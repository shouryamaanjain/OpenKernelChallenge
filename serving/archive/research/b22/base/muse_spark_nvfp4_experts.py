"""Routed NVFP4 experts of one Muse Spark expert-parallel rank as one persistent kernel.

One launch replaces the Marlin chain (align, gate/up GEMM, SiLU, down GEMM, post-expert
finalize) for W4A16 on Hopper. The weights stay NVFP4: `pack_muse_spark_nvfp4_experts`
only permutes codes and re-encodes block scales exactly into the unit layout the kernel
streams with TMA. Every BF16 rounding point of the Marlin chain is kept, so outputs differ
from it only by fp32 summation order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.arch import get_activation_cuda_cflags
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Fixed by the kernel: one EP8 rank of Muse Spark Open.
NUM_LOCAL_EXPERTS = 32
HIDDEN_SIZE = 4096
TOP_K = 8
# The post-expert RMSNorm the kernel applies: weight first, then normalize with this eps.
POST_NORM_EPS = 1e-8
# Tokens per launch (kernel MAXM): the route lists must fit in shared memory.
_MAX_TOKENS_PER_LAUNCH = 1024
_MAX_PAIRS = _MAX_TOKENS_PER_LAUNCH * TOP_K
# The route-row build takes one local route per row, so a launch holds as many rows as
# the token builds hold (token, slot) pairs. A token's rows stay in one launch: the next
# token opens a new launch once this many rows are laid out.
_MAX_ROWS_PER_LAUNCH = _MAX_PAIRS
_LAUNCH_FILL_ROWS = _MAX_ROWS_PER_LAUNCH - (TOP_K - 1)
_PADDING_ROW_ID = -1  # no rank's local expert
# Packed operand tiles: every route plus padding of each expert pass to 64 rows.
_TILE_SCRATCH_BYTES = (_MAX_PAIRS + 64 * 160) * 2 * HIDDEN_SIZE
_SENTINEL = -1  # 0xFFFF in the BF16 scratch rows: not written yet
_CTRL_INTS = 1024  # the kernel's control counters
# Kernel WMIN: an expert needs this many tokens to take the wide-tile path.
_WIDE_PATH_MIN_TOKENS = 9
# Kernel MAX_CALL_TOKENS of the multi-pass build: its 64 (expert, pass) entries hold
# every routing of this many tokens.
_MULTI_PASS_MAX_TOKENS = 32
_MAX_CTAS = 135  # kernel MAX_CTAS: the persistent grid its schedule arrays hold
_GRANULE_BYTES = 1152  # 16 rows x 128 columns: 1024 B of codes + 128 B of scales


class MuseSparkNvfp4ExpertsScratch(msgspec.Struct, frozen=True):
    """Per-device scratch shared by every layer (0.57 GB); calls on a device must be
    serialized. Allocate it while the weights load: the first use may be inside a
    CUDA graph capture, and the KV pool is sized from what is free after loading."""

    inter: torch.Tensor
    zbuf: torch.Tensor
    token_tiles: torch.Tensor
    inter_tiles: torch.Tensor
    prev_routes: torch.Tensor
    ctrl: torch.Tensor
    num_blocks: int


@cache_once
def muse_spark_nvfp4_experts_scratch(
    device: torch.device,
) -> MuseSparkNvfp4ExpertsScratch:
    rows = 2 * (_MAX_PAIRS + 1)

    def sentinel_rows() -> torch.Tensor:
        filled = torch.full(
            (rows, HIDDEN_SIZE), _SENTINEL, dtype=torch.int16, device=device
        )
        return filled.view(torch.bfloat16)

    return MuseSparkNvfp4ExpertsScratch(
        inter=sentinel_rows(),
        zbuf=sentinel_rows(),
        token_tiles=torch.zeros(_TILE_SCRATCH_BYTES, dtype=torch.uint8, device=device),
        inter_tiles=torch.zeros(_TILE_SCRATCH_BYTES, dtype=torch.uint8, device=device),
        prev_routes=torch.full(
            (2 * _MAX_PAIRS,), NUM_LOCAL_EXPERTS, dtype=torch.uint8, device=device
        ),
        ctrl=torch.zeros(_CTRL_INTS, dtype=torch.int32, device=device),
        num_blocks=min(
            torch.cuda.get_device_properties(device).multi_processor_count, _MAX_CTAS
        ),
    )


class RouteRows(msgspec.Struct, frozen=True):
    """A call's local routes as one row each, in (token, slot) order, for the route-row
    build. Launch ``l`` is rows ``[l * 8192, (l + 1) * 8192)`` and holds exactly the
    routes of tokens ``[launch_tokens[l], launch_tokens[l + 1])``."""

    row_ids: torch.Tensor  # int32 [launches * 8192], _PADDING_ROW_ID on unused rows
    row_weights: torch.Tensor  # fp32 [launches * 8192]
    row_token: torch.Tensor  # int32 [launches * 8192]
    token_rows: torch.Tensor  # int32 [tokens]: first row | number of rows << 24
    launch_tokens: torch.Tensor  # int32 [launches + 1]


def _variant(num_tokens: int) -> tuple[str, tuple[str, ...]]:
    # Batches too small for any expert to take the wide-tile path get builds without
    # it: its code alone costs several percent of a call. All bounds are what the
    # builds can hold, not tuning points.
    if num_tokens < _WIDE_PATH_MIN_TOKENS:
        return "rows8", ("-DA_PATH_ONLY", "-DEARLYARR")
    if num_tokens <= _MULTI_PASS_MAX_TOKENS:
        return "rows32", ("-DA_PATH_ONLY", "-DMPASS", "-DEARLYARR")
    if num_tokens <= _MAX_TOKENS_PER_LAUNCH:
        return "full", ()
    return "routes", ("-DTOPK_N=1",)


@cache_once
def _jit_module(variant: str, flags: tuple[str, ...]) -> Module:
    route_rows = variant == "routes"
    return load_jit(
        "muse_spark_nvfp4_experts",
        variant,
        cuda_files=["muse_spark/nvfp4_experts.cuh"],
        extra_cuda_cflags=[
            *get_activation_cuda_cflags(),
            f"-DMAXM_N={_MAX_ROWS_PER_LAUNCH if route_rows else _MAX_TOKENS_PER_LAUNCH}",
            *flags,
        ],
        cuda_wrappers=[
            (
                "forward",
                "muse_spark_nvfp4_experts_rows_forward"
                if route_rows
                else "muse_spark_nvfp4_experts_forward",
            )
        ],
    )


def _scale_bytes(scale: torch.Tensor) -> torch.Tensor:
    """E4M3 block scales -> the E5M3 bytes Marlin keeps (nvfp4_marlin_process_scales).

    The high byte of ``fp16(scale * 2^7) << 1``: 5 exponent bits (bias 15) and 3 mantissa
    bits, exact for every finite E4M3 value; the sign is shifted out, as in Marlin.
    """
    half = scale.to(torch.bfloat16).to(torch.half) * 128.0
    return (half.view(torch.int16) << 1).view(torch.uint8)[..., 1::2].to(torch.int64)


def _place_code_bits(
    cv: torch.Tensor, m: int, e0: int, e1: int, s: int
) -> torch.Tensor:
    return (
        ((cv & 1) << m)
        | (((cv >> 1) & 1) << e0)
        | (((cv >> 2) & 1) << e1)
        | (((cv >> 3) & 1) << s)
    )


def _pack_matrix(w: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """One expert's matrix: w uint8 [R, K/2], sf e4m3 [R, K/16], rows [n_mt, 16] (row of each m-tile row)
    -> uint8 [n_mt, 32 granules, 1152]: granule G covers K [128 G, 128 G + 128): codes [chunk 2][lane 32][16 B]
    (a lane's word holds its 8 codes of one mma k-step), then scales [lane 32][chunk 2][rows g, g + 8]."""
    dev = w.device
    R = w.shape[0]
    K = w.shape[1] * 2
    assert K == HIDDEN_SIZE
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, K).to(torch.int32)
    # A zero block scale makes the block zero whatever its codes are.
    codes.mul_((sf.float() != 0).repeat_interleave(16, dim=1))
    sbytes = _scale_bytes(sf)
    n_mt = rows.shape[0]
    lane = torch.arange(32, device=dev)
    g, c = lane // 4, lane % 4
    p = torch.arange(8, device=dev).view(8, 1, 1, 1)
    j = torch.arange(8, device=dev).view(1, 8, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 1, 4)
    k0 = (512 * p + 64 * j + 16 * c.view(1, 1, 32, 1) + 4 * s).view(1, 8, 8, 32, 4)
    rg = rows[:, g].view(n_mt, 1, 1, 32, 1)
    rh = rows[:, g + 8].view(n_mt, 1, 1, 32, 1)
    # bit positions (m, e0, e1, s) per code: a0 in place, a1 / a2 rotated left by 10 / 13, a3 via the multiply spread
    word = (
        _place_code_bits(codes[rg, k0], 6, 7, 8, 15)
        | _place_code_bits(codes[rg, k0 + 1], 22, 23, 24, 31)
        | _place_code_bits(codes[rh, k0], 28, 29, 30, 5)
        | _place_code_bits(codes[rh, k0 + 1], 12, 13, 14, 21)
        | _place_code_bits(codes[rg, k0 + 2], 25, 26, 27, 2)
        | _place_code_bits(codes[rg, k0 + 3], 9, 10, 11, 18)
        | _place_code_bits(codes[rh, k0 + 2], 4, 0, 1, 3)
        | _place_code_bits(codes[rh, k0 + 3], 20, 16, 17, 19)
    )
    # word: int32 [n_mt, 8p, 8j, 32, 4]
    code_bytes = (
        word.contiguous().view(torch.uint8).view(n_mt, 32, 1024)
    )  # j = 2 G' + jj: granule 4p + G'
    # scales: [n_mt, 8p, 32 lanes, 8j, 2 (rows g, g+8)] of block 32p + 4j + c
    h = torch.arange(2, device=dev)
    srow = rows[:, (g.view(32, 1) + 8 * h.view(1, 2))].view(n_mt, 1, 32, 1, 2)
    blk = (
        32 * torch.arange(8, device=dev).view(8, 1, 1, 1)
        + 4 * torch.arange(8, device=dev).view(1, 1, 8, 1)
        + c.view(1, 32, 1, 1)
    ).view(1, 8, 32, 8, 1)
    sc = (
        sbytes[srow, blk]
        .to(torch.uint8)
        .view(n_mt, 8, 32, 4, 2, 2)
        .permute(0, 1, 3, 2, 4, 5)
    )
    scale_bytes = sc.contiguous().view(n_mt, 32, 128)
    return torch.cat([code_bytes, scale_bytes], dim=-1).contiguous()


def kernel_global_scale(global_scale: torch.Tensor) -> torch.Tensor:
    """Per-expert fp32 scale the kernel multiplies by: 2^7 x the BF16 global scale."""
    return (global_scale.to(torch.bfloat16).to(torch.float32) * 128.0).contiguous()


def pack_muse_spark_nvfp4_experts(
    *,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack NVFP4 expert weights into the kernel's unit layout.

    ``w13`` is uint8 ``[experts, 2 * 4096, 4096 / 2]`` (two E2M1 codes per byte, gate rows
    then up rows) with E4M3 block scales ``[experts, 2 * 4096, 4096 / 16]``; ``w2`` and its
    scales likewise for ``[experts, 4096, ...]``. Returns uint8 ``[experts, 512, 32, 1152]``
    and ``[experts, 256, 32, 1152]``: one unit per 16 output rows (8 gate + 8 up rows for
    w13) holding 32 granules of 128 input columns, 1024 B of codes then 128 B of scales.
    """
    device = w13.device
    inter = w13.shape[1] // 2
    lane8 = torch.arange(8, device=device)
    unit = torch.arange(inter // 8, device=device).view(-1, 1)
    rows13 = torch.cat([8 * unit + lane8, inter + 8 * unit + lane8], dim=1)
    rows2 = 16 * torch.arange(w2.shape[1] // 16, device=device).view(
        -1, 1
    ) + torch.arange(16, device=device)
    num_experts = w13.shape[0]
    packed13 = torch.empty(
        (num_experts, rows13.shape[0], 32, _GRANULE_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    packed2 = torch.empty(
        (num_experts, rows2.shape[0], 32, _GRANULE_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    for e in range(num_experts):
        packed13[e] = _pack_matrix(w13[e], w13_scale[e], rows13)
        packed2[e] = _pack_matrix(w2[e], w2_scale[e], rows2)
    return packed13, packed2


def _route_rows(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, local_start: int
) -> RouteRows:
    """Lay the local routes out for the route-row build. Shapes depend on the token
    count only and nothing syncs with the host, so this is CUDA-graph safe."""
    num_tokens = topk_ids.shape[0]
    device = topk_ids.device
    # Enough launches for every slot being local.
    num_launches = -(-num_tokens * TOP_K // _LAUNCH_FILL_ROWS)
    num_rows = num_launches * _MAX_ROWS_PER_LAUNCH
    local_ids = topk_ids - local_start
    is_local = (local_ids >= 0) & (local_ids < NUM_LOCAL_EXPERTS)
    slot_rank = torch.cumsum(is_local, dim=1, dtype=torch.int32)
    counts = slot_rank[:, -1]
    ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    # A token's first row if the routes were packed without gaps.
    starts = ends - counts
    # Launch l begins with the first token whose packed first row reaches l * fill, so
    # its rows span less than fill + TOP_K - 1 <= 8192 and no token is split.
    fills = torch.arange(num_launches, dtype=torch.int32, device=device)
    first_tokens = torch.searchsorted(starts, fills * _LAUNCH_FILL_ROWS)
    launch_tokens = torch.cat([first_tokens, first_tokens.new_full((1,), num_tokens)])
    launch = torch.div(starts, _LAUNCH_FILL_ROWS, rounding_mode="floor")
    launch_start = torch.cat([starts, ends[-1:]])[first_tokens]
    first_rows = launch * _MAX_ROWS_PER_LAUNCH + (starts - launch_start[launch.long()])
    # Slots without a local expert all write one spare row past the end.
    rows = torch.where(is_local, first_rows[:, None] + slot_rank - 1, num_rows)
    rows = rows.flatten().long()

    def scattered(values: torch.Tensor, fill: int) -> torch.Tensor:
        table = torch.full((num_rows + 1,), fill, dtype=values.dtype, device=device)
        return table.scatter_(0, rows, values.flatten())[:num_rows]

    tokens = torch.arange(num_tokens, dtype=torch.int32, device=device)
    return RouteRows(
        row_ids=scattered(topk_ids, _PADDING_ROW_ID),
        row_weights=scattered(topk_weights, 0),
        row_token=scattered(tokens[:, None].expand(-1, TOP_K), 0),
        token_rows=first_rows | (counts << 24),
        launch_tokens=launch_tokens.to(torch.int32),
    )


@debug_kernel_api
def muse_spark_nvfp4_experts(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    post_norm_weight: torch.Tensor,
    local_start: int,
) -> torch.Tensor:
    """Weighted sum of the post-normed outputs of the local experts each token routes to.

    ``hidden_states`` is bf16 ``[tokens, 4096]`` after the pre-expert norm, ``topk_ids``
    int32 ``[tokens, 8]`` global expert ids, ``topk_weights`` fp32 ``[tokens, 8]``. The
    local experts are ``local_start .. local_start + 31``; ``w13`` / ``w2`` come from
    `pack_muse_spark_nvfp4_experts`, ``w13_scale`` / ``w2_scale`` are fp32 ``[32]`` holding
    128 x the BF16 global scales, ``post_norm_weight`` fp32 ``[4096]``. Tokens without a
    local expert get zeros.
    """
    num_tokens = hidden_states.shape[0]
    scratch = muse_spark_nvfp4_experts_scratch(hidden_states.device)
    variant, flags = _variant(num_tokens)
    out = torch.empty_like(hidden_states)
    operands = (
        w13,
        w2,
        w13_scale,
        w2_scale,
        post_norm_weight,
        scratch.inter,
        scratch.zbuf,
        scratch.token_tiles,
        scratch.inter_tiles,
        scratch.prev_routes,
        scratch.ctrl,
        out,
        local_start,
        scratch.num_blocks,
    )
    if num_tokens > _MAX_TOKENS_PER_LAUNCH:
        # Several launches: each streams every expert its rows route to, so a launch is
        # filled with routes (8192), not tokens.
        route_rows = _route_rows(topk_ids, topk_weights, local_start)
        _jit_module(variant, flags).forward(
            hidden_states,
            route_rows.row_ids,
            route_rows.row_weights,
            route_rows.row_token,
            route_rows.token_rows,
            route_rows.launch_tokens,
            *operands,
        )
    else:
        _jit_module(variant, flags).forward(
            hidden_states, topk_ids, topk_weights, *operands
        )
    return out
