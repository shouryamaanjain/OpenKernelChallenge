"""Speculative-verify attention of one Muse Spark attention-TP rank as one launch per layer.

For target-verify forwards of 8 tokens per request on Hopper, one kernel replaces the
chain fused QK-norm (+ RoPE), FP8 KV cache write, FlashAttention-3 and RMS-norm gate.
Every rounding point of that chain is kept: the query and the new cache rows are the
chain's bit for bit, and the output differs from it only by fp32 summation order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (
    qk_norm_triton_config,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Fixed by the kernels: tokens per request, head width, query heads per KV head.
BLOCK_TOKENS = 8
HEAD_DIM = 64
Q_HEADS_PER_KV_HEAD = 8
# Muse Spark's sliding window (keys a query sees, itself included); lean8s splits exactly
# this window over 16 CTAs.
_LEAN_WINDOW = 2048
_ATTN8, _ATTN8_WIDE, _LEAN8 = 0, 1, 2
# fp32 values one cluster hands to the cross-cluster merge: 128 query rows x (64 + max, sum, pad).
_PARTIAL_VALUES = 128 * 68
# Sliding layers take one cluster per request; larger clusters are faster while every
# request's cluster still runs in the first wave. Measured on H100.
_SLIDING_CLUSTER_SIZES = (12, 6, 3)
# attn8w alternates key tiles between its two consumers, which pays once a CTA's share
# of a full-length context is long. Measured on H100: the crossover lies between 2,200
# and 3,300 keys per CTA.
_WIDE_MIN_KEYS_PER_CTA = 3072
_FULL_CLUSTER_SIZES = (16, 8, 4, 2, 1)
# merge_global in the kernel takes at most this many clusters per request.
_MAX_CLUSTERS_PER_REQUEST = 16


class VerifyAttentionPlan(msgspec.Struct, frozen=True):
    """Launch plan of one (requests, layer type): static, so it is CUDA-graph safe."""

    kernel: int
    num_clusters: int
    cluster_size: int
    norm_lanes: int


class VerifyAttentionInputs(msgspec.Struct, frozen=True):
    """One layer's arguments of `muse_spark_verify_attention` besides qkv and positions."""

    cos_sin_cache: Optional[torch.Tensor]
    cache_seqlens: torch.Tensor
    page_table: torch.Tensor
    cache_loc: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    plan: VerifyAttentionPlan
    window: int
    qk_scale: float
    eps: float


class VerifyAttentionWorkspace(msgspec.Struct, frozen=True):
    """Per-device buffers shared by every layer; calls on a device must be serialized."""

    partials: torch.Tensor
    counters: torch.Tensor
    unit_scale: torch.Tensor


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=["muse_spark/verify_attention.cuh"],
        cuda_wrappers=[
            ("forward", "muse_spark_verify_attention_forward"),
            ("max_active_clusters", "muse_spark_verify_attention_max_active_clusters"),
        ],
    )


@cache_once
def _max_active_clusters(kernel: int, cluster_size: int, device: torch.device) -> int:
    with torch.cuda.device(device):
        return int(_jit_module().max_active_clusters(kernel, cluster_size))


def _qk_norm_lanes(num_requests: int, num_kv_heads: int) -> int:
    """Lanes per row of the Triton QK-norm this replaces; they fix its fp32 sum order."""
    heads = (Q_HEADS_PER_KV_HEAD + 1) * num_kv_heads
    block_m, num_warps = qk_norm_triton_config(BLOCK_TOKENS * num_requests * heads)
    return num_warps * 32 // block_m


def _sliding_plan(
    num_requests: int, window: int, num_kv_heads: int, device: torch.device
) -> tuple[int, int, int]:
    # lean8s runs each request's window on 2 clusters of 16 small CTAs per KV head. It
    # wins while they all run in the first wave (measured on H100: 5.4-10.6 us against
    # attn8's 11.3 from 1 request up to the 4 that fill the device).
    if window == _LEAN_WINDOW and _max_active_clusters(
        kernel=_LEAN8, cluster_size=16, device=device
    ) >= (2 * num_kv_heads * num_requests):
        return _LEAN8, 1, 16
    num_launched = num_requests * num_kv_heads // 2
    for cluster_size in _SLIDING_CLUSTER_SIZES:
        if (
            _max_active_clusters(
                kernel=_ATTN8, cluster_size=cluster_size, device=device
            )
            >= num_launched
        ):
            break
    return _ATTN8, 1, cluster_size


def _full_plan(
    num_requests: int, num_kv_heads: int, max_context: int, device: torch.device
) -> tuple[int, int, int]:
    """The split with the most CTAs per request that runs in one wave: as many
    clusters per request as fit, of the largest cluster size among equals."""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    num_launched = num_requests * num_kv_heads // 2
    ctas_per_request = max(1, (num_sms // 8 * 8) // num_launched)
    best = (0, 1, 1)
    for cluster_size in _FULL_CLUSTER_SIZES:
        if cluster_size > ctas_per_request:
            continue
        # attn8 and attn8w have the same footprint, so one occupancy query serves both.
        num_clusters = min(
            ctas_per_request // cluster_size,
            _max_active_clusters(
                kernel=_ATTN8, cluster_size=cluster_size, device=device
            )
            // num_launched,
            _MAX_CLUSTERS_PER_REQUEST,
        )
        if num_clusters * cluster_size > best[0]:
            best = (num_clusters * cluster_size, num_clusters, cluster_size)
    wide = max_context >= _WIDE_MIN_KEYS_PER_CTA * max(best[0], 1)
    return (_ATTN8_WIDE if wide else _ATTN8), best[1], best[2]


@cache_once
def verify_attention_plan(
    num_requests: int,
    window: int,
    num_kv_heads: int,
    max_context: int,
    device: torch.device,
) -> Optional[VerifyAttentionPlan]:
    """Plan for a sliding layer (``window`` keys per query, itself included) or a full
    layer (``window`` 0) of contexts up to ``max_context`` tokens; None when the kernels
    do not cover it on this device."""
    norm_lanes = _qk_norm_lanes(num_requests=num_requests, num_kv_heads=num_kv_heads)
    if norm_lanes not in (16, 32):
        return None
    if window:
        kernel, num_clusters, cluster_size = _sliding_plan(
            num_requests=num_requests,
            window=window,
            num_kv_heads=num_kv_heads,
            device=device,
        )
    else:
        kernel, num_clusters, cluster_size = _full_plan(
            num_requests=num_requests,
            num_kv_heads=num_kv_heads,
            max_context=max_context,
            device=device,
        )
    if (
        _max_active_clusters(kernel=kernel, cluster_size=cluster_size, device=device)
        == 0
    ):
        return None
    return VerifyAttentionPlan(
        kernel=kernel,
        num_clusters=num_clusters,
        cluster_size=cluster_size,
        norm_lanes=norm_lanes,
    )


@cache_once
def verify_attention_workspace(device: torch.device) -> VerifyAttentionWorkspace:
    """Allocate before CUDA-graph capture. A plan with several clusters per request
    launches them all in one wave, so the SM count bounds every size here."""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return VerifyAttentionWorkspace(
        partials=torch.zeros(
            num_sms * _PARTIAL_VALUES, dtype=torch.float32, device=device
        ),
        counters=torch.zeros(num_sms, dtype=torch.int32, device=device),
        unit_scale=torch.ones(1, dtype=torch.float32, device=device),
    )


@debug_kernel_api
def muse_spark_verify_attention(
    *,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    cache_seqlens: torch.Tensor,
    page_table: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    plan: VerifyAttentionPlan,
    window: int,
    qk_scale: float,
    eps: float,
) -> torch.Tensor:
    """Gated, normed attention output ``[8 B, 8 Hkv * 64]`` bf16 of a verify block.

    ``qkv`` is bf16 ``[8 B, (16 Hkv + 2 Hkv) * 64]`` (q, k, v, gate; request-major),
    ``positions`` int64 ``[8 B]``, ``cos_sin_cache`` fp32 ``[max_position, 64]`` on RoPE
    layers and None otherwise, ``cache_seqlens`` int32 ``[B]`` counting the block,
    ``page_table`` int32 ``[B, W]`` and ``cache_loc`` int64 ``[8 B]`` with page size 1,
    ``k_cache`` / ``v_cache`` fp8 e4m3 ``[rows, Hkv * 64]`` (the block's rows are
    written). ``window`` is the keys a query sees including itself on a sliding layer
    (RoPE on) and 0 on a full layer (RoPE off).
    """
    workspace = verify_attention_workspace(qkv.device)
    out = torch.empty(
        (qkv.shape[0], Q_HEADS_PER_KV_HEAD * k_cache.shape[1]),
        dtype=qkv.dtype,
        device=qkv.device,
    )
    _jit_module().forward(
        qkv,
        positions,
        cos_sin_cache,
        cache_seqlens,
        page_table,
        cache_loc,
        k_cache,
        v_cache,
        workspace.unit_scale,
        workspace.unit_scale,
        workspace.partials,
        workspace.counters,
        out,
        plan.kernel,
        plan.num_clusters,
        plan.cluster_size,
        window,
        plan.norm_lanes,
        qk_scale,
        eps,
    )
    return out
