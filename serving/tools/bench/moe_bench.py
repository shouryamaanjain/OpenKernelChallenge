"""Time the Muse Spark NVFP4 Marlin MoE path at one TP8/EP8 rank's shapes.

Run inside the okc-serve container, e.g.
    PYTHONPATH=/work/serving/sglang/python python /work/serving/rig/bench/moe_bench.py --tokens 8,32,128,256

Builds one MuseSpark1xFp4Experts layer the way test_moe_wna16_marlin.py does (random NVFP4
weights, Marlin repack), then times CUDA-graph replays with a cold L2 before every replay:
the whole `_forward_marlin`, and each stage on its own.
"""

import argparse
import contextlib
import fcntl
import statistics
import sys
from types import SimpleNamespace

import torch

_FLUSH = None
BLOCK_M = 0  # 0 = stock heuristic


def flush_l2():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.ones(64 << 20, dtype=torch.float32, device="cuda")  # 256 MB > L2
    _FLUSH.sum()


_POOL = None


def capture(fn):
    # One memory pool for every graph: cuBLAS keeps a single workspace per handle, and a
    # graph captured into its own pool faults on replay once a later capture moves it.
    global _POOL
    if _POOL is None:
        _POOL = torch.cuda.graph_pool_handle()
    fn()  # warm: JIT compile, lazy init
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=_POOL):
        out = fn()
    torch.cuda.synchronize()
    return g, out


def time_graphs(graphs, reps, fixed=0.0):
    events = [[] for _ in graphs]
    order = list(range(len(graphs)))
    for r in range(reps):
        for i in order if r % 2 == 0 else order[::-1]:
            flush_l2()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            graphs[i].replay()
            b.record()
            events[i].append((a, b))
    torch.cuda.synchronize()
    return [
        statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev) - fixed
        for ev in events
    ]


def fixed_cost(reps):
    x = torch.zeros(1, device="cuda")

    def f():
        x.add_(1)

    g, _ = capture(f)
    return time_graphs([g], reps)[0]


_LOCK_FILE = None


def hold_gpu_lock(path="/work/.gpu.lock"):
    """Take the shared GPU lock for the rest of the process; call before touching the GPU."""
    global _LOCK_FILE
    if _LOCK_FILE is None:
        _LOCK_FILE = open(path, "w")
        fcntl.flock(_LOCK_FILE, fcntl.LOCK_EX)


@contextlib.contextmanager
def gpu_lock(path="/work/.gpu.lock"):
    hold_gpu_lock(path)
    yield


def build_layer(local_experts, global_experts, hidden, intermediate, dtype, seed, keep_refs=False):
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin,
    )
    from sglang.test.test_marlin_utils import make_nvfp4_weight_and_ref

    torch.manual_seed(seed)
    layer = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    torch.nn.Module.__init__(layer)
    layer.quant_config = SimpleNamespace(group_size=16)
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.params_dtype = dtype
    layer.hidden_size = hidden
    layer.intermediate_size_per_partition = intermediate
    layer.num_local_experts = local_experts
    layer.global_num_experts = global_experts
    expert_map = None
    if local_experts != global_experts:
        expert_map = torch.full((global_experts,), -1, dtype=torch.int32, device="cuda")
        expert_map[:local_experts] = torch.arange(local_experts, dtype=torch.int32)
    layer._expert_map = expert_map
    layer.use_experts_kernel = False  # port tree: keep the Marlin path for comparisons
    for prefix, n, k in (("w13", 2 * intermediate, hidden), ("w2", hidden, intermediate)):
        packed, scales, gscales = [], [], []
        for _ in range(local_experts):
            p, s, g, ref = make_nvfp4_weight_and_ref(n, k, dtype)
            if keep_refs:
                layer.__dict__.setdefault(f"_ref_{prefix}", []).append(ref)
            del ref
            packed.append(p)
            scales.append(s)
            gscales.append(g)
        for suffix, tensors in (
            ("weight", packed),
            ("weight_scale", scales),
            ("weight_scale_2", gscales),
        ):
            setattr(
                layer,
                f"{prefix}_{suffix}",
                torch.nn.Parameter(torch.stack(tensors), requires_grad=False),
            )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    post = MuseSpark1xRMSNormWithInputScale(hidden, eps=1e-8).to("cuda", dtype)
    post.weight.data.copy_(torch.linspace(0.5, 1.5, hidden, device="cuda", dtype=dtype))
    layer._post_expert_norm = post
    layer._post_expert_norm_weight = post.weight.detach()
    layer._post_expert_norm_eps = post.eps
    layer._post_expert_norm_weight_first = True
    pre = MuseSpark1xRMSNorm(hidden, eps=1e-5).to("cuda", dtype)
    # The norm weight is created uninitialised (zeros in practice): without this every
    # activation, and so every output, is exactly 0 and output comparisons are vacuous.
    pre.weight.data.copy_(torch.linspace(0.5, 1.5, hidden, device="cuda", dtype=dtype))
    return layer, post, pre


def make_routes(tokens, topk, global_experts, skew, gen):
    """Global top-k ids per token; skew > 0 concentrates routing on few experts (Zipf-like)."""
    if skew <= 0:
        p = torch.ones(global_experts)
    else:
        p = 1.0 / torch.arange(1, global_experts + 1, dtype=torch.float64) ** skew
        p = p[torch.randperm(global_experts, generator=gen)]
    ids = torch.multinomial(
        p.expand(tokens, -1).float(), topk, replacement=False, generator=gen
    )
    return ids.to(device="cuda", dtype=torch.int32)


def stage_fns(layer, x, weights, ids, post, pre):
    """Closures for each stage of `_marlin_expert_outputs` + finalize, mirroring its calls."""
    from sgl_kernel.scalar_type import scalar_types

    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        _map_topk_ids_to_local_experts,
    )
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    num_tokens, size_k = x.shape
    topk = ids.shape[1]
    size_n = layer.intermediate_size_per_partition
    gemm1_n = 2 * size_n
    expert_map = layer._expert_map
    if hasattr(M, "_marlin_block_size_m"):  # patched tree: sized by this rank's share
        block_size_m = M._marlin_block_size_m(num_tokens * topk / layer.global_num_experts)
    else:
        for block_size_m in M._MARLIN_BLOCK_SIZE_M_CANDIDATES:
            if num_tokens * topk / layer.num_local_experts / block_size_m < 0.9:
                break
    if BLOCK_M:
        block_size_m = BLOCK_M
    st = SimpleNamespace(block_size_m=block_size_m)
    st.h = pre(x)
    st.local = _map_topk_ids_to_local_experts(ids.to(torch.int32), expert_map).contiguous()
    st.w = weights.to(torch.float32).contiguous()
    st.workspace = marlin_make_workspace(x.device, max_blocks_per_sm=4)
    st.cache2 = torch.empty((num_tokens * topk, size_n), device="cuda", dtype=x.dtype)
    st.cache13 = torch.empty(
        (num_tokens * topk * max(gemm1_n, size_k),), device="cuda", dtype=x.dtype
    )
    st.cache1 = st.cache13[: num_tokens * topk * gemm1_n].view(-1, gemm1_n)
    st.cache3 = st.cache13[: num_tokens * topk * size_k].view(-1, size_k)

    def prenorm():
        st.h = pre(x)
        return st.h

    def align():
        st.local = _map_topk_ids_to_local_experts(
            ids.to(torch.int32), expert_map
        ).contiguous()
        st.sorted, st.eids, st.npad = moe_align_block_size(
            st.local, block_size_m, layer.global_num_experts,
            return_inactive_prefix_count=False,
        )
        return st.sorted

    def gemm(a, c, w, s, s2, n, k, m, tk):
        return moe_wna16_marlin_gemm(
            a, c, w, None, s, s2, None, None, None, st.workspace,
            st.sorted, st.eids, st.npad, st.w,
            moe_block_size=block_size_m, top_k=tk, mul_topk_weights=False, is_ep=True,
            b_q_type=scalar_types.float4_e2m1f, size_m=m, size_n=n, size_k=k,
            is_k_full=True, use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False,
            expert_ids_are_sorted=True, has_inactive_prefix_count=False,
        )

    def gemm1():
        return gemm(st.h.contiguous(), st.cache1, layer.w13_weight, layer.w13_weight_scale,
                    layer.w13_weight_scale_2, gemm1_n, size_k, num_tokens, topk)

    def silu():
        silu_and_mul(st.cache1.view(-1, gemm1_n), st.cache2,
                     expert_ids=st.local.view(-1), expert_step=1)
        return st.cache2

    def gemm2():
        st.out = gemm(st.cache2, st.cache3, layer.w2_weight, layer.w2_weight_scale,
                      layer.w2_weight_scale_2, size_k, size_n, num_tokens * topk, 1
                      ).view(num_tokens, topk, size_k)
        return st.out

    def finalize():
        return fused_post_expert_norm_weighted_sum(
            st.out, weights, norm_weight=layer._post_expert_norm_weight,
            eps=layer._post_expert_norm_eps, weight_first=True, slot_expert_ids=st.local,
        )

    return st, [("prenorm", prenorm), ("align", align), ("gemm1", gemm1), ("silu", silu),
                ("gemm2", gemm2), ("finalize", finalize)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="8,32,128,256")
    ap.add_argument("--local-experts", type=int, default=32)
    ap.add_argument("--global-experts", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--intermediate", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--block-m", type=int, default=0, help="force Marlin moe_block_size")
    args = ap.parse_args()

    if not args.no_lock:
        hold_gpu_lock()
    import sglang

    global BLOCK_M
    BLOCK_M = args.block_m
    if BLOCK_M:
        from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M

        M._MARLIN_BLOCK_SIZE_M_CANDIDATES = (BLOCK_M,)
    print("sglang from", sglang.__file__, "| device", torch.cuda.get_device_name(0))
    dtype = torch.bfloat16
    layer, post, pre = build_layer(
        args.local_experts, args.global_experts, args.hidden, args.intermediate, dtype, args.seed
    )
    gen = torch.Generator().manual_seed(args.seed)
    lock = contextlib.nullcontext() if args.no_lock else gpu_lock()
    with lock, torch.inference_mode():
        fixed = fixed_cost(args.reps)
        print(f"graph fixed cost {fixed:.1f} us (subtracted)")
        for tokens in [int(t) for t in args.tokens.split(",")]:
            x = torch.randn((tokens, args.hidden), device="cuda", dtype=dtype) / 20
            ids = make_routes(tokens, args.topk, args.global_experts, args.skew, gen)
            weights = torch.rand((tokens, args.topk), device="cuda") + 0.1
            local = int((ids < args.local_experts).sum())
            distinct = int(torch.unique(ids[ids < args.local_experts]).numel())

            def full():
                return layer._forward_marlin(x, weights, ids, post, pre_expert_norm=pre)

            g_full, out = capture(full)
            st, stages = stage_fns(layer, x, weights, ids, post, pre)
            graphs = []
            for _, fn in stages:
                g, _ = capture(fn)
                graphs.append(g)
            t = time_graphs([g_full] + graphs, args.reps, fixed)
            parts = "  ".join(f"{n} {v:6.1f}" for (n, _), v in zip(stages, t[1:]))
            print(
                f"T={tokens:4d} local_routes={local:4d} distinct_local_experts={distinct:2d} "
                f"block_m={st.block_size_m:2d} | full {t[0]:7.1f} us | {parts} | "
                f"sum {sum(t[1:]):7.1f} | finite={bool(torch.isfinite(out).all())}"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
