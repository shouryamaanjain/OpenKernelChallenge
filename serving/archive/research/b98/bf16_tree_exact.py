"""PL9q11 change 2, exactness and cost: the TREE's own MuseSpark1xMoE._sorted_bf16_experts (imported from the tree on
PYTHONPATH) against the tree's MuseSpark1xBf16Experts forward (stock's fused Triton experts, H200 configs), one rank's
judge shapes (32 of 256 experts, 4096 wide, top-8), at part sizes of 4,096-8,192 rows.

Run inside okc-serve with the tree first on PYTHONPATH (rig shim for the image's Rust extensions):
    PYTHONPATH=/work/serving/rig/shim:/work/serving/snap-PL9q11/python RIG_STOCK_EXT_DIR=/sgl-workspace/sglang/python \
      python bf16_tree_exact.py [--rows 4096,...] [--routes NPY] [--reps 20]
Per case: unequal elements (exact count), max |diff| in bf16 ulps of the larger value, and for the timed cases the
median time and peak allocation of both paths.
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="4096,4104,5120,6000,6144,7168,8184,8192")
    ap.add_argument("--routes", default="/work/serving/rig/real/analysis/routes_prompt_night1.npy")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as C
    from sglang.srt.layers.muse_spark import muse_spark_expert_lending as EL
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    from sglang.srt.models import muse_spark as M
    from sglang.srt.runtime_context import get_context

    print(f"tree module: {M.__file__}; threshold {M._SP_SORTED_BF16_MIN_TOKENS}, block {M._SP_SORTED_BF16_BLOCK}")
    C.get_device_name = lambda *a, **k: "NVIDIA H200"
    ctx = get_context().override_server_args(
        model_path="dummy", device="cuda", moe_runner_backend="auto",
        ep_dispatch_algorithm=None, enable_eplb=False, enable_waterfill=False,
    )
    ctx.__enter__()
    torch.manual_seed(0)
    dtype = torch.bfloat16
    L, G, H, K = 32, 256, 4096, 8
    experts = MuseSpark1xBf16Experts(
        num_experts=G, num_local_experts=L, local_expert_offset=0,
        expert_hidden_size=H, intermediate_size=H, top_k=K,
    ).to("cuda", dtype)
    with torch.no_grad():
        for p in (experts.gate_up_proj, experts.down_proj):
            for e in range(L):
                p.data[e].normal_(0, 0.02)
    post = MuseSpark1xRMSNormWithInputScale(H, eps=1e-8).to("cuda", dtype)
    post.weight.data.copy_(torch.linspace(0.5, 1.5, H, device="cuda", dtype=dtype))
    experts.post_expert_norm = post
    experts.prepare_trtllm_weights(post)
    print(f"runner: triton={experts.use_triton} trtllm={experts.use_trtllm}")
    assert experts.use_triton

    class Moe:  # what _sorted_bf16_experts reads from its MuseSpark1xMoE
        side_stream = None
        _side_stream = M.MuseSpark1xMoE._side_stream

    moe = Moe()
    moe.experts = experts
    rec = np.load(args.routes, mmap_mode="r")
    gen = torch.Generator().manual_seed(0)

    def routes_of(ids):
        scores = torch.rand(ids.shape, device="cuda", generator=None) + 0.1
        return M._SpRoutes(topk_scores=scores, topk_ids=ids, counts=EL.count_routes(topk_ids=ids, num_experts=G))

    def timed(fn, reps):
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return out, sorted(times)[len(times) // 2] * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30

    total_cases = total_bad = 0
    with torch.inference_mode():
        for rows in [int(r) for r in args.rows.split(",")]:
            cases = [(f"uniform seed {s}", B.make_routes(rows, K, G, 0.0, gen), s == 0) for s in range(args.seeds)]
            for layer in (0, 61):
                ids_l = np.asarray(rec[:rows, layer]).astype("int32")
                busiest = int(np.bincount(ids_l.reshape(-1) // L, minlength=G // L).argmax())
                for rank in range(G // L):
                    ids = torch.from_numpy((ids_l - L * rank) % G).to("cuda")
                    cases.append((f"layer {layer} rank {rank}{' (busiest)' if rank == busiest else ''}", ids, rank == busiest))
            for name, ids, time_it in cases:
                torch.manual_seed(rows)
                routes = routes_of(ids)
                for scale_name, x in (("x/20", torch.randn((rows, H), device="cuda", dtype=dtype) / 20),
                                      ("N(0,1)", torch.randn((rows, H), device="cuda", dtype=dtype))):
                    sorted_fn = lambda: M.MuseSpark1xMoE._sorted_bf16_experts(moe, x, routes)  # noqa: E731
                    fused_fn = lambda: experts(x, routes.topk_scores, routes.topk_ids, post)  # noqa: E731
                    if time_it and scale_name == "x/20":
                        a, ta, pa = timed(fused_fn, args.reps)
                        b, tb, pb = timed(sorted_fn, args.reps)
                        timing = f" | fused {ta:.3f} ms peak {pa:.3f} GiB, by expert {tb:.3f} ms peak {pb:.3f} GiB: time x{tb / ta:.3f}, peak x{pb / pa:.3f}"
                    else:
                        a, b, timing = fused_fn(), sorted_fn(), ""
                    af, bf = a.float(), b.float()
                    bad = int((a != b).sum())
                    ulp = torch.maximum(af.abs(), bf.abs()).clamp_min(1e-30).log2().floor().sub(7).exp2()
                    max_ulp = float(((af - bf).abs() / ulp).max())
                    total_cases += 1
                    total_bad += bad > 0
                    local = int((ids < L).sum())
                    print(f"rows {rows:5d} {name:24s} {scale_name:6s} local routes {local:6d}: unequal {bad} of {a.numel()}, "
                          f"max ulp {max_ulp:.2f}, finite {bool(torch.isfinite(bf).all())}, bitwise equal {torch.equal(a, b)}{timing}")
                    sys.stdout.flush()
    print(f"SUMMARY: {total_cases} comparisons, {total_bad} with any unequal element")


if __name__ == "__main__":
    main()
