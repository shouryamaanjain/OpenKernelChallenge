"""One rank's BF16 experts (layers 0 and 61) over a prefill part: one call against even slices (tree wt-pl9q4).

Run inside the okc-serve container, GPU otherwise idle:
    python /work/serving/rig/bench/bf16_slice_bench.py [--rows 16384,10928,8192] [--slice 4096] [--skew 0.56]
Per row count: time and peak allocation of `layer(x, weights, ids, post)` in one call and in slices (the loop of
`_forward_sp_experts_gathered`), and whether the two outputs are bit-identical. Routing: 8 of 256 experts per row,
of which the rank's 32 are local (ids >= 32 are masked by the layer), --skew 0.56 puts the busiest rank's 1.56x on it.
"""
import argparse
import sys
import time

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="16384,10928,8192")
    ap.add_argument("--slice", type=int, default=4096)
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--device-name", default="NVIDIA H200")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as C
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    from sglang.srt.runtime_context import get_context

    C.get_device_name = lambda *a, **k: args.device_name
    ctx = get_context().override_server_args(
        model_path="dummy", device="cuda", moe_runner_backend="auto",
        ep_dispatch_algorithm=None, enable_eplb=False, enable_waterfill=False,
    )
    ctx.__enter__()
    torch.manual_seed(0)
    dtype = torch.bfloat16
    L, G, H = 32, 256, 4096
    layer = MuseSpark1xBf16Experts(
        num_experts=G, num_local_experts=L, local_expert_offset=0,
        expert_hidden_size=H, intermediate_size=H, top_k=8,
    ).to("cuda", dtype)
    with torch.no_grad():
        for p in (layer.gate_up_proj, layer.down_proj):
            for e in range(L):
                p.data[e].normal_(0, 0.02)
    post = MuseSpark1xRMSNormWithInputScale(H, eps=1e-8).to("cuda", dtype)
    post.weight.data.copy_(torch.linspace(0.5, 1.5, H, device="cuda", dtype=dtype))
    layer.post_expert_norm = post
    layer.prepare_trtllm_weights(post)
    print(f"runner: trtllm={layer.use_trtllm} triton={layer.use_triton}; slice {args.slice}")
    gen = torch.Generator().manual_seed(0)

    def run(fn):
        fn()  # warm (Triton compile, allocator)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(args.reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        peak = torch.cuda.max_memory_allocated() - base
        return out, sorted(times)[len(times) // 2] * 1e3, min(times) * 1e3, peak / 2**30

    with B.gpu_lock(), torch.inference_mode():
        for rows in [int(t) for t in args.rows.split(",")]:
            x = torch.randn((rows, H), device="cuda", dtype=dtype) / 20
            ids = B.make_routes(rows, 8, G, args.skew, gen)
            weights = torch.rand((rows, 8), device="cuda") + 0.1
            local = int((ids < L).sum())
            # The tree's rule (snap-PL9q4): the fewest even slices of at most --slice rows, in multiples of 16.
            cuts = [0, rows]
            if rows > args.slice:
                step = -(-(-(-rows // -(-rows // args.slice))) // 16) * 16
                cuts = [*range(0, rows, step), rows]
            step = cuts[1]

            def whole():
                return layer(x, weights, ids, post)

            def sliced():
                parts = [layer(x[a:b], weights[a:b], ids[a:b], post) for a, b in zip(cuts, cuts[1:])]
                return parts[0] if len(parts) == 1 else torch.cat(parts)

            a, ta, tamin, pa = run(whole)
            b, tb, tbmin, pb = run(sliced)
            print(f"rows={rows:6d} local routes={local:6d} | one call {ta:7.2f} ms (min {tamin:6.2f}) peak {pa:5.2f} GiB | "
                  f"{len(cuts) - 1} slices of {step}: {tb:7.2f} ms (min {tbmin:6.2f}) peak {pb:5.2f} GiB | "
                  f"time x{tb / ta:.3f} | bit-identical {bool(torch.equal(a, b))}")
            sys.stdout.flush()
            del a, b, x, ids, weights


if __name__ == "__main__":
    main()
