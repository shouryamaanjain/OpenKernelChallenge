"""Time the expert op as a tree ships it on recorded prefill routing (rig-only).

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/bench/experts_op_time.py [--busiest] [--windows 6]
Per window of --tokens prompt tokens (one layer, one rank): best of --reps calls, ms and ns per local route.
"""

import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="/work/serving/rig/real/analysis/routes_prompt_night1.npy")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--busiest", action="store_true")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.test import test_marlin_utils as TMU

    raw = []
    orig = TMU.make_nvfp4_weight_and_ref

    def recording(n, k, dtype, *a, **kw):
        p, s, g, ref = orig(n, k, dtype, *a, **kw)
        raw.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(L, G, H, H, dtype, args.seed)
    TMU.make_nvfp4_weight_and_ref = orig
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(
        w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
        w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
    s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous()
    s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
    postw = post._get_effective_weight().float().contiguous()
    del raw, layer
    torch.cuda.empty_cache()
    routes = np.load(args.routes, mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    T = args.tokens
    tot, tot_routes = 0.0, 0
    with torch.inference_mode():
        for wi in range(args.windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(routes[s : s + T, li, :]).astype(np.int64)
            counts = [int((((win - 32 * rk) % 256) < 32).sum()) for rk in range(8)]
            rk = int(np.argmax(counts)) if args.busiest else int(rng.integers(8))
            g = (win - 32 * rk) % 256
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32).contiguous()
            best = 1e9
            for rep in range(args.reps + 1):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                           w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)
                torch.cuda.synchronize()
                if rep:
                    best = min(best, time.perf_counter() - t0)
            tot += best
            tot_routes += counts[rk]
            print(f"{wi:3d} layer {li:2d} rank {rk} routes {counts[rk]:6d}: {best * 1e3:7.3f} ms ({best / counts[rk] * 1e9:5.1f} ns/route)")
            sys.stdout.flush()
    print(f"total {tot * 1e3:.2f} ms, {tot / tot_routes * 1e9:.1f} ns/route")


if __name__ == "__main__":
    main()
