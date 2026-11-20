"""Re-time the Marlin block sizes with REAL expert routing recorded from Muse Spark Open.

Run inside the okc-serve container (stock tree, so every block size can be forced):
    python /work/serving/rig/bench/moe_real_routes.py --routes /work/serving/rig/real/analysis/routes_night1.npy
`routes` is an int16 array [tokens, 62, 8] of global top-8 expert ids for consecutive generated
tokens (exported from the recorded turns). A verify batch of B requests is B blocks of 8
consecutive tokens taken from different places; for one layer and one EP8 rank the global ids are
shifted so that the rank's 32 experts become the benchmark layer's local experts. Times the whole
`_forward_marlin` (cold L2, CUDA graph) for the stock block size and forced sizes, averaged over
sampled (layer, rank, batch) cases.
"""

import argparse
import random
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--requests", default="1,4,8,16,24,32")
    ap.add_argument("--blocks", default="8,16,32")
    ap.add_argument("--cases", type=int, default=12)
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slab", type=int, default=0,
                    help="sample each request's window inside one slab of this many rows (0 = anywhere)")
    ap.add_argument("--block-tokens", type=int, default=8,
                    help="consecutive tokens per request in one verify step (the speculative block)")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M

    assert not hasattr(M, "_marlin_block_size_m"), "run with the stock tree"
    stock = M._MARLIN_BLOCK_SIZE_M_CANDIDATES
    routes = np.load(args.routes).astype(np.int64)  # [N, 62, 8]
    rng = random.Random(args.seed)
    blocks = [int(b) for b in args.blocks.split(",")]
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(32, 256, 4096, 4096, dtype, args.seed)
    with torch.inference_mode():
        fixed = B.fixed_cost(args.reps)
        print("req  T | routes/rank distinct maxper | stock (bm) " + " ".join(f"  bm{b:<2d}" for b in blocks)
              + " | best vs stock | patch choice vs stock")
        for nreq in [int(x) for x in args.requests.split(",")]:
            T = args.block_tokens * nreq
            sums = np.zeros(1 + len(blocks))
            rt = ds = mx = 0.0
            for _ in range(args.cases):
                bt = args.block_tokens
                if args.slab:
                    starts = [
                        rng.randrange(routes.shape[0] // args.slab) * args.slab
                        + rng.randrange(0, args.slab - bt + 1)
                        for _ in range(nreq)
                    ]
                else:
                    starts = [rng.randrange(0, routes.shape[0] - bt) for _ in range(nreq)]
                li = rng.randrange(1, 61)
                rk = rng.randrange(8)
                g = np.concatenate([routes[s : s + bt, li, :] for s in starts], 0)  # [T, 8]
                g = (g - 32 * rk) % 256
                ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32)
                loc = g[g < 32]
                cnt = np.bincount(loc, minlength=32)
                rt += len(loc)
                ds += (cnt > 0).sum()
                mx += cnt.max()
                x = torch.randn((T, 4096), device="cuda", dtype=dtype)
                w = torch.rand((T, 8), device="cuda") + 0.1

                def full():
                    return layer._forward_marlin(x, w, ids, post, pre_expert_norm=pre)

                graphs = []
                for cand in [stock] + [(b,) for b in blocks]:
                    M._MARLIN_BLOCK_SIZE_M_CANDIDATES = cand
                    gph, _ = B.capture(full)
                    graphs.append(gph)
                M._MARLIN_BLOCK_SIZE_M_CANDIDATES = stock
                sums += np.array(B.time_graphs(graphs, args.reps, fixed))
            t = sums / args.cases
            sb = next((bm for bm in stock if T * 8 / 32 / bm < 0.9), stock[-1])
            mu = T * 8 / 256
            pb = 8 if mu < 1 else next((bm for bm in (16, 32, 48, 64) if mu / bm < 0.9), 64)
            patch_t = t[1 + blocks.index(pb)] if pb in blocks else float("nan")
            print(f"{nreq:3d} {T:3d} | {rt / args.cases:6.1f} {ds / args.cases:8.1f} {mx / args.cases:6.1f} "
                  f"| {t[0]:6.0f} ({sb:2d}) " + " ".join(f"{v:6.0f}" for v in t[1:])
                  + f" | {min(t[1:]) / t[0] - 1:+6.1%}        | bm{pb}: {patch_t / t[0] - 1:+6.1%}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
