"""Would per-expert block sizes help the Marlin MoE? Emulate it with two passes (stock tree).

Run inside the okc-serve container:
    python /work/serving/rig/bench/moe_two_pass.py --routes /work/serving/rig/real/analysis/routes_night1.npy
For real routing of B requests x K consecutive tokens on one EP8 rank, compares the two Marlin
GEMMs + SiLU (`_marlin_expert_outputs`) run once with a single block size against two runs that
split the rank's experts by their route count: experts with at most `thr` routes in small blocks,
the rest in large blocks (each run sees the other group's routes as non-local). The split is
computed on the host here; a real implementation would do it in the align kernel.
"""

import argparse
import random
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

NONLOCAL = 255  # a global expert id that is not local to rank 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--shapes", default="16x8,16x16,32x8,32x12,32x16", help="requests x tokens per request")
    ap.add_argument("--cases", type=int, default=10)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M

    assert not hasattr(M, "_marlin_block_size_m"), "run with the stock tree"
    routes = np.load(args.routes).astype(np.int64)
    rng = random.Random(args.seed)
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(32, 256, 4096, 4096, dtype, args.seed)
    variants = ["bm16", "bm32", "bm64", "16|32 thr16", "16|64 thr16", "16|64 thr24", "32|64 thr32", "16|48 thr16"]
    with torch.inference_mode():
        fixed = B.fixed_cost(args.reps)
        print("shape     T | routes distinct maxper heavy16 | " + " | ".join(f"{v:>11s}" for v in variants) + " | best two-pass vs best single")
        for shape in args.shapes.split(","):
            nreq, bt = (int(v) for v in shape.split("x"))
            T = nreq * bt
            sums = np.zeros(len(variants))
            stats = np.zeros(4)
            for _ in range(args.cases):
                starts = [rng.randrange(0, routes.shape[0] - bt) for _ in range(nreq)]
                li, rk = rng.randrange(1, 61), rng.randrange(8)
                g = np.concatenate([routes[s : s + bt, li, :] for s in starts], 0)
                g = (g - 32 * rk) % 256
                cnt = np.bincount(g[g < 32], minlength=32)
                stats += [cnt.sum(), (cnt > 0).sum(), cnt.max(), (cnt > 16).sum()]
                x = torch.randn((T, 4096), device="cuda", dtype=dtype)
                h = pre(x)
                w = torch.rand((T, 8), device="cuda") + 0.1
                ids_all = torch.from_numpy(g).to(device="cuda", dtype=torch.int32)

                def split(thr):
                    heavy = np.isin(g, np.nonzero(cnt > thr)[0])
                    light = (g < 32) & ~heavy
                    a = np.where(light, g, NONLOCAL)
                    b = np.where(heavy, g, NONLOCAL)
                    return (torch.from_numpy(a).to(device="cuda", dtype=torch.int32),
                            torch.from_numpy(b).to(device="cuda", dtype=torch.int32), bool(heavy.any()))

                def single(bm):
                    def f():
                        M._MARLIN_BLOCK_SIZE_M_CANDIDATES = (bm,)
                        return layer._marlin_expert_outputs(h, w, ids_all)
                    return f

                def two(bm_small, bm_large, thr):
                    a, b, any_heavy = split(thr)

                    def f():
                        M._MARLIN_BLOCK_SIZE_M_CANDIDATES = (bm_small,)
                        out = [layer._marlin_expert_outputs(h, w, a)]
                        if any_heavy:
                            M._MARLIN_BLOCK_SIZE_M_CANDIDATES = (bm_large,)
                            out.append(layer._marlin_expert_outputs(h, w, b))
                        return out
                    return f

                fns = [single(16), single(32), single(64), two(16, 32, 16), two(16, 64, 16), two(16, 64, 24),
                       two(32, 64, 32), two(16, 48, 16)]
                graphs = [B.capture(f)[0] for f in fns]
                sums += np.array(B.time_graphs(graphs, args.reps, fixed))
            t = sums / args.cases
            s = stats / args.cases
            best_single, best_two = min(t[:3]), min(t[3:])
            print(f"{shape:>6s} {T:4d} | {s[0]:6.1f} {s[1]:8.1f} {s[2]:6.1f} {s[3]:7.1f} | "
                  + " | ".join(f"{v:11.0f}" for v in t) + f" | {best_two / best_single - 1:+.1%}")
            sys.stdout.flush()
    M._MARLIN_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)


if __name__ == "__main__":
    main()
