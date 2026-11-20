"""CPU only: one hot-expert replica per rank per layer with a FIXED split, planned once from early chunks.

    python replica_static_sim.py routes_prompt.npy [--plan-chunks 2] [--cap 4096]
Plan (per layer, from the first --plan-chunks chunks): repeatedly take the busiest rank that has not donated,
replicate its hottest expert on the lightest rank with a free slot, and fix the share of that expert's routes
the replica takes (0..1 in 1/8 steps, the best for the planning chunks). Scored on the remaining chunks:
busiest rank / mean, summed over layers. --cap limits the routes a replica may take per chunk.
"""
import argparse

import numpy as np

E, R, PER = 256, 8, 32
STOCK = np.arange(E) // PER
ap = argparse.ArgumentParser()
ap.add_argument("routes")
ap.add_argument("--tokens", type=int, default=16384)
ap.add_argument("--plan-chunks", type=int, default=2)
ap.add_argument("--cap", type=int, default=4096)
args = ap.parse_args()
routes = np.load(args.routes, mmap_mode="r")
T = args.tokens
n_chunks = routes.shape[0] // T
nl = routes.shape[1]
counts = np.zeros((n_chunks, nl, E))
for c in range(n_chunks):
    win = np.asarray(routes[c * T : (c + 1) * T]).astype(np.int64)
    for li in range(nl):
        counts[c, li] = np.bincount(win[:, li, :].ravel(), minlength=E)


def apply(cnt, plan, cap):
    load = np.bincount(STOCK, weights=cnt, minlength=R).astype(np.float64)
    for e, h, g, f in plan:
        x = min(cnt[e] * f, cap)
        load[h] -= x
        load[g] += x
    return load


def make_plan(hist, cap):
    plan = []
    donated, hosting = set(), set()
    for _ in range(R):
        load = sum(apply(h, plan, cap) for h in hist)
        cand_h = [r for r in np.argsort(-load) if r not in donated]
        cand_g = [r for r in np.argsort(load) if r not in hosting]
        if not cand_h or not cand_g:
            break
        h, g = int(cand_h[0]), int(cand_g[0])
        if h == g or load[h] <= load[g]:
            break
        tot = sum(hist)
        ex = np.flatnonzero(STOCK == h)
        e = int(ex[np.argmax(tot[ex])])
        best = (max(sum(apply(hc, plan, cap) for hc in hist)), 0.0)
        for f in np.arange(1, 9) / 8:
            v = max(sum(apply(hc, plan + [(e, h, g, f)], cap) for hc in hist))
            if v < best[0]:
                best = (v, f)
        if best[1] == 0.0:
            break
        plan.append((e, h, g, best[1]))
        donated.add(h)
        hosting.add(g)
    return plan


K = args.plan_chunks
stock_tot = rep_tot = mean_tot = 0.0
nrep = 0
for li in range(nl):
    plan = make_plan([counts[c, li] for c in range(K)], args.cap)
    nrep += len(plan)
    for c in range(K, n_chunks):
        cnt = counts[c, li]
        base = np.bincount(STOCK, weights=cnt, minlength=R)
        stock_tot += base.max()
        rep_tot += apply(cnt, plan, args.cap).max()
        mean_tot += cnt.sum() / R
print(f"plan from {K} chunks, cap {args.cap} routes per replica per chunk, mean replicas per layer {nrep / nl:.1f}")
print(f"busiest rank / mean on the other {n_chunks - K} chunks: stock {stock_tot / mean_tot:.3f}  with replicas {rep_tot / mean_tot:.3f}")
