"""CPU only: ranks paired once; each rank holds a replica of its partner's hottest expert; per chunk and layer the
busier rank of a pair sheds min((La - Lb) / 2, routes of its replicated expert, cap) to the partner (closed form).

    python replica_pair_sim.py routes_prompt.npy [--plan-chunks 1] [--cap 100000]
Reported: busiest rank / mean summed over layers, on the chunks after the planning ones.
"""
import argparse
import itertools

import numpy as np

E, R, PER = 256, 8, 32
STOCK = np.arange(E) // PER
ap = argparse.ArgumentParser()
ap.add_argument("routes")
ap.add_argument("--tokens", type=int, default=16384)
ap.add_argument("--plan-chunks", type=int, default=1)
ap.add_argument("--cap", type=int, default=100000)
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


def balanced(cnt, pairs, hot, cap):
    load = np.bincount(STOCK, weights=cnt, minlength=R).astype(np.float64)
    out = load.copy()
    for a, b in pairs:
        hi, lo = (a, b) if load[a] >= load[b] else (b, a)
        x = min((load[hi] - load[lo]) / 2, cnt[hot[hi]], cap)
        out[hi] -= x
        out[lo] += x
    return out


def matchings(items):
    if not items:
        yield []
        return
    a = items[0]
    for i in range(1, len(items)):
        b = items[i]
        rest = items[1:i] + items[i + 1 :]
        for m in matchings(rest):
            yield [(a, b)] + m


ALL = list(matchings(list(range(R))))  # 105 perfect matchings of 8 ranks
K = args.plan_chunks
stock = rep = oracle = mean = 0.0
for li in range(nl):
    hist = counts[:K, li].sum(0)
    hot = [int(np.flatnonzero(STOCK == r)[np.argmax(hist[STOCK == r])]) for r in range(R)]
    best = min(ALL, key=lambda m: sum(balanced(counts[c, li], m, hot, args.cap).max() for c in range(K)))
    for c in range(K, n_chunks):
        cnt = counts[c, li]
        stock += np.bincount(STOCK, weights=cnt, minlength=R).max()
        rep += balanced(cnt, best, hot, args.cap).max()
        hot_now = [int(np.flatnonzero(STOCK == r)[np.argmax(cnt[STOCK == r])]) for r in range(R)]
        oracle += min(balanced(cnt, m, hot_now, args.cap).max() for m in ALL)
        mean += cnt.sum() / R
print(f"plan from {K} chunk(s), cap {args.cap}: stock {stock / mean:.3f}  paired replicas {rep / mean:.3f}  (per-chunk best pairing and hot experts: {oracle / mean:.3f})")
