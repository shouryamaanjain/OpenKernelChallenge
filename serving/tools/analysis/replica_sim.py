"""CPU only: hot-expert replicas with a per-chunk split, on recorded routes.

    python replica_sim.py routes_prompt.npy [--tokens 16384] [--slots 1]
Stock placement (expert e on rank e // 32) plus `slots` replica slots per rank per layer. A replica
is a second copy of one expert on another rank; the routes of a replicated expert can be split
between its two hosts, so the busiest rank can shed load after routing is known.
  plan     which experts are replicated where: greedy on the counts of earlier chunks ("causal"),
           of a different part of the stream ("other"), or of the scored chunk ("oracle plan")
  split    per chunk and layer, the split that minimises the busiest rank: exact LP, and the
           greedy pass a kernel could run (move from the busiest rank along its replica edges)
Reported: busiest rank / mean, summed over layers (every layer waits for its slowest rank).
"""
import argparse

import numpy as np
from scipy.optimize import linprog

E, R, PER = 256, 8, 32
STOCK = np.arange(E) // PER


def chunk_counts(win):
    nl = win.shape[1]
    out = np.zeros((nl, E))
    for li in range(nl):
        out[li] = np.bincount(win[:, li, :].ravel(), minlength=E)
    return out


def lp_split(base, edges, cap):
    """min tau: base[r] - out(r) + in(r) <= tau, 0 <= x <= cap. edges: list of (src, dst)."""
    n = len(edges)
    if n == 0:
        return base.max()
    A = np.zeros((R, n + 1))
    for j, (s, d) in enumerate(edges):
        A[s, j] -= 1
        A[d, j] += 1
    A[:, n] = -1
    c = np.zeros(n + 1)
    c[n] = 1
    res = linprog(c, A_ub=A, b_ub=-base, bounds=[(0, float(u)) for u in cap] + [(0, None)], method="highs")
    return res.x[n]


def greedy_split(base, edges, cap, iters=64):
    """What a single-thread kernel could run: repeatedly level the busiest rank with one neighbour."""
    load = base.astype(np.float64).copy()
    left = np.array(cap, dtype=np.float64)
    moved = np.zeros(len(edges))
    for _ in range(iters):
        hi = int(np.argmax(load))
        best, best_gain = -1, 0.0
        for j, (s, d) in enumerate(edges):
            if s == hi and left[j] > 0:
                x = min(left[j], (load[s] - load[d]) / 2)
                if x > best_gain:
                    best, best_gain = j, x
            elif d == hi and moved[j] > 0:
                x = min(moved[j], (load[d] - load[s]) / 2)
                if x > best_gain:
                    best, best_gain = j, -x
        if best < 0 or abs(best_gain) < 1:
            break
        s, d = edges[best]
        x = best_gain if best_gain > 0 else 0.0
        if best_gain > 0:
            load[s] -= x
            load[d] += x
            left[best] -= x
            moved[best] += x
        else:
            y = -best_gain
            load[d] -= y
            load[s] += y
            left[best] += y
            moved[best] -= y
    return load.max()


def plan(counts, slots):
    """Greedy: give the busiest rank's hottest unreplicated expert a copy on the lightest rank with a free slot."""
    load = np.bincount(STOCK, weights=counts, minlength=R).astype(np.float64)
    free = np.full(R, slots)
    edges, experts = [], []
    taken = np.zeros(E, dtype=bool)
    for _ in range(R * slots):
        cur = lp_split(load, edges, [counts[e] for e in experts]) if edges else load.max()
        best = None
        order = np.argsort(-load)
        for hi in order[:3]:
            cand = np.flatnonzero((STOCK == hi) & ~taken)
            if cand.size == 0:
                continue
            e = cand[np.argmax(counts[cand])]
            hosts = np.flatnonzero((free > 0) & (np.arange(R) != hi))
            if hosts.size == 0:
                continue
            d = hosts[np.argmin(load[hosts])]
            val = lp_split(load, edges + [(int(hi), int(d))], [counts[x] for x in experts] + [counts[e]])
            if best is None or val < best[0]:
                best = (val, int(hi), int(d), int(e))
        if best is None or best[0] >= cur - 1e-6:
            break
        _, hi, d, e = best
        edges.append((hi, d))
        experts.append(e)
        taken[e] = True
        free[d] -= 1
    return edges, experts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--layers", default="")
    args = ap.parse_args()
    routes = np.load(args.routes, mmap_mode="r")
    T = args.tokens
    n_chunks = routes.shape[0] // T
    nl = routes.shape[1]
    layers = [int(v) for v in args.layers.split(",")] if args.layers else list(range(nl))
    counts = np.stack([chunk_counts(np.asarray(routes[c * T : (c + 1) * T]).astype(np.int64)) for c in range(n_chunks)])
    names = ("stock", "causal+lp", "causal+greedy", "first+lp", "other+lp", "oracle+lp")
    tot = dict.fromkeys(names, 0.0)
    mean_tot = 0.0
    n_rep = 0
    cum = np.zeros((nl, E))
    first_plan = {}
    other_plan = {}
    half = n_chunks // 2
    for li in layers:
        other_plan[li] = (plan(counts[:half, li].sum(0), args.slots), plan(counts[half:, li].sum(0), args.slots))
    for c in range(n_chunks):
        for li in layers:
            cnt = counts[c, li]
            base = np.bincount(STOCK, weights=cnt, minlength=R)
            if c == 1:
                first_plan[li] = plan(cum[li], args.slots)
            if c >= 1:
                mean_tot += cnt.sum() / R
                tot["stock"] += base.max()
                edges, ex = plan(cum[li], args.slots)
                n_rep += len(ex)
                cap = [cnt[e] for e in ex]
                tot["causal+lp"] += lp_split(base, edges, cap)
                tot["causal+greedy"] += greedy_split(base, edges, cap)
                edges, ex = first_plan[li]
                tot["first+lp"] += lp_split(base, edges, [cnt[e] for e in ex])
                edges, ex = other_plan[li][0 if c >= half else 1]
                tot["other+lp"] += lp_split(base, edges, [cnt[e] for e in ex])
                edges, ex = plan(cnt, args.slots)
                tot["oracle+lp"] += lp_split(base, edges, [cnt[e] for e in ex])
        cum += counts[c]
    print(f"{n_chunks} chunks of {T} tokens, {len(layers)} layers, {args.slots} replica slot(s) per rank per layer "
          f"(mean replicas used per layer {n_rep / (n_chunks - 1) / len(layers):.1f})")
    for k in names:
        print(f"  {k:14s} {tot[k] / mean_tot:.3f}")


if __name__ == "__main__":
    main()
