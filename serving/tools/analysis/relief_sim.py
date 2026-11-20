"""CPU only: per-chunk split of hot experts' tokens across replicas, on top of a static placement.

    python relief_sim.py routes.npy --bounds routes.bounds.npy [--slots 1,2] [--iters 15000] [--folds 2]
Every EP rank sees all tokens and routing ids, so all ranks can compute the same split of an expert's tokens
between its home rank and a replica without communication. Model: each rank gets `slots` extra expert slots per
layer; a replicated expert's routes may be divided freely between its copies; a layer's cost on a chunk is the
busiest rank's routes. Reported: busiest/mean over held-out prompts (placement and replica choice are fitted
on the other fold; the split is solved per chunk, as it would be online).
  placement        fitted static placement only (place_fit chunkwise)
  +replicas even   replicas chosen on the training fold, tokens split evenly (stock `dynamic` dispatch)
  +replicas LP     same replicas, per-chunk optimal split (linear program) - what an online rule can approach
  +replicas greedy same replicas, a simple per-chunk rule: repeatedly move routes from the busiest rank's
                   replicated experts to their other copy until the two ranks level out (bounded passes)
Replica choice: for each rank in turn, the expert not on it with the largest (mean load x load variability)
that is not yet replicated elsewhere. Arbitrary but data-driven; a better choice can only help.
"""
import argparse
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, "/home/ubuntu/okc-work/serving/rig/analysis")
import place_fit as PF  # noqa: E402

E, R, PER = PF.E, PF.R, PF.PER


def choose_replicas(x, rank_of, slots):
    """x [windows, E] training counts -> list of (expert, replica_rank)"""
    mean, std = x.mean(0), x.std(0)
    score = mean * (0.5 + std / np.maximum(mean, 1e-9))
    taken, out = set(), []
    for _ in range(slots):
        for r in range(R):
            cand = [e for e in np.argsort(-score) if rank_of[e] != r and e not in taken]
            e = int(cand[0])
            taken.add(e)
            out.append((e, r))
    return out


def loads(c, rank_of):
    return np.bincount(rank_of, weights=c, minlength=R)


def split_even(c, rank_of, reps):
    load = loads(c, rank_of)
    for e, r in reps:
        load[rank_of[e]] -= c[e] / 2
        load[r] += c[e] / 2
    return load.max()


def split_lp(c, rank_of, reps):
    """min T s.t. load_r + sum(moved in) - sum(moved out) <= T, 0 <= moved_e <= c_e"""
    n = len(reps)
    base = loads(c, rank_of)
    A = np.zeros((R, n + 1))
    for i, (e, r) in enumerate(reps):
        A[rank_of[e], i] -= 1.0
        A[r, i] += 1.0
    A[:, n] = -1.0
    cost = np.zeros(n + 1)
    cost[n] = 1.0
    bounds = [(0, float(c[e])) for e, _ in reps] + [(0, None)]
    res = linprog(cost, A_ub=A, b_ub=-base, bounds=bounds, method="highs")
    return res.x[n]


def split_greedy(c, rank_of, reps, passes=4):
    load = loads(c, rank_of)
    left = {i: float(c[e]) for i, (e, _) in enumerate(reps)}  # routes still on the home rank
    for _ in range(passes):
        for i in sorted(left, key=lambda i: -load[rank_of[reps[i][0]]]):
            home, rep = rank_of[reps[i][0]], reps[i][1]
            gap = load[home] - load[rep]
            if gap <= 0 or left[i] <= 0:
                continue
            m = min(left[i], gap / 2)
            load[home] -= m
            load[rep] += m
            left[i] -= m
    return load.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("--bounds")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--sub", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--slots", default="1,2")
    args = ap.parse_args()
    routes = np.load(args.routes, mmap_mode="r")
    bounds = np.load(args.bounds) if args.bounds else None
    chunks, owner = PF.window_counts(routes, args.tokens, bounds)
    subs, sub_owner = PF.window_counts(routes, args.sub, bounds)
    L = chunks.shape[1]
    rng = np.random.default_rng(0)
    fold_of, sub_fold = owner % args.folds, sub_owner % args.folds
    slot_list = [int(v) for v in args.slots.split(",")]
    tot = {"stock": 0.0, "placement": 0.0, "mean": 0.0}
    for s in slot_list:
        for k in ("even", "LP", "greedy"):
            tot[(s, k)] = 0.0
    stock = np.arange(E) // PER
    for f in range(args.folds):
        te = np.flatnonzero(fold_of == f)
        for li in range(L):
            xtr = subs[sub_fold != f, li]
            rank_of = PF.chunkwise_fit(xtr, PF.aggregate_fit(chunks[fold_of != f, li].sum(0)), args.iters, rng)
            reps = {s: choose_replicas(xtr, rank_of, s) for s in slot_list}
            for w in te:
                c = chunks[w, li]
                tot["stock"] += loads(c, stock).max()
                tot["placement"] += loads(c, rank_of).max()
                tot["mean"] += c.sum() / R
                for s in slot_list:
                    tot[(s, "even")] += split_even(c, rank_of, reps[s])
                    tot[(s, "LP")] += split_lp(c, rank_of, reps[s])
                    tot[(s, "greedy")] += split_greedy(c, rank_of, reps[s])
        print(f"fold {f} done", flush=True)
    m = tot["mean"]
    print(f"{chunks.shape[0]} windows, {L} layers, held-out by prompt")
    print(f"stock {tot['stock'] / m:.3f}   placement {tot['placement'] / m:.3f}")
    for s in slot_list:
        print(f"+{s} replica slot(s) per rank per layer ({s * 1.74:.2f} GB of weights per rank): "
              f"even {tot[(s, 'even')] / m:.3f}   LP {tot[(s, 'LP')] / m:.3f}   greedy {tot[(s, 'greedy')] / m:.3f}")


if __name__ == "__main__":
    main()
