"""CPU only: simulate an ONLINE expert rebalancer for Muse (no fitted file): ranks start from the trivial placement
and, after each large prefill chunk, swap a few experts between ranks using only the routing seen so far.

    python online_eplb_sim.py routes_long_place1.npy --bounds routes_long_place1.bounds.npy [--also other.npy --also-bounds ...]
        [--window 16] [--swaps 4] [--epochs 2] [--every 1] [--static placement.json]

Stream = the recorded prompts in order, each cut into 16384-token chunks (a first-turn prefill is 4-5 such chunks).
Chunk t is scored (busiest rank's routes / mean, summed over layers) under the placement in force BEFORE it was seen,
then its per-expert counts enter a sliding window and every layer takes up to --swaps best-improvement swaps of two
experts on different ranks, minimising sum over the window of the busiest rank's routes. A swap moves two experts'
packed weights (2 x 28.3 MB) between two ranks.
"""
import argparse
import json

import numpy as np

from place_fit import E, PER, R, score, window_counts

EXPERT_MB = 28.3


def best_swap(x, rank_of, load):
    """x [W, E], load [W, R] -> (gain, e1, e2) of the best swap between the most-often-busiest rank and any other."""
    busiest = np.bincount(load.argmax(1), minlength=R).argmax()
    a = np.flatnonzero(rank_of == busiest)
    b = np.flatnonzero(rank_of != busiest)
    d = x[:, b][:, None, :] - x[:, a][:, :, None]  # [W, |a|, |b|]: load added to `busiest`
    rb = rank_of[b]
    # Max over ranks other than `busiest` and the partner rank, per window and partner rank.
    others = np.empty((load.shape[0], R))
    for r in range(R):
        keep = [q for q in range(R) if q != busiest and q != r]
        others[:, r] = load[:, keep].max(1)
    new_hi = load[:, busiest][:, None, None] + d
    new_lo = load[:, rb][:, None, :] - d
    new_max = np.maximum(np.maximum(new_hi, new_lo), others[:, rb][:, None, :])
    total = new_max.sum(0)  # [|a|, |b|]
    i, j = np.unravel_index(np.argmin(total), total.shape)
    return load.max(1).sum() - total[i, j], a[i], b[j]


def rebalance(window, placement, max_swaps, min_gain):
    """window [W, L, E]; placement [L, E] rank_of, updated in place -> swaps done.
    min_gain: a swap must lower the layer's busiest/mean over the window by at least this much."""
    done = 0
    for li in range(window.shape[1]):
        x = window[:, li]
        rank_of = placement[li]
        load = np.stack([x[:, rank_of == r].sum(1) for r in range(R)], axis=1)
        for _ in range(max_swaps):
            gain, e1, e2 = best_swap(x, rank_of, load)
            if gain <= max(min_gain * load.mean(1).sum(), 1e-9):
                break
            r1, r2 = rank_of[e1], rank_of[e2]
            d = x[:, e2] - x[:, e1]
            load[:, r1] += d
            load[:, r2] -= d
            rank_of[e1], rank_of[e2] = r2, r1
            done += 1
    return done


def chunk_ratio(c, placement):
    hi = mean = 0.0
    for li in range(c.shape[0]):
        load = np.array([c[li][placement[li] == r].sum() for r in range(R)])
        hi, mean = hi + load.max(), mean + load.mean()
    return hi, mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("--bounds")
    ap.add_argument("--also", help="second stream, appended after the first (e.g. another kind of traffic)")
    ap.add_argument("--also-bounds")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--window", type=int, default=16, help="chunks of history the swaps are scored on")
    ap.add_argument("--swaps", type=int, default=4, help="max swaps per layer after a chunk")
    ap.add_argument("--every", type=int, default=1, help="rebalance after every N-th chunk")
    ap.add_argument("--min-gain", type=float, default=0.0,
                    help="smallest drop of a layer's busiest/mean (over the window) a swap must bring")
    ap.add_argument("--epochs", type=int, default=2, help="passes over the stream (later ones in a shuffled prompt order)")
    ap.add_argument("--static", help="placement JSON to compare against")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    def load(path, bounds_path):
        routes = np.load(path, mmap_mode="r")
        bounds = np.load(bounds_path) if bounds_path else None
        return window_counts(routes, args.tokens, bounds)

    chunks, owner = load(args.routes, args.bounds)
    marks = [("first stream", 0, len(chunks))]
    if args.also:
        c2, o2 = load(args.also, args.also_bounds)
        marks.append(("second stream", len(chunks), len(chunks) + len(c2)))
        owner = np.concatenate([owner, o2 + owner.max() + 1])
        chunks = np.concatenate([chunks, c2])
    C, L = chunks.shape[:2]
    stock = np.repeat(np.arange(R), PER)[None].repeat(L, 0)
    print(f"{C} chunks of {args.tokens} tokens, {L} layers; trivial placement busiest/mean {score(chunks, stock):.3f}")
    if args.static:
        rows = json.load(open(args.static))["physical_to_logical_map"]
        given = np.zeros((L, E), dtype=np.int64)
        for li in range(L):
            given[li, np.asarray(rows[li])] = np.arange(E) // PER
        print(f"static {args.static}: {score(chunks, given):.3f}")
        for name, lo, hi in marks:
            print(f"   {name}: trivial {score(chunks[lo:hi], stock):.3f}  static {score(chunks[lo:hi], given):.3f}")

    placement = stock.copy()
    history = []
    seen = swaps_total = 0
    for ep in range(args.epochs):
        prompts = np.unique(owner)
        if ep:
            prompts = rng.permutation(prompts)
        order = np.concatenate([np.flatnonzero(owner == p) for p in prompts])
        hi_acc, mean_acc, rows = [], [], []
        ep_swaps = 0
        for t in order:
            hi, mean = chunk_ratio(chunks[t], placement)
            hi_acc.append(hi)
            mean_acc.append(mean)
            history.append(chunks[t])
            history = history[-args.window :]
            seen += 1
            if seen % args.every == 0:
                ep_swaps += rebalance(np.stack(history), placement, args.swaps, args.min_gain)
        swaps_total += ep_swaps
        hi_acc, mean_acc = np.asarray(hi_acc), np.asarray(mean_acc)

        def span(lo, hi):
            return hi_acc[lo:hi].sum() / mean_acc[lo:hi].sum()

        parts = [f"all {span(0, C):.3f}"]
        for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 64), (64, C)):
            if lo < C:
                parts.append(f"chunks {lo}-{min(hi, C) - 1}: {span(lo, hi):.3f}")
        if ep == 0:
            for name, lo, hi in marks[1:]:
                parts.append(f"{name}: {span(lo, hi):.3f}")
        print(f"epoch {ep}: online busiest/mean " + " | ".join(parts) +
              f" | swaps {ep_swaps} ({ep_swaps / L:.1f} per layer, {ep_swaps * 2 * EXPERT_MB / 1024:.1f} GB moved)")
    print(f"final placement on the whole stream (in-sample): {score(chunks, placement):.3f}; total swaps {swaps_total}")


if __name__ == "__main__":
    main()
