"""Rebalancer policies on recorded routing: one early rebalance against cumulative statistics with backoff (CPU only).

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 python3 /work/serving/rig/analysis/eplb_backoff_sim.py
Same stream and scoring as research/b33/eplb_cost_sim.py (recorded prompts cut into 16,384-token passes; per pass the
busiest rank's routes over the mean, summed over the 60 packed layers, under the placement in force before the pass;
our tree's swap algorithm does the fitting). Policies:
  once@8            one rebalance after 8 passes, fitted on them (what the stop rule does on these recordings)
  window k@...      rebalances at the listed passes, each fitted on the passes since the previous one
  cumulative@...    rebalances at the listed passes, each fitted on every pass seen so far (as separate passes, or
                    "summed" into one)
  fitted on ...     one fit applied from the start (all passes: in-sample bound; first half: its last-half column
                    is out of sample)
Prints the mean ratio over the stream, over its last half, the rebalances and the bytes moved.
"""
import importlib.util
import sys

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
E, R, PER = sim.E, sim.R, sim.PER


def fit(p2l, window):
    L = p2l.shape[0]
    new_p2l, _, _ = sim.swap.rebalance_experts(
        tokens_per_expert=torch.from_numpy(np.stack(window)), physical_to_logical_map=torch.from_numpy(p2l),
        num_physical_experts=E, num_local_physical_experts=PER)
    new_p2l = new_p2l.numpy()
    new_p2l[[0, L - 1]] = p2l[[0, L - 1]]
    return new_p2l


def run(counts, at, cumulative, p2l0=None):
    L = counts.shape[1]
    p2l = np.tile(np.arange(E), (L, 1)) if p2l0 is None else p2l0.copy()
    rank_of = np.empty((L, E), dtype=np.int64)
    ratios, moved, last = [], [], 0
    for t in range(counts.shape[0]):
        for li in range(L):
            rank_of[li, p2l[li]] = np.arange(E) // PER
        ratios.append(sim.ratio(counts[t], rank_of)[0])
        if t + 1 in at:
            window = counts[: t + 1] if cumulative else counts[last : t + 1]
            # "sum": the cumulative window as one summed pass; otherwise every pass separately
            new = fit(p2l, [window.sum(0)] if cumulative == "sum" else list(window))
            moved.append(int((new != p2l).sum()))
            p2l, last = new, t + 1
    return np.array(ratios), moved


def main():
    torch.set_num_threads(4)
    counts = sim.chunk_counts(["routes_long_place1", "routes_long_gen1"])
    n = counts.shape[0]
    half = n // 2
    print(f"{n} large passes")
    rows = [("no rebalancer", run(counts, set(), False))]
    rows.append(("once@8", run(counts, {8}, False)))
    rows.append(("once@16", run(counts, {16}, False)))
    rows.append(("once@32", run(counts, {32}, False)))
    rows.append(("window@8,16,32,64", run(counts, {8, 16, 32, 64}, False)))
    rows.append(("cumulative (summed)@8,16,32,64", run(counts, {8, 16, 32, 64}, "sum")))
    rows.append(("cumulative@8,16", run(counts, {8, 16}, True)))
    rows.append(("cumulative@8,16,32", run(counts, {8, 16, 32}, True)))
    rows.append(("cumulative@8,16,32,64", run(counts, {8, 16, 32, 64}, True)))
    rows.append(("cumulative@8,32", run(counts, {8, 32}, True)))
    rows.append(("cumulative@4,8,16,32,64", run(counts, {4, 8, 16, 32, 64}, True)))
    start = np.tile(np.arange(E), (counts.shape[1], 1))
    rows.append(("fitted on all passes (summed), from the start", run(counts, set(), False, p2l0=fit(start, [counts.sum(0)]))))
    rows.append(("fitted on all passes (separate), from the start", run(counts, set(), False, p2l0=fit(start, list(counts)))))
    rows.append(("fitted on the first half (separate), from the start", run(counts, set(), False, p2l0=fit(start, list(counts[:half])))))
    twice = fit(fit(start, list(counts[:half])), list(counts[:half]))
    rows.append(("fitted twice on the first half, from the start", run(counts, set(), False, p2l0=twice)))
    base = rows[0][1][0].mean()
    for name, (ratios, moved) in rows:
        gb = sum(moved) * sim.EXPERT_BYTES / 1e9
        print(f"{name:42s} ratio mean {ratios.mean():.3f}  last half {ratios[half:].mean():.3f}  "
              f"expert time vs none {100 * (ratios.mean() / base - 1):+5.1f}%  rebalances {len(moved)}  slots {moved}  moved {gb:.1f} GB")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
