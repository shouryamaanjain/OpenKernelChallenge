"""Just-in-time expert mirroring on recorded routing (CPU only).

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 python3 /work/serving/rig/analysis/jit_mirror_sim.py
Idea: in a large prefill pass every rank knows all routes of a layer before its experts run. The busiest ranks then
lend packed experts (28.3 MB each) to the idlest ranks for this layer only, and each lent expert's routes are split
between owner and borrower by token index (eighths). No placement changes and nothing to fit: the decision uses the
pass's own counts.
Per pass and layer (16,384-token passes of the recorded prompts, trivial placement, 60 packed layers), greedy:
repeat up to `loans` times: donor = busiest rank that may still lend (`lend` experts per rank), borrower = idlest rank
that still has a free slot (`slots` loans hosted per rank); lend the donor's expert whose split brings the two closest to their common mean (split fraction in
eighths, at most the whole expert). Reports busiest / mean summed over layers, the expert-time change, the bytes
moved per layer and the most any rank receives.
"""
import argparse
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
E, R, PER = sim.E, sim.R, sim.PER
HOME = np.arange(E) // PER


def layer(counts, loans, slots, lend=99):
    load = np.bincount(HOME, weights=counts, minlength=R).astype(float)
    free = np.full(R, slots)
    can_lend = np.full(R, lend)
    lent = np.zeros(E, dtype=bool)
    received = np.zeros(R, dtype=int)
    for _ in range(loans):
        donors = [r for r in np.argsort(-load) if can_lend[r] > 0]
        if not donors:
            break
        donor = int(donors[0])
        hosts = [r for r in np.argsort(load) if free[r] > 0 and r != donor]
        if not hosts:
            break
        host = int(hosts[0])
        gap = (load[donor] - load[host]) / 2
        if gap <= 0:
            break
        best, best_move = -1, 0.0
        for e in np.nonzero((HOME == donor) & ~lent)[0]:
            c = counts[e]
            if c == 0:
                continue
            k = min(8, int(round(8 * gap / c)))  # eighths of the expert's routes that go to the borrower
            move = c * k / 8
            if k > 0 and abs(gap - move) < abs(gap - best_move):
                best, best_move = int(e), move
        if best < 0 or best_move <= 0:
            break
        load[donor] -= best_move
        load[host] += best_move
        lent[best] = True
        free[host] -= 1
        can_lend[donor] -= 1
        received[host] += 1
    return load.max(), load.mean(), int(lent.sum()), int(received.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=0, help="first N passes only (0 = all)")
    a = ap.parse_args()
    counts = sim.chunk_counts(["routes_long_place1", "routes_long_gen1"])
    if a.passes:
        counts = counts[: a.passes]
    n = counts.shape[0]
    layers = range(1, 61)
    print(f"{n} passes")
    for loans, slots, lend in ((0, 1, 99), (1, 1, 99), (2, 1, 99), (4, 1, 99), (8, 1, 99), (8, 2, 99),
                               (8, 8, 1), (8, 1, 1), (4, 8, 1), (16, 8, 2), (8, 8, 2)):
        mx = mn = 0.0
        nl, worst = 0, 0
        for t in range(n):
            for li in layers:
                m, u, k, w = layer(counts[t, li].astype(float), loans, slots, lend)
                mx += m
                mn += u
                nl += k
                worst = max(worst, w)
        if loans == 0:
            base = mx / mn
        print(f"up to {loans:2d} loans per layer, {slots} hosted per rank, {'any number' if lend > 8 else lend} lent per rank: busiest / mean {mx / mn:.3f} "
              f"({100 * (mx / mn / base - 1):+5.1f}% expert time) | loans used per layer {nl / (n * 60):.2f} "
              f"({nl / (n * 60) * 28.3:.0f} MB), most received by one rank {worst}")


if __name__ == "__main__":
    main()
