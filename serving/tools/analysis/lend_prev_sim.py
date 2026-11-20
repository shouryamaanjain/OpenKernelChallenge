"""Predictive lending (CPU only): who lends which expert to whom comes from the PREVIOUS pass's routing of the same
layer (so the host knows it before the pass and can ship weights early, to the borrower only); how many eighths of
the lent expert's routes move comes from the CURRENT pass's counts (cheap, on the GPU, no transfer involved).

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 python3 /work/serving/rig/analysis/lend_prev_sim.py
Plan from pass t-1 (greedy, up to `loans` loans, a rank lends at most `lend` experts and hosts at most `slots`): list
of (expert, donor, borrower). Applied to pass t in plan order: k = round(8 * (load_d - load_b) / 2 / count_e) clamped
to 0..8 with the loads as they stand (0 if the donor is not busier: lending never moves load uphill).
Also prints the same plans applied with their own pass's counts (the bound) and "half" (fixed 4 eighths).
"""
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
E, R, PER = sim.E, sim.R, sim.PER
HOME = np.arange(E) // PER


def plan(counts, loans, slots, lend):
    load = np.bincount(HOME, weights=counts, minlength=R).astype(float)
    free = np.full(R, slots)
    can = np.full(R, lend)
    lent = np.zeros(E, dtype=bool)
    out = []
    for _ in range(loans):
        donors = [r for r in np.argsort(-load, kind="stable") if can[r] > 0]
        if not donors:
            break
        d = int(donors[0])
        hosts = [r for r in np.argsort(load, kind="stable") if free[r] > 0 and r != d]
        if not hosts:
            break
        b = int(hosts[0])
        gap = (load[d] - load[b]) / 2
        if gap <= 0:
            break
        best, move = -1, 0.0
        for e in np.nonzero((HOME == d) & ~lent)[0]:
            c = counts[e]
            if c == 0:
                continue
            k = min(8, int(round(8 * gap / c)))
            if k > 0 and abs(gap - c * k / 8) < abs(gap - move):
                best, move = int(e), c * k / 8
        if best < 0:
            break
        load[d] -= move
        load[b] += move
        lent[best] = True
        free[b] -= 1
        can[d] -= 1
        out.append((best, d, b))
    return out


def apply(counts, loans, mode):
    load = np.bincount(HOME, weights=counts, minlength=R).astype(float)
    before = load.max()
    for e, d, b in loans:
        c = counts[e]
        if c == 0:
            continue
        if mode == "half":
            k = 4
        else:
            gap = (load[d] - load[b]) / 2
            k = max(0, min(8, int(round(8 * gap / c))))
        load[d] -= c * k / 8
        load[b] += c * k / 8
    return load.max(), load.mean(), before


def main():
    counts = sim.chunk_counts(["routes_long_place1", "routes_long_gen1"])
    n = counts.shape[0]
    layers = range(1, 61)
    base = sum(np.bincount(HOME, weights=counts[t, li], minlength=R).max() for t in range(1, n) for li in layers) / \
        sum(np.bincount(HOME, weights=counts[t, li], minlength=R).mean() for t in range(1, n) for li in layers)
    print(f"{n} passes; no lending (passes 1..): busiest / mean {base:.3f}")
    for loans, slots, lend in ((1, 1, 1), (2, 1, 1), (4, 1, 1), (4, 1, 2), (8, 1, 2), (8, 2, 2), (8, 1, 8), (16, 2, 8)):
        acc = {"prev": [0.0, 0.0, 0], "own": [0.0, 0.0, 0], "prev-half": [0.0, 0.0, 0]}
        for t in range(1, n):
            for li in layers:
                cur = counts[t, li].astype(float)
                p_prev = plan(counts[t - 1, li].astype(float), loans, slots, lend)
                for name, pl, mode in (("prev", p_prev, "fit"), ("prev-half", p_prev, "half"),
                                       ("own", plan(cur, loans, slots, lend), "fit")):
                    m, u, before = apply(cur, pl, mode)
                    acc[name][0] += m
                    acc[name][1] += u
                    acc[name][2] += m > before + 1e-9
        print(f"<= {loans:2d} loans, {lend} lent / {slots} hosted per rank: " + " | ".join(
            f"{name} {a[0] / a[1]:.3f} ({100 * (a[0] / a[1] / base - 1):+5.1f}%, worse in {a[2]} layers)" for name, a in acc.items()))


if __name__ == "__main__":
    main()
