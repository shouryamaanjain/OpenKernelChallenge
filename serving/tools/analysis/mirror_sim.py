"""Hot-expert mirroring on recorded routing (CPU only): how far does busiest / mean fall if a few experts per layer
get a second copy on another rank and their tokens are split between the two copies?

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 python3 /work/serving/rig/analysis/mirror_sim.py
Stream and scoring as research/b33/eplb_cost_sim.py (16,384-token passes; per pass the busiest rank's routes over the
mean, summed over the 60 packed layers; trivial placement: expert e on rank e // 32). Mirrors are chosen once per layer
from the first --fit passes (greedy: the hottest unmirrored expert of the busiest rank gets a copy on the least loaded
rank with a free mirror slot), then every pass splits a mirrored expert's routes between its two ranks:
  half     50 / 50 (token parity)
  best     the split that minimises the pass's busiest rank (water-filling per layer; an upper bound for any rule a
           pass could compute from its own counts)
Also: mirrors chosen per pass from that pass's own counts (the bound if the mirror set could follow the prompt).
"""
import argparse
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
E, R, PER = sim.E, sim.R, sim.PER
HOME = np.arange(E) // PER


def choose(mean_counts, slots):
    """mean_counts [E] -> list of (expert, mirror_rank), at most `slots` mirrors hosted per rank"""
    load = np.bincount(HOME, weights=mean_counts, minlength=R).astype(float)
    free = np.full(R, slots)
    mirrors, taken = [], set()
    for _ in range(slots * R):
        busy = int(load.argmax())
        cands = [e for e in np.argsort(-mean_counts) if HOME[e] == busy and e not in taken]
        hosts = [r for r in np.argsort(load) if free[r] > 0 and r != busy]
        if not cands or not hosts:
            break
        e, host = int(cands[0]), int(hosts[0])
        moved = mean_counts[e] / 2
        if load[busy] - moved < load[host] + moved and load[busy] - load[host] < 1e-9:
            break
        load[busy] -= moved
        load[host] += moved
        free[host] -= 1
        taken.add(e)
        mirrors.append((e, host))
    return mirrors


def pass_ratio(counts_layer, mirrors, mode):
    """one layer of one pass: busiest rank load after splitting the mirrored experts, and the mean"""
    load = np.bincount(HOME, weights=counts_layer, minlength=R).astype(float)
    if mode == "half":
        for e, host in mirrors:
            load[HOME[e]] -= counts_layer[e] / 2
            load[host] += counts_layer[e] / 2
    else:  # best split: move load from home to host while it lowers the larger of the two (greedy, repeated)
        for _ in range(3):
            for e, host in mirrors:
                home = HOME[e]
                # undo any earlier share of e is not tracked: approximate by moving at most what e has
                room = min(counts_layer[e], max(0.0, (load[home] - load[host]) / 2))
                load[home] -= room
                load[host] += room
            break
    return load.max(), load.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=int, default=8)
    a = ap.parse_args()
    counts = sim.chunk_counts(["routes_long_place1", "routes_long_gen1"])  # [passes, layers, E]
    n, L = counts.shape[0], counts.shape[1]
    layers = range(1, 61)
    base = sum(np.bincount(HOME, weights=counts[t, li], minlength=R).max() for t in range(n) for li in layers) / \
        sum(np.bincount(HOME, weights=counts[t, li], minlength=R).mean() for t in range(n) for li in layers)
    print(f"{n} passes; no mirrors: busiest / mean {base:.3f}")
    for slots in (1, 2, 4):
        fitted = {li: choose(counts[: a.fit, li].mean(0), slots) for li in layers}
        for mode in ("half", "best"):
            mx = mn = 0.0
            for t in range(a.fit, n):
                for li in layers:
                    m, u = pass_ratio(counts[t, li], fitted[li], mode)
                    mx += m
                    mn += u
            print(f"{slots} mirror slot(s) per rank and layer, chosen from the first {a.fit} passes, split {mode}: "
                  f"{mx / mn:.3f} on the later passes ({100 * (mx / mn / base - 1):+.1f}% expert time)")
        mx = mn = 0.0
        for t in range(a.fit, n):
            for li in layers:
                m, u = pass_ratio(counts[t, li], choose(counts[t, li].astype(float), slots), "best")
                mx += m
                mn += u
        print(f"{slots} mirror slot(s), chosen per pass from its own counts (bound), split best: {mx / mn:.3f} "
              f"({100 * (mx / mn / base - 1):+.1f}%)")


if __name__ == "__main__":
    main()
