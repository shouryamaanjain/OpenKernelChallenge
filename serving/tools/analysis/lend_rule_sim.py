"""One-shot lending rules that need no sequential greedy (CPU only): rank loads sorted once, the i-th busiest rank
lends to the i-th idlest (pairs 0..pairs-1), each donor lends ONE expert and the split is in eighths of that expert's
routes by token index.

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 python3 /work/serving/rig/analysis/lend_rule_sim.py
Rules for the lent expert: "hottest" (the donor's expert with most routes) or "fit" (the one whose eighths come
closest to half the load gap). Integer arithmetic only. Same stream and scoring as jit_mirror_sim.py.
"""
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
E, R, PER = sim.E, sim.R, sim.PER


def layer(counts, pairs, rule):
    c = counts.reshape(R, PER)
    load = c.sum(1)
    order = np.argsort(-load, kind="stable")  # busiest first, ties by lowest rank
    new = load.astype(np.int64).copy()
    for i in range(pairs):
        d, b = int(order[i]), int(order[R - 1 - i])
        gap2 = int(load[d] - load[b])  # twice the routes to move
        if gap2 <= 0:
            continue
        if rule == "hottest":
            e = int(c[d].argmax())
            k = min(8, (8 * gap2 + c[d, e]) // (2 * c[d, e])) if c[d, e] else 0  # round(8 * (gap2 / 2) / c)
        else:
            ks = np.minimum(8, (8 * gap2 + c[d]) // np.maximum(2 * c[d], 1))
            err = np.abs(gap2 * 8 - 2 * c[d] * ks)  # |gap/2 - c k / 8| scaled by 16
            err[c[d] == 0] = np.iinfo(np.int64).max
            e = int(err.argmin())
            k = int(ks[e])
        move = int(c[d, e]) * k // 8
        new[d] -= move
        new[b] += move
    return new.max(), new.mean(), load.max()


def main():
    counts = sim.chunk_counts(["routes_long_place1", "routes_long_gen1"])
    n = counts.shape[0]
    base_mx = base_mn = 0.0
    res = {}
    worse = {}
    for t in range(n):
        for li in range(1, 61):
            cl = counts[t, li].astype(np.int64)
            load = cl.reshape(R, PER).sum(1)
            base_mx += load.max()
            base_mn += load.mean()
            for pairs in (1, 2, 3, 4):
                for rule in ("hottest", "fit"):
                    m, u, before = layer(cl, pairs, rule)
                    a = res.setdefault((pairs, rule), [0.0, 0.0])
                    a[0] += m
                    a[1] += u
                    if m > before:
                        worse[(pairs, rule)] = worse.get((pairs, rule), 0) + 1
    base = base_mx / base_mn
    print(f"{n} passes; no lending: busiest / mean {base:.3f}")
    for (pairs, rule), (mx, mn) in sorted(res.items()):
        print(f"{pairs} pair(s), lend the {rule:7s} expert: busiest / mean {mx / mn:.3f} ({100 * (mx / mn / base - 1):+5.1f}% expert time); "
              f"layers made worse: {worse.get((pairs, rule), 0)}")


if __name__ == "__main__":
    main()
