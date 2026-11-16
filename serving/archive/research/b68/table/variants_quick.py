"""Quick look at the heuristic host-assignment variants (no search), incl. a sweep of the greedy's transfer factor f,
and the variants on better sources (whole prompt). Same steps/seed/kernel as table_study.py."""
import sys
import time

import numpy as np

sys.path.insert(0, "/work/serving/research/b68/table")
import table_study as TS  # noqa: E402
from table_study import A, BS, NL, Source, Steps, evaluate, load_rows, ms, tab_arrays  # noqa: E402


def main():
    t0 = time.time()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    nconv = len(bounds) - 1
    rng = np.random.default_rng(68)
    test = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}
    srng = np.random.default_rng(681)
    variants = ["rr", "idle", "greedy0", "greedy0.25", "greedy0.5", "greedy1", "pair"]

    def tables(src, R, v):
        out = []
        for li in range(NL):
            p = src.pop[li]
            if v == "rr":
                t = TS.table_rr(p, R)
            elif v == "idle":
                t = TS.table_rr_idle(p, R, src.Lr[li])
            elif v.startswith("greedy"):
                t = TS.table_greedy(p, R, src.Lr[li], src.te[li], f=float(v[6:]))
            elif v == "pair":
                t = TS.table_pair(p, R, src.Lr[li])
            out.append(tab_arrays(t))
        return out

    res = {}
    for w in ("first8192", "whole"):
        for c in range(nconv):
            rows = load_rows(place, int(bounds[c]), int(bounds[c + 1]))
            src = Source(w, rows[:8192] if w == "first8192" else rows, srng, s_train=500)
            for R in (1, 2, 3, 4):
                for v in variants:
                    res[(w, c, R, v)] = {B: evaluate(test[B], tables(src, R, v)) for B in BS}
    osrc = Source("oracle", dec, srng, s_train=500)
    for R in (1, 2, 3, 4):
        for v in variants:
            res[("oracle", 0, R, v)] = {B: evaluate(test[B], tables(osrc, R, v)) for B in BS}
    print(f"[eval] {time.time() - t0:.0f}s", flush=True)
    for R in (1, 2, 3, 4):
        print(f"\n-- R={R}: mean over conversations, (variant - rr) ± paired SE, wins/25")
        for w in ("first8192", "whole", "oracle"):
            convs = [0] if w == "oracle" else list(range(nconv))
            for v in variants:
                cells = []
                for B in BS:
                    m = np.mean([res[(w, c, R, v)][B] for c in convs], 0)
                    d = m - np.mean([res[(w, c, R, "rr")][B] for c in convs], 0)
                    wins = sum(res[(w, c, R, v)][B].mean() < res[(w, c, R, "rr")][B].mean() for c in convs)
                    cells.append(f"{m.mean():6.2f} ({ms(d)[0]:+.3f}±{ms(d)[1]:.3f} {wins:2d})")
                print(f"{w:9s} {v:10s}" + "  ".join(cells))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
