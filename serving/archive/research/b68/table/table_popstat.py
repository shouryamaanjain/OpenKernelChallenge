"""Which popularity STATISTIC should order the table? (CPU only; companion of table_study.py, same steps/seed/kernel.)

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 okc-serve bash -c \
        "cd /tmp && nice -n 19 python3 -I /work/serving/research/b68/table/table_popstat.py"

Per place1 conversation and source rows (first 8,192 rows; whole prompt): route counts (what a lending pass histograms)
vs the number of b-row blocks of the source that touch the expert (b = 8, 64; a verify block touches an expert once
however many of its tokens route there). Round-robin hosts, R = 1..4.
"""
import sys
import time

import numpy as np

sys.path.insert(0, "/work/serving/research/b68/table")
from table_study import A, BS, NE, NL, Source, Steps, build_tables, evaluate, load_rows, ms  # noqa: E402


def block_touch(rows, b):
    n = (rows.shape[0] // b) * b
    r = rows[:n].reshape(n // b, b, NL, 8).transpose(2, 0, 1, 3).reshape(NL, n // b, b * 8)
    out = np.zeros((NL, NE), np.int64)
    for li in range(NL):
        t = np.zeros((n // b, NE), bool)
        t[np.repeat(np.arange(n // b), b * 8), r[li].reshape(-1)] = True
        out[li] = t.sum(0)
    return out


def main():
    t0 = time.time()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    nconv = len(bounds) - 1
    rng = np.random.default_rng(68)
    test = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}
    srng = np.random.default_rng(1)
    stats = ["routes", "blocks8", "blocks64"]
    res = {(w, s): {R: {B: [] for B in BS} for R in (1, 2, 3, 4)} for w in ("first8192", "whole") for s in stats}
    for c in range(nconv):
        rows = load_rows(place, int(bounds[c]), int(bounds[c + 1]))
        for w, r in (("first8192", rows[:8192]), ("whole", rows)):
            src = Source(w, r, srng, train=False)
            pops = {"routes": src.pop, "blocks8": block_touch(r, 8), "blocks64": block_touch(r, 64)}
            for s in stats:
                src.pop = pops[s]
                for R in (1, 2, 3, 4):
                    tabs = build_tables(src, R, "rr")
                    for B in BS:
                        res[(w, s)][R][B].append(evaluate(test[B], tabs))
    print(f"[eval] {time.time() - t0:.0f}s", flush=True)
    for R in (1, 2, 3, 4):
        print(f"\n-- R={R}: mean over {nconv} conversations (difference to route counts of the same rows ± paired SE)")
        for w in ("first8192", "whole"):
            for s in stats:
                cells = []
                for B in BS:
                    m = np.mean(res[(w, s)][R][B], 0)
                    d = m - np.mean(res[(w, "routes")][R][B], 0)
                    cells.append(f"{m.mean():6.2f} ({ms(d)[0]:+.3f}±{ms(d)[1]:.3f})")
                print(f"{w:10s} {s:9s}" + "  ".join(cells))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
