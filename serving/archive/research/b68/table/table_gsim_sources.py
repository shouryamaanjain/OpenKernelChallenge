"""gsim (table_gsim.py) with implementable sources: which rows should the one-time build keep? (CPU only)

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 okc-serve bash -c \
        "cd /tmp && nice -n 19 python3 -I /work/serving/research/b68/table/table_gsim_sources.py"

Sources per place1 conversation (first 12): first 8192 rows (pass 1), rows 8192-16383 (pass 2 alone), first 16384
(passes 1-2), "spread" = the first 2048 rows of each of the first 4 passes (8192 rows kept, built at pass 4), first
32768 (passes 1-4), whole prompt. R = 2 and 3; round-robin vs gsim. Same decode steps as table_study.py.
"""
import sys
import time

import numpy as np

sys.path.insert(0, "/work/serving/research/b68/table")
from table_gsim import tables  # noqa: E402
from table_study import A, BS, Source, Steps, evaluate, load_rows, ms  # noqa: E402


def main():
    t0 = time.time()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    nconv = 12
    rng = np.random.default_rng(68)
    test = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}
    srng = np.random.default_rng(682)
    kinds = ["first8192", "pass2", "first16384", "spread", "first32768", "whole"]
    res = {}
    for c in range(nconv):
        rows = load_rows(place, int(bounds[c]), int(bounds[c + 1]))
        srcs = {"first8192": rows[:8192], "pass2": rows[8192:16384], "first16384": rows[:16384],
                "spread": np.concatenate([rows[k * 8192:k * 8192 + 2048] for k in range(4)]),
                "first32768": rows[:32768], "whole": rows}
        for k, r in srcs.items():
            s = Source(k, r, srng)
            for R in (2, 3):
                for kind in ("rr", "gsim"):
                    tt = tables(s, R, kind)
                    res[(k, c, R, kind)] = {B: evaluate(test[B], tt) for B in BS}
        print(f"[src] conv {c} {time.time() - t0:.0f}s", flush=True)
    for R in (2, 3):
        print(f"\n-- R={R}: mean over {nconv} conversations; (x - first8192 rr) ± paired SE")
        for k in kinds:
            for kind in ("rr", "gsim"):
                cells = []
                for B in BS:
                    m = np.mean([res[(k, c, R, kind)][B] for c in range(nconv)], 0)
                    d = m - np.mean([res[("first8192", c, R, "rr")][B] for c in range(nconv)], 0)
                    cells.append(f"{m.mean():6.2f} ({ms(d)[0]:+.3f}±{ms(d)[1]:.3f})")
                print(f"{k:11s} {kind:5s}" + "  ".join(cells))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
