"""Which part of a prompt makes the best table? (CPU only; companion of table_study.py, same steps/seed/kernel.)

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 okc-serve bash -c \
        "cd /tmp && nice -n 19 python3 -I /work/serving/research/b68/table/table_position.py"

Sources per place1 conversation: the 8,192-row chunk k (k = 0..3), the LAST 8,192 rows, the first 8,192 x k rows
(accumulated), the whole prompt. Round-robin hosts, R = 1..4, decode steps as table_study.py (seed 68, 8000 steps).
Also: does the system-prompt part of conversations coincide at a shift (aligned-route test)?
"""
import sys
import time

import numpy as np

sys.path.insert(0, "/work/serving/research/b68/table")
from table_study import A, BS, NL, Source, Steps, build_tables, evaluate, load_rows, ms  # noqa: E402


def main():
    t0 = time.time()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    nconv = len(bounds) - 1

    # system-prompt check: best shift alignment of conversation c's first 2048 rows against conversation 0's
    r0 = load_rows(place, 0, 3000)
    s0 = np.sort(r0, 2)
    out = []
    for c in range(1, nconv):
        rc = np.sort(load_rows(place, int(bounds[c]), int(bounds[c]) + 3000), 2)
        best = (0, -1)
        for k in range(-200, 201):
            a = s0[max(0, k):max(0, k) + 2048]
            b = rc[max(0, -k):max(0, -k) + 2048]
            n = min(len(a), len(b))
            eq = (a[:n] == b[:n]).all(2).mean(1)
            # longest run of identical rows (>= 90% of layers) from the start of the overlap
            run = int(np.argmax(eq < 0.9)) if (eq < 0.9).any() else n
            if run > best[1]:
                best = (k, run)
        out.append(best)
    print("[prefix] best shift / identical leading rows vs conversation 0: "
          + " ".join(f"{k:+d}/{r}" for k, r in out), flush=True)

    rng = np.random.default_rng(68)
    test = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}
    base = {B: evaluate(test[B], None) for B in BS}
    print("none".ljust(30) + " ".join(f"{ms(base[B])[0]:6.2f}" for B in BS), flush=True)
    srng = np.random.default_rng(1)
    kinds = ["chunk0", "chunk1", "chunk2", "chunk3", "last8192", "first16384", "first32768", "whole"]
    res = {k: {R: {B: [] for B in BS} for R in (1, 2, 3, 4)} for k in kinds}
    for c in range(nconv):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        rows = load_rows(place, lo, hi)
        srcs = {f"chunk{k}": rows[k * 8192:(k + 1) * 8192] for k in range(4)}
        srcs["last8192"] = rows[-8192:]
        srcs["first16384"] = rows[:16384]
        srcs["first32768"] = rows[:32768]
        srcs["whole"] = rows
        for k, r in srcs.items():
            s = Source(k, r, srng, train=False)
            for R in (1, 2, 3, 4):
                tabs = build_tables(s, R, "rr")
                for B in BS:
                    res[k][R][B].append(evaluate(test[B], tabs))
    print(f"[eval] {time.time() - t0:.0f}s", flush=True)
    for R in (1, 2, 3, 4):
        print(f"\n-- R={R}: mean over {nconv} conversations (± paired SE of the difference to chunk0); min / max over conversations")
        for k in kinds:
            cells = []
            for B in BS:
                m = np.mean(res[k][R][B], 0)
                d = m - np.mean(res["chunk0"][R][B], 0)
                per = [x.mean() for x in res[k][R][B]]
                cells.append(f"{m.mean():6.2f} ({ms(d)[0]:+.3f}±{ms(d)[1]:.3f}; {min(per):.2f}-{max(per):.2f})")
            print(k.ljust(12) + "  ".join(cells))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
