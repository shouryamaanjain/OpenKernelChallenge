"""Closed-form-ish replacement of the local search: greedy table construction by simulation on the source rows.

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 okc-serve bash -c \
        "cd /tmp && nice -n 19 python3 -I /work/serving/research/b68/table/table_gsim.py"

gsim (per layer, from the SAME source rows as the table: 8-row blocks of the source = verify-shaped steps of
B = 1/4/16/32 requests, S_train per B): 8R rounds; each round runs the FIXED rule with the current table over the
source steps and credits every touched, not-yet-replicated expert of the busiest rank(s) (1/k for a k-way tie;
weight 1/no-replica mean of that B), and each non-owner rank that would have slack for it (D[h] + 1 < D[owner]); the
expert with the largest credit joins the table on its best free host. Table sorted most popular first (rule order).
Compared with round-robin (all 25 conversations, R = 1..4) and, for conversations 0-7, with table_study.py's search.
Same decode steps as table_study.py (seed 68, 8000 per B, 60 layers).
"""
import sys
import time

import numba as nb
import numpy as np

sys.path.insert(0, "/work/serving/research/b68/table")
import table_study as TS  # noqa: E402
from table_study import A, BS, L, NE, NL, NR, Source, Steps, evaluate, load_rows, ms, tab_arrays  # noqa: E402


@nb.njit(cache=False)
def gsim_pass(touched, d0, te, th, intable, w, vals, hostv):
    S = touched.shape[0]
    d = np.empty(NR, np.int32)
    for s in range(S):
        for r in range(NR):
            d[r] = d0[s, r]
        for k in range(te.shape[0]):
            e = te[k]
            h = th[k]
            o = e // L
            if touched[s, e] != 0 and d[h] + 1 < d[o]:
                d[o] -= 1
                d[h] += 1
        m = d[0]
        for r in range(1, NR):
            if d[r] > m:
                m = d[r]
        nk = 0
        for r in range(NR):
            if d[r] == m:
                nk += 1
        c = w / nk
        for r in range(NR):
            if d[r] != m:
                continue
            for j in range(L):
                e = r * L + j
                if touched[s, e] != 0 and not intable[e]:
                    vals[e] += c
                    for h in range(NR):
                        if h != r and d[h] + 1 < d[r]:
                            hostv[e, h] += c


def table_gsim(pop, R, train, base):
    intable = np.zeros(NE, np.bool_)
    table, free = [], [R] * NR
    for _ in range(NR * R):
        te, th = tab_arrays(TS.sort_table(table, pop)) if table else (np.zeros(0, np.int64), np.zeros(0, np.int64))
        vals = np.zeros(NE)
        hostv = np.zeros((NE, NR))
        for B, (t, d) in train.items():
            gsim_pass(t, d, te, th, intable, 1.0 / base[B], vals, hostv)
        pick = None
        for e in np.lexsort((-pop, -vals)):  # by credit, then popularity
            e = int(e)
            if intable[e]:
                continue
            hosts = [h for h in range(NR) if free[h] and h != e // L]
            if hosts:
                pick = (e, max(hosts, key=lambda x: (hostv[e, x], -x)))
                break
        if pick is None:
            break
        e, h = pick
        table.append((e, h))
        intable[e] = True
        free[h] -= 1
    return TS.sort_table(table, pop)


def tables(src, R, kind):
    out = []
    for li in range(NL):
        p = src.pop[li]
        if kind == "rr":
            t = TS.table_rr(p, R)
        else:
            train = {B: (src.train[B].touched[li], src.train[B].d0[li]) for B in BS}
            base = {B: src.train[B].d0[li].max(1).mean() for B in BS}
            t = table_gsim(p, R, train, base)
        out.append(tab_arrays(t))
    return out


def main():
    t0 = time.time()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    nconv = len(bounds) - 1
    rng = np.random.default_rng(68)
    test = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}
    srng = np.random.default_rng(681)  # same source training steps as table_study.py's first8192 sources
    res = {}
    for c in range(nconv):
        rows = load_rows(place, int(bounds[c]), int(bounds[c + 1]))
        s8 = Source("first8192", rows[:8192], srng)
        for R in (1, 2, 3, 4):
            for kind in ("rr", "gsim"):
                tt = tables(s8, R, kind)
                res[("first8192", c, R, kind)] = {B: evaluate(test[B], tt) for B in BS}
        if c < 8:
            sw = Source("whole", rows, srng)
            for R in (1, 2, 3, 4):
                for kind in ("rr", "gsim"):
                    tt = tables(sw, R, kind)
                    res[("whole", c, R, kind)] = {B: evaluate(test[B], tt) for B in BS}
        print(f"[gsim] conv {c} {time.time() - t0:.0f}s", flush=True)
    osrc = Source("oracle", dec, np.random.default_rng(5))
    for R in (1, 2, 3, 4):
        for kind in ("rr", "gsim"):
            tt = tables(osrc, R, kind)
            res[("oracle", 0, R, kind)] = {B: evaluate(test[B], tt) for B in BS}
    for R in (1, 2, 3, 4):
        print(f"\n-- R={R}: mean busiest (gsim - rr ± paired SE, wins)")
        for w, convs in (("first8192", range(nconv)), ("first8192", range(8)), ("whole", range(8)), ("oracle", [0])):
            for kind in ("rr", "gsim"):
                cells = []
                for B in BS:
                    m = np.mean([res[(w, c, R, kind)][B] for c in convs], 0)
                    d = m - np.mean([res[(w, c, R, "rr")][B] for c in convs], 0)
                    wins = sum(res[(w, c, R, kind)][B].mean() < res[(w, c, R, "rr")][B].mean() for c in convs)
                    cells.append(f"{m.mean():6.2f} ({ms(d)[0]:+.3f}±{ms(d)[1]:.3f} {wins:2d}/{len(convs)})")
                print(f"{w:9s} c{min(convs)}-{max(convs):<3d} {kind:5s}" + "  ".join(cells))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
