"""What does the local search (table_study.py V4) change, and can a closed-form rule get it? (CPU only)

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 okc-serve bash -c \
        "cd /tmp && nice -n 19 python3 -I /work/serving/research/b68/table/search_anatomy.py [--anatomy 4]"

1. Anatomy (first --anatomy conversations, R = 2): search with host swaps only / expert substitutions only / both;
   decode result, share of substituted experts, owners of the table's experts by the source's expected-load rank.
2. "loadfill" (closed form, from the same source rows): repeat 8R times -- the rank with the largest expected load
   (distinct experts it touches, from the source's own verify-shaped steps at a reference B) gives its most-touched
   unreplicated expert to the free non-owner rank with the smallest expected load; loads move by g * P(touched).
   Table then sorted most popular first (rule unchanged). All 25 conversations, R = 1..4, vs round-robin.
Same decode steps as table_study.py (seed 68, 8000 steps per B, 60 layers).
"""
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, "/work/serving/research/b68/table")
import table_study as TS  # noqa: E402
from table_study import A, BS, L, NE, NL, NR, Source, Steps, evaluate, load_rows, ms, tab_arrays  # noqa: E402


def loadfill(pop, R, Lb, tb, g):
    table, free, w, used = [], [R] * NR, Lb.astype(float).copy(), set()
    for _ in range(NR * R):
        pick = None
        for o in np.argsort(-w, kind="stable"):
            o = int(o)
            cands = [e for e in range(o * L, (o + 1) * L) if e not in used]
            hosts = [h for h in range(NR) if free[h] and h != o]
            if cands and hosts:
                pick = (o, cands, hosts)
                break
        if pick is None:
            break
        o, cands, hosts = pick
        e = max(cands, key=lambda x: (tb[x], pop[x], -x))
        h = min(hosts, key=lambda x: (w[x], x))
        table.append((int(e), h))
        used.add(e)
        free[h] -= 1
        w[o] -= g * tb[e]
        w[h] += g * tb[e]
    return TS.sort_table(table, pop)


def ref_loads(src, li, bref):
    if bref == "mean":
        Ls = [src.train[B].d0[li].mean(0) for B in BS]
        ts = [src.train[B].touched[li].mean(0) for B in BS]
        scale = [x.mean() for x in Ls]
        return np.mean([x / s for x, s in zip(Ls, scale)], 0), np.mean([t / s for t, s in zip(ts, scale)], 0)
    B = int(bref)
    return src.train[B].d0[li].mean(0).astype(float), src.train[B].touched[li].mean(0).astype(float)


def tables_of(src, R, kind):
    out = []
    for li in range(NL):
        p = src.pop[li]
        if kind == "rr":
            t = TS.table_rr(p, R)
        elif kind.startswith("search"):
            moves = kind.split(":")[1]
            train = {B: (src.train[B].touched[li], src.train[B].d0[li]) for B in BS}
            base = {B: src.train[B].d0[li].max(1).mean() for B in BS}
            t = TS.table_search(p, R, train, base, TS.table_rr(p, R), moves=moves)
        elif kind.startswith("loadfill"):
            _, bref, g = kind.split(":")
            Lb, tb = ref_loads(src, li, bref)
            t = loadfill(p, R, Lb, tb, float(g))
        out.append(t)
    return out


def anatomy_stats(src, tabs, rr_tabs):
    sub, own = [], np.zeros(NR)
    for li in range(NL):
        es = {e for e, _ in tabs[li]}
        er = {e for e, _ in rr_tabs[li]}
        sub.append(len(es - er) / max(1, len(er)))
        lr = src.train[32].d0[li].mean(0)
        rank = np.empty(NR, int)
        rank[np.argsort(-lr, kind="stable")] = np.arange(NR)
        for e, _ in tabs[li]:
            own[rank[e // L]] += 1
    return float(np.mean(sub)), own / own.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anatomy", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    nconv = len(bounds) - 1
    rng = np.random.default_rng(68)
    test = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}
    srng = np.random.default_rng(681)
    srcs = [Source(f"c{c}", load_rows(place, int(bounds[c]), int(bounds[c]) + 8192), srng) for c in range(nconv)]
    print(f"[setup] {time.time() - t0:.0f}s", flush=True)

    def ev(tabs):
        tt = [tab_arrays(t) for t in tabs]
        return {B: evaluate(test[B], tt) for B in BS}

    # ---- 1. anatomy
    print("\n== 1. search anatomy, R=2 (mean over the first %d conversations; owner share by the source's B=32 expected-load"
          " rank, busiest first)" % args.anatomy)
    acc = {}
    for c in range(args.anatomy):
        rr = tables_of(srcs[c], 2, "rr")
        for kind in ("rr", "search:swap", "search:sub", "search:both", "loadfill:32:1", "loadfill:mean:1"):
            tabs = rr if kind == "rr" else tables_of(srcs[c], 2, kind)
            r = ev(tabs)
            s, own = anatomy_stats(srcs[c], tabs, rr)
            acc.setdefault(kind, []).append((r, s, own))
        print(f"[anatomy] conv {c} {time.time() - t0:.0f}s", flush=True)
    for kind, lst in acc.items():
        vals = []
        for B in BS:
            d = np.mean([x[0][B] - y[0][B] for x, y in zip(lst, acc["rr"])], 0)
            vals.append(f"{np.mean([x[0][B].mean() for x in lst]):6.2f} ({ms(d)[0]:+.3f}±{ms(d)[1]:.3f})")
        own = np.mean([x[2] for x in lst], 0)
        print(f"{kind:16s}" + "  ".join(vals) + f"   substituted {np.mean([x[1] for x in lst]):.2f}   owner share "
              + " ".join(f"{v:.2f}" for v in own))

    # ---- 2. closed-form loadfill on all conversations
    kinds = ["rr"] + [f"loadfill:{b}:{g}" for b in ("1", "4", "16", "32", "mean") for g in ("0.5", "1")]
    res = {}
    for c in range(nconv):
        for R in (1, 2, 3, 4):
            for kind in kinds:
                res[(c, R, kind)] = ev(tables_of(srcs[c], R, kind))
    print(f"\n[loadfill] {time.time() - t0:.0f}s", flush=True)
    for R in (1, 2, 3, 4):
        print(f"\n-- R={R}: mean over {nconv} conversations; (variant - rr) ± paired SE; wins")
        for kind in kinds:
            cells = []
            for B in BS:
                m = np.mean([res[(c, R, kind)][B] for c in range(nconv)], 0)
                d = m - np.mean([res[(c, R, "rr")][B] for c in range(nconv)], 0)
                wins = sum(res[(c, R, kind)][B].mean() < res[(c, R, "rr")][B].mean() for c in range(nconv))
                cells.append(f"{m.mean():6.2f} ({ms(d)[0]:+.3f}±{ms(d)[1]:.3f} {wins:2d})")
            print(f"{kind:16s}" + "  ".join(cells))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
