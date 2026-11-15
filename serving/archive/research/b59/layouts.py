"""Batch 59 job 1 (CPU): launch layouts of the route-row build scored with b58's model S (and model L as a check).

Layouts of a rank's own call (rows = its local routes):
  a   today: token order, a token's rows in one launch, fill 8,185 (MAXM 8,192)
  b   token order, fill 12,281 (MAXM 12,288, the X2 proposal)
  c1  token order, fill 16,377 (MAXM 16,384)    c2  fill 20,473 (MAXM 20,480)   (upper bounds)
  d   rows sorted by local expert, launches cut every 8,185 rows (each launch a contiguous expert range)
  d2  sorted, cut every 12,281 rows (extra)
Plans: none; R = wt-g's v2 plan_loans (routes; loans do not depend on the layout); Lp = b58's launch-aware plan with
_LAUNCH_ROWS set to the layout's fill (on a and b; "e" = b + Lp).
Recorded routing (routes_prompt_night1) in shard order as b58/plan_sim.py, layers 1..60.
Scores: slowest rank (max over ranks of own call + borrowed call) and mean rank, model S H100 fit, model S H200-like
(A and launch terms x 0.7, E), and model L (H100; routes + launches only, so blind to the sort).
Cross-check: model S's ratio expert-sorted / token order at 8,192-row launches on the busiest rank of contiguous 16K
windows, against the Nov 14 18:00 measurement (209.7 / 224.1 ns per route = x0.936).
Run: python3 -I layouts.py [passes for 16K and 8K] [passes for 12K and 6K]
"""
import sys

import numpy as np

sys.path.insert(0, "/work/serving/research/b58")
import plan_launch as pl  # noqa: E402
import plan_sim as ps  # noqa: E402

R, PER = 8, 32
LAYOUTS = {"a": (8185, False), "b": (12281, False), "c1": (16377, False), "c2": (20473, False), "d": (8185, True),
           "d2": (12281, True)}


def own_counts(p, r, lent, fill, sort):
    rows, ex = p.rank_rows[r], p.rank_exp[r]
    if lent:
        keep = np.ones(len(rows), bool)
        for e, s in lent:
            keep &= ~((ex == e - r * PER) & (rows % 8 < s))
        rows, ex = rows[keep], ex[keep]
    if len(rows) == 0:
        return np.zeros((1, PER), np.int64)
    if not sort:
        per_tok = np.bincount(rows, minlength=p.T)
        first = np.cumsum(per_tok) - per_tok
        launch = (first // fill)[rows]
        nl = int(launch.max()) + 1
        return np.bincount(launch * PER + ex, minlength=nl * PER).reshape(nl, PER)
    c = np.bincount(ex, minlength=PER)
    lo = np.cumsum(c) - c
    hi = lo + c
    nl = -(-int(c.sum()) // fill)
    L0 = np.arange(nl)[:, None] * fill
    return np.clip(np.minimum(hi[None, :], L0 + fill) - np.maximum(lo[None, :], L0), 0, None)


def scores(p, models, lent, hosted, fill, sort):
    out = {k: [] for k in models}
    for r in range(R):
        C = own_counts(p, r, lent[r], fill, sort)
        w, a, nl = ps.work(C)
        routes = int(C.sum())
        bw = p.borrowed_work(hosted[r])
        for k, m in models.items():
            if k == "L":
                t = m["c0"] + m["c16"] * m["is16"] + m["kr"] * routes + m["kl"] * nl
                if bw is not None:
                    t += m["c0"] + m["kr"] * sum(int(p.prefix[e][s]) for e, s in hosted[r]) + m["kl"]
            else:
                t = m.own(w, a, nl) + (m.borrowed(bw[0], bw[1]) if bw is not None else 0.0)
            out[k].append(t)
    return {k: (max(v), float(np.mean(v))) for k, v in out.items()}


def busiest_check(routes, coef, n_windows=6):
    """Model S ratio sorted / token order, 8,192-row launches, busiest rank of contiguous 16K windows."""
    rng = np.random.default_rng(1418)
    m = ps.Model(tuple(coef), 1.0)
    rat, npr = [], []
    for _ in range(n_windows):
        s0 = int(rng.integers(0, routes.shape[0] - 16384))
        li = int(rng.integers(1, 61))
        p = ps.Pass(np.asarray(routes[s0 : s0 + 16384, li, :]).astype(np.int64))
        r = int(np.argmax([len(x) for x in p.rank_rows]))
        t_tok = m.own(*ps.work(own_counts(p, r, [], 8192 - 7, False)))
        t_srt = m.own(*ps.work(own_counts(p, r, [], 8192, True)))
        rat.append(t_srt / t_tok)
        npr.append(len(p.rank_rows[r]))
    print(f"cross-check, busiest rank of {n_windows} contiguous 16K windows ({min(npr)}-{max(npr)} routes): model S "
          f"sorted / token order at 8,192-row launches = x{np.mean(rat):.3f} (range {min(rat):.3f}-{max(rat):.3f}); "
          f"measured Nov 14: x0.936")


def main():
    n_big = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    n_small = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    f = np.load("/work/serving/research/b58/expert_class_features.npz")
    t = f["t"]
    X = np.column_stack([np.ones(len(t)), f["wcost_units"], f["a_units"], f["launches"], f["is16"]])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    XL = np.column_stack([np.ones(len(t)), f["rows"], np.ceil(f["rows"] / 8185), f["is16"]])
    cl, *_ = np.linalg.lstsq(XL, t, rcond=None)
    plan_mod = ps.load_wtg_plan()
    routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
    busiest_check(routes, coef)
    rng = np.random.default_rng(59)
    cases = ([(lay, "none") for lay in LAYOUTS] + [(lay, "R") for lay in LAYOUTS]
             + [("a", "Lp"), ("b", "Lp"), ("c1", "Lp"), ("c2", "Lp")])
    for T, parts, passes in ((16384, 4, n_big), (12288, 3, n_small), (8192, 2, n_big), (6144, 1, n_small)):
        rows = T // (parts * R)
        g = np.arange(T)
        tok = ((g % (T // R)) // rows) * (T // parts) + (g // (T // R)) * rows + (g % (T // R)) % rows
        is16 = float(T == 16384)
        models = {"S": ps.Model(tuple(coef), is16),
                  "S200": ps.Model((coef[0], coef[1], coef[2] * 0.7, coef[3] * 0.7, coef[4]), is16),
                  "L": dict(c0=cl[0], kr=cl[1], kl=cl[2], c16=cl[3], is16=is16)}
        acc = {c: {k: [] for k in models} for c in cases}
        nl_census = {c: [] for c in cases}
        for _ in range(passes):
            s0 = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            p = ps.Pass(np.asarray(routes[s0 : s0 + T, li, :]).astype(np.int64)[tok])
            hist = p.hist.astype(np.int32)
            plans = {"none": ([[] for _ in range(R)], [[] for _ in range(R)])}
            lr = plan_mod.plan_loans(hist, num_ranks=R)
            le, ho = [[] for _ in range(R)], [[] for _ in range(R)]
            for x in lr:
                le[x.donor].append((x.expert, x.split))
                ho[x.borrower].append((x.expert, x.split))
            plans["R"] = (le, ho)
            for lay, plan in cases:
                fill, sort = LAYOUTS[lay]
                if plan == "Lp":
                    pl._LAUNCH_ROWS = fill
                    le, ho = [[] for _ in range(R)], [[] for _ in range(R)]
                    for e, d, b, s, _m in pl.plan_loans_launch(hist, num_ranks=R):
                        le[d].append((e, s))
                        ho[b].append((e, s))
                    lent, hosted = le, ho
                else:
                    lent, hosted = plans[plan]
                sc = scores(p, models, lent, hosted, fill, sort)
                for k in models:
                    acc[(lay, plan)][k].append(sc[k])
                nl_census[(lay, plan)] += [int((own_counts(p, r, lent[r], fill, sort).sum(1) > 0).sum()) for r in range(R)]
        print(f"\nT={T} (parts {parts}), {passes} passes. Slowest / mean rank in us; % vs layout a with the same plan")
        print("  layout plan  | S H100: slowest (vs a)  mean (vs a)  | S H200-like: same           | L H100: same                | own-call launches")
        if False: print(
              f"{'L H100':>7s} {'mean':>7s} | own-call launches (histogram)")
        for lay, plan in cases:
            ref = ("a", "R" if plan == "Lp" else plan)
            row = f"  {lay:7s}{plan:5s} |"
            for k in ("S", "S200", "L"):
                mx = np.mean([x[0] for x in acc[(lay, plan)][k]])
                mn = np.mean([x[1] for x in acc[(lay, plan)][k]])
                rmx = np.mean([x[0] for x in acc[ref][k]])
                rmn = np.mean([x[1] for x in acc[ref][k]])
                row += f" {mx:6.0f} ({mx / rmx - 1:+6.1%}) {mn:6.0f} ({mn / rmn - 1:+6.1%}) |"
            row += " " + str(np.bincount(nl_census[(lay, plan)]).tolist())
            print(row)


if __name__ == "__main__":
    main()
