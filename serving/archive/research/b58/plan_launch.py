"""Batch 58 job 2, the integer form (CPU): wt-g's plan_loans with a launch-aware load, as it could ship.

plan_loans_launch below is wt-g's greedy (same limits, same donor / borrower choice, exact moved routes from the
(expert, row % 8) histogram) with three changes:
  1. a rank's load is its own call's routes + _LAUNCH_ROUTES x its launches, ceil(routes / 8,185) (the route-row
     build's launches; exact except within 7 rows past a boundary, where it may count one launch too many), plus
     what it borrowed (routes + the borrowed call's charge, as today);
  2. per expert two splits are tried: wt-g's even split, and the smallest split that takes the donor's own call
     below its last launch boundary ("cut");
  3. a loan is taken if it lowers the larger of the donor's and the borrower's new loads below the donor's load
     (min-max; it never moves load uphill), and the best such loan is the one with the lowest of those maxima.
Scores R (wt-g), Lp (this function) and L (plan_sim's all-split min-max, K = 1,448) with model S (H100 fit, and the
H200-like variant) on recorded routing in shard order, at T = 16K / 12K / 8K / 6K; times both plan functions.
Run: python3 -I plan_launch.py
"""
import sys
import time
from bisect import bisect_left

import numpy as np

sys.path.insert(0, "/work/serving/research/b58")
import plan_sim as ps  # noqa: E402

_SPLIT_UNITS = 8
_MAX_LOANS = 8
_MAX_LENT_PER_RANK = 4
_MAX_BORROWED_PER_RANK = 2
_MIN_MOVED_ROUTES = 512
_BORROWED_CALL_ROUTES = 512
# Kernel LAUNCH_FILL_ROWS: the route-row build opens a new launch past this many rows.
_LAUNCH_ROWS = 8192 - 7
# A launch re-streams the weights of every expert its rows touch: ~260 us on an H100, i.e. ~1,450 routes of expert
# work (fit of rig/logs/expert_cost_samples.npy); about 0.7x that on an H200. Any value in 700..2,200 plans the same.
_LAUNCH_ROUTES = 1024


def _call_load(routes):
    return routes + _LAUNCH_ROUTES * -(-routes // _LAUNCH_ROWS)


def plan_loans_launch(counts, *, num_ranks):
    taken = counts.reshape(num_ranks, -1, _SPLIT_UNITS).cumsum(axis=2).tolist()
    experts_per_rank = len(taken[0])
    own = [sum(expert[-1] for expert in rank) for rank in taken]
    extra = [0] * num_ranks  # borrowed routes + the borrowed call's charge
    load = [_call_load(n) for n in own]
    lends = [0] * num_ranks
    hosts = [0] * num_ranks
    lent = set()
    loans = []
    for _ in range(_MAX_LOANS):
        donors = [rank for rank in range(num_ranks) if lends[rank] < _MAX_LENT_PER_RANK]
        if not donors:
            break
        donor = max(donors, key=lambda rank: (load[rank], -rank))
        borrowers = [rank for rank in range(num_ranks) if hosts[rank] < _MAX_BORROWED_PER_RANK and rank != donor]
        if not borrowers:
            break
        borrower = min(borrowers, key=lambda rank: (load[rank], rank))
        charge = 0 if hosts[borrower] else _BORROWED_CALL_ROUTES
        gap = load[donor] - load[borrower] - charge
        # routes in the donor's last launch: moving at least these saves that launch
        tail = own[donor] - _LAUNCH_ROWS * ((own[donor] - 1) // _LAUNCH_ROWS)
        best = None
        for local, by_split in enumerate(taken[donor]):
            expert = donor * experts_per_rank + local
            count = by_split[-1]
            if count == 0 or expert in lent:
                continue
            even = min(_SPLIT_UNITS, (_SPLIT_UNITS * gap + count) // (2 * count))
            cut = bisect_left(by_split, tail) + 1
            for split in (even, cut) if cut != even else (even,):
                if split <= 0 or split > _SPLIT_UNITS:
                    continue
                moved = by_split[split - 1]
                if moved < _MIN_MOVED_ROUTES:
                    continue
                d_new = _call_load(own[donor] - moved) + extra[donor]
                b_new = load[borrower] + moved + charge
                peak = d_new if d_new > b_new else b_new
                if peak < load[donor] and (best is None or peak < best[0]):
                    best = (peak, expert, split, moved, d_new, b_new)
        if best is None:
            break
        _, expert, split, moved, d_new, b_new = best
        loans.append((expert, donor, borrower, split, moved))
        lent.add(expert)
        lends[donor] += 1
        hosts[borrower] += 1
        own[donor] -= moved
        extra[borrower] += moved + charge
        load[donor], load[borrower] = d_new, b_new
    return loans


def main():
    feats = np.load("/work/serving/research/b58/expert_class_features.npz")
    t = feats["t"]
    X = np.column_stack([np.ones(len(t)), feats["wcost_units"], feats["a_units"], feats["launches"], feats["is16"]])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    plan_mod = ps.load_wtg_plan()
    routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
    rng = np.random.default_rng(5858)
    t_r, t_l = [], []
    for T, parts, passes in ((16384, 4, 60), (12288, 3, 40), (8192, 2, 60), (6144, 1, 40)):
        rows = T // (parts * ps.R)
        g = np.arange(T)
        tok = ((g % (T // ps.R)) // rows) * (T // parts) + (g // (T // ps.R)) * rows + (g % (T // ps.R)) % rows
        is16 = float(T == 16384)
        m100 = ps.Model((coef[0], coef[1], coef[2], coef[3], coef[4]), is16)
        m200 = ps.Model((coef[0], coef[1], coef[2] * 0.7, coef[3] * 0.7, coef[4]), is16)
        acc = {(n, m): [] for n in ("none", "R", "Lp", "L") for m in ("h100", "h200")}
        nloans = {"R": 0, "Lp": 0, "L": 0}
        for _ in range(passes):
            s0 = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            p = ps.Pass(np.asarray(routes[s0 : s0 + T, li, :]).astype(np.int64)[tok])
            hist = p.hist.astype(np.int32)
            t0 = time.perf_counter()
            lr = plan_mod.plan_loans(hist, num_ranks=ps.R)
            t_r.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            lp = plan_loans_launch(hist, num_ranks=ps.R)
            t_l.append(time.perf_counter() - t0)
            plans = {"none": ([[] for _ in range(ps.R)], [[] for _ in range(ps.R)])}
            for name, loans in (("R", [(x.expert, x.donor, x.borrower, x.split) for x in lr]),
                                ("Lp", [x[:4] for x in lp])):
                le, ho = [[] for _ in range(ps.R)], [[] for _ in range(ps.R)]
                for e, d, b, s in loans:
                    le[d].append((e, s))
                    ho[b].append((e, s))
                plans[name] = (le, ho)
                nloans[name] += len(loans)

            def cost_L(r, lent_r, hosted_r):
                n = p.routes_own(r, lent_r)
                c = n + 1448 * -(-n // ps.FILL)
                if hosted_r:
                    c += sum(int(p.prefix[e][s]) for e, s in hosted_r) + ps.CHARGE
                return c

            plans["L"] = ps.greedy(p, cost_L)
            nloans["L"] += sum(len(x) for x in plans["L"][0])
            for name, (le, ho) in plans.items():
                acc[(name, "h100")].append(ps.cost_of(p, m100, np.zeros(ps.R), le, ho).max())
                acc[(name, "h200")].append(ps.cost_of(p, m200, np.zeros(ps.R), le, ho).max())
        print(f"T={T:5d} (parts {parts}), {passes} passes: slowest rank (model S, us) | none / R / Lp / L | Lp vs R, L vs R"
              f" | loans per pass R {nloans['R'] / passes:.2f}, Lp {nloans['Lp'] / passes:.2f}, L {nloans['L'] / passes:.2f}")
        for m in ("h100", "h200"):
            v = {n: np.mean(acc[(n, m)]) for n in ("none", "R", "Lp", "L")}
            d = 1 - np.array(acc[("Lp", m)]) / np.array(acc[("R", m)])
            print(f"   {m}: {v['none']:7.1f} / {v['R']:7.1f} / {v['Lp']:7.1f} / {v['L']:7.1f} | {1 - v['Lp'] / v['R']:+.2%}, "
                  f"{1 - v['L'] / v['R']:+.2%} | Lp vs R per pass: p10 {np.percentile(d, 10):+.2%}, worse in "
                  f"{int((d < -1e-9).sum())} of {passes}, worst {d.min():+.2%}")
    print(f"plan time on this CPU (median, us): wt-g {1e6 * np.median(t_r):.0f}, launch-aware {1e6 * np.median(t_l):.0f}")


if __name__ == "__main__":
    main()
