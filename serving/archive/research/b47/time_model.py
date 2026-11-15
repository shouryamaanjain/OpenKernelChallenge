"""Batch 47 job C (and B): a time model of a rank's expert call, fitted on the H100 lending bench, and the plan grid
scored with it (CPU only).

    nice -n 19 python3 -I research/b47/time_model.py

1. Rebuild the bench's 8 windows (rig/bench/lending_bench.py: seed 0, 16,384 tokens of routes_prompt_night1, one layer
   each) and check that wt-g's plan reproduces the loans printed in rig/logs/lending-bench5.out.
2. Fit, on window 0's per-rank numbers (8 ranks before and after lending; the first 9 lines of the log):
     M1: t = a + b * routes                                  (+ F + b2 * routes per borrowed expert)
     M2: t = a + b * routes + c * passes, passes = sum_e ceil(routes_e / 128)   (+ F per borrowed expert)
   and check both on the other 7 windows' slowest rank, without and with lending.
3. Score the plan grid on the recorded stream (routes_long_place1 + routes_long_gen1, 16,384-token passes, layers
   1..60): mean over (pass, layer) of the slowest rank's modelled time, for _BORROWED_CALL_ROUTES x _MAX_LOANS x
   _MIN_MOVED_ROUTES (2 loans per donor), with the borrower's fixed cost F as fitted, and with F = 0 for a single-call
   (aliased) loan.
"""
import itertools
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "b46"))
import plan_grid as G  # noqa: E402

E, R, PER, UNITS, PASS = 256, 8, 32, 8, 128
ANALYSIS = HERE.parents[1] / "rig" / "real" / "analysis"

# Window 0 of rig/logs/lending-bench5.out (layer 39): routes and ms per rank, before -> after lending.
W0 = [  # rank, role, routes before, routes after, ms before, ms after
    (0, "B", 15135, 16186, 2.983, 3.499),
    (1, "-", 16149, 16149, 3.188, 3.195),
    (2, "D", 18321, 17081, 3.834, 3.666),
    (3, "-", 17352, 17352, 3.768, 3.781),
    (4, "DB", 22310, 16230, 4.796, 3.916),
    (5, "B", 14018, 16896, 3.054, 3.970),
    (6, "DD", 20473, 16544, 4.160, 3.811),
    (7, "B", 7314, 14634, 1.751, 3.767),
]
# Slowest rank, ms, before -> after (side-stream pull), windows 0..7.
SLOWEST = [(4.796, 3.970), (4.872, 4.181), (4.925, 4.618), (5.083, 4.427), (5.821, 4.163), (5.824, 4.836),
           (4.496, 4.160), (4.688, 4.041)]
LOANS_LOG = [
    [(134, 4, 7, 8), (221, 6, 5, 6), (67, 2, 4, 2), (204, 6, 0, 5)],
    [(11, 0, 4, 8), (106, 3, 1, 8), (3, 0, 5, 8), (123, 3, 7, 8)],
    [(21, 0, 5, 8), (23, 0, 4, 8), (109, 3, 6, 8), (175, 5, 7, 8)],
    [(158, 4, 1, 8), (157, 4, 6, 8), (83, 2, 5, 7)],
    [(195, 6, 1, 8), (194, 6, 2, 8), (49, 1, 3, 8)],
    [(95, 2, 1, 8), (114, 3, 6, 6), (69, 2, 7, 7), (104, 3, 5, 7)],
    [(226, 7, 1, 3), (10, 0, 5, 7), (95, 2, 4, 6)],
    [(105, 3, 2, 8), (43, 1, 7, 8), (212, 6, 5, 6), (28, 0, 4, 8)],
]


def windows():
    routes = np.load(ANALYSIS / "routes_prompt_night1.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    T = 16384
    out = []
    for _ in range(8):
        s = int(rng.integers(0, routes.shape[0] - T))
        li = int(rng.integers(1, 61))
        out.append((li, np.asarray(routes[s:s + T, li, :]).astype(np.int64)))
    return out


def per_expert_after(win, loans):
    """routes per (rank, local expert) for each rank's main call after lending, plus each borrower's borrowed routes."""
    T = win.shape[0]
    counts = np.bincount(win.reshape(-1), minlength=E)[:E].copy()
    unit = (np.arange(T) % UNITS)[:, None]
    borrowed = {}
    for expert, donor, borrower, split in loans:
        m = int(((win == expert) & (unit < split)).sum())
        counts[expert] -= m
        borrowed[borrower] = m
    return counts.reshape(R, PER), borrowed


def passes_of(c):
    return np.ceil(c / PASS).sum(axis=-1)


def fit():
    wins = windows()
    li0, win0 = wins[0]
    for wi, (li, win) in enumerate(wins):
        counts = np.bincount(win.reshape(-1), minlength=E)[:E]
        plan = [(l[0], l[1], l[2], l[3]) for l in G.plan_loans(counts, 4, 2, 512, 512)]
        assert plan == LOANS_LOG[wi], (wi, li, plan, LOANS_LOG[wi])
    base0 = np.bincount(win0.reshape(-1), minlength=E)[:E].reshape(R, PER)
    after0, borrowed0 = per_expert_after(win0, LOANS_LOG[0])
    rows_m1, rows_m2, y = [], [], []
    for rank, _, rb, ra, tb, ta in W0:
        assert base0[rank].sum() == rb
        y.append(tb)
        rows_m1.append([1, rb, 0, 0])
        rows_m2.append([1, rb, passes_of(base0[rank]), 0, 0])
        bor = borrowed0.get(rank, 0)
        assert after0[rank].sum() + bor == ra, (rank, after0[rank].sum(), bor, ra)
        y.append(ta)
        rows_m1.append([1, after0[rank].sum(), 1 if bor else 0, bor])
        rows_m2.append([1, after0[rank].sum() + bor, passes_of(after0[rank]) + np.ceil(bor / PASS), 1 if bor else 0, 0])
    y = np.array(y)
    res = {}
    for name, X in (("M1", np.array(rows_m1, float)), ("M2", np.array(rows_m2, float))):
        if name == "M2":
            X = X[:, :4]  # a, b, c, F (borrowed routes at b)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        rms = float(np.sqrt(np.mean((pred - y) ** 2)))
        res[name] = coef
        print(f"{name}: coefficients {np.round(coef, 6).tolist()} | rms error on window 0 (16 points) {rms * 1e3:.0f} us")
    # validation: slowest rank of every window, before and after
    for name in ("M1", "M2"):
        coef = res[name]
        errs = []
        for wi, (li, win) in enumerate(wins):
            base = np.bincount(win.reshape(-1), minlength=E)[:E].reshape(R, PER)
            after, bor = per_expert_after(win, LOANS_LOG[wi])
            tb = model(coef, name, base, {})
            ta = model(coef, name, after, bor)
            errs.append((tb.max() - SLOWEST[wi][0], ta.max() - SLOWEST[wi][1]))
            print(f"   {name} window {wi} (layer {li:2d}): slowest {SLOWEST[wi][0]:.3f} -> {SLOWEST[wi][1]:.3f} ms measured, "
                  f"{tb.max():.3f} -> {ta.max():.3f} modelled")
        e = np.array(errs)
        print(f"   {name}: mean error before {e[:, 0].mean() * 1e3:+.0f} us, after {e[:, 1].mean() * 1e3:+.0f} us; "
              f"rms {np.sqrt((e ** 2).mean()) * 1e3:.0f} us; modelled gain {sum(SLOWEST[i][0] for i in range(8)):.2f} -> ...")
    return res


def model(coef, name, per_expert, borrowed, fixed=None):
    """ms per rank. per_expert [R, 32] routes of each rank's main call; borrowed {rank: routes}."""
    if name == "M1":
        a, b, F, b2 = coef
        t = a + b * per_expert.sum(axis=1)
        for r, m in borrowed.items():
            t[r] += (F if fixed is None else fixed) + b2 * m
    else:
        a, b, c, F = coef
        t = a + b * per_expert.sum(axis=1) + c * passes_of(per_expert)
        for r, m in borrowed.items():
            t[r] += (F if fixed is None else fixed) + b * m + c * np.ceil(m / PASS)
    return t


def grid(res):
    name = "M2"
    coef = res[name]
    charges, max_loans, min_moved = (512, 1024, 1400, 2048), (4, 6), (256, 512, 1024)
    combos = list(itertools.product(charges, max_loans, min_moved))
    tot = {k: 0.0 for k in combos}
    tot_alias = {k: 0.0 for k in combos}
    loans_n = {k: 0 for k in combos}
    base_tot = 0.0
    n = 0
    for tokens, c8 in G.passes():
        if tokens != 16384:
            continue
        for li in range(60):
            counts8 = c8[li]
            counts = counts8.sum(axis=1)
            per_expert = counts.reshape(R, PER)
            base_tot += model(coef, name, per_expert, {}).max()
            n += 1
            for k in combos:
                charge, ml, mm = k
                loans = G.plan_loans(counts, ml, 2, mm, charge)
                after = counts.copy()
                bor = {}
                for expert, d, b, split in loans:
                    m = int(counts8[expert, :split].sum())
                    after[expert] -= m
                    bor[b] = m
                pe = after.reshape(R, PER)
                tot[k] += model(coef, name, pe, bor).max()
                tot_alias[k] += model(coef, name, pe, bor, fixed=0.0).max()
                loans_n[k] += len(loans)
    print(f"\nplan grid on the recorded stream ({n} layer-passes of 16,384 rows), model {name}, mean slowest rank per layer:")
    print(f"   no lending: {base_tot / n:.3f} ms")
    print(f"   {'charge':>6} {'loans':>5} {'min_moved':>9} | two calls (fixed {coef[3] * 1e3:.0f} us) | single call (fixed 0) | loans/layer")
    for k in sorted(combos, key=lambda k: tot[k]):
        print(f"   {k[0]:>6} {k[1]:>5} {k[2]:>9} | {tot[k] / n:.3f} ms ({tot[k] / base_tot:.3f}) | "
              f"{tot_alias[k] / n:.3f} ms ({tot_alias[k] / base_tot:.3f}) | {loans_n[k] / n:.2f}")


def main():
    res = fit()
    grid(res)


if __name__ == "__main__":
    main()
