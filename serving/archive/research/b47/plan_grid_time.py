"""Batch 47 job C (and B): the lending plan grid scored with a TIME model instead of routes (CPU only).

    nice -n 19 python3 -I research/b47/plan_grid_time.py

Stream: routes_long_place1 + routes_long_gen1, 16,384-token passes, layers 1..60, trivial placement; the routes a
split really moves (row % 8 < split). Plan: wt-g's plan_loans (copy in research/b46/plan_grid.py), 2 loans per donor.
Per (pass, layer) the slowest rank's modelled time; reported as the mean per layer and as a ratio to no lending.

Time models (ms), own = routes of the rank's main call, lent = routes it lent away, m = routes it borrowed:
  T1 (coordinator's form, numbers from the bench log): t = 0.195 + 207e-6 * own + [borrower] (0.29 + 239e-6 * m)
  T2 (fit3.py on the bench, donors keep part of a lent route's cost):
      t = 215e-6 * own + 60e-6 * lent + [borrower] (0.05 + 300e-6 * m)
Single call (job B's aliasing): an aliased loan's routes join the borrower's main call at the main-call rate
(t += b * m, no fixed cost); a borrower without a zero-route local expert falls back to the two-call cost.
"""
import itertools
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "b46"))
import plan_grid as G  # noqa: E402

R, PER = 8, 32
MODELS = {
    "T1": dict(a=0.195, b=207e-6, d=0.0, F=0.29, b2=239e-6),
    "T2": dict(a=0.0, b=215e-6, d=60e-6, F=0.05, b2=300e-6),
}


def times(model, own, lent, bor, alias_ok, single):
    t = model["a"] + model["b"] * own + model["d"] * lent
    for r, m in bor.items():
        if single and alias_ok[r]:
            t[r] += model["b"] * m
        else:
            t[r] += model["F"] + model["b2"] * m
    return t


def main():
    charges, max_loans, min_moved = (0, 256, 512, 1024, 1400, 2048), (4, 6), (256, 512, 1024)
    combos = list(itertools.product(charges, max_loans, min_moved))
    keys = [(name, single) for name in MODELS for single in (False, True)]
    tot = {(k, c): 0.0 for k in keys for c in combos}
    base = {name: 0.0 for name in MODELS}
    loans_n = {c: 0 for c in combos}
    aliased = {c: 0 for c in combos}
    n = 0
    for tokens, c8 in G.passes():
        if tokens != 16384:
            continue
        for li in range(60):
            counts8 = c8[li]
            counts = counts8.sum(axis=1)
            per_rank = counts.reshape(R, PER)
            own0 = per_rank.sum(axis=1).astype(float)
            free = (per_rank == 0).any(axis=1)
            for name, model in MODELS.items():
                base[name] += times(model, own0, np.zeros(R), {}, free, False).max()
            n += 1
            for c in combos:
                charge, ml, mm = c
                loans = G.plan_loans(counts, ml, 2, mm, charge)
                own = own0.copy()
                lent = np.zeros(R)
                bor = {}
                for expert, d, b, split in loans:
                    m = int(counts8[expert, :split].sum())
                    own[d] -= m
                    lent[d] += m
                    bor[b] = m
                loans_n[c] += len(loans)
                aliased[c] += sum(1 for b in bor if free[b])
                for k in keys:
                    tot[(k, c)] += times(MODELS[k[0]], own, lent, bor, free, k[1]).max()
    print(f"{n} layer-passes of 16,384 rows; mean slowest rank per layer without lending: "
          + ", ".join(f"{name} {base[name] / n:.3f} ms" for name in MODELS))
    print("ratio = slowest-rank time with lending / without (lower is better); two calls = today, single = aliased")
    hdr = " | ".join(f"{name} two calls  {name} single" for name in MODELS)
    print(f"{'charge':>6} {'loans':>5} {'min_moved':>9} | {hdr} | loans/layer aliasable")
    order = sorted(combos, key=lambda c: tot[(("T1", False), c)])
    for c in order:
        cells = " | ".join(
            f"{tot[((name, False), c)] / base[name]:.3f}       {tot[((name, True), c)] / base[name]:.3f}"
            for name in MODELS)
        print(f"{c[0]:>6} {c[1]:>5} {c[2]:>9} | {cells} | {loans_n[c] / n:5.2f} {aliased[c] / max(loans_n[c], 1):6.1%}")


if __name__ == "__main__":
    main()
