"""Batch 47 job C: the coordinator's time model plus a donor term, fitted on the H100 lending bench (window 0's
16 per-rank times + the 16 slowest-rank times of windows 0..7), by grid search:
    t = a + b * own_routes + d * routes_lent_away + [borrower] * (F + b2 * borrowed_routes)
d > 0 means a donor saves less than b per route it lends (its lent experts' weight passes stay).

    nice -n 19 python3 -I research/b47/fit3.py
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import time_model as TM  # noqa: E402


def features(win, loans):
    T = win.shape[0]
    counts = np.bincount(win.reshape(-1), minlength=TM.E)[:TM.E].copy()
    unit = (np.arange(T) % TM.UNITS)[:, None]
    lent = np.zeros(TM.R)
    bor = np.zeros(TM.R)
    flag = np.zeros(TM.R)
    for expert, donor, borrower, split in loans:
        m = int(((win == expert) & (unit < split)).sum())
        counts[expert] -= m
        lent[donor] += m
        bor[borrower] += m
        flag[borrower] = 1
    own = counts.reshape(TM.R, TM.PER).sum(axis=1).astype(float)
    return np.stack([np.ones(TM.R), own, lent, flag, bor], axis=1)


def main():
    wins = TM.windows()
    rank_rows, rank_y, max_sets, max_y = [], [], [], []
    for wi, (li, win) in enumerate(wins):
        fb, fa = features(win, []), features(win, TM.LOANS_LOG[wi])
        if wi == 0:
            for rank, _, _, _, tb, ta in TM.W0:
                rank_rows += [fb[rank], fa[rank]]
                rank_y += [tb, ta]
        max_sets += [fb, fa]
        max_y += [TM.SLOWEST[wi][0], TM.SLOWEST[wi][1]]
    X, y = np.array(rank_rows), np.array(rank_y)
    M, my = np.stack(max_sets), np.array(max_y)
    grids = [np.linspace(0, 0.5, 11), np.linspace(150e-6, 230e-6, 17), np.linspace(0, 200e-6, 11),
             np.linspace(0, 0.6, 13), np.linspace(150e-6, 300e-6, 16)]
    P = np.stack([g.ravel() for g in np.meshgrid(*grids, indexing="ij")], axis=1)
    best = None
    for chunk in np.array_split(np.arange(len(P)), 50):
        p = P[chunk]
        e1 = ((p @ X.T - y) ** 2).sum(axis=1)
        e2 = ((np.einsum("nk,srk->nsr", p, M).max(axis=2) - my) ** 2).sum(axis=1)
        i = int((e1 + e2).argmin())
        if best is None or e1[i] + e2[i] < best[0]:
            best = (float(e1[i] + e2[i]), p[i], float(e1[i]), float(e2[i]))
    _, p, e1, e2 = best
    print(f"best: a {p[0]:.3f} ms, b {p[1] * 1e6:.0f} ns/route, d {p[2] * 1e6:.0f} ns per lent route, "
          f"F {p[3] * 1e3:.0f} us, b2 {p[4] * 1e6:.0f} ns per borrowed route | rms per-rank {np.sqrt(e1 / 16) * 1e3:.0f} us, "
          f"rms slowest {np.sqrt(e2 / 16) * 1e3:.0f} us")
    pm = np.einsum("k,srk->sr", p, M).max(axis=1)
    for wi in range(8):
        print(f"   window {wi}: slowest {my[2 * wi]:.3f} -> {my[2 * wi + 1]:.3f} measured, "
              f"{pm[2 * wi]:.3f} -> {pm[2 * wi + 1]:.3f} modelled")
    print(f"   sum of slowest: measured {my[0::2].sum():.2f} -> {my[1::2].sum():.2f} ms, "
          f"modelled {pm[0::2].sum():.2f} -> {pm[1::2].sum():.2f} ms")
    np.save(HERE / "fit3_coef.npy", p)


if __name__ == "__main__":
    main()
