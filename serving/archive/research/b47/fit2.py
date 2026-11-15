"""Batch 47 job C: constrained fit of t = a + b * routes + c * passes (+ F + b * m + c * ceil(m / 128) per borrowed
expert) on the H100 lending bench: window 0's 16 per-rank times plus the 16 slowest-rank times of windows 0..7.
Grid search (non-negative, physically ordered parameters); prints the best fits and their residuals.

    nice -n 19 python3 -I research/b47/fit2.py
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import time_model as TM  # noqa: E402


def features(per_expert, borrowed):
    """[R, 4]: routes, passes, borrower flag, per rank (borrowed routes and passes folded in)."""
    routes = per_expert.sum(axis=1).astype(float)
    passes = TM.passes_of(per_expert).astype(float)
    flag = np.zeros(TM.R)
    for r, m in borrowed.items():
        routes[r] += m
        passes[r] += np.ceil(m / TM.PASS)
        flag[r] = 1
    return np.stack([np.ones(TM.R), routes, passes, flag], axis=1)


def main():
    wins = TM.windows()
    rank_rows, rank_y, max_sets, max_y = [], [], [], []
    for wi, (li, win) in enumerate(wins):
        base = np.bincount(win.reshape(-1), minlength=TM.E)[:TM.E].reshape(TM.R, TM.PER)
        after, bor = TM.per_expert_after(win, TM.LOANS_LOG[wi])
        fb, fa = features(base, {}), features(after, bor)
        if wi == 0:
            for rank, _, _, _, tb, ta in TM.W0:
                rank_rows += [fb[rank], fa[rank]]
                rank_y += [tb, ta]
        max_sets += [fb, fa]
        max_y += [TM.SLOWEST[wi][0], TM.SLOWEST[wi][1]]
    X = np.array(rank_rows)            # [16, 4]
    y = np.array(rank_y)
    M = np.stack(max_sets)             # [16, R, 4]
    my = np.array(max_y)
    a = np.linspace(0.0, 0.6, 25)
    b = np.linspace(80e-6, 260e-6, 37)
    c = np.linspace(0.0, 0.03, 31)
    F = np.linspace(0.0, 0.6, 25)
    A, B, C, FF = np.meshgrid(a, b, c, F, indexing="ij")
    P = np.stack([A.ravel(), B.ravel(), C.ravel(), FF.ravel()], axis=1)  # [n, 4]
    best = None
    for chunk in np.array_split(np.arange(len(P)), 40):
        p = P[chunk]
        pr = p @ X.T                                   # [n, 16]
        e1 = ((pr - y) ** 2).sum(axis=1)
        pm = np.einsum("nk,srk->nsr", p, M).max(axis=2)  # [n, 16]
        e2 = ((pm - my) ** 2).sum(axis=1)
        tot = e1 + e2
        i = int(tot.argmin())
        if best is None or tot[i] < best[0]:
            best = (float(tot[i]), p[i], float(e1[i]), float(e2[i]))
    _, p, e1, e2 = best
    print(f"best: a {p[0]:.3f} ms, b {p[1] * 1e6:.0f} ns/route, c {p[2] * 1e3:.1f} us/pass, F {p[3] * 1e3:.0f} us | "
          f"rms per-rank {np.sqrt(e1 / 16) * 1e3:.0f} us, rms slowest {np.sqrt(e2 / 16) * 1e3:.0f} us")
    pm = np.einsum("k,srk->sr", p, M).max(axis=1)
    for wi in range(8):
        print(f"   window {wi}: slowest {my[2 * wi]:.3f} -> {my[2 * wi + 1]:.3f} measured, "
              f"{pm[2 * wi]:.3f} -> {pm[2 * wi + 1]:.3f} modelled")
    np.save(HERE / "fit2_coef.npy", p)


if __name__ == "__main__":
    main()
