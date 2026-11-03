"""Fit XMOE stream-K cost tables from per-CTA phase-end stamps (sub_xdbg36.py 'XCTA' lines).
usage: python dev/fit_rtc.py LOGFILE [--tables A8 B8] ; LOGFILE = an okc log / local log with XCTA lines.
Rebuilds XMOE's job list from the local token counts (route(): fat jobs (cnt > 8, <= 64 tokens each) by expert, then
skinny), the stream-K ranges per CTA for the tables used (default: T88 for T <= 48, compiled otherwise), and fits
phase-A duration per CTA = sum_n stages_n * t_n + c0 (least squares, n = n-tiles of each stage's job). Prints t_n
relative to N8 and a table proportional to the fitted per-stage times."""
import re, sys
import numpy as np

A_DEF = (112, 135, 140, 158, 173, 185, 200, 207); B_DEF = (100, 104, 115, 123, 132, 144, 156, 174)
T88 = ((88,) + A_DEF[1:], (92,) + B_DEF[1:])
G, SK_T, FT_T = 132, 8, 64


def jobs_from_counts(cnt):
    fat, skinny = [], []
    for e, tot in enumerate(cnt):
        if tot > SK_T:
            nfj = (tot + FT_T - 1) // FT_T
            for q in range(nfj):
                fat.append((e, min(FT_T, tot - q * FT_T)))
        elif tot > 0:
            skinny.append((e, tot))
    return fat + skinny


def ranges(jobs, table, pb):
    sh = 9 - pb
    cost = [table[((c + 7) >> 3) - 1] << sh for _, c in jobs]
    pre = np.concatenate([[0], np.cumsum(cost)])
    tot = int(pre[-1])

    def stage_at(x):
        lo = int(np.searchsorted(pre, x, side="right") - 1)
        lo = min(lo, len(jobs) - 1)
        cs = table[((jobs[lo][1] + 7) >> 3) - 1]
        return (lo << sh) + (x - int(pre[lo])) // cs

    out = []
    for c in range(G):
        g0 = stage_at(tot * c // G)
        g1 = (len(jobs) << sh) if c == G - 1 else stage_at(tot * (c + 1) // G)
        out.append((g0, g1))
    return out


def composition(jobs, rg, pb):
    sh = 9 - pb
    comp = np.zeros((G, 8))
    for c, (g0, g1) in enumerate(rg):
        for g in range(g0, g1):
            j = g >> sh
            comp[c, ((jobs[j][1] + 7) >> 3) - 1] += 1
    return comp


def main():
    txt = open(sys.argv[1]).read()
    shapes = {}
    for m in re.finditer(r"XCTA (\w+) (\w+) (cnt|join|phA|phB|dA|dB)=([\d,-]+)", txt):
        shapes.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = [int(x) for x in m.group(4).split(",")]
    for (ld, lay), d in shapes.items():
        if "cnt" not in d or ("phA" not in d and "dA" not in d):
            continue
        cnt = d["cnt"]
        T = sum(cnt) // 8 if sum(cnt) else 0
        jobs = jobs_from_counts(cnt)
        tabA = T88[0] if ld in ("d32",) else A_DEF
        rg = ranges(jobs, tabA, 0)
        comp = composition(jobs, rg, 0)
        y = np.array((d["dA"] if "dA" in d else d["phA"])[:G], dtype=float) / 10.0
        if "join" in d:
            y = y - np.array(d["join"][:G], dtype=float) / 10.0   # phase-A duration from the CTA's stream start
        cols = [n for n in range(8) if comp[:, n].sum() > 0]
        X = np.concatenate([comp[:, cols], np.ones((G, 1))], 1)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        t = dict(zip(cols, coef[:-1]))
        base = t.get(0, None)
        print(f"== {ld} {lay}: jobs {len(jobs)} (fat {sum(1 for _, c in jobs if c > 8)}), phA end spread {y.min():.1f}..{y.max():.1f} us, "
              f"fit c0 {coef[-1]:.2f} us, resid rms {np.sqrt(np.mean((X @ coef - y) ** 2)):.2f}")
        print("   stage us by N: " + "  ".join(f"N{8 * (n + 1)} {t[n]:.3f} ({int(comp[:, n].sum())} st)" for n in cols))
        if base:
            print("   ratio to N8:  " + "  ".join(f"N{8 * (n + 1)} {t[n] / base:.3f}" for n in cols))
            print("   table A (x112): " + ", ".join(str(int(round(112 * t[n] / base))) if n in t else "-" for n in range(8)))
        X0 = comp[:, cols]   # no intercept: duration from the CTA's stream start = stage time (+ per-unit overheads)
        coef0, *_ = np.linalg.lstsq(X0, y, rcond=None)
        t0 = dict(zip(cols, coef0))
        if t0.get(0):
            print(f"   no-intercept: resid rms {np.sqrt(np.mean((X0 @ coef0 - y) ** 2)):.2f}; " + "  ".join(f"N{8 * (n + 1)} {t0[n]:.3f}" for n in cols))
            print("   no-intercept table A (x112): " + ", ".join(str(int(round(112 * t0[n] / t0[0]))) if n in t0 else "-" for n in range(8)))
        print(f"   per-CTA duration: mean {y.mean():.1f} sd {y.std():.2f} min {y.min():.1f} max {y.max():.1f} us")


if __name__ == "__main__":
    main()
