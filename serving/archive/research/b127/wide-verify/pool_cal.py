#!/usr/bin/env python3
"""Pooled rows with CALIBRATED survival scores (in-sample, an optimistic bound for the ranking):
walk rows: P(walk lead > j | cumulative pick probability bin), copy rows: P(chain lead > j | eligible, m bin).
Then pure pooling and priced pooling (buy rows whose survival > theta_n = c_n / 8 * B * tokens-per-step)."""
import numpy as np
import pool as P
import wide_size as W
from score_wide import LOADS, SHARE, ELAST, NEFF, COSTS

ATT = dict(zip(LOADS, (0.022, 0.013, 0.005, 0.004)))
BATCH = dict(zip(LOADS, (1, 4, 16, 32)))
BINS = np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1.01])


def thr(G, s):
    return 1 / (1 - s + s / (1 + G)) - 1


def calibrate(recs_items, elig):
    rs = {id(r): r for r, *_ in recs_items}.values()
    wk = [[[] for _ in BINS] for _ in range(7)]
    cp = {}
    for r in rs:
        cum = np.cumprod(r["pw"], axis=1)
        for k in range(len(r["m"])):
            sc, lead, e = P.cand_rows(r, k, elig)
            m = int(r["m"][k])
            if e or r["U"][k] or (r["agree"][k] == 7 and m >= 1):
                key = (bool(e), min(m, 16) // 4)
                a = cp.setdefault(key, [np.zeros(P.DMAX), 0])
                a[0][: min(lead, len(sc))] += 1
                a[1] += 1
            else:
                for j in range(7):
                    b = np.searchsorted(BINS, cum[k, j], side="right") - 1
                    wk[j][b].append(lead > j)
    wt = np.array([[np.mean(x) if len(x) >= 5 else np.nan for x in row] for row in wk])
    ct = {k: v[0] / max(v[1], 1) for k, v in cp.items()}
    return wt, ct


def make_cand(wt, ct, elig):
    def f(r, k, _e):
        sc, lead, e = orig(r, k, elig)
        m = int(r["m"][k])
        if e or r["U"][k] or (r["agree"][k] == 7 and m >= 1):
            s = ct[(bool(e), min(m, 16) // 4)][: len(sc)].copy()
        else:
            cum = np.cumprod(r["pw"][k])
            b = np.searchsorted(BINS, cum, side="right") - 1
            s = np.array([wt[j, b[j]] if not np.isnan(wt[j, b[j]]) else cum[j] for j in range(7)])
        s = np.minimum.accumulate(s)
        return s, lead, e
    return f


recs = W.load_all()
D = W.datasets(recs)
orig = P.cand_rows
for dn in ("assistant spans", "pooled agentic text", "unclipped fresh replies"):
    items = D[dn]
    P.cand_rows = orig
    b = P.replay(items, 1, "none", 0)
    tps0 = b["toks"] / b["req_steps"]
    print(f"\n== {dn} (union {tps0:.3f} tok/req-step)")
    for elig in ("astra", "cons"):
        P.cand_rows = orig
        wt, ct = calibrate(items, elig)
        cal = make_cand(wt, ct, elig)
        P.cand_rows = cal
        for priced in (False, True):
            Gs = {}
            line = []
            for n in LOADS:
                B = BATCH[n]
                theta = COSTS["A"][n] / 8 * B * tps0 if priced else None
                rs = [P.replay(items, B, elig, sd, theta=theta) for sd in range(6)]
                R = np.mean([x["toks"] / x["req_steps"] for x in rs]) / tps0
                tiles = np.mean([x["tiles"] / x["req_steps"] for x in rs])
                lam = np.mean([x["extra_lanes"] / x["req_steps"] for x in rs])
                M = 1 + COSTS["A"][n] * NEFF[n] * lam + ATT[n] * NEFF[n] * max(0.0, tiles - 1 - lam)
                Gs[n] = R / M - 1
                line.append(f"B={B}: R {R:.3f} lanes {lam:.3f} tiles {tiles:.2f}")
            sc = 100 * sum(ELAST[n] * thr(Gs[n], SHARE[n]) for n in LOADS)
            g = " ".join(f"{100 * Gs[n]:+5.1f}" for n in LOADS)
            print(f"   {'priced' if priced else 'pure  '} pool, calibrated, {elig:<5} decode {g} | score {sc:+5.2f}%")
            print("      " + " | ".join(line))
