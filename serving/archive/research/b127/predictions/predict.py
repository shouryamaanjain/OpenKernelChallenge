#!/usr/bin/env python3
"""b127 predictions: Monte Carlo of tonight's three checks (1 / 4 / 32 users) and the scored run for PL9q26 (union
gate) and PL9q27 (+ occurrence consensus), registered before the data exist. CPU only.
    cd /home/ubuntu/okc-work/serving && python3 research/b127/predictions/predict.py > research/b127/predictions/predict.out
Inputs: evidence.json (evidence.py: paired bootstrap of the tokens-per-step gain on the replay sets), the judge's past
readings (hard-coded below from rig/logs/judge-*.json, see dump_judge.py), the frontier model of
rig/analysis/score_predict.py (read_curve) on the Nov 19 scored run 8fe555e7.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/okc-work/serving/rig/analysis")
from score_predict import read_curve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
L = "/home/ubuntu/okc-work/serving/rig/logs"
R = np.random.default_rng(127)
N = 400_000
EV = json.load(open(os.path.join(HERE, "evidence.json")))

# ------------------------------------------------------------------ judge noise, from the past readings (Nov 15-19)
ACC_HIST = {1: [4.2, 4.1, 4.0, 4.1],                       # runs Nov 15/17/18/19 (Nov 19 check = same trajectory)
            4: [4.1, 3.9, 4.1, 4.0, 3.9, 4.0, 3.9],
            16: [3.9, 3.9, 4.0, 3.9, 4.0, 4.0],
            32: [4.1, 4.0, 4.1, 4.1, 4.1, 4.1, 4.0, 4.0, 4.0, 4.0, 4.1, 4.3, 4.1]}
A0, SA = {}, {}
for u, v in ACC_HIST.items():
    v = np.array(v)
    A0[u] = v.mean()
    SA[u] = math.sqrt(max(v.var(ddof=1) - 0.01 / 12, 1e-6)) / v.mean()   # minus the rounding variance
REF = {1: (12278.8, 4.1, 379.0), 4: (20289.6, 4.0, 193.6), 32: (34954.4, 4.3, 91.6)}   # Nov 19 checks (viewer REF)
P0 = {1: 377.2, 4: 193.5, 32: 89.5}          # decode p50 of the base config at the mean acceptance A0
T0 = {1: 12147.0, 4: 20264.0, 32: 34910.0}   # tok/s/GPU, mean of the Nov 19 check and scored rung
EP = {1: 1.0, 4: 0.9, 32: 0.8}               # elasticity of p50 to tokens per step
SP = {1: 0.007, 4: 0.008, 32: 0.015}         # p50 noise at fixed acceptance (same-patch pairs)
ST = {1: 0.009, 4: 0.010, 16: 0.012, 32: 0.005}   # tok/s/GPU noise at fixed acceptance (same-patch pairs)
SH = {1: 0.60, 4: 0.52, 16: 0.30, 32: 0.27}  # decode share of the wall
FLOORS = {1: 11051, 4: 19377, 32: 33731}

# ------------------------------------------------------------------ prior on the judge's gain g (tokens per step)
W_S2, W_FU, W_FC, W_AG, W_HARM = 0.45, 0.25, 0.10, 0.15, 0.05
P_INERT = 0.07
TRANSFER = 0.01


def draw_g(n):
    comp = R.choice(5, size=n, p=[W_S2, W_FU, W_FC, W_AG, W_HARM])
    gu, gc = np.zeros(n), np.zeros(n)
    for k, key in enumerate(("S2 spans (serving start)", "fresh unclipped", "fresh clipped")):
        m = comp == k
        bu, bc = np.array(EV[key]["union"]["boot"]), np.array(EV[key]["cons"]["boot"])
        j = R.integers(0, len(bu), m.sum())
        gu[m], gc[m] = bu[j], bc[j]
    m = comp == 3
    gu[m] = R.normal(0.09, 0.025, m.sum()); gc[m] = gu[m] + R.normal(0.009, 0.004, m.sum())
    m = comp == 4
    gu[m] = R.normal(-0.02, 0.01, m.sum()); gc[m] = gu[m] + R.normal(0.0, 0.005, m.sum())
    t = R.normal(0, TRANSFER, n)
    inert = R.random(n) < P_INERT
    gu, gc = gu + t, gc + t
    gu[inert] = 0; gc[inert] = 0
    return gu, gc, inert


# step cost of the lookup (fraction of a decode step); q27 has a 10% tail (periodic-history search, pending lat27)
def step_cost(cand, n):
    if cand == "q26":
        return {1: np.full(n, 3e-4), 4: np.full(n, 5e-4), 16: np.full(n, 1e-3), 32: np.full(n, 1e-3)}
    tail = R.random(n) < 0.10
    return {1: np.full(n, 6e-4), 4: np.where(tail, 5e-3, 1e-3), 16: np.where(tail, 1.5e-2, 2e-3),
            32: np.where(tail, 2e-2, 2e-3)}


def wall(x, s):
    return 1.0 / (1.0 - s * (1.0 - 1.0 / x))


def checks(g, inert, cost):
    """One check per load: printed acceptance, p50, tok/s/GPU, viewer ratio."""
    out = {}
    n = len(g)
    for u in (1, 4, 32):
        eps = R.normal(0, SA[u], n)
        if u == 1:
            eps = np.where(inert, 0.0, eps)            # inert: last night's 1-user trajectory again
            a_cont = np.where(inert, 4.1 + R.normal(0, 0.012, n), A0[u] * (1 + g) * np.exp(eps))
            x = a_cont / np.where(inert, 4.1, A0[u])
        else:
            a_cont = A0[u] * (1 + g) * np.exp(eps)
            x = a_cont / A0[u]
        acc = np.round(a_cont, 1)
        p50 = P0[u] * x ** EP[u] * (1 - cost[u]) * np.exp(R.normal(0, SP[u], n))
        tps = T0[u] * wall(x / (1 + cost[u]), SH[u]) * np.exp(R.normal(0, ST[u], n))
        out[u] = dict(acc=acc, a=a_cont, p50=p50, tps=tps, ratio=tps / REF[u][0], p50r=p50 / REF[u][2])
    return out


# ------------------------------------------------------------------ score model (frontier, Nov 19 base)
base = json.load(open(f"{L}/judge-8fe555e7.json"))["result"]
ours = {g_["concurrency"]: (g_["tok_s_per_user_e2e"], g_["tok_s_per_gpu"]) for g_ in base["rungs"]}
stock = {q["concurrency"]: (q["tok_s_per_user"], q["stock_tok_s_per_gpu"]) for q in base["frontier"]["points"]}


def score_of(f):
    """f: dict load -> factor on both coordinates of our point."""
    pts = {u: (ours[u][0] * f[u], ours[u][1] * f[u]) for u in ours}
    return math.exp(sum(math.log(read_curve(list(pts.values()), stock[c][0]) / stock[c][1]) for c in stock) / 4)


S_MODEL0 = score_of({u: 1.0 for u in ours})
BIAS = base["frontier"]["score"] / S_MODEL0
# vectorise read_curve through a lookup on a grid of per-load factors is overkill: sample 40k scores
NS = 40_000


def scored(g, cost):
    n = len(g)
    fs = {}
    for u in (1, 4, 16, 32):
        a0 = A0[u]
        x = (1 + g[:n]) * np.exp(R.normal(0, SA[u], n))
        fs[u] = wall(x / (1 + cost[u][:n]), SH[u]) * np.exp(R.normal(0, ST[u], n))
    sc = np.array([score_of({u: fs[u][i] for u in fs}) for i in range(n)]) * BIAS
    return sc


def q(x, p=(10, 50, 90)):
    return np.percentile(x, p)


def acc_dist(acc):
    vals, cnt = np.unique(acc, return_counts=True)
    return ", ".join(f"{v:.1f}: {c / len(acc):.0%}" for v, c in zip(vals, cnt) if c / len(acc) >= 0.01)


def main():
    print(f"judge acceptance base A0 {', '.join(f'{u}u {A0[u]:.3f}' for u in A0)}; reroll sd (log) "
          f"{', '.join(f'{u}u {100 * SA[u]:.2f}%' for u in SA)}")
    print(f"frontier model on 8fe555e7: {S_MODEL0:.4f} (judge {base['frontier']['score']}), bias x{BIAS:.4f}")
    gu, gc, inert = draw_g(N)
    G = {"q26": gu, "q27": gc}
    alive = ~inert
    for cand in ("q26", "q27"):
        g = G[cand]
        print(f"\n=== {cand}: alive g mean {100 * g[alive].mean():+.2f}%  median {100 * np.median(g[alive]):+.2f}%  "
              f"80% [{q(100 * g[alive])[0]:+.2f}, {q(100 * g[alive])[2]:+.2f}]  P(g<0 | alive) {np.mean(g[alive] < 0):.2f}")
    # ---------- checks
    res = {}
    for cand in ("q26", "q27", "inert"):
        if cand == "inert":
            g = np.zeros(N); ine = np.ones(N, bool); cost = step_cost("q26", N)
        else:
            g = G[cand]; ine = inert; cost = step_cost(cand, N)
        c = checks(g, ine, cost)
        res[cand] = (g, ine, c)
        print(f"\n=== checks, {cand} ({'all draws, P(inert)=%.2f' % P_INERT if cand != 'inert' else 'batch-wide veto'})")
        for u in (1, 4, 32):
            d = c[u]
            print(f"  {u:2d} users: acceptance {acc_dist(d['acc'])} (continuous {q(d['a'])[1]:.2f} [{q(d['a'])[0]:.2f}, {q(d['a'])[2]:.2f}]) | p50 {q(d['p50'])[1]:.1f} [{q(d['p50'])[0]:.1f}, {q(d['p50'])[2]:.1f}]"
                  f" ({100 * (q(d['p50r'])[1] - 1):+.1f}% v Nov 19 check) | tok/s/GPU {q(d['tps'])[1]:,.0f} [{q(d['tps'])[0]:,.0f}, {q(d['tps'])[2]:,.0f}]"
                  f" ({100 * (q(d['ratio'])[1] - 1):+.1f}% v check) | P(below floor) {np.mean(d['tps'] < FLOORS[u]):.3f}")
        if cand != "inert":
            m = ~ine
            print(f"  alive only:")
            for u in (1, 4, 32):
                d = c[u]
                print(f"  {u:2d} users: acceptance {acc_dist(d['acc'][m])} (continuous {q(d['a'][m])[1]:.2f} [{q(d['a'][m])[0]:.2f}, {q(d['a'][m])[2]:.2f}]) | p50 {q(d['p50'][m])[1]:.1f} [{q(d['p50'][m])[0]:.1f}, {q(d['p50'][m])[2]:.1f}]"
                      f" | tok/s/GPU {q(d['tps'][m])[1]:,.0f} [{q(d['tps'][m])[0]:,.0f}, {q(d['tps'][m])[2]:,.0f}]")
    # ---------- hypotheses and likelihood ratios for ONE check, and for all three
    print("\n=== decision table (hypotheses by the true gain on the judge; probabilities from the q26 / q27 draws)")
    for cand in ("q26", "q27"):
        g, ine, c = res[cand]
        cut = 0.025 if cand == "q26" else 0.03
        H = {"PRED (alive, g>=%.1f%%)" % (100 * cut): (~ine) & (g >= cut), "WEAK (alive, 0<=g<cut)": (~ine) & (g >= 0) & (g < cut),
             "INERT (veto)": ine, "HARM (alive, g<0)": (~ine) & (g < 0)}
        print(f"\n--- {cand}: priors " + ", ".join(f"{k} {m.mean():.2f}" for k, m in H.items()))
        for u in (1, 4, 32):
            d = c[u]
            print(f"  {u} users, P(printed acceptance | H):")
            for v in np.arange(3.8, 4.85, 0.1):
                row = [np.mean(np.isclose(d['acc'][m], v)) for m in H.values()]
                if max(row) >= 0.01:
                    print(f"     {v:.1f}: " + "  ".join(f"{p:5.2f}" for p in row))
            edges = [0, 0.97, 0.99, 1.01, 1.03, 1.05, 1.08, 1.12, 9]
            print(f"  {u} users, P(p50 / Nov 19 check {REF[u][2]} in bin | H):")
            for lo, hi in zip(edges, edges[1:]):
                row = [np.mean((d['p50r'][m] >= lo) & (d['p50r'][m] < hi)) for m in H.values()]
                print(f"     [{lo:.2f},{hi:.2f}): " + "  ".join(f"{p:5.2f}" for p in row))
        # posterior after the 1-user check by (acceptance, p50 bin)
        d = c[1]
        print(f"  POSTERIOR after the 1-user check ({cand}), rows = printed acceptance, cols = p50 bin; cell = P(PRED)/P(WEAK)/P(INERT)/P(HARM)")
        pb = [(0, 371), (371, 383), (383, 391), (391, 399), (399, 410), (410, 9e9)]
        for v in np.arange(3.9, 4.65, 0.1):
            cells = []
            for lo, hi in pb:
                sel = np.isclose(d['acc'], v) & (d['p50'] >= lo) & (d['p50'] < hi)
                if sel.sum() < 200:
                    cells.append("     -     ")
                    continue
                cells.append("/".join(f"{100 * np.mean(m[sel]):.0f}" for m in H.values()))
            print(f"     {v:.1f}: " + " | ".join(f"{c_:>11s}" for c_ in cells) + "   (p50 bins " + " ".join(f"{lo:.0f}-{hi:.0f}" for lo, hi in pb[:-1]) + " 410+)")
        # posterior after the 32-user check by acceptance
        d = c[32]
        print(f"  POSTERIOR after the 32-user check alone ({cand}), by printed acceptance: P(PRED)/P(WEAK)/P(INERT)/P(HARM)")
        for v in np.arange(3.9, 4.85, 0.1):
            sel = np.isclose(d['acc'], v)
            if sel.sum() > 500:
                print(f"     {v:.1f}: " + "/".join(f"{100 * np.mean(m[sel]):.0f}" for m in H.values()) + f"   (P(print) {sel.mean():.2f})")
        d = c[4]
        print(f"  POSTERIOR after the 4-user check alone ({cand}), by printed acceptance: P(PRED)/P(WEAK)/P(INERT)/P(HARM)")
        for v in np.arange(3.8, 4.75, 0.1):
            sel = np.isclose(d['acc'], v)
            if sel.sum() > 500:
                print(f"     {v:.1f}: " + "/".join(f"{100 * np.mean(m[sel]):.0f}" for m in H.values()) + f"   (P(print) {sel.mean():.2f})")
        # all three: pooled log acceptance ratio estimator
        est = (np.log(c[1]['acc'] / 4.1) + np.log(c[4]['acc'] / 4.0) + np.log(c[32]['acc'] / 4.1)) / 3
        print(f"  ALL THREE: ghat = mean of ln(printed acc / ref), ref 4.1 / 4.0 / 4.1 (long-run means 4.10 / 3.99 / 4.08) by H: "
              + "; ".join(f"{k.split()[0]} {100 * np.median(est[m]):+.1f}% [{q(100 * est[m])[0]:+.1f}, {q(100 * est[m])[2]:+.1f}]" for k, m in H.items()))
        for lo, hi in ((-9, -0.01), (-0.01, 0.01), (0.01, 0.025), (0.025, 0.045), (0.045, 0.07), (0.07, 9)):
            sel = (est >= lo) & (est < hi)
            if sel.sum() > 300:
                print(f"     pooled acceptance change in [{100 * lo:+.1f}%, {100 * hi:+.1f}%): P(sel) {sel.mean():.2f}  posterior "
                      + "/".join(f"{100 * np.mean(m[sel]):.0f}" for m in H.values()) + f"  median true g {100 * np.median(g[sel]):+.1f}%")
    # ---------- the viewer's projected score D (moves the 1 / 4 / 32 points by check / Nov 19 check)
    print("\n=== projected score from all three checks (both coordinates moved by the tok/s/GPU ratio)")
    for cand in ("q26", "q27", "inert"):
        g, ine, c = res[cand]
        idx = R.choice(N, NS, replace=False)
        D = []
        for i in idx[:20000]:
            f = {1: c[1]['ratio'][i], 4: c[4]['ratio'][i], 16: 1.0, 32: c[32]['ratio'][i]}
            D.append(score_of(f) / S_MODEL0 - 1)
        D = np.array(D)
        print(f"  {cand}: D median {100 * np.median(D):+.2f}% 80% [{q(100 * D)[0]:+.2f}, {q(100 * D)[2]:+.2f}]  -> about {base['frontier']['score'] * (1 + np.median(D)):.3f}")
    # ---------- scored run
    print("\n=== scored run (frontier model, per-load reroll + throughput noise; candidate scored)")
    neutral = scored(np.zeros(NS), step_cost("q26", NS))
    print(f"  neutral reroll of the Nov 19 config (model): median {np.median(neutral):.4f}, 80% [{q(neutral)[0]:.4f}, {q(neutral)[2]:.4f}], "
          f"sd {neutral.std() / np.median(neutral) * 100:.2f}%, P(> 2.7543) {np.mean(neutral > 2.7543):.2f}")
    out = {}
    for cand in ("q26", "q27"):
        g = G[cand][:NS]
        s = scored(g, step_cost(cand, NS))
        out[cand] = s
        al = ~inert[:NS]
        print(f"  {cand}: median {np.median(s):.4f}, mean {s.mean():.4f}, 80% [{q(s)[0]:.4f}, {q(s)[2]:.4f}], P(> 2.7543) {np.mean(s > 2.7543):.2f}"
              f" | alive only: median {np.median(s[al]):.4f}, P(>2.7543) {np.mean(s[al] > 2.7543):.2f} | inert: P {np.mean(s[~al] > 2.7543):.2f}")
        for lo, hi in ((-1, 0), (0, 0.025), (0.025, 0.05), (0.05, 1)):
            m = (g >= lo) & (g < hi) & al
            print(f"     alive with g in [{100 * lo:+.1f}, {100 * hi:+.1f})%: P {m.mean():.2f}, median score {np.median(s[m]):.4f}, P(> 2.7543) {np.mean(s[m] > 2.7543):.2f}")
    d = out["q27"] - out["q26"]
    print(f"  q27 - q26 (paired draws): median {np.median(d):+.4f}, P(q27 > q26) {np.mean(d > 0):.2f}")


if __name__ == "__main__":
    main()
