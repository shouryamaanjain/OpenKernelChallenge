#!/usr/bin/env python3
"""Hybrid control estimate: host picks the lane COUNT from last-known gates, GPU assigns lanes to requests gated now.
1 user = the lagged simulation (dead lanes at 1/4 of a live lane's cost); 4 users = midpoint of lagged and immediate;
16 / 32 users = immediate (counts average over 12-20 requests). Cost sets A / B as in score_wide.py."""
import json
from score_wide import LOADS, SHARE, ELAST, NEFF, COSTS

res = json.load(open("/home/ubuntu/okc-work/serving/research/b127/wide-verify/wide_size.json"))
rows = [("K=15", "W1 K=15 m>=16 g>=7", "LAG K=15 m>=16 g>=7 (host lane, 1-step lag)"),
        ("K=23", "W1 K=23 m>=16 g>=7", "LAG K=23 m>=16 g>=7 (host lane, 1-step lag)"),
        ("K=31", "W1 K=31 m>=16 g>=7", "LAG K=31 m>=16 g>=7 (host lane, 1-step lag)"),
        ("ADAPT<=31", "ADAPT lanes by g (7/15/23), m>=16", "LAG ADAPT m>=16 (host lanes, 1-step lag)"),
        ("ADAPT<=23", "ADAPT max 2 lanes, m>=16", "LAG ADAPT max 2 lanes")]


def thr(G, s):
    return 1 / (1 - s + s / (1 + G)) - 1


for dn in ("assistant spans", "pooled agentic text", "unclipped fresh replies"):
    base = res[dn]["union (narrow, tonight)"]["steps"]
    print(f"\n{dn}: hybrid control, decode gain per load and score")
    for lab, im, lg in rows:
        d, e = res[dn][im], res[dn][lg]
        R1, l1 = base / d["steps"], d["lanes"] / d["steps"]
        R2, p2, v2 = base / e["steps"], e["lanes"] / e["steps"], e["live"] / e["steps"]
        l2 = v2 + 0.25 * (p2 - v2)
        out = []
        for cs in ("A", "B"):
            c = COSTS[cs]
            Gs = {}
            for n in LOADS:
                if n == 1:
                    R, lam = R2, l2
                elif n == 4:
                    R, lam = (R1 + R2) / 2, (l1 + l2) / 2
                else:
                    R, lam = R1, l1
                Gs[n] = R / (1 + c[n] * NEFF[n] * lam) - 1
            sc = 100 * sum(ELAST[n] * thr(Gs[n], SHARE[n]) for n in LOADS)
            out.append((Gs, sc))
        g = " ".join(f"{100 * out[0][0][n]:+5.1f}" for n in LOADS)
        print(f"   {lab:<10} decode A {g}  | score A {out[0][1]:+5.2f}%  B {out[1][1]:+5.2f}%")
