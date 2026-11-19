#!/usr/bin/env python3
"""b127 wide-verify: score of a per-request wide verify from wide_size.json. CPU only.

Per load n (1 / 4 / 16 / 32 users): R = union steps / policy steps (tokens per step gain), lambda = paid extra lanes
per request-step; step cost M = 1 + c_n * n_eff * lambda; decode speed G = R / M - 1; throughput at the load
1 / (1 - s + s / (1 + G)) - 1 with s the decode share of wall; score = sum e_n * throughput gain.
BRIEF.md: s = 0.60 / 0.52 / 0.30 / 0.27; +10% throughput at a load = +0.8 / +4.3 / +2.5 / +4.9% score.
Lane costs per extra 8-row lane, of a step: set A (BRIEF.md) 15% at 1, 10% at 4, 1% at 20 requests; set B (log Nov 18
20:08: +1.1 ms / 10.9 ms, +0.6 ms / ~12 ms, +0.3 ms / ~28 ms). 16 users: 12 requests in a decode batch at 1.5% (A) /
2.2% (B); 32 users: 20 requests at 1% / 1.1%.
"""
import json
import sys

LOADS = (1, 4, 16, 32)
SHARE = dict(zip(LOADS, (0.60, 0.52, 0.30, 0.27)))
ELAST = dict(zip(LOADS, (0.08, 0.43, 0.25, 0.49)))
NEFF = dict(zip(LOADS, (1, 4, 12, 20)))
COSTS = {"A": dict(zip(LOADS, (0.15, 0.10, 0.015, 0.01))), "B": dict(zip(LOADS, (0.10, 0.05, 0.022, 0.011)))}


def score(R, lam, cost):
    out = {}
    tot = 0.0
    for n in LOADS:
        M = 1 + cost[n] * NEFF[n] * lam
        G = R / M - 1
        s = SHARE[n]
        thr = 1 / (1 - s + s / (1 + G)) - 1
        out[n] = (100 * G, 100 * thr)
        tot += ELAST[n] * thr
    return out, 100 * tot


def score2(R, lam_live, lam_dead, cost, dead_frac):
    """Lanes split into live (real rows) and dead (masked rows: dead_frac of a live lane's cost)."""
    return score(R, lam_live + dead_frac * lam_dead, cost)


def table():
    """Compact table for REPORT.md: immediate (GPU-decided, no dead lanes) v host-lagged lanes."""
    res = json.load(open("/home/ubuntu/okc-work/serving/research/b127/wide-verify/wide_size.json"))
    rows = [("K=15", "W1 K=15 m>=16 g>=7", "LAG K=15 m>=16 g>=7 (host lane, 1-step lag)"),
            ("K=23", "W1 K=23 m>=16 g>=7", "LAG K=23 m>=16 g>=7 (host lane, 1-step lag)"),
            ("K=31", "W1 K=31 m>=16 g>=7", "LAG K=31 m>=16 g>=7 (host lane, 1-step lag)"),
            ("ADAPT<=31", "ADAPT lanes by g (7/15/23), m>=16", "LAG ADAPT m>=16 (host lanes, 1-step lag)"),
            ("ADAPT<=23", "ADAPT max 2 lanes, m>=16", "LAG ADAPT max 2 lanes")]
    for dn in ("assistant spans", "pooled agentic text", "unclipped fresh replies"):
        base = res[dn]["union (narrow, tonight)"]["steps"]
        print(f"\n{dn}: score A / B (lanes free = floor)")
        print("   width      | immediate: dsteps  live/step  A      B      floor | lagged: dsteps paid/step live/step  "
              "A(dead=1) A(dead=.25) B(dead=.25)")
        for lab, im, lg in rows:
            d, e = res[dn][im], res[dn][lg]
            R1, l1 = base / d["steps"], d["lanes"] / d["steps"]
            R2, p2, v2 = base / e["steps"], e["lanes"] / e["steps"], e["live"] / e["steps"]
            a1 = score(R1, l1, COSTS["A"])[1]
            b1 = score(R1, l1, COSTS["B"])[1]
            f1 = score(R1, 0, COSTS["A"])[1]
            a2 = score2(R2, v2, p2 - v2, COSTS["A"], 1.0)[1]
            a3 = score2(R2, v2, p2 - v2, COSTS["A"], 0.25)[1]
            b3 = score2(R2, v2, p2 - v2, COSTS["B"], 0.25)[1]
            print(f"   {lab:<10} | {100 * (1 / R1 - 1):+6.2f}%  {l1:6.3f}  {a1:+5.2f}% {b1:+5.2f}% {f1:+5.2f}% | "
                  f"{100 * (1 / R2 - 1):+6.2f}%  {p2:6.3f}  {v2:6.3f}  {a2:+6.2f}%   {a3:+6.2f}%    {b3:+6.2f}%")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--table":
        return table()
    res = json.load(open("/home/ubuntu/okc-work/serving/research/b127/wide-verify/wide_size.json"))
    pols = [p for p in next(iter(res.values())).keys() if not p.startswith("union") and not p.startswith("consensus")]
    for dn in ("assistant spans", "pooled agentic text", "unclipped fresh replies", "clipped fresh replies"):
        base = res[dn]["union (narrow, tonight)"]["steps"]
        print(f"\n== {dn} (union {int(base)} steps)")
        print(f"   {'policy':<46} {'R':>6} {'lam':>6} | decode gain 1/4/16/32 users (cost A)   | score A | score B")
        for p in pols:
            d = res[dn][p]
            R = base / d["steps"]
            lam = d["lanes"] / d["steps"]
            oa, sa = score(R, lam, COSTS["A"])
            _, sb = score(R, lam, COSTS["B"])
            g = " ".join(f"{oa[n][0]:+5.1f}" for n in LOADS)
            print(f"   {p[:46]:<46} {R:6.3f} {lam:6.3f} | {g:<38} | {sa:+6.2f}% | {sb:+6.2f}%")
    # floor: wide rows free (cost 0)
    print("\nfloor (lanes free), assistant spans:")
    for p in pols:
        d = res["assistant spans"][p]
        R = res["assistant spans"]["union (narrow, tonight)"]["steps"] / d["steps"]
        _, s0 = score(R, 0.0, COSTS["A"])
        print(f"   {p[:46]:<46} R {R:6.3f} score {s0:+6.2f}%")


if __name__ == "__main__":
    main()
