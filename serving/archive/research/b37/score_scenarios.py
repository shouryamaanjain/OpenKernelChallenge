"""Batch 37: score gain of time cuts at each load, through the judge's frontier model. CPU only.

The frontier reader is copied from rig/analysis/score_predict.py (log-log between our load points, flat beyond the
slowest), so nothing under rig/ is imported or written. Base: the Nov 15 scored run (job 724b81b5, score 2.2823).

A cut of fraction c in a part that takes share s of a load's wall shrinks that load's wall by s * c; tok/s/GPU and
e2e tok/s per user both scale by 1 / (1 - s * c) (as score_predict.py --scale does).
Shares per load (wall at 1 user, GPU-serial time from 4 users up; see the Batch 37 entry for how each is known):
  1 user:   decode 0.62, first-turn prefill 0.22, later-turn prefill 0.15 (TTFT; the forward itself ~0.12)
  4 users:  decode 0.42, first-turn prefill 0.41, later-turn prefill 0.17
  16 users: decode 0.23, first-turn prefill 0.56, later-turn prefill 0.20
  32 users: decode 0.20, first-turn prefill 0.63, later-turn prefill 0.12, unexplained 0.05
Run: python3 -I score_scenarios.py
"""
import json
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RES = json.loads((HERE.parent / "b33" / "judge-724b81b5.json").read_text())["result"]
OURS = {g["concurrency"]: (g["tok_s_per_user_e2e"], g["tok_s_per_gpu"]) for g in RES["rungs"]}
STOCK = {p["concurrency"]: (p["tok_s_per_user"], p["stock_tok_s_per_gpu"]) for p in RES["frontier"]["points"]}
SHARE = {
    1: dict(decode=0.62, first=0.22, later=0.15),
    4: dict(decode=0.42, first=0.41, later=0.17),
    16: dict(decode=0.23, first=0.56, later=0.20),
    32: dict(decode=0.20, first=0.63, later=0.12),
}


def read_curve(points, x):
    pts = sorted(points, reverse=True)
    if x >= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x1 <= x <= x0:
            f = math.log(x0 / x) / math.log(x0 / x1)
            return y0 * (y1 / y0) ** f
    return pts[-1][1]


def score(ours):
    return math.exp(sum(math.log(read_curve(list(ours.values()), STOCK[c][0]) / STOCK[c][1]) for c in STOCK)
                    / len(STOCK))


BASE = score(OURS)


def scenario(cuts, extra=None):
    """cuts: {load: {part: fraction}}; extra: {load: throughput factor}."""
    ours = dict(OURS)
    factors = {}
    for c, parts in cuts.items():
        shrink = sum(SHARE[c][k] * v for k, v in parts.items())
        factors[c] = 1 / (1 - shrink)
    for c, f in (extra or {}).items():
        factors[c] = factors.get(c, 1.0) * f
    for c, f in factors.items():
        ours[c] = (ours[c][0] * f, ours[c][1] * f)
    return score(ours), factors


ROWS = [
    ("later-turn prefill -10% at 1 and 4 users", {1: dict(later=0.10), 4: dict(later=0.10)}),
    ("later-turn prefill -30% at 1 and 4 users", {1: dict(later=0.30), 4: dict(later=0.30)}),
    ("later-turn prefill -10% at all loads", {c: dict(later=0.10) for c in SHARE}),
    ("later-turn prefill -30% at all loads", {c: dict(later=0.30) for c in SHARE}),
    ("decode step -5% at 1 and 4 users", {1: dict(decode=0.05), 4: dict(decode=0.05)}),
    ("decode step -10% at 1 and 4 users", {1: dict(decode=0.10), 4: dict(decode=0.10)}),
    ("decode step -5% at all loads", {c: dict(decode=0.05) for c in SHARE}),
    ("decode step -10% at all loads", {c: dict(decode=0.10) for c in SHARE}),
    ("first-turn chunk -5% at all loads", {c: dict(first=0.05) for c in SHARE}),
    ("first-turn chunk -10% at all loads", {c: dict(first=0.10) for c in SHARE}),
    ("+3% at 32 users only", {}, {32: 1.03}),
    ("+3% at 16 users only", {}, {16: 1.03}),
    ("+3% at 4 users only", {}, {4: 1.03}),
    ("+3% at 1 user only", {}, {1: 1.03}),
]

# Mechanism scenarios (Batch 37 ranking). Decode step per load (ms): 10.9 at 1 user (judge: acceptance / decode p50),
# ~13.7 / ~21 / ~28 at 4 / 16 / 32 (Batch 36 fit: DEC0 + DEC1 * mean batch). Experts' share of a decode step on a
# real rank (E): ~0.30 / 0.45 / 0.55 / 0.55.
STEP = {1: 10.9, 4: 13.7, 16: 21.0, 32: 28.0}
EXPERT_SHARE = {1: 0.30, 4: 0.45, 16: 0.55, 32: 0.55}
MECH = [
    ("M1 SP attention collectives overlapped: chunk -5%", {c: dict(first=0.05) for c in SHARE}),
    ("M1 SP attention collectives overlapped: chunk -8%", {c: dict(first=0.08) for c in SHARE}),
    ("M2 later-turn forward -5% (slice limits) all loads", {c: dict(later=0.05) for c in SHARE}),
    ("M2 later-turn forward -15% (slices + host) all loads", {c: dict(later=0.15) for c in SHARE}),
    ("M3 decode experts -10% of their time", {c: dict(decode=0.10 * EXPERT_SHARE[c]) for c in SHARE}),
    ("M3 decode experts -20% of their time", {c: dict(decode=0.20 * EXPERT_SHARE[c]) for c in SHARE}),
    ("M4 decode glue -0.4 ms per step", {c: dict(decode=0.4 / STEP[c]) for c in SHARE}),
    ("M4 decode glue -0.6 ms per step", {c: dict(decode=0.6 / STEP[c]) for c in SHARE}),
    ("M5 decode collectives -0.3 ms per step (1-4 users)", {c: dict(decode=0.3 / STEP[c]) for c in (1, 4)}),
    ("M5 decode collectives -0.6 ms per step (all loads)", {c: dict(decode=0.6 / STEP[c]) for c in SHARE}),
    ("rebalancer: chunk -2.4% at all loads", {c: dict(first=0.024) for c in SHARE}),
    ("rebalancer: chunk -3.4% at all loads", {c: dict(first=0.034) for c in SHARE}),
]
ROWS += MECH

print(f"base: model score {BASE:.4f} (judge {RES['frontier']['score']}); readings: "
      + ", ".join(f"c{c} {read_curve(list(OURS.values()), STOCK[c][0]) / STOCK[c][1]:.3f}" for c in sorted(STOCK)))
print(f"{'scenario':46s} {'load factors':38s} score   gain")
for row in ROWS:
    s, f = scenario(*row[1:])
    print(f"{row[0]:46s} {', '.join(f'c{c} x{v:.4f}' for c, v in sorted(f.items())):38s} {s:.4f} {100 * (s / BASE - 1):+.2f}%")
