#!/usr/bin/env python3
"""Flag-only block-length curve (rig-only):  python3 curve.py [replay root, default /opt/dlami/nvme/okc/replay]
Reads <root>/blk<N>/model__none__r0 for N in 8..16. Tokens per step = completion tokens / verify steps."""
import glob
import json
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/okc/replay"
BUCKETS = [(1, 50), (50, 100), (100, 150), (150, 220)]


def load(n):
    d = os.path.join(ROOT, f"blk{n}", "model__none__r0")
    if not os.path.isdir(d):
        return None
    turns = {}
    for p in sorted(glob.glob(os.path.join(d, "t*_*.jsonl"))):
        turns[os.path.basename(p)[:-6]] = [e for e in map(json.loads, open(p)) if not e.get("overrun")]
    drv = {}
    for l in open(os.path.join(d, "driver.jsonl")):
        x = json.loads(l)
        drv[f"{x['conv']}_{x['turn']}"] = x
    errs = sum(len(json.loads(l)["errors"]) for l in open(os.path.join(d, "turns.jsonl")))
    return turns, drv, errs


def pct(xs, q):
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


per_turn_by_n = {}
print(f"{'N':>2} turns exact srv_ct err | tok/step mean pooled | steps steps/reply | all-drafts-accepted | "
      f"tok/step by first drafted reply index 1-49 50-99 100-149 150-219 | draft graph steps")
for n in range(8, 17):
    r = load(n)
    if r is None:
        continue
    turns, drv, errs = r
    pt = {}
    full = full_possible = 0
    graph = 0
    b = {k: [0, 0] for k in BUCKETS}
    for k, st in turns.items():
        em = 1 + sum(e["emitted"] for e in st)
        pt[k] = em / len(st)
        for e in st:
            a = min(e["accepted"], len(e["true"]))
            full += a == e["nd"]
            full_possible += len(e["true"]) == e["nd"]
            graph += bool(e.get("draft_graph"))
            for lo, hi in BUCKETS:
                if lo <= e["g"] < hi:
                    b[(lo, hi)][0] += 1
                    b[(lo, hi)][1] += e["emitted"]
    per_turn_by_n[n] = pt
    V = sum(len(st) for st in turns.values())
    C = sum(1 + sum(e["emitted"] for e in st) for st in turns.values())
    exact = sum(x["exact"] for x in drv.values())
    srv = sum(drv[k]["spec_verify_ct"] == len(turns[k]) for k in turns)
    print(f"{n:>2} {len(turns):5d} {exact:2d}/{len(drv)} {srv:2d}/{len(turns)} {errs:3d} | "
          f"{sum(pt.values()) / len(pt):6.3f} {C / V:6.3f} | {V:5d} {V / len(turns):6.2f} | "
          f"{full:4d} = {full / V:5.1%} of steps ({full / max(1, full_possible):5.1%} of steps with N-1 tokens left) | "
          + "  ".join(f"{s[1] / max(1, s[0]):5.2f} ({s[0]})" for s in b.values()) + f" | {graph}/{V}")

print("\nper-turn tokens/step spread: min p10 median p90 max")
for n in (8, 12):
    xs = list(per_turn_by_n[n].values())
    print(f"  N={n:2d}: " + " ".join(f"{pct(xs, q):.3f}" for q in (0, 0.1, 0.5, 0.9, 1.0)))
a, c = per_turn_by_n[8], per_turn_by_n[12]
worse = sorted(((c[k] - a[k], k) for k in a if c[k] < a[k] - 1e-12))
print(f"turns where N=12 < N=8: {len(worse)}/66; worst {worse[0][0]:+.3f} tok/step ({worse[0][1]}: "
      f"{a[worse[0][1]]:.3f} -> {c[worse[0][1]]:.3f})" if worse else "turns where N=12 < N=8: 0/66")
if worse:
    print("  all: " + ", ".join(f"{k} {d:+.3f}" for d, k in worse))
better = sum(c[k] > a[k] + 1e-12 for k in a)
print(f"turns where N=12 > N=8: {better}/66, equal: {66 - better - len(worse)}")
