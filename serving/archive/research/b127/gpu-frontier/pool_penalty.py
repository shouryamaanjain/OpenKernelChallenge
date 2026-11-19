#!/usr/bin/env python3
"""Row pooling step penalty from va_pool.out (gpu-frontier, Nov 19).
    pool_penalty.py va_pool.out [--judge-attn-ms-at-22 2.0]
Judge step time S(B) = 12.7 + 0.77 B ms (main thread's fit of the judge's verify steps). H100 -> judge scale for the
verify attention: k = (judge attention at 22 requests, main thread's figure: ~2 ms in the 16 full layers) / (this bench's
16 full calls at B = 22, T = 22). Penalty(B, f) = k x (attention at T = f B tiles - attention at T = B) / S(B); also the
unscaled H100 figure (an upper bound if the judge's attention is faster). Thresholds: 1.9% (fresh) and 5.2% (spans).
"""
import argparse
import collections

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--judge-attn-ms-at-22", type=float, default=2.0)
a = ap.parse_args()
rows = collections.defaultdict(dict)  # B -> (T, variant) -> (full, slide, total)
for line in open(a.out):
    p = line.split()
    if len(p) < 9 or not p[0].isdigit():
        continue
    try:
        B, T = int(p[0]), int(p[1])
        full, slide, tot = float(p[4]), float(p[5]), float(p[6])
    except ValueError:
        continue
    rows[B][(T, p[3])] = (full, slide, tot)
base22 = rows.get(22, {}).get((22, "today"))
k = (a.judge_attn_ms_at_22 * 1e3 / base22[0]) if base22 else None  # 2 ms = the 16 full layers only
k2 = (a.judge_attn_ms_at_22 * 1e3 / base22[2]) if base22 else None  # 2 ms = all 62 layers' verify attention
print(f"# H100 -> judge scale: k = {a.judge_attn_ms_at_22} ms / bench full-layer attention at B=22 "
      f"({base22[0] / 1e3 if base22 else float('nan'):.2f} ms) = {k if k else float('nan'):.2f}; "
      f"k2 (2 ms read as all layers, bench total {base22[2] / 1e3 if base22 else float('nan'):.2f} ms) = {k2 if k2 else float('nan'):.2f}")
print(f"{'B':>3} {'T':>3} {'T/B':>5} {'variant':8} {'attn H100 ms':>12} {'d H100 ms':>9} {'S(B) ms':>8} "
      f"{'pen H100':>9} {'pen k':>9} {'pen k2':>9}  (total attention share of the step at T=B: H100 / judge)")
for B in sorted(rows):
    base = rows[B].get((B, "today"))
    if not base:
        continue
    S = 12.7 + 0.77 * B
    for (T, v), (f, s, tot) in sorted(rows[B].items()):
        d = (tot - base[2]) / 1e3
        pj = (k * d / S) if k else float("nan")
        pj2 = (k2 * d / S) if k2 else float("nan")
        share = f"{base[2] / 1e3 / S:.1%} / {k * base[2] / 1e3 / S:.1%}" if k else ""
        print(f"{B:3d} {T:3d} {T / B:5.2f} {v:8} {tot / 1e3:12.3f} {d:9.3f} {S:8.1f} {d / S:9.2%} {pj:9.2%} {pj2:9.2%}  "
              f"{share if T == B else ''}")
