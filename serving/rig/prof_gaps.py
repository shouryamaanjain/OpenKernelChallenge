#!/usr/bin/env python3
"""Idle gaps and memcpy traffic in an nsys capture (run inside okc-serve).

    python3 prof_gaps.py NAME [--min-gap-ms 5]
Prints GPU busy time (union of kernel + memcpy intervals), memcpy totals by direction, and the
largest gaps between GPU activities with the kernels before and after each.
"""
import argparse
import sqlite3

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--min-gap-ms", type=float, default=5.0)
ap.add_argument("--top", type=int, default=25)
ap.add_argument("--from-ms", type=float, default=0.0, help="only events starting this long after the first one")
ap.add_argument("--to-ms", type=float, default=1e18)
args = ap.parse_args()
db = sqlite3.connect(f"/work/serving/rig/prof/{args.name}.sqlite")
names = dict(db.execute("select id, value from StringIds"))
ker = db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
try:
    mc = db.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
except sqlite3.OperationalError:
    mc = []
kinds = {1: "HtoD", 2: "DtoH", 8: "DtoD"}
t_first = min(ker[0][0], mc[0][0] if mc else ker[0][0])
lo, hi = t_first + args.from_ms * 1e6, t_first + args.to_ms * 1e6
ker = [k for k in ker if lo <= k[0] <= hi]
mc = [m for m in mc if lo <= m[0] <= hi]
tot = {}
for s, e, b, k in mc:
    t = tot.setdefault(kinds.get(k, str(k)), [0, 0.0, 0])
    t[0] += 1
    t[1] += (e - s) / 1e6
    t[2] += b
for k, (n, ms, b) in tot.items():
    print(f"memcpy {k}: {n} copies, {ms:.1f} ms, {b / 2**30:.2f} GiB")
ev = sorted([(s, e, names.get(n, "?")) for s, e, n in ker] + [(s, e, f"memcpy {kinds.get(k, k)} {b / 2**20:.1f} MiB") for s, e, b, k in mc])
t0, t1 = ev[0][0], max(e for _, e, _ in ev)
busy, cur_s, cur_e = 0, ev[0][0], ev[0][1]
gaps = []
prev_name = ev[0][2]
for s, e, n in ev[1:]:
    if s > cur_e:
        busy += cur_e - cur_s
        gaps.append((s - cur_e, cur_e, prev_name, n))
        cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
    prev_name = n
busy += cur_e - cur_s
print(f"window {(t1 - t0) / 1e6:.0f} ms, GPU busy (kernels + memcpy) {busy / 1e6:.0f} ms")
big = [g for g in gaps if g[0] / 1e6 >= args.min_gap_ms]
print(f"gaps >= {args.min_gap_ms} ms: {len(big)}, total {sum(g[0] for g in big) / 1e6:.0f} ms; gaps < that: total {sum(g[0] for g in gaps if g[0] / 1e6 < args.min_gap_ms) / 1e6:.0f} ms in {len(gaps) - len(big)} gaps")
for g in sorted(big, reverse=True)[: args.top]:
    print(f"  {g[0] / 1e6:8.1f} ms at t={(g[1] - t0) / 1e6:8.1f} ms  after [{g[2][-50:]}] before [{g[3][-50:]}]")
