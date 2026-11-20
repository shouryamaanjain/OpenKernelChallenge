"""Aggregate an nsys CUDA-kernel trace (sqlite export) by kernel name.

    python kernel_agg.py NAME [--top 30] [--gap-ms 2]      (reads /work/serving/rig/prof/NAME.sqlite)
Prints the busy span, total kernel time, and per kernel name: launches, total ms, share. Kernels are grouped into
bursts separated by more than --gap-ms of GPU idle time, so the prefill forward and the following decode step show
up as separate bursts.
"""
import argparse
import re
import sqlite3
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--top", type=int, default=30)
ap.add_argument("--gap-ms", type=float, default=2.0)
args = ap.parse_args()
db = sqlite3.connect(f"/work/serving/rig/prof/{args.name}.sqlite")
cols = [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
nc = "demangledName" if "demangledName" in cols else "shortName"
rows = db.execute(
    f"SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.{nc}=s.id ORDER BY k.start"
).fetchall()


def short(n):
    n = re.sub(r"\(.*", "", n)
    n = re.sub(r"<.*", "", n)
    return n[-64:]


bursts, cur = [], []
for s, e, n in rows:
    if cur and (s - max(x[1] for x in cur[-50:])) / 1e6 > args.gap_ms:
        bursts.append(cur)
        cur = []
    cur.append((s, e, short(n)))
if cur:
    bursts.append(cur)
print(f"{len(rows)} kernels in {len(bursts)} bursts")
for bi, b in enumerate(bursts):
    span = (max(x[1] for x in b) - b[0][0]) / 1e6
    busy = sum(x[1] - x[0] for x in b) / 1e6
    if span < 1.0:
        continue
    agg = defaultdict(lambda: [0, 0.0])
    for s, e, n in b:
        agg[n][0] += 1
        agg[n][1] += (e - s) / 1e6
    print(f"\nburst {bi}: {len(b)} kernels, span {span:.2f} ms, kernel time {busy:.2f} ms")
    for n, (cnt, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1])[: args.top]:
        print(f"  {ms:8.3f} ms  {100 * ms / busy:5.1f}%  x{cnt:<5d} {n}")
