#!/usr/bin/env python3
"""Per (recording, bound): peak reserved above the first pass's start (min..max over seeds and ranks) and trims (max),
fresh 32 users and the ladder x3, from replay lines.   bound_summary.py PASS_ROWS FILE [FILE ...]"""
import collections
import re
import sys

rows = int(sys.argv[1])
data = collections.defaultdict(list)
for f in sys.argv[2:]:
    for line in open(f):
        m = re.match(r"(\S+) soft:([\d.]+) users (\S+) x\d seed (\d) rank (\d): \+([\d.-]+) at end, peak reserved \+([\d.]+); trims (\d+)", line)
        if m:
            data[(m[1], float(m[2]), "fresh" if m[3] == "32" else "ladder")].append((float(m[7]), int(m[8]), (int(m[4]), int(m[5]))))
for tag in sorted({k[0] for k in data}):
    for g in sorted({k[1] for k in data if k[0] == tag}, reverse=True):
        cells = []
        for kind in ("fresh", "ladder"):
            v = data.get((tag, g, kind), [])
            if v:
                cells.append(f"{kind} peak +{min(x[0] for x in v):.2f}..+{max(x[0] for x in v):.2f} GiB, trims max {max(x[1] for x in v)} (n={len(v)})")
        print(f"{tag:8s} {g * 2**20 / rows:5.0f} KiB ({g:5.2f} GiB): " + " | ".join(cells))
