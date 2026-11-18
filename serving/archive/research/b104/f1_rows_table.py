#!/usr/bin/env python3
"""Table of time_f1.py's after-GEMM saving (us per norm) by (H, weight, rows) across several outputs.
    f1_rows_table.py OUT1 [OUT2 ...]"""
import re
import sys

runs = []
for path in sys.argv[1:]:
    d = {}
    for line in open(path):
        m = re.match(r"^\s*(\d+)\s+(yes|no)\s+(\d+)\s+\|.*\|\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$", line)
        if m:
            d[(int(m.group(1)), m.group(2), int(m.group(3)))] = float(m.group(7))
    runs.append(d)
keys = sorted(set().union(*runs))
for h, w in sorted({(k[0], k[1]) for k in keys}):
    cells = []
    for k in [k for k in keys if k[:2] == (h, w)]:
        cells.append(f"{k[2]}: " + " / ".join(f"{r[k]:.1f}" if k in r else "-" for r in runs))
    print(f"H {h} w {w}: " + ", ".join(cells))
