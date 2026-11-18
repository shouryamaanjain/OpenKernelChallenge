#!/usr/bin/env python3
"""One line per (routing, rows) from bf16_loop_bench.py outputs: the tree's form (lean4 block 8192 step 0, fp32
reductions) against stock's fused Triton experts.   bench_summary.py LABEL=FILE ..."""
import re
import sys

for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    text = open(path).read()
    tri = {int(m[0]): (float(m[1]), float(m[2])) for m in re.findall(r"rows=\s*(\d+) local routes=.*?\| Triton\s+([\d.]+) ms peak\s+([\d.]+) GiB", text)}
    routes = {int(m[0]): (int(m[1]), int(m[2])) for m in re.findall(r"rows=\s*(\d+) local routes=\s*(\d+) busiest expert (\d+)", text)}
    for m in re.finditer(r"rows=\s*(\d+) lean4 block 8192 step 0 \(fp32 reductions\):\s+([\d.]+) ms peak\s+([\d.]+) GiB \((\d+) KiB per row\) \| time x([\d.]+) of Triton.*?elements equal to Triton ([\d.]+), max \|diff\| ([\d.e+-]+)", text):
        rows = int(m[1]); t_ms, t_peak = tri.get(rows, (float("nan"), float("nan")))
        r, b = routes.get(rows, (0, 0))
        print(f"{label:9s} rows {rows:5d} (local routes {r}, busiest expert {b}): fused {t_ms:.2f} ms peak {t_peak:.2f} GiB | by expert {float(m[2]):.2f} ms "
              f"peak {float(m[3]):.2f} GiB ({m[4]} KiB/row) | time x{float(m[5]):.3f}, peak x{float(m[3]) / t_peak:.2f} | equal share {m[6]}, max |diff| {m[7]}")
