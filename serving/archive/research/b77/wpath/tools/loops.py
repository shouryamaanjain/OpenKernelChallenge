#!/usr/bin/env python3
"""loops.py TSV: the innermost backward-branch loops that contain HGMMA (stage loops), with their HGMMA shapes,
size and LDL/STL counts; then every LDL/STL of the function grouped by the outermost run_w / run_wide call line
of its location chain (E:16xx), split into inside / outside the stage loops."""
import collections
import re
import sys

rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
lab, ins = {}, []
for r in rows:
    if len(r) == 1 and r[0].endswith(":"):
        lab[r[0][:-1]] = len(ins)
    else:
        ins.append(r + [""] * (3 - len(r)))
loops = []
for i, r in enumerate(ins):
    m = re.search(r"BRA\s+`\((\.L_x_\d+)\)", r[1])
    if m and m.group(1) in lab and lab[m.group(1)] <= i:
        t = lab[m.group(1)]
        body = ins[t : i + 1]
        h = [b for b in body if "HGMMA" in b[1]]
        if h and i - t < 1500:
            shapes = sorted(set(re.search(r"HGMMA\.(\S+?)\.F32", b[1]).group(1) for b in h))
            nl = sum(1 for b in body if re.match(r"(@\S+ )?(LDL|STL)", b[1]))
            maxr = max(int(x) for b in body for x in re.findall(r"\bR(\d+)\b", b[1]))
            loops.append((t, i))
            print(f"loop {ins[t][0]}..{r[0]} n={i - t + 1} HGMMA={len(h)} {shapes} LDL/STL={nl} maxR={maxr} at {r[2]}")
inloop = set()
for t, i in loops:
    inloop.update(range(t, i + 1))
grp = collections.Counter()
for j, r in enumerate(ins):
    m = re.match(r"(@\S+ )?(LDL|STL)(\.\S+)?", r[1])
    if m:
        calls = re.findall(r"E:(16\d\d)", r[2])
        key = (m.group(2), calls[-1] if calls else "-", "loop" if j in inloop else "out", r[2].split("<")[0])
        grp[key] += 1
for k, v in sorted(grp.items()):
    print(f"{k[0]} call E:{k[1]} {k[2]:4s} innermost {k[3]}: {v}")
