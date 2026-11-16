#!/usr/bin/env python3
"""spillnames.py TSV LOOP_START LOOP_END
For every local-memory slot [R1+off] touched inside the loop [LOOP_START, LOOP_END] (hex) of a li_extract.py
listing: its STL / LDL sites inside and outside the loop, and for each LDL outside the loop the first later
instruction (within 60) that reads the loaded register, with its source-line chain -- the value's use names it.
Also, for each STL, the instruction that last wrote the stored register before it (its definition)."""
import collections
import re
import sys

tsv, a0, a1 = sys.argv[1], int(sys.argv[2], 16), int(sys.argv[3], 16)
ins = []
for line in open(tsv):
    p = line.rstrip("\n").split("\t")
    if len(p) >= 2 and re.match(r"^[0-9a-f]+$", p[0]):
        ins.append((int(p[0], 16), p[1], p[2] if len(p) > 2 else ""))
slot_re = re.compile(r"\[R1\+(0x[0-9a-f]+)\]")
loop_slots = set()
for a, s, l in ins:
    if a0 <= a <= a1 and re.match(r"(@\S+ )?(LDL|STL)", s):
        m = slot_re.search(s)
        if m:
            loop_slots.add(m.group(1))


def regs_of(s):
    return re.findall(r"\bR(\d+)\b", s)


def dest(s):
    s2 = re.sub(r"^@\S+ ", "", s)
    parts = s2.split(None, 1)
    if len(parts) < 2:
        return None
    m = re.match(r"R(\d+)", parts[1])
    return m.group(1) if m else None


for off in sorted(loop_slots, key=lambda x: int(x, 16)):
    print(f"== [R1+{off}]")
    for i, (a, s, l) in enumerate(ins):
        if not re.match(r"(@\S+ )?(LDL|STL)", s) or f"[R1+{off}]" not in s:
            continue
        where = "loop" if a0 <= a <= a1 else "out "
        if "STL" in s:
            r = regs_of(s.split(",")[-1])[0] if regs_of(s.split(",")[-1]) else None
            d = ""
            for j in range(i - 1, max(0, i - 200), -1):
                if dest(ins[j][1]) == r and not ins[j][1].startswith("STL"):
                    d = f"def {ins[j][0]:x} {ins[j][1][:50]} @ {ins[j][2]}"
                    break
            print(f"  {where} {a:x} {s[:40]:40s} @ {l}   <- {d}")
        else:
            r = dest(s)
            u = ""
            if where == "out ":
                for j in range(i + 1, min(len(ins), i + 60)):
                    if r in regs_of(ins[j][1].split(None, 1)[1] if len(ins[j][1].split(None, 1)) > 1 else "")[1:] or (
                        r in regs_of(ins[j][1]) and dest(ins[j][1]) != r
                    ):
                        u = f"use {ins[j][0]:x} {ins[j][1][:50]} @ {ins[j][2]}"
                        break
            print(f"  {where} {a:x} {s[:40]:40s} @ {l}   {u}")
