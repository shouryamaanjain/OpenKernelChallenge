#!/usr/bin/env python3
"""List the prose blocks a patch ADDS (comment runs of 2+ lines, docstrings of 2+ lines), largest first.
    prose_blocks.py PATCH.diff [N]"""
import re
import sys

d = open(sys.argv[1]).read()
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
blocks = []
for f in re.split(r"^diff --git ", d, flags=re.M)[1:]:
    name = f.split()[0][2:]
    lines = f.splitlines()
    i = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("+") and not l.startswith("+++"):
            s = l[1:].strip()
            if s.startswith(("#", "//", "/*", "*")) or s.startswith(('"""', "'''")):
                j = i
                if s.startswith(('"""', "'''")):
                    q = s[:3]
                    if not (s.count(q) >= 2 and len(s) > 3):
                        j = i + 1
                        while j < len(lines) and q not in lines[j]:
                            j += 1
                else:
                    while j + 1 < len(lines) and lines[j + 1].startswith("+") and lines[j + 1][1:].strip().startswith(("#", "//", "*", "/*")):
                        j += 1
                if j > i:
                    blk = "\n".join(x[1:] for x in lines[i : j + 1])
                    blocks.append((len(blk), name, i, blk))
                i = j + 1
                continue
        i += 1
for size, name, i, blk in sorted(blocks, reverse=True)[:n]:
    print(f"=== {size} B  {name} (diff line {i})\n{blk}\n")
