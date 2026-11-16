"""Per mid-run Triton build: kernel, rung, the specialised signature from its TTIR (divisibility / constant args)."""
import os
import re
import sys

base = sys.argv[1]
for rung in ("c1", "c4"):
    for line in open(f"/work/serving/research/b71/cold/new_{rung}.txt"):
        p = line.strip()
        if "/triton/" not in p or not p.endswith(".ttir"):
            continue
        txt = open(os.path.join(base, p[2:])).read()
        m = re.search(r"tt\.func public @(\w+)\((.*?)\)\s*attributes", txt, re.S)
        if not m:
            m = re.search(r"tt\.func public @(\w+)\((.*?)\)", txt, re.S)
        args = m.group(2) if m else ""
        parts = [a.strip() for a in re.split(r",\s*(?=%arg)", args)]
        short = []
        for a in parts:
            t = re.search(r":\s*([^{]+?)\s*(\{.*\})?\s*(loc\(.*\))?$", a)
            typ = t.group(1).strip() if t else "?"
            attr = "d16" if "divisibility = 16" in a else ""
            short.append(f"{typ.replace('!tt.ptr<', 'p<')}{'/'+attr if attr else ''}")
        h = p.split("/")[3][:6]
        print(f"{rung} {m.group(1) if m else '?'} [{h}] ({len(parts)} args) " + ", ".join(short))
