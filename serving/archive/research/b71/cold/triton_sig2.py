"""Per mid-run Triton build: the specialised argument list (types, divisibility-16 marks) and constexpr-folded values."""
import os
import re
import sys

base = sys.argv[1]
seen = {}
for rung in ("c1", "c4"):
    for line in open(f"/work/serving/research/b71/cold/new_{rung}.txt"):
        p = line.strip()
        if "/triton/" not in p or not p.endswith(".ttir"):
            continue
        txt = open(os.path.join(base, p[2:])).read()
        txt = re.sub(r"\s*loc\([^()]*(\([^()]*\))*[^()]*\)", "", txt)
        m = re.search(r"tt\.func public @(\w+)\((.*?)\)\s*(attributes|\{)", txt, re.S)
        name, args = m.group(1), m.group(2)
        items = re.findall(r"%arg(\d+):\s*([^,{]+?)\s*(\{[^}]*\})?(?=,\s*%arg|\s*$)", args.strip())
        sig = []
        for idx, typ, attr in items:
            typ = typ.replace("!tt.ptr<", "*").replace(">", "")
            sig.append(f"{idx}:{typ}{'/16' if attr and 'divisibility = 16' in attr else ''}")
        print(f"{rung} {name} [{p.split('/')[3][:6]}] " + " ".join(sig))
