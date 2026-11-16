"""Mid-run Triton builds of the cold ladder: per kernel variant, which integer args are specialised (divisibility 16,
or folded as == 1 constants, i.e. absent) and the block shapes in its TTIR. Read-only."""
import os
import re
import sys

base = sys.argv[1]
ready = set(open("/work/serving/rig/logs/shape-snap-V9-cold/cache-ready.txt").read().split())


def sig(path):
    txt = open(path).read()
    head = txt[txt.index("tt.func public"):]
    head = head[: head.index("attributes")]
    args = re.findall(r"%(\w+): ([^{l]+?)\s*(\{tt\.divisibility = 16 : i32\})?\s*loc", head)
    ints = [f"{n}{'/16' if d else ''}" for n, t, d in args if t.strip() in ("i32", "i64")]
    shapes = sorted(set(re.findall(r"tensor<(\d+(?:x\d+)*)x(?:bf16|f32|i32|i64|i1|f16)>", txt)), key=lambda s: -len(s))[:3]
    return ints, shapes


def ready_variants(name):
    out = []
    for p in ready:
        if p.endswith(f"/{name}.ttir"):
            out.append(sig(os.path.join(base, p[2:])))
    return out


for rung in ("c1", "c4"):
    for line in open(f"/work/serving/research/b71/cold/new_{rung}_v9.txt"):
        p = line.strip()
        if "/triton/" not in p or not p.endswith(".ttir"):
            continue
        name = os.path.basename(p)[:-5]
        ints, shapes = sig(os.path.join(base, p[2:]))
        rv = ready_variants(name)
        print(f"{rung} {name}: int args {' '.join(ints)} | shapes {shapes} | variants at ready: {len(rv)}"
              + (f" e.g. {' '.join(rv[0][0])} {rv[0][1]}" if rv else ""))
