"""Opcode counts of the W stage-loop body: SASS lines from the loop head (backward-branch target) to the back edge
that encloses the N64 HGMMAs, per stage (divided by the number of stage bodies)."""
import re, sys
from collections import Counter

def load(path):
    out = []
    for line in open(path):
        m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Za-z0-9_.]+)(.*?);", line)
        if m:
            out.append((int(m.group(1), 16), m.group(3), m.group(4).strip(), line.strip()))
    return out

def loop_body(ins, hg):
    idx = [i for i, x in enumerate(ins) if x[1].startswith(hg)]
    lo = idx[0]
    # back edge: first BRA after the first HGMMA whose target is before it (the loop enclosing the first HGMMA)
    for j in range(lo, len(ins)):
        if ins[j][1] == "BRA":
            t = re.search(r"0x([0-9a-f]+)", ins[j][2])
            if t and int(t.group(1), 16) <= ins[lo][0]:
                tgt = int(t.group(1), 16)
                start = next(i for i, x in enumerate(ins) if x[0] >= tgt)
                body = ins[start:j + 1]
                return body, sum(1 for x in body if x[1].startswith(hg))
    raise SystemExit("no loop")

for path, hg, per_stage in [(a.split(":")[0], a.split(":")[1], int(a.split(":")[2])) for a in sys.argv[1:]]:
    ins = load(path)
    body, nh = loop_body(ins, hg)
    stages = nh / per_stage
    c = Counter(x[1].split(".")[0] if not x[1].startswith(("HMUL2", "HFMA2", "HGMMA", "WARPGROUP", "SYNCS", "BAR")) else x[1] for x in body)
    print(f"{path}: {len(body)} instr, {nh} {hg}, {stages:.1f} stage bodies, {len(body) / stages:.1f} instr/stage")
    print("   ", ", ".join(f"{k} {v / stages:.1f}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])))
