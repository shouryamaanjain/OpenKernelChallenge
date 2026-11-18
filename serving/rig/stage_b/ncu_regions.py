"""Attribute ncu warp-stall samples (source page CSV, SASS level) to kernel regions: the W stage loops (the loop
enclosing each HGMMA variant), and the rest. Per region: share of all samples, stall-reason mix, instructions
executed, and inside the N64 loop the samples on R2UR / HGMMA / WARPGROUP.DEPBAR / decode / barrier wait."""
import csv, re, sys
from collections import Counter, defaultdict

path = sys.argv[1]
rows = list(csv.reader(open(path)))
hdr = rows[1]
col = {h: i for i, h in enumerate(hdr)}
stall_cols = [h for h in hdr if h.startswith("stall_") and "Not Issued" not in h]
ins = []
for r in rows[2:]:
    if len(r) < len(hdr):
        continue
    a = int(r[0], 16)
    src = r[1].strip()
    op = src.split()[0] if src else ""
    if op.startswith("@"):
        op = src.split()[1]
    ins.append(dict(a=a, src=src, op=op, s=int(r[col["Warp Stall Sampling (All Samples)"]] or 0),
                    ex=int(r[col["Instructions Executed"]] or 0),
                    st={h: int(r[col[h]] or 0) for h in stall_cols}))
base = ins[0]["a"]
tot = sum(x["s"] for x in ins)
tot_ex = sum(x["ex"] for x in ins)


def loop_of(pattern):
    idx = [i for i, x in enumerate(ins) if re.match(pattern, x["src"])]
    if not idx:
        return None
    lo = idx[0]
    for j in range(lo, len(ins)):
        if ins[j]["op"] == "BRA":
            t = re.search(r"0x([0-9a-f]+)", ins[j]["src"])
            if t and int(t.group(1), 16) <= ins[lo]["a"]:
                tgt = int(t.group(1), 16)
                st = next(i for i, x in enumerate(ins) if x["a"] >= tgt)
                return st, j
    return None


regions = {}
for name, pat in [("W N64 loop", r"HGMMA\.64x64x16"), ("W N48 loop", r"HGMMA\.64x48x16"),
                  ("W N32 loop", r"HGMMA\.64x32x16")]:
    lp = loop_of(pat)
    if lp:
        regions[name] = lp
covered = set()
print(f"{path}: {tot} samples, {tot_ex} warp instructions executed")
for name, (a, b) in regions.items():
    seg = ins[a:b + 1]
    covered.update(range(a, b + 1))
    s = sum(x["s"] for x in seg)
    ex = sum(x["ex"] for x in seg)
    mix = Counter()
    for x in seg:
        mix.update(x["st"])
    print(f"  {name}: SASS {seg[0]['a'] - base:#x}-{seg[-1]['a'] - base:#x} ({len(seg)} instr), samples {s} = "
          f"{100 * s / tot:.1f}%, executed {100 * ex / tot_ex:.1f}%")
    print("     stalls: " + ", ".join(f"{k[6:]} {100 * v / max(s, 1):.0f}%" for k, v in mix.most_common(8)))
    by = defaultdict(int)
    for x in seg:
        o = x["op"]
        key = ("HGMMA" if o.startswith("HGMMA") else "R2UR" if o == "R2UR" else
               "WARPGROUP.DEPBAR (wgmma wait)" if o.startswith("WARPGROUP.DEPBAR") else
               "WARPGROUP.ARRIVE (wgmma fence)" if o.startswith("WARPGROUP.ARRIVE") else
               "SYNCS (mbarrier wait/arrive)" if o.startswith("SYNCS") else
               "decode ALU/FMA (LOP3/SHF/IMAD/HMUL2/PRMT/VIADD)" if o.split(".")[0] in ("LOP3", "SHF", "IMAD", "HMUL2", "PRMT", "VIADD", "IADD3", "LEA") else
               "LDS" if o.startswith("LDS") else "other " + o.split(".")[0])
        by[key] += x["s"]
    print("     samples by instruction: " + ", ".join(f"{k} {100 * v / max(s, 1):.0f}%" for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:9]))
rest = [x for i, x in enumerate(ins) if i not in covered]
s = sum(x["s"] for x in rest)
mix = Counter()
for x in rest:
    mix.update(x["st"])
print(f"  rest of kernel: samples {100 * s / tot:.1f}%; stalls: " + ", ".join(f"{k[6:]} {100 * v / max(s, 1):.0f}%" for k, v in mix.most_common(6)))
top = sorted(rest, key=lambda x: -x["s"])[:8]
print("  rest, top instructions: " + "; ".join(f"{x['a'] - base:#x} {x['src'][:48]} {100 * x['s'] / tot:.1f}%" for x in top))

# stall reasons per instruction class inside the N64 loop
if "W N64 loop" in regions:
    a, b = regions["W N64 loop"]
    cls = defaultdict(Counter)
    for x in ins[a:b + 1]:
        o = x["op"]
        k = ("HGMMA" if o.startswith("HGMMA") else "R2UR" if o == "R2UR" else "DEPBAR" if o.startswith("WARPGROUP.DEPBAR")
             else "ARRIVE" if o.startswith("WARPGROUP.ARRIVE") else "HMUL2" if o.startswith("HMUL2")
             else "int ALU (LOP3/SHF/PRMT/IADD3/LEA)" if o.split(".")[0] in ("LOP3", "SHF", "PRMT", "IADD3", "LEA")
             else "IMAD/VIADD" if o.split(".")[0] in ("IMAD", "VIADD") else "other")
        cls[k].update(x["st"])
    s = sum(sum(c.values()) for c in cls.values())
    print("  N64 loop, samples per class (share of loop samples) and its top stall reasons:")
    for k, c in sorted(cls.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        print(f"     {k:36s} {100 * n / s:5.1f}%: " + ", ".join(f"{r[6:]} {100 * v / s:.1f}" for r, v in c.most_common(5)))
