"""Summarize an ncu --page source --csv export (SASS view): per-instruction stall samples -> top instructions and
coarse regions (consecutive instructions grouped until a gap of low-sample code), with opcode mix per region.
usage: python scratch/ncu_src_regions.py src.csv [topN]"""
import csv, sys, re, collections

rows = list(csv.reader(open(sys.argv[1], newline="")))
# find the header row (contains 'Address' and 'Source')
hi = next(i for i, r in enumerate(rows) if any(c.strip() == "Address" for c in r))
hdr = [c.strip() for c in rows[hi]]
data = rows[hi + 1:]
ia = hdr.index("Address")
isrc = hdr.index("Source")
cand = [i for i, h in enumerate(hdr) if "Warp Stall Sampling (All" in h]
isam = cand[0] if cand else None
cand2 = [i for i, h in enumerate(hdr) if "Warp Stall Sampling (Not-issued" in h]
inot = cand2[0] if cand2 else None
print("columns:", [h for h in hdr][:12], "...")
ins = []
for r in data:
    if len(r) <= max(ia, isrc, isam or 0):
        continue
    try:
        addr = int(r[ia], 16)
    except ValueError:
        continue
    s = r[isrc].strip()
    try:
        n = float(r[isam]) if isam is not None and r[isam] else 0.0
    except ValueError:
        n = 0.0
    ins.append((addr, s, n))
tot = sum(n for _, _, n in ins)
print(f"instructions {len(ins)}, samples {tot:.0f}")
top = int(sys.argv[2]) if len(sys.argv) > 2 else 40
print("--- top instructions")
for a, s, n in sorted(ins, key=lambda x: -x[2])[:top]:
    print(f"{a:#08x} {100 * n / tot:5.2f}%  {s[:90]}")
# regions: split where 64 consecutive instructions carry < 0.05% of samples
print("--- regions (>= 0.3% of samples)")
reg = []
cur = []
quiet = 0
for a, s, n in ins:
    cur.append((a, s, n))
    quiet = quiet + 1 if n < 0.0005 * tot else 0
    if quiet >= 64:
        reg.append(cur); cur = []; quiet = 0
if cur:
    reg.append(cur)
for r in reg:
    rs = sum(n for _, _, n in r)
    if rs < 0.003 * tot:
        continue
    ops = collections.Counter()
    for a, s, n in r:
        op = re.sub(r"^@!?U?P\d+\s+", "", s).split(" ")[0].split(".")[0]
        ops[op] += n
    mix = ", ".join(f"{k} {100 * v / rs:.0f}%" for k, v in ops.most_common(6))
    print(f"{r[0][0]:#08x}-{r[-1][0]:#08x} ({len(r)} instr) {100 * rs / tot:5.1f}%  [{mix}]")
