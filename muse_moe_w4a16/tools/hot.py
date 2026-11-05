import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
hdr = rows[1]
idx_s = hdr.index("Warp Stall Sampling (All Samples)")
idx_e = hdr.index("Instructions Executed")
data = []
for i, r in enumerate(rows[2:]):
    try:
        data.append((int(r[idx_s]), int(r[idx_e]), i, r[1]))
    except: pass
tot = sum(d[0] for d in data)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
print("total samples", tot)
for s, e, i, src in sorted(data, reverse=True)[:n]:
    print(f"{s:6d} {100*s/tot:5.1f}% exec {e:8d}  #{i:5d}  {src.strip()[:100]}")
