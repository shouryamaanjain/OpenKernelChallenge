# Summarize ncu per-SASS stall samples: totals by reason, and top instructions.
import csv, sys, collections
rows = list(csv.reader(open(sys.argv[1])))
hdr = rows[1]; data = rows[2:]
ix = {h: i for i, h in enumerate(hdr)}
reasons = [h for h in hdr if h.startswith("stall_") and "Not Issued" not in h]
tot = collections.Counter()
def num(x):
    try: return float(x)
    except: return 0.0
allc = ix["Warp Stall Sampling (All Samples)"]
T = sum(num(r[allc]) for r in data)
for r in data:
    for h in reasons: tot[h] += num(r[ix[h]])
print("total samples", T)
for h, v in tot.most_common(): print(f"  {h:28s} {100*v/T:6.1f}%")
lo = int(sys.argv[2], 16) if len(sys.argv) > 2 else 0
hi = int(sys.argv[3], 16) if len(sys.argv) > 3 else 1 << 40
top = sorted(data, key=lambda r: -num(r[allc]))[:int(sys.argv[4]) if len(sys.argv) > 4 else 40]
for r in top:
    a = int(r[ix["Address"]], 16) if r[ix["Address"]].startswith("0x") else int(r[ix["Address"]])
    st = sorted(((num(r[ix[h]]), h[6:]) for h in reasons), reverse=True)[:3]
    print(f'{a:6x} {100*num(r[allc])/T:5.2f}%  {r[ix["Source"]][:60]:60s} ' + " ".join(f"{n}:{100*v/T:.2f}" for v, n in st if v > 0))
