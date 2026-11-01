import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
hdr = rows[1]; data = rows[2:]
ix = {h: i for i, h in enumerate(hdr)}
stalls = [h for h in hdr if h.startswith("stall_") and "Not Issued" not in h]
def num(x):
    try: return float(x.replace(",", ""))
    except Exception: return 0.0
tot = {s: 0.0 for s in stalls}; total = 0
for r in data:
    for s in stalls: tot[s] += num(r[ix[s]])
    total += num(r[ix["# Samples"]])
print("total samples", total)
for s, v in sorted(tot.items(), key=lambda kv: -kv[1])[:12]:
    print("  %-28s %8.0f %5.1f%%" % (s, v, 100 * v / total))
top = sorted(data, key=lambda r: -num(r[ix["# Samples"]]))[:int(sys.argv[2]) if len(sys.argv) > 2 else 40]
print("top instructions:")
for r in top:
    st = sorted(((num(r[ix[s]]), s) for s in stalls), reverse=True)[:3]
    print("  %6s %6.0f  %-62s %s" % (r[ix["Address"]], num(r[ix["# Samples"]]), r[ix["Source"]][:62], " ".join("%s:%.0f" % (s[6:], v) for v, s in st)))
