import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
hdr = rows[1]; data = rows[2:]
ix = {h: i for i, h in enumerate(hdr)}
addrs = [r[ix["Address"]] for r in data]
def num(x):
    try: return float(x.replace(",", ""))
    except Exception: return 0.0
for target in sys.argv[2:]:
    k = [i for i, a in enumerate(addrs) if a.endswith(target)]
    if not k: print("not found", target); continue
    k = k[0]
    print("=== around", target)
    for r in data[max(0, k - int(14)):k + 4]:
        print("  %s %6.0f  %s" % (r[ix["Address"]][-5:], num(r[ix["# Samples"]]), r[ix["Source"]][:90]))
