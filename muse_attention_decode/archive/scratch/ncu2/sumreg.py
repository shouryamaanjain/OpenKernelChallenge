# sum stall reasons over SASS index ranges: sumreg.py csv lo-hi[,lo-hi...]
import csv, sys, collections
rows = list(csv.reader(open(sys.argv[1], errors="ignore")))
hi = [i for i, r in enumerate(rows) if r and r[0] == "Address"][0]
hdr = rows[hi]; ix = {h: i for i, h in enumerate(hdr)}
data = [r for r in rows[hi + 1:] if len(r) == len(hdr) and r[0].startswith("0x")]
SC = [h for h in hdr if h.startswith("stall_") and "Not Issued" not in h]
def I(r, c):
    try: return int(float(r[ix[c]] or 0))
    except: return 0
tot = sum(I(r, "Warp Stall Sampling (All Samples)") for r in data)
for spec in sys.argv[2].split(","):
    lo, hi_ = [int(x) for x in spec.split("-")]
    seg = data[lo:hi_ + 1]
    n = sum(I(r, "Warp Stall Sampling (All Samples)") for r in seg)
    c = collections.Counter()
    for r in seg:
        for s in SC: c[s[6:]] += I(r, s)
    ins = sum(I(r, "Instructions Executed") for r in seg)
    print(f"[{lo},{hi_}] samples {n} ({100*n/tot:.1f}% of {tot}) instr {ins}: " + " ".join(f"{k}:{100*v/max(n,1):.0f}%" for k, v in c.most_common(9)))
