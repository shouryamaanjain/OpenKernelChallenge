# group SASS by executed count; print hot instructions with stall breakdown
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
toti = sum(I(r, "Instructions Executed") for r in data)
print("total samples", tot, "instr executed", toti)
mode = sys.argv[2] if len(sys.argv) > 2 else "list"
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi_ = int(sys.argv[4]) if len(sys.argv) > 4 else len(data)
if mode == "list":
    for k, r in enumerate(data[lo:hi_], lo):
        n = I(r, "Warp Stall Sampling (All Samples)"); e = I(r, "Instructions Executed")
        st = sorted(((I(r, c), c[6:]) for c in SC), reverse=True)[:3]
        print(f"{k:5d} {e:8d} {n:6d} {r[ix['Source']].strip()[:70]:70s} " + " ".join(f"{c}:{v}" for v, c in st if v))
elif mode == "seg":   # segments by exec-count band
    cur = None; segs = []
    for k, r in enumerate(data):
        e = I(r, "Instructions Executed")
        band = e // int(sys.argv[3]) if len(sys.argv) > 3 else e
        if cur is None or band != cur[0]:
            cur = [band, k, k, 0, 0, collections.Counter()]; segs.append(cur)
        cur[2] = k; cur[3] += I(r, "Warp Stall Sampling (All Samples)"); cur[4] += e
        for c in SC: cur[5][c[6:]] += I(r, c)
    for band, a, b, n, e, cnt in segs:
        if n > tot * 0.004:
            print(f"[{a:5d},{b:5d}] n_instr {b-a+1:4d} exec {e:9d} samples {n:6d} ({100*n/tot:5.1f}%) " + " ".join(f"{c}:{v}" for c, v in cnt.most_common(4)))
