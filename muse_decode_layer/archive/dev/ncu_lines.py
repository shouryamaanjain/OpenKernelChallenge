"""per-CUDA-line stall samples from an ncu 'cuda,sass' source CSV: python ncu_lines.py file.csv [min_pct]"""
import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
hdr = rows[2]
mn = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
iS = 4   # Warp Stall Sampling (All Samples)
stall_cols = [i for i, h in enumerate(hdr) if h.startswith("stall_") and "Not Issued" not in h]
lines = []
tot = 0
for r in rows[3:]:
    if r[0] and r[0] != "":
        try: s = int(r[iS])
        except: continue
        lines.append((int(r[0]), r[1], s, {hdr[i]: int(r[i]) for i in stall_cols if r[i] not in ("", "-") and int(r[i]) > 0}, int(r[7]) if r[7] not in ("", "-") else 0))
        tot += s
print("total samples", tot)
for ln, src, s, st, ex in lines:
    if 100.0 * s / tot >= mn:
        top = sorted(st.items(), key=lambda kv: -kv[1])[:4]
        print(f"{ln:5d} {100.0*s/tot:5.1f}% ex {ex:9d} | {src.strip()[:90]:90s} | " + " ".join(f"{k[6:]}:{100.0*v/tot:.1f}" for k, v in top))
