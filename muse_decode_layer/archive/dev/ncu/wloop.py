import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
hdr = rows[2]; ix = {h: i for i, h in enumerate(hdr)}
def f(v):
    try: return float(v.replace(",", ""))
    except: return 0.0
tot = 0; data = {}
cols = ["stall_long_sb","stall_wait","stall_selected","stall_not_selected","stall_math","stall_barrier","stall_short_sb","stall_no_inst","stall_dispatch","stall_branch_resolving","stall_sleep"]
for r in rows[3:]:
    if r and r[0].isdigit():
        s = f(r[ix["Warp Stall Sampling (All Samples)"]]); ie = f(r[ix["Instructions Executed"]])
        data[int(r[0])] = (r[1], s, ie, {c: f(r[ix[c]]) for c in cols})
        tot += s
a, b = int(sys.argv[2]), int(sys.argv[3])
for ln in range(a, b):
    if ln in data:
        t, s, ie, d = data[ln]
        if s == 0 and ie == 0 and not t.strip(): continue
        top = sorted(d.items(), key=lambda x: -x[1])[:3]
        print(f"{ln:5d} {100*s/tot:5.2f}% ie={ie:9.0f} " + " ".join(f"{k[6:]}={100*v/tot:.2f}" for k, v in top if v > 0) + f" | {t.rstrip()[:105]}")
