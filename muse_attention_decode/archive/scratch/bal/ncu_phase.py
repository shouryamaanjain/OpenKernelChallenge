import csv, re, sys
rows = list(csv.reader(open(sys.argv[1], errors="ignore")))
hi = [i for i, r in enumerate(rows) if r and r[0] == "Address"][0]
hdr = rows[hi]
data = [r for r in rows[hi + 1:] if len(r) == len(hdr) and r[0].startswith("0x")]
idx = {h: i for i, h in enumerate(hdr)}
SC = ['stall_barrier', 'stall_branch_resolving', 'stall_dispatch', 'stall_drain', 'stall_imc', 'stall_lg', 'stall_long_sb', 'stall_math', 'stall_membar', 'stall_mio', 'stall_misc', 'stall_no_inst', 'stall_not_selected', 'stall_selected', 'stall_short_sb', 'stall_sleep', 'stall_tex', 'stall_wait']
bounds = [int(x) for x in sys.argv[2].split(",")]
names = sys.argv[3].split(",")
tot = sum(int(r[idx["Warp Stall Sampling (All Samples)"]] or 0) for r in data)
for k in range(len(bounds) - 1):
    seg = data[bounds[k]:bounds[k + 1]]
    n = sum(int(r[idx["Warp Stall Sampling (All Samples)"]] or 0) for r in seg)
    st = {c: sum(int(r[idx[c]] or 0) for r in seg) for c in SC}
    top = sorted(st.items(), key=lambda kv: -kv[1])[:5]
    print(f"{names[k]:28s} [{bounds[k]:4d},{bounds[k+1]:4d}) samples {n:5d} ({100*n/tot:4.1f}%)  " + "  ".join(f"{c[6:]}:{v}" for c, v in top if v))
    if len(sys.argv) > 4:
        hot = sorted(seg, key=lambda r: -int(r[idx["Warp Stall Sampling (All Samples)"]] or 0))[:int(sys.argv[4])]
        for r in hot:
            n1 = int(r[idx["Warp Stall Sampling (All Samples)"]] or 0)
            if n1: print(f"      {n1:4d}  {r[idx['Source']].strip()[:80]}  " + " ".join(f"{c[6:]}:{r[idx[c]]}" for c in SC if r[idx[c]] not in ('0', '')))
