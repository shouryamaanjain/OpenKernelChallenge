import csv, sys, re
rows = list(csv.reader(open(sys.argv[1], errors="ignore")))
hi = [i for i, r in enumerate(rows) if r and r[0] == "Address"][0]
hdr = rows[hi]
data = [r for r in rows[hi + 1:] if len(r) == len(hdr) and r[0].startswith("0x")]
idx = {h: i for i, h in enumerate(hdr)}
stall_cols = [h for h in hdr if h.startswith("stall_") or "Stall" in h and h not in ("Warp Stall Sampling (All Samples)", "Warp Stall Sampling (Not-issued Samples)")]
tot = sum(int(r[idx["Warp Stall Sampling (All Samples)"]] or 0) for r in data)
print("instructions", len(data), "total samples", tot)
# print landmarks with cumulative sample share
cum = 0
marks = re.compile(r"(UCGABAR|BAR\.|SYNCS|STAS|ST\.ASYNC|STG|REDG|ATOMG|MEMBAR|ERRBAR|CCTL|LDGSTS|HMMA|MUFU\.EX2|SHFL|EXIT|WARPSYNC|BSYNC|LDS|STS|ARRIVES)")
seg = 0
out = []
for i, r in enumerate(data):
    n = int(r[idx["Warp Stall Sampling (All Samples)"]] or 0)
    cum += n
    src = r[idx["Source"]].strip()
    if n >= tot * 0.004 or re.search(r"(UCGABAR|SYNCS|STAS|STG|REDG|ATOMG|MEMBAR|EXIT|BAR\.SYNC|BAR\.ARV)", src):
        out.append(f"{i:5d} {n:5d} {100*cum/tot:6.1f}%  {src[:90]}")
print("\n".join(out))
