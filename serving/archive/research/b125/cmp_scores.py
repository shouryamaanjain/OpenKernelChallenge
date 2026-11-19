#!/usr/bin/env python3
"""b125: compare the per-rank lattice digests written by the B125_SCORES hook. python3 cmp_scores.py <dir>"""
import glob, os, re, sys
d = sys.argv[1]
paths = sorted(glob.glob(os.path.join(d, "rank*.txt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
R = [[l.split() for l in open(p) if l.strip()] for p in paths]
if len(R) < 2:
    print(f"ranks found: {len(R)} in {d}: NOTHING TO COMPARE"); sys.exit(1)
n = min(len(r) for r in R)
print("ranks", len(R), "steps per rank", [len(r) for r in R], "buffers per rank", sorted(set(int(r[0][2]) for r in R if r)))
bad_fit = bad_all = bad_bs = 0
first = None
for i in range(n):
    bs = {r[i][1] for r in R}; ha = {r[i][3] for r in R}; hf = {r[i][4] for r in R}
    bad_bs += len(bs) > 1; bad_all += len(ha) > 1; bad_fit += len(hf) > 1
    if first is None and (len(ha) > 1 or len(hf) > 1 or len(bs) > 1):
        first = i
bss = sorted(set(int(r[1]) for r in R[0][:n]))
distinct = len(set(r[4] for r in R[0][:n]))
print(f"steps compared {n} (batch sizes seen {bss}; distinct digests on rank 0: {distinct}): differing in the live rows' digest {bad_fit}, "
      f"in the all-buffers digest {bad_all}, in bs {bad_bs}; first differing step {first}")
print("SCORES ACROSS RANKS: " + ("ALL BIT-IDENTICAL" if (bad_fit == 0 and bad_all == 0 and bad_bs == 0 and len(set(len(r) for r in R)) == 1 and n > 0) else "DIFFER (or step counts differ)"))
