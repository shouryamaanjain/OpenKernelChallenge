"""Compare the drafter's proposals of two rig runs (RIG_DUMP_DRAFTS): python3 cmp_drafts.py DIR_A DIR_B"""
import sys

import torch

a = torch.load(f"{sys.argv[1]}/drafts.pt")
b = torch.load(f"{sys.argv[2]}/drafts.pt")
n = min(len(a), len(b))
bad = [i for i in range(n) if a[i].shape != b[i].shape or not torch.equal(a[i], b[i])]
print(f"verify steps a/b {len(a)}/{len(b)}; draft tokens compared {sum(x.numel() for x in a[:n])}; steps that differ {len(bad)}"
      + (f" (first at step {bad[0]}: {a[bad[0]].tolist()[:8]} vs {b[bad[0]].tolist()[:8]})" if bad else ""))
print("DRAFTS", "PASS" if not bad and len(a) == len(b) and n > 0 else "FAIL")
