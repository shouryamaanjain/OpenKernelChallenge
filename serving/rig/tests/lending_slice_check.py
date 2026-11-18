"""Lending on vs off on the SAME tree and real-like weights: the first captured layer of every large forward.

    python lending_slice_check.py DIR_OFF DIR_ON [--expect wrong]
The first aux slice is the stream after layer 0, whose routing is the same in both launches (it is computed before
the layer's experts). So lending may change a row only by the bf16 rounding of regrouped partial sums: every row's
relative error must stay below --tol (0.02; rounding is below 0.01 on this model), and rows without a lent route are
bit-identical. With --expect wrong (negative control: the borrower pulls the wrong expert) the check passes only if
many rows are far off.
"""
import argparse
import glob
import os
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("off")
ap.add_argument("on")
ap.add_argument("--slices", type=int, default=5)
ap.add_argument("--min-rows", type=int, default=8192)
ap.add_argument("--tol", type=float, default=0.02)
ap.add_argument("--expect", default="rounding", choices=("rounding", "wrong"))
args = ap.parse_args()
seen = bad_total = 0
for pa in sorted(glob.glob(os.path.join(args.off, "aux-*.pt")), key=lambda p: int(p.split("-")[-1][:-3])):
    pb = os.path.join(args.on, os.path.basename(pa))
    if not os.path.exists(pb):
        continue
    a, b = torch.load(pa).double(), torch.load(pb).double()
    if a.shape != b.shape or a.shape[0] < args.min_rows:
        continue
    w = a.shape[1] // args.slices
    per_row = (a[:, :w] - b[:, :w]).norm(dim=-1) / a[:, :w].norm(dim=-1).clamp(min=1e-30)
    bad = int((per_row > args.tol).sum())
    seen += 1
    bad_total += bad
    print(f"{os.path.basename(pa)} rows {a.shape[0]}: identical {int((per_row == 0).sum())}, rounding-level "
          f"{int(((per_row > 0) & (per_row <= args.tol)).sum())} (max {float(per_row[per_row <= args.tol].max()):.1e}), "
          f"above {args.tol}: {bad} (max {float(per_row.max()):.1e})")
ok = seen > 0 and ((bad_total == 0) if args.expect == "rounding" else (bad_total > 100 * seen))
print(("PASS" if ok else "FAIL") + f" (expected {args.expect}; {seen} forwards)")
sys.exit(0 if ok else 1)
