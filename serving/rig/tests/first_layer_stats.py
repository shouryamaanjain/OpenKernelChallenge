"""First captured layer of two launches' aux dumps: how many rows are identical, differ by rounding, or are far off.

    python first_layer_stats.py DIR_A DIR_B [--min-rows 4096] [--tol 0.02] [--max-off 0.10 | --min-off 0.90]
On real-like (random) weights a rounding-level change of a layer's attention output flips a top-8 routing tie in a
few percent of the rows (one route replaced: error about 0.4), so "correct up to summation order" shows as a small
share of rows above --tol and a wrong exchange as nearly all of them. --max-off / --min-off turn the share into a
PASS / FAIL.
"""
import argparse
import glob
import os
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--slices", type=int, default=5)
ap.add_argument("--min-rows", type=int, default=4096)
ap.add_argument("--tol", type=float, default=0.02)
ap.add_argument("--max-off", type=float)
ap.add_argument("--min-off", type=float)
args = ap.parse_args()
shares = []
for pa in sorted(glob.glob(os.path.join(args.a, "aux-*.pt")), key=lambda p: int(p.split("-")[-1][:-3])):
    pb = os.path.join(args.b, os.path.basename(pa))
    if not os.path.exists(pb):
        continue
    a, b = torch.load(pa).double(), torch.load(pb).double()
    if a.shape != b.shape or a.shape[0] < args.min_rows:
        continue
    w = a.shape[1] // args.slices
    per_row = (a[:, :w] - b[:, :w]).norm(dim=-1) / a[:, :w].norm(dim=-1).clamp(min=1e-30)
    off = int((per_row > args.tol).sum())
    shares.append(off / a.shape[0])
    small = per_row[per_row <= args.tol]
    print(f"{os.path.basename(pa)} rows {a.shape[0]}: identical {int((per_row == 0).sum())}, rounding-level "
          f"{int(((per_row > 0) & (per_row <= args.tol)).sum())}"
          + (f" (median {float(small.median()):.1e}, max {float(small.max()):.1e})" if small.numel() else "")
          + ", "
          f"far off {off} = {100 * off / a.shape[0]:.1f}% (median {float(per_row[per_row > args.tol].median()) if off else 0:.2f})")
if not shares:
    print("FAIL (no forwards compared)")
    sys.exit(1)
worst, best = max(shares), min(shares)
if args.max_off is not None:
    ok = worst <= args.max_off
    print(("PASS" if ok else "FAIL") + f" (far-off share at most {100 * worst:.1f}%, limit {100 * args.max_off:.0f}%)")
    sys.exit(0 if ok else 1)
if args.min_off is not None:
    ok = best >= args.min_off
    print(("PASS" if ok else "FAIL") + f" (far-off share at least {100 * best:.1f}%, expected at least {100 * args.min_off:.0f}%)")
    sys.exit(0 if ok else 1)
