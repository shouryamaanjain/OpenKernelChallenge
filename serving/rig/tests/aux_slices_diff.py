"""Per-layer view of two launches' aux hidden-state dumps (RIG_DUMP_HIDDEN): where a difference starts.

    python aux_slices_diff.py DIR_A DIR_B [--slices 5] [--min-rows 4096]
An aux dump holds the streams captured at several layers side by side; this prints the relative L2 error and the
worst row of each of its --slices equal column blocks, for dumps of at least --min-rows rows. With random
(real-like) weights a rounding difference grows from layer to layer, so only the first slice that differs tells a
summation-order change (about 1e-3) from a wrong value (rows near 1).
"""
import argparse
import glob
import os

import torch

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--slices", type=int, default=5)
ap.add_argument("--min-rows", type=int, default=4096)
args = ap.parse_args()
for pa in sorted(glob.glob(os.path.join(args.a, "aux-*.pt")), key=lambda p: int(p.split("-")[-1][:-3])):
    pb = os.path.join(args.b, os.path.basename(pa))
    if not os.path.exists(pb):
        print(f"{os.path.basename(pa)}: missing in {args.b}")
        continue
    a, b = torch.load(pa).double(), torch.load(pb).double()
    if a.shape != b.shape or a.shape[0] < args.min_rows:
        continue
    cells = []
    for x, y in zip(a.tensor_split(args.slices, dim=1), b.tensor_split(args.slices, dim=1)):
        per_row = (x - y).norm(dim=-1) / y.norm(dim=-1).clamp(min=1e-30)
        cells.append(f"{float((x - y).norm() / y.norm()):.1e} (worst row {float(per_row.max()):.1e}, rows > 0.05: {int((per_row > 0.05).sum())})")
    print(f"{os.path.basename(pa)} rows {a.shape[0]}: " + " | ".join(cells))
