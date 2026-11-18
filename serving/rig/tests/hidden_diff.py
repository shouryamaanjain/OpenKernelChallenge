"""Compare the hidden-state dumps of two rig launches (RIG_DUMP_HIDDEN, see shim/sitecustomize.py).

    python hidden_diff.py DIR_A DIR_B [--shards 8] [--tol 0.02]
For every hs-<n>.pt / aux-<n>.pt present in both: relative L2 error over all rows and per
token shard (rows split into --shards contiguous blocks, the sequence-parallel layout), plus
the worst single row. Two correct launches of one model differ only by floating-point
summation order; a routing or sharding mistake shows as an error near 1 in some shard.
"""
import argparse
import glob
import os
import sys

import torch


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--tol", type=float, default=0.02)
    args = ap.parse_args()
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.a, "*.pt")))
    ok, seen = True, 0
    for name in names:
        pb = os.path.join(args.b, name)
        if not os.path.exists(pb):
            print(f"{name}: missing in {args.b}")
            ok = False
            continue
        a = torch.load(os.path.join(args.a, name)).double()
        b = torch.load(pb).double()
        if a.shape != b.shape:
            print(f"{name}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
            ok = False
            continue
        seen += 1
        rows = a.shape[0]
        per_row = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-30)
        shard = [rel(x, y) for x, y in zip(a.tensor_split(args.shards), b.tensor_split(args.shards)) if x.numel()]
        total = rel(a, b)
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        ok &= finite and total < args.tol and max(shard) < args.tol
        print(f"{name}: rows {rows:6d} width {a.shape[1]:6d} finite {finite}  rel L2 {total:.2e}  "
              f"worst row {float(per_row.max()):.2e}  per shard " + " ".join(f"{v:.1e}" for v in shard))
    print("PASS" if ok and seen else "FAIL")
    sys.exit(0 if ok and seen else 1)


if __name__ == "__main__":
    main()
