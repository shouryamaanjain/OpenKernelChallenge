"""Compare the hidden-state dumps of two rig launches whose prefill passes are cut differently (RIG_DUMP_HIDDEN).

    python hidden_cat_diff.py DIR_A DIR_B [--kinds hs,aux]
The dumps of each launch are concatenated in forward order (hs-0, hs-1, ...), so a launch that ran a prompt in
8,192-row passes lines up with one that ran it in 16,384-row passes. Per pass of side B: rows, whether every row
is bit-identical to side A's, and otherwise the relative L2 error and the first differing row.
"""
import argparse
import glob
import os
import sys

import torch


def load(d, kind):
    paths = sorted(glob.glob(os.path.join(d, f"{kind}-*.pt")), key=lambda p: int(p.rsplit("-", 1)[1][:-3]))
    return [torch.load(p) for p in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--kinds", default="hs,aux")
    args = ap.parse_args()
    ok = True
    for kind in args.kinds.split(","):
        a, b = load(args.a, kind), load(args.b, kind)
        rows_a, rows_b = sum(x.shape[0] for x in a), sum(x.shape[0] for x in b)
        print(f"{kind}: side a {len(a)} dumps / {rows_a} rows ({[x.shape[0] for x in a]}), side b {len(b)} dumps / "
              f"{rows_b} rows ({[x.shape[0] for x in b]})")
        if not a or rows_a != rows_b:
            ok = False
            continue
        whole = torch.cat(a)
        start = 0
        for i, y in enumerate(b):
            x = whole[start:start + y.shape[0]]
            start += y.shape[0]
            same = (x == y).all(dim=-1)
            if bool(same.all()):
                print(f"  {kind}-{i}: {y.shape[0]:6d} rows bit-identical")
                continue
            ok = False
            bad = (~same).nonzero().flatten()
            xd, yd = x.double(), y.double()
            print(f"  {kind}-{i}: {y.shape[0]:6d} rows, {bad.numel()} differ (first {int(bad[0])}, last {int(bad[-1])}), "
                  f"rel L2 {float((xd - yd).norm() / xd.norm().clamp(min=1e-30)):.2e}, finite {bool(torch.isfinite(yd).all())}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
