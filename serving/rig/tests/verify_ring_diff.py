"""Compare two verify-step rings (shim RIG_DUMP_VERIFY): python verify_ring_diff.py A_DIR B_DIR [TOL] [WIDTH]
Rows are the packed aux hidden states of the DFlash verify forwards in order (graph padding rows included), one
slice of WIDTH (default 8192) per tapped layer. Per slice: rows compared, bit-identical rows, and the relative L2
error of the others (median, 99th percentile, largest). Random weights amplify rounding from layer to layer, so
only the FIRST slice that differs is judged: exit 1 if its largest row error is above TOL (default 0.02)."""
import sys

import torch

a = torch.load(sys.argv[1] + "/verify.pt").float()
b = torch.load(sys.argv[2] + "/verify.pt").float()
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
width = int(sys.argv[4]) if len(sys.argv) > 4 else 8192
n = min(a.shape[0], b.shape[0])
a, b = a[:n], b[:n]
verdict = None
for s in range(a.shape[1] // width):
    x, y = a[:, s * width : (s + 1) * width], b[:, s * width : (s + 1) * width]
    err = (x - y).norm(dim=1) / x.norm(dim=1).clamp(min=1e-30)
    same = (x == y).all(dim=1)
    d = err[~same]
    q = lambda p: float(d.quantile(p)) if d.numel() else 0.0
    print(f"slice {s}: rows {n}, identical {int(same.sum())}, differing {int((~same).sum())}: relative error median "
          f"{q(0.5):.1e}, p99 {q(0.99):.1e}, largest {float(err.max()) if n else 0:.1e}; rows over 1e-2: "
          f"{int((err > 1e-2).sum())}, finite {bool(torch.isfinite(y).all())}")
    if verdict is None and d.numel():
        verdict = float(err.max()) <= tol
        print(f"  first differing slice: {'within' if verdict else 'ABOVE'} {tol}")
print("no slice differs" if verdict is None else ("PASS" if verdict else "FAIL"))
sys.exit(0 if n and verdict is not False else 1)
