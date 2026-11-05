"""Factorial read of tonight's scored runs: per-shape log speedups fitted as base + component effects (least squares).
Runs: v296s (base) and the Nov 3 23:00 combos of RWARM (W), MS1X4 (W) and the D1K variant (PERM1 / per-E RTE).
usage: python tools/runfactor.py   (reads profiles/sub_<v>.<job>.txt of every finished run)"""
import glob, math, os, re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# tag: (RWARM, MS1X4, D1K PERM1, D1K RTE)
RUNS = {"v296": (0, 0, 0, 0), "v300a": (0, 1, 0, 0), "v312": (1, 0, 1, 0), "v311": (1, 1, 1, 0), "v307": (1, 1, 0, 0),
        "v313": (1, 0, 0, 0), "v302": (0, 0, 1, 0), "v314": (1, 0, 0, 1), "v315": (1, 1, 0, 1), "v316": (0, 0, 0, 1)}
NAMES = ["rwarm", "ms1x4", "perm1", "rte"]
SHAPES = ["decode 1", "decode 16", "decode 32", "verify 1", "verify 16", "verify 32"]


def read(tag):
    fs = sorted(glob.glob(os.path.join(ROOT, "profiles", f"sub_{tag}.*.txt")), key=os.path.getmtime)
    for f in reversed(fs):
        txt = open(f, errors="replace").read()
        if "passed      true" not in txt:
            continue
        sp = {}
        for sh in SHAPES:
            m = re.search(r"load=" + sh + r" sharding=ep8\s+[\d.]+\s+[\d.]+\s+([\d.]+)x", txt)
            if m:
                sp[sh] = float(m.group(1))
        tot = re.search(r"^speedup\s+([\d.]+)", txt, re.M)
        if len(sp) == len(SHAPES) and tot:
            return sp, float(tot.group(1))
    return None, None


rows = []
for tag, fac in RUNS.items():
    sp, tot = read(tag)
    if sp is None:
        print(f"{tag:6s} (no finished run yet)")
        continue
    rows.append((tag, fac, sp, tot))
    print(f"{tag:6s} {tot:.4f} | " + " ".join(f"{sh.split()[0][0]}{sh.split()[1]} {sp[sh]:.3f}" for sh in SHAPES))
if len(rows) < 3:
    raise SystemExit("too few finished runs")
X = np.array([[1.0] + list(f) for _, f, _, _ in rows])
keep = [0] + [i + 1 for i in range(4) if X[:, i + 1].any() and not X[:, i + 1].all()]
X = X[:, keep]
names = ["base"] + [NAMES[i - 1] for i in keep[1:]]
print(f"\nadditive fit on log speedup ({len(rows)} runs; effects in % of speedup, +-1 s.e.):")
geo = np.zeros(len(names))
for sh in SHAPES + ["GEOMEAN"]:
    y = np.array([math.log(r[3]) if sh == "GEOMEAN" else math.log(r[2][sh]) for r in rows])
    b, res, rk, _ = np.linalg.lstsq(X, y, rcond=None)
    dof = max(len(y) - len(b), 1)
    s2 = float(((y - X @ b) ** 2).sum()) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    print(f"  {sh:10s} base {math.exp(b[0]):.3f} | " + " | ".join(
        f"{n} {100 * (math.exp(b[i]) - 1):+.2f}+-{100 * se[i]:.2f}" for i, n in enumerate(names) if i))
