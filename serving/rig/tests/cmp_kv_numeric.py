"""How far apart are the rows cmp_kv.py reports as differing? Per pool (draft pool only by default): every B write
is matched by (layer, slot) to A's rows and compared numerically.
    python3 cmp_kv_numeric.py DIR_A DIR_B"""
import collections
import glob
import sys

import torch


def load(d):
    out = []
    for f in sorted(glob.glob(f"{d}/kv-*.pt")):
        r = torch.load(f)
        if "float8" in r["pool"]:
            continue
        n = min(r["loc"].numel(), r["k"].shape[0])
        out.append((r["pool"], r["layer"], r["loc"].reshape(-1)[:n], r["k"].reshape(r["k"].shape[0], -1)[:n].float(), r["v"].reshape(r["v"].shape[0], -1)[:n].float()))
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
index = collections.defaultdict(dict)  # (pool, layer) -> slot -> (write, row)
for w, (pool, layer, loc, k, v) in enumerate(a):
    for i, s in enumerate(loc.tolist()):
        index[(pool, layer)][s] = (w, i)
for w, (pool, layer, loc, k, v) in enumerate(b):
    rows = [index[(pool, layer)].get(s) for s in loc.tolist()]
    if any(r is None for r in rows):
        print(f"B write {w} layer {layer} rows {len(rows)}: {sum(r is None for r in rows)} slots A never wrote"); continue
    ka = torch.stack([a[wa][3][ia] for wa, ia in rows]); va = torch.stack([a[wa][4][ia] for wa, ia in rows])
    dk, dv = (k - ka).abs(), (v - va).abs()
    if float(dk.max()) or float(dv.max()):
        print(f"B write {w} layer {layer} rows {len(rows)} (A rows from writes of {sorted({a[wa][3].shape[0] for wa, _ in rows})} rows): "
              f"K differs in {float((dk > 0).float().mean()):.4f} of elements, max |dK| {float(dk.max()):.3e}, mean |K| {float(ka.abs().mean()):.3e}, "
              f"max |dK| / max |K| {float(dk.max() / ka.abs().max()):.2e}; V: {float((dv > 0).float().mean()):.4f}, max |dV| {float(dv.max()):.3e}, mean |V| {float(va.abs().mean()):.3e}")
print("done")
