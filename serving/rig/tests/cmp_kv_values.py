"""Diagnose a cmp_kv.py FAIL on the draft pool: are B's rows A's values at other slots (allocation differs), or other
values? Per pool and layer: B rows whose (K, V) hash occurs anywhere in A's writes of that layer; and for the rows
that differ at their slot, how far along the write they sit.
    python3 cmp_kv_values.py DIR_A DIR_B"""
import collections
import glob
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/tests")
sys.argv, argv = sys.argv[:1], sys.argv
_KEYS = {}


def hashes(rows):
    b = rows.contiguous().view(torch.uint8).reshape(rows.shape[0], -1).numpy().astype(np.uint64)
    if b.shape[1] not in _KEYS:
        rng = np.random.default_rng(b.shape[1])
        _KEYS[b.shape[1]] = rng.integers(1, 2**63, size=(2, b.shape[1]), dtype=np.uint64) | np.uint64(1)
    with np.errstate(over="ignore"):
        return (b @ _KEYS[b.shape[1]].T).astype(np.uint64)


def load(d):
    out = []
    for f in sorted(glob.glob(f"{d}/kv-*.pt")):
        r = torch.load(f)
        n = min(r["loc"].numel(), r["k"].shape[0])
        k = r["k"].reshape(r["k"].shape[0], -1)[:n]
        v = r["v"].reshape(r["v"].shape[0], -1)[:n]
        h = hashes(torch.cat([k, v], dim=1))
        out.append((r["pool"], r["layer"], r["loc"].reshape(-1)[:n].numpy(), h[:, 0] ^ (h[:, 1] << np.uint64(1)), float(k.float().abs().mean())))
    return out


a, b = load(argv[1]), load(argv[2])
for pool in sorted({w[0] for w in a}):
    if "float8" in pool:
        continue
    anyv = collections.defaultdict(set); at = collections.defaultdict(dict)
    for p, layer, loc, h, _ in a:
        if p == pool:
            anyv[layer].update(h.tolist())
            for s, x in zip(loc.tolist(), h.tolist()):
                at[layer].setdefault(s, set()).add(x)
    print(pool)
    shown = 0
    for i, (p, layer, loc, h, mean) in enumerate(b):
        if p != pool:
            continue
        same = np.array([x in at[layer].get(s, ()) for s, x in zip(loc.tolist(), h.tolist())])
        elsewhere = np.array([x in anyv[layer] for x in h.tolist()])
        if not same.all() and shown < 14:
            shown += 1
            bad = np.flatnonzero(~same)
            print(f"  write {i} layer {layer} rows {len(h)} (slots {loc.min()}..{loc.max()}, mean |K| {mean:.3f}): differ at their slot {len(bad)} "
                  f"(positions {bad.min()}..{bad.max()} of the write), of those A has the value at another slot {int(elsewhere[bad].sum())}")
    tot = sum(len(w[3]) for w in b if w[0] == pool)
    print(f"  B rows {tot}")
