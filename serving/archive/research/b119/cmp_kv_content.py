"""b119: compare two runs' KV writes (RIG_DUMP_KV, rank 0) by CONTENT, ignoring which slot a row went to.

    python3 cmp_kv_content.py DIR_A DIR_B
Lookup changes how many tokens each verify step commits, so the allocator hands later prompts other slots than in
the reference run; rig/tests/cmp_kv.py keys rows by (layer, slot) and would report those as differences. Here every
written row is reduced to (pool, layer, 128-bit hash of its K and V bytes) and the two runs' multisets are compared:
rows B wrote that A never wrote (with multiplicity) must be 0, and the share of A's rows B also wrote is printed.
"""
import collections
import glob
import sys

import numpy as np
import torch

_KEYS = {}


def hashes(rows):
    b = rows.contiguous().view(torch.uint8).reshape(rows.shape[0], -1).numpy().astype(np.uint64)
    if b.shape[1] not in _KEYS:
        rng = np.random.default_rng(b.shape[1])
        _KEYS[b.shape[1]] = rng.integers(1, 2**63, size=(2, b.shape[1]), dtype=np.uint64) | np.uint64(1)
    with np.errstate(over="ignore"):
        return (b @ _KEYS[b.shape[1]].T).astype(np.uint64)


def load(d):
    counts = collections.defaultdict(collections.Counter)
    files = sorted(glob.glob(f"{d}/kv-*.pt"))
    for f in files:
        r = torch.load(f)
        n = min(r["loc"].numel(), r["k"].shape[0])
        k = r["k"].reshape(r["k"].shape[0], -1)[:n]
        v = r["v"].reshape(r["v"].shape[0], -1)[:n]
        for h in hashes(torch.cat([k, v], dim=1)).tolist():
            counts[r["pool"]][(r["layer"], h[0], h[1])] += 1
    return counts, len(files)


a, fa = load(sys.argv[1])
b, fb = load(sys.argv[2])
ok = True
print(f"A: {fa} writes; B: {fb} writes")
for pool in sorted(set(a) | set(b)):
    ca, cb = a.get(pool, collections.Counter()), b.get(pool, collections.Counter())
    extra = sum((cb - ca).values())
    shared = sum((ca & cb).values())
    na, nb = sum(ca.values()), sum(cb.values())
    good = extra == 0
    ok &= good
    print(f"{pool}: A rows {na}, B rows {nb}; B rows A never wrote {extra}; A rows also in B {shared / max(na, 1):.3f} "
          f"-> {'OK' if good else 'DIFFER'}")
print("KV CONTENT", "PASS" if ok else "FAIL")
