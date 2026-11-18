"""Compare two trees' KV writes recorded with RIG_DUMP_KV (rank 0, tests/run_kv_pair.sh).

    python3 cmp_kv.py DIR_A DIR_B
A is the reference tree, B the tree under test. Per pool (class and dtype):
- every write of B must hold, for each (layer, slot), exactly the K and V rows that A wrote there;
- the share of A's rows that B also writes is printed per pool (1.000 for the target pool is required: a tree may
  leave draft context unwritten, never target KV).
A slot written more than once (freed and reused) is matched against any of A's writes to it.
Rows are compared through two 64-bit hashes of their bytes (K and V together), a write at a time.
"""
import collections
import glob
import sys

import numpy as np
import torch

_KEYS = {}


def hashes(rows):
    """Two wrapping 64-bit hashes of every row's bytes, [n, 2] uint64."""
    b = rows.contiguous().view(torch.uint8).reshape(rows.shape[0], -1).numpy().astype(np.uint64)
    if b.shape[1] not in _KEYS:
        rng = np.random.default_rng(b.shape[1])
        _KEYS[b.shape[1]] = rng.integers(1, 2**63, size=(2, b.shape[1]), dtype=np.uint64) | np.uint64(1)
    with np.errstate(over="ignore"):
        return (b @ _KEYS[b.shape[1]].T).astype(np.uint64)


def load(d):
    """{pool: {(layer, slot): {row hash, ...}}} and the row count per pool."""
    rows = collections.defaultdict(lambda: collections.defaultdict(set))
    count = collections.Counter()
    files = sorted(glob.glob(f"{d}/kv-*.pt"))
    for f in files:
        r = torch.load(f)
        n = min(r["loc"].numel(), r["k"].shape[0])  # padded rows carry no slot
        k = r["k"].reshape(r["k"].shape[0], -1)[:n]
        v = r["v"].reshape(r["v"].shape[0], -1)[:n]
        h = hashes(torch.cat([k, v], dim=1)).tolist()
        table = rows[r["pool"]]
        for slot, key in zip(r["loc"].reshape(-1)[:n].tolist(), h):
            table[(r["layer"], slot)].add((key[0], key[1]))
        count[r["pool"]] += n
    return rows, count, len(files)


a, na, fa = load(sys.argv[1])
b, nb, fb = load(sys.argv[2])
print(f"A: {fa} writes {dict(na)}; B: {fb} writes {dict(nb)}")
ok = True
for pool in sorted(set(a) | set(b)):
    bad = missing = checked = 0
    layers = collections.Counter()
    for key, writes in b.get(pool, {}).items():
        ref = a.get(pool, {}).get(key)
        if ref is None:
            missing += len(writes)
            continue
        checked += len(writes)
        layers[key[0]] += len(writes)
        bad += len(writes - ref)
    share = nb.get(pool, 0) / max(na.get(pool, 0), 1)
    target = "float8" in pool
    good = bad == 0 and missing == 0 and (not target or nb.get(pool, 0) == na.get(pool, 0))
    ok &= good
    print(f"{pool}: B rows checked {checked}, differ {bad}, written by B only {missing}; B writes {share:.3f} of A's rows; "
          f"rows per layer {dict(sorted(layers.items()))} -> {'OK' if good else 'FAIL'}")
print("KV PAIR", "PASS" if ok else "FAIL")
