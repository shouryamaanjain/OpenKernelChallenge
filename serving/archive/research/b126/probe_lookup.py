# CPU NumPy re-implementation of _lookup_tile + the index part of _apply_lookup
# (dflash.py in tree-cand26). Checks: every ring access lies in [lo, end] of the
# request; proposals never contain a token outside the request; no modulo by zero;
# key fits int32. Gates (conf / fork) are assumed to pass (worst case for leakage).
import numpy as np
rng = np.random.default_rng(0)
FOREIGN = 10**6
def run(W, TILE, seq, end):
    ring = np.full(W, -1, np.int64)
    # stale content of a previous occupant everywhere
    ring[:] = FOREIGN + rng.integers(0, 50, W)
    for p in range(max(0, end + 1 - W), end + 1):
        ring[p % W] = seq[p]
    lo = max(0, end + 1 - W)
    acc = []
    last = ring[end % W]; acc.append(end)
    best = -1
    for pid in range((W + TILE - 1) // TILE):
        start = lo + 2 + pid * TILE
        if start >= end:
            continue
        i = start + np.arange(TILE)
        m = i < end
        ids = np.where(m, ring[i % W], -1); acc += list(i[m])
        hit = m & (ids == last)
        if not hit.any():
            continue
        depth = np.arange(16)
        sm = end - depth >= lo
        suffix = np.where(sm, ring[(end - depth) % W], -1); acc += list((end - depth)[sm])
        p = i[:, None] - depth[None, :]
        valid = hit[:, None] & (p >= lo)
        ids2 = np.where(valid, ring[p % W], -1); acc += list(p[valid])
        eq = valid & (ids2 == suffix[None, :])
        length = np.where(eq, 16, depth[None, :]).min(1)
        key = np.where(length >= 3, length * W + (i - lo), -1).max()
        best = max(best, int(key))
    out = None
    if best >= 0:
        assert best < 2**31
        match_end = lo + (best & (W - 1))
        period = end - match_end
        assert period >= 1, (end, match_end)
        j = np.arange(8)
        pos = match_end + 1 + j % period
        acc += list(pos)
        out = ring[pos % W][:7]
    acc = np.array(acc)
    assert ((acc >= lo) & (acc <= end)).all(), (lo, end, acc.min(), acc.max())
    if out is not None:
        assert (out < FOREIGN).all()
    return best, out
n_hits = 0
for trial in range(3000):
    W = int(rng.choice([64, 128, 256]))
    TILE = int(rng.choice([16, 32, 128]))
    n = int(rng.integers(2, 3 * W))
    vocab = int(rng.choice([3, 5, 20]))
    seq = rng.integers(0, vocab, n + 1)
    if rng.random() < 0.5:  # inject repeats
        k = int(rng.integers(3, 20)); k = min(k, (n + 1) // 2)
        s = int(rng.integers(0, max(1, n + 1 - 2 * k)))
        seq[n + 1 - k:n + 1] = seq[s:s + k].copy()
    end = n
    b, o = run(W, TILE, seq, end)
    n_hits += o is not None
print("trials 3000, with a proposal:", n_hits, "-> all accesses within [lo, end], no foreign token, period >= 1")
