#!/usr/bin/env python3
"""audit-bar copy of audit-q27/fuzz.py, K27 -> tree-cand31 kernels, emulator with Triton truncating //.
audit-q27: run the REAL kernel bodies of tree-cand27 and tree-cand26 (CPU emulator, lookup_cpu.py) on random
rings and compare against an independent reference written from the U8 <rule> text. CPU only, host numpy.

  cd /home/ubuntu/okc-work/serving && python3 research/b127/audit-q27/fuzz.py [n_batches]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lookup_cpu import Kernels, Tensor  # noqa: E402

ROOT = Path("/home/ubuntu/okc-work/serving")
REL = "python/sglang/kernels/ops/speculative/dflash.py"
K27 = Kernels(ROOT / "research/b125/q31/tree-cand31" / REL)  # audit-bar: q31 kernel bodies (name kept)
K26 = Kernels(ROOT / "research/b119/tree-cand26" / REL)
SLOTS, K = 7, 4
N_MIN, CONF_MAX, CONF_SLOTS, FORK_MIN = 12, 0.7, 3, 5


def T(x):
    return np.array(x).copy().view(Tensor)


# ------------------------------------------------------------------ independent reference (rule text)
def ref_keys(stream, W):
    end = len(stream) - 1
    lo = max(0, end + 1 - W)
    keys = []
    for i in range(lo, end):
        n = 0
        while n < 16 and i - n >= lo and stream[i - n] == stream[end - n]:
            n += 1
        if n >= 3:
            keys.append(n * W + (i - lo))
    if not keys:
        return -1, -1, lo
    k1 = max(keys)
    below = [k for k in keys if k < k1]
    return k1, (max(below) if below else -1), lo


def ref_chain(stream, i):
    end = len(stream) - 1
    obs = stream[i + 1 : end + 1]
    return [obs[j % len(obs)] for j in range(SLOTS)]


def ref_walk_probs(lat):
    """lat [SLOTS, K, K] fp32: greedy walk from parent 0; returns fp32 confidence product of first 3, fp64 p per slot."""
    parent = 0
    conf = np.float32(1.0)
    p64 = []
    for s in range(SLOTS):
        x = lat[s, parent].astype(np.float32)
        peak = x.max()
        pick = int(np.argmax(x == peak))
        if s < CONF_SLOTS:
            conf = np.float32(conf * np.divide(np.float32(1.0), np.sum(np.exp(x - peak)), dtype=np.float32))
        z = x.astype(np.float64)
        p64.append(1.0 / np.sum(np.exp(z - z.max())))
        parent = pick
    return conf, p64


def ref_decide(stream, W, walk, lat, fork_max, fork_agree, fork_split, consensus=True):
    k1, k2, lo = ref_keys(stream, W)
    if k1 < 0:
        return list(walk), k1, k2
    m = k1 // W
    i1 = lo + (k1 % W)
    chain = ref_chain(stream, i1)
    if min(chain) < 0:
        return list(walk), k1, k2
    a = 0
    while a < SLOTS and chain[a] == walk[a]:
        a += 1
    if a == SLOTS:
        return list(walk), k1, k2
    cutoff = fork_max
    if consensus and k2 >= 0 and k2 // W == m:
        chain2 = ref_chain(stream, lo + (k2 % W))
        if min(chain2) >= 0:
            g = 0
            while g < SLOTS and chain2[g] == chain[g]:
                g += 1
            cutoff = fork_agree if g > a else fork_split
    conf, p64 = ref_walk_probs(lat)
    armed = m >= N_MIN and conf < CONF_MAX
    fork = cutoff > 0 and m + a >= FORK_MIN and p64[a] < cutoff
    return (chain if (armed or fork) else list(walk)), k1, k2


# ------------------------------------------------------------------ random cases
def make_stream(rng, W):
    kind = rng.integers(0, 7)
    n = int(rng.integers(4, 3 * W))
    if kind == 0:  # small alphabet, many repeats
        s = rng.integers(0, 4, n).tolist()
    elif kind == 1:  # periodic text
        per = int(rng.integers(1, 9))
        base = rng.integers(0, 50, per).tolist()
        s = (base * (n // per + 2))[:n]
        if rng.random() < 0.5:
            s[int(rng.integers(0, n))] = 77
    elif kind == 2:  # ids < 0 sprinkled
        s = rng.integers(-1, 6, n).tolist()
    elif kind == 3:  # random text with copied spans (ties of same m at several places)
        s = rng.integers(0, 40, n).tolist()
        for _ in range(int(rng.integers(1, 5))):
            L = int(rng.integers(3, 20))
            at = int(rng.integers(0, max(1, len(s) - L)))
            s.extend(s[at : at + L])
    elif kind == 4:  # marker repeated with distinct continuations (agree / split classes)
        mk = rng.integers(100, 120, int(rng.integers(3, 18))).tolist()
        s = []
        for _ in range(int(rng.integers(1, 5))):
            s += rng.integers(0, 30, int(rng.integers(0, 12))).tolist() + mk
            s += rng.integers(200, 203, int(rng.integers(1, 9))).tolist()
        s += mk
    elif kind == 5:  # long stream to force window wrap
        n = int(rng.integers(W + 1, 3 * W))
        s = rng.integers(0, 6, n).tolist()
    else:  # tiny
        s = rng.integers(0, 3, int(rng.integers(1, 8))).tolist()
    return s


def batch(rng, W, bs):
    streams = [make_stream(rng, W) for _ in range(bs)]
    rows = np.array([*range(bs, 0, -1), 0], dtype=np.int64)  # padding lane row 0 last
    rings = np.full((bs + 1, W), 53, dtype=np.int32)
    rings[0] = rng.integers(0, 3, W)  # row 0 = scratch with repeats; must never be touched
    for r, s in enumerate(streams, 1):
        start = max(0, len(s) - W)
        rings[r, np.arange(start, len(s)) % W] = s[start:]
    ends = np.array([len(streams[r - 1]) - 1 if r else W - 1 for r in rows], dtype=np.int64)
    pos = np.full((bs + 1, SLOTS + 1), 9999, dtype=np.int64)
    pos[:, 0] = ends
    walk = rng.integers(300, 330, (bs + 1, SLOTS)).astype(np.int64)
    lat = rng.normal(0, rng.choice([0.5, 2.0, 6.0]), (bs + 1, SLOTS, K, K)).astype(np.float32)
    # walk agreement prefix with the first chain
    for b, r in enumerate(rows[:-1]):
        s = streams[r - 1]
        k1, _, lo = ref_keys(s, W)
        if k1 >= 0:
            ch = ref_chain(s, lo + k1 % W)
            a = int(rng.integers(0, SLOTS + 1))
            walk[b, :a] = ch[:a]
    return streams, rows, rings, pos, walk, lat


def run(kern, rings, rows, pos, walk, lat, best_shape, **opt):
    ring, reqs, positions, scores = T(rings), T(rows), T(pos), T(lat)
    best = T(np.full(best_shape, -1, np.int32))
    if len(best_shape) == 2:
        best[:, 0] = [514, 213]  # row 0 stale values must survive
    else:
        best[0] = 514
    out = T(walk)
    tags = np.ones(len(rows), np.uint8)
    tags[-1] = 0
    kern.launches.clear()
    kern.substitute_lookup(ring, reqs, positions[:, 0], best, out, T(tags), scores, **opt)
    assert np.array_equal(np.asarray(ring), rings), "ring modified"
    return np.asarray(out).copy(), np.asarray(best).copy(), list(kern.launches)


def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = np.random.default_rng(20261119)
    cases = mism = id_mism = id0_mism = key_mism = 0
    classes = {"agree": 0, "split": 0, "none": 0}
    subst = 0
    for it in range(nb):
        W = int(rng.choice([64, 128, 256]))
        bs = int(rng.integers(1, 40))
        streams, rows, rings, pos, walk, lat = batch(rng, W, bs)
        # 1) the two searches alone vs reference keys
        ring, reqs, positions = T(rings), T(rows), T(pos)
        best = T(np.full((2, bs + 1), -1, np.int32))
        grid = (bs + 1, (W + 127) // 128)
        anchors = positions[:, 0]
        from lookup_cpu import Launch

        Launch(K27, "_lookup_tile")[grid](ring, reqs, anchors, best, anchors.stride(0), W, 128)
        Launch(K27, "_lookup_tile")[grid](ring, reqs, anchors, best[1], anchors.stride(0), W, 128, best)
        for b, r in enumerate(rows[:-1]):
            k1, k2, _ = ref_keys(streams[r - 1], W)
            if (best[0, r], best[1, r]) != (k1, k2):
                key_mism += 1
                print("KEY MISMATCH", W, streams[r - 1][-40:], (best[0, r], best[1, r]), (k1, k2))
        assert best[0, 0] == -1 and best[1, 0] == -1
        # 2) full wrapper, consensus constants, vs reference
        o27, b27, l27 = run(K27, rings, rows, pos, walk, lat, (2, bs + 1))
        assert l27 == ["_lookup_tile", "_lookup_tile", "_apply_lookup"], l27
        assert (b27[:, 1:] == -1).all() and list(b27[:, 0]) == [514, 213], b27
        for b, r in enumerate(rows[:-1]):
            want, k1, k2 = ref_decide(streams[r - 1], W, walk[b], lat[b], 0.95, 0.999, 0.5)
            cases += 1
            if list(o27[b]) != list(want):
                mism += 1
                print("DECISION MISMATCH", W, streams[r - 1][-30:], o27[b], want)
            if list(o27[b]) != list(walk[b]):
                subst += 1
            m = k1 // W if k1 >= 0 else 0
            if k1 >= 0 and k2 >= 0 and k2 // W == m:
                s = streams[r - 1]
                lo = max(0, len(s) - W)
                c1, c2 = ref_chain(s, lo + k1 % W), ref_chain(s, lo + k2 % W)
                if min(c2) >= 0 and min(c1) >= 0:
                    a = 0
                    while a < SLOTS and c1[a] == walk[b][a]:
                        a += 1
                    g = 0
                    while g < SLOTS and c1[g] == c2[g]:
                        g += 1
                    classes["agree" if g > a else "split"] += 1
                else:
                    classes["none"] += 1
            else:
                classes["none"] += 1
        assert list(o27[-1]) == list(walk[-1]), "padding lane changed"
        # 3) identity: equal constants == cand26 bit for bit, one search, best[1] never read
        for fm in (0.95, 0.5, 0.0):
            oi, bi, li = run(K27, rings, rows, pos, walk, lat, (2, bs + 1), fork_max=fm, fork_agree=fm, fork_split=fm)
            o6, b6, l6 = run(K26, rings, rows, pos, walk, lat, (bs + 1,), fork_max=fm)
            assert li == ["_lookup_tile", "_apply_lookup"], li
            if not np.array_equal(oi, o6):
                (id_mism if fm else id0_mism)
                if fm:
                    id_mism += 1
                else:
                    id0_mism += 1
                print("IDENTITY MISMATCH fm", fm)
        # 4) 1-D best fallback path (torch.full_like) gives the same proposals as the 2-D path
        o1, b1, l1 = run(K27, rings, rows, pos, walk, lat, (bs + 1,))
        assert np.array_equal(o1, o27) and (b1[1:] == -1).all() and b1[0] == 514
        # 5) mixed constants: fork_max 0 with consensus on, armed off
        om, _, _ = run(K27, rings, rows, pos, walk, lat, (2, bs + 1), fork_max=0.0, n_min=17)
        for b, r in enumerate(rows[:-1]):
            k1, k2, lo = ref_keys(streams[r - 1], W)
            want = walk[b]
            if k1 >= 0:
                saved = globals()["N_MIN"]
                globals()["N_MIN"] = 17
                want, _, _ = ref_decide(streams[r - 1], W, walk[b], lat[b], 0.0, 0.999, 0.5)
                globals()["N_MIN"] = saved
            if list(om[b]) != list(want):
                mism += 1
                print("MIXED MISMATCH", streams[r - 1][-30:], om[b], want)
    print(
        f"batches={nb} rows={cases} substituted={subst} classes={classes} key_mismatch={key_mism} "
        f"decision_mismatch={mism} identity(0.95/0.5)_mismatch={id_mism} identity(0)_mismatch={id0_mism}"
    )


if __name__ == "__main__":
    main()
