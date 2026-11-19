#!/usr/bin/env python3
"""audit-q27: compare the offline reference research/b127/consensus-ref/consensus.py (lookup: m, i1, chain, has2,
i2, chain2, g) with this audit's rule-text reference (fuzz.py ref_keys / ref_chain, which matched the real kernel
bodies) on random non-negative sequences shorter than the window. CPU only."""
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/consensus-ref")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/audit-q27")
import consensus as C  # noqa: E402

SLOTS = 7
W = 131072


def ref(seq, a):
    s = seq[: a + 1].tolist()
    keys = []
    for i in range(0, a):
        n = 0
        while n < 16 and i - n >= 0 and s[i - n] == s[a - n]:
            n += 1
        if n >= 3:
            keys.append(n * W + i)
    if not keys:
        return None
    k1 = max(keys)
    below = [k for k in keys if k < k1]
    k2 = max(below) if below else -1
    m, i1 = k1 // W, k1 % W

    def chain(i):
        obs = s[i + 1 : a + 1]
        return [obs[j % len(obs)] for j in range(SLOTS)]

    c1 = chain(i1)
    has2 = k2 >= 0 and k2 // W == m
    i2 = k2 % W if has2 else -1
    g = -1
    c2 = None
    if has2:
        c2 = chain(i2)
        g = 0
        while g < SLOTS and c2[g] == c1[g]:
            g += 1
    return m, i1, c1, has2, i2, g


def main():
    rng = np.random.default_rng(5)
    n_cmp = bad = has2n = 0
    for t in range(300):
        kind = t % 4
        L = int(rng.integers(30, 600))
        if kind == 0:
            seq = rng.integers(0, 4, L)
        elif kind == 1:
            per = int(rng.integers(1, 7))
            seq = np.tile(rng.integers(0, 20, per), L // per + 1)[:L]
            seq[rng.integers(0, L, 3)] = 99
        elif kind == 2:
            seq = rng.integers(0, 30, L)
            for _ in range(6):
                n = int(rng.integers(3, 20))
                at = int(rng.integers(0, len(seq) - n))
                seq = np.concatenate([seq, seq[at : at + n], rng.integers(0, 30, int(rng.integers(0, 5)))])
        else:
            mk = rng.integers(100, 110, int(rng.integers(3, 18)))
            parts = []
            for _ in range(5):
                parts += [rng.integers(0, 30, int(rng.integers(0, 6))), mk, rng.integers(200, 203, 8)]
            seq = np.concatenate(parts + [mk])
        seq = seq.astype(np.int64)
        anchors = np.unique(rng.integers(3, len(seq), 12))
        r = C.lookup(seq, anchors)
        for k, a in enumerate(anchors):
            mine = ref(seq, int(a))
            m = int(r["m"][k])
            if mine is None:
                ok = m < 3
            else:
                mm, i1, c1, has2, i2, g = mine
                ok = (
                    m == mm
                    and int(r["i1"][k]) == i1
                    and list(r["chain"][k]) == c1
                    and bool(r["has2"][k]) == has2
                    and (not has2 or (int(r["i2"][k]) == i2 and int(r["g"][k]) == g))
                )
                has2n += has2
            n_cmp += 1
            if not ok:
                bad += 1
                if bad < 5:
                    print("MISMATCH", int(a), seq[max(0, a - 20) : a + 1].tolist(), mine, {x: r[x][k] for x in ("m", "i1", "has2", "i2", "g")})
    print(f"anchors={n_cmp} with_has2={has2n} mismatches={bad}")


if __name__ == "__main__":
    main()
