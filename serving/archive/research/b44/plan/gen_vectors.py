"""Batch 44: test vectors (counts -> plan) for the recommended lending rule and for the counts-only variant.

    python3 -I gen_vectors.py
Writes
  vectors_exact_S1H1.npz  recommended: exact moves, re-evaluated busiest, eighths, S = 1, a borrower takes <= 1 expert;
                          inputs counts8 [N, 256, 8] int32 (routes per expert per token eighth) and penalty [N] int32
  vectors_est_S1.npz      the counts-only variant of the first design (moves estimated as c * k / 8, any number of
                          borrowed experts); inputs counts [N, 256] int32
Each file: the inputs, then expert / borrower / k [N, 8] int32 per lending rank (-1 / -1 / 0 when it lends
nothing), loads_after [N, 8] int64 (planned; for the exact rule also the actual loads), and `kind` [N] strings.
Mix (N = 2,000): 1,200 recorded 16K layers, 200 recorded 4,096-row, 200 recorded 8,624-row, 100 recorded with rank 3
emptied, 100 uniform, 60 front-loaded, 40 one-hot (3 shapes), 100 hand-made edge cases (all zero, one expert,
all equal, ties everywhere, the estimate's counterexample); penalties alternate 0 and tokens // 10.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan_ref as P  # noqa: E402
import plan_study as S  # noqa: E402

R, PER, E = 8, 32, 256


def edge_cases(rng):
    out = []
    T = 16384
    out.append(("all_zero", np.zeros((E, 8), np.int64)))
    one = np.zeros((E, 8), np.int64)
    one[5] = T // 8
    out.append(("one_expert", one))
    out.append(("all_equal", np.full((E, 8), T * 8 // (E * 8), np.int64)))
    tie = np.zeros((E, 8), np.int64)
    tie[np.arange(R) * PER] = 100  # one expert per rank, equal: nothing to do
    tie[0] += 100
    tie[PER] += 100  # ranks 0 and 1 tie as busiest
    out.append(("tied_busiest", tie))
    # the estimate's counterexample: expert 0 holds 8,000 routes, all in the first eighth
    cx = np.zeros((E, 8), np.int64)
    cx[0, 0] = 8000
    cx[1:PER, :] = 0
    cx[1, :] = 250  # rank 0: 8,000 + 2,000
    for r in range(1, R):
        cx[r * PER, :] = 5000 // 8 + (1 if r == 7 else 0)
    out.append(("estimate_counterexample", cx))
    while len(out) < 100:
        c8 = np.zeros((E, 8), np.int64)
        hot = rng.integers(0, E, rng.integers(1, 20))
        for e in hot:
            c8[e, rng.integers(0, 8, rng.integers(1, 9))] += rng.integers(1, 4000)
        out.append(("random_sparse", c8))
    return out


def main():
    rng = np.random.default_rng(44)
    items = []
    rec = S.stream(S.CHUNK, S.MIN_TOKENS)
    for _ in range(1200):
        items.append(("recorded_16k", rec[rng.integers(rec.shape[0]), rng.integers(rec.shape[1])]))
    small = S.stream(4096, 4096, every=7, limit=200)
    for _ in range(200):
        items.append(("recorded_4096", small[rng.integers(small.shape[0]), rng.integers(small.shape[1])]))
    last = S.stream(8624, 8624, every=5, limit=200)
    for _ in range(200):
        items.append(("recorded_8624", last[rng.integers(last.shape[0]), rng.integers(last.shape[1])]))
    for _ in range(100):
        c8 = rec[rng.integers(rec.shape[0]), rng.integers(rec.shape[1])].copy()
        c8[3 * PER : 4 * PER] = 0
        items.append(("recorded_rank3_empty", c8))
    for kind, n in (("uniform", 100), ("front_loaded", 60)):
        syn = S.synthetic(kind, rng, n=1)
        for i in range(n):
            items.append((kind, syn[0, i % 60]))
    for kind in ("onehot_rank0", "onehot_spread", "onehot_mixed"):
        syn = S.synthetic(kind, rng, n=1)
        for i in range(14 if kind == "onehot_rank0" else 13):
            items.append((kind, syn[0, i]))
    items += edge_cases(rng)
    assert len(items) == 2000, len(items)

    n = len(items)
    c8s = np.stack([c for _, c in items]).astype(np.int32)
    kinds = np.array([k for k, _ in items])
    pen = np.array([0 if i % 2 == 0 else int(c8s[i].sum()) // 8 // 10 for i in range(n)], np.int32)
    ex = dict(expert=np.zeros((n, R), np.int32), borrower=np.zeros((n, R), np.int32), k=np.zeros((n, R), np.int32),
              loads_after=np.zeros((n, R), np.int64), actual_after=np.zeros((n, R), np.int64))
    es = dict(expert=np.zeros((n, R), np.int32), borrower=np.zeros((n, R), np.int32), k=np.zeros((n, R), np.int32),
              loads_after_x8=np.zeros((n, R), np.int64), actual_after=np.zeros((n, R), np.int64))
    harm_est = []
    for i in range(n):
        c8 = c8s[i].astype(np.int64)
        e, b, k, lg, _ = P.plan(c8.sum(1), S=1, G=8, exact=True, counts8=c8, host_limit=1, penalty=int(pen[i]))
        ex["expert"][i], ex["borrower"][i], ex["k"][i], ex["loads_after"][i] = e[:, 0], b[:, 0], k[:, 0], lg
        ex["actual_after"][i] = P.evaluate(c8, e, b, k, 8)
        e2, b2, k2, lg2, _ = P.plan(c8.sum(1), S=1, G=8)
        es["expert"][i], es["borrower"][i], es["k"][i], es["loads_after_x8"][i] = e2[:, 0], b2[:, 0], k2[:, 0], lg2
        es["actual_after"][i] = P.evaluate(c8, e2, b2, k2, 8)
        before = int(c8.sum(1).reshape(R, PER).sum(1).max())
        if es["actual_after"][i].max() > before:
            harm_est.append((kinds[i], before, int(es["actual_after"][i].max())))
        assert ex["actual_after"][i].max() <= before
        assert ex["actual_after"][i].sum() == c8.sum()  # routes are only moved, never lost
    np.savez_compressed(HERE / "vectors_exact_S1H1.npz", counts8=c8s, penalty=pen, kind=kinds, **ex)
    np.savez_compressed(HERE / "vectors_est_S1.npz", counts=c8s.sum(2).astype(np.int32), kind=kinds, **es)
    lends = (ex["expert"] >= 0).sum(1)
    print(f"{n} vectors; recommended rule: loans per vector mean {lends.mean():.2f}, max {lends.max()}; "
          f"actual busiest never above the start (checked); counts-only variant raised the actual busiest in "
          f"{len(harm_est)} vectors: {harm_est[:5]}")


if __name__ == "__main__":
    main()
