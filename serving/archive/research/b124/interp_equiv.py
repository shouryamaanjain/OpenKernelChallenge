"""b124 audit probe (CPU only, Triton interpreter): PL9q25 with fork_max=0 vs PL9q23 bit for bit,
and PL9q25 default vs a float64 numpy reference of (armed OR fork). Run inside okc-serve with
TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python3 -I research/b124/interp_equiv.py
"""
import importlib.util
import sys

import numpy as np
import torch

ROOT = "/work/serving/research/b119"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


q23 = load("dflash_q23", f"{ROOT}/tree-cand23/python/sglang/kernels/ops/speculative/dflash.py")
q25 = load("dflash_q25", f"{ROOT}/tree-cand25/python/sglang/kernels/ops/speculative/dflash.py")

SLOTS, K, WIDTH = 7, 16, 64


def walk_p(scores):
    bs = scores.shape[0]
    res = np.empty((bs, SLOTS))
    ar = np.arange(bs)
    prev = np.zeros(bs, dtype=int)
    with np.errstate(invalid="ignore", over="ignore"):
        for s in range(SLOTS):
            z = scores[ar, s, prev].astype(np.float64)
            prev = z.argmax(1)
            w = np.exp(z - z.max(1, keepdims=True))
            res[:, s] = w[ar, prev] / w.sum(1)
    return res


def make(rng, bs):
    vocab = int(rng.integers(2, 6))
    ring = np.full((bs + 1, WIDTH), -1, dtype=np.int32)
    rows = rng.permutation(np.arange(1, bs + 1)).astype(np.int64)
    rows[rng.random(bs) < 0.15] = 0  # padding lanes
    ends = rng.integers(6, WIDTH - 1, size=bs)
    for b in range(bs):
        if rows[b]:
            ring[rows[b], : ends[b] + 1] = rng.integers(0, vocab, size=ends[b] + 1)
            if rng.random() < 0.1:
                ring[rows[b], rng.integers(0, ends[b])] = -1
    scale = rng.choice([0.3, 1.0, 3.0, 8.0], size=(bs, 1, 1, 1))
    scores = (rng.normal(0, 1, (bs, SLOTS, K, K)) * scale).astype(np.float32)
    return ring, rows, ends, scores, vocab


def run(mod, ring, rows, ends, walk, scores, tags, **kw):
    out = torch.from_numpy(walk.copy())
    best = torch.full((len(ring),), -1, dtype=torch.int32)
    mod.substitute_lookup(
        torch.from_numpy(ring), torch.from_numpy(rows), torch.from_numpy(ends),
        best, out, torch.from_numpy(tags), torch.from_numpy(scores), **kw)
    return out.numpy(), best.numpy()


def main(trials):
    rng = np.random.default_rng(124)
    n_sub23 = n_sub25 = n_fork_only = n_rows = mism_eq = mism_ref = 0
    for t in range(trials):
        bs = int(rng.integers(1, 12))
        ring, rows, ends, scores, vocab = make(rng, bs)
        tags = np.ones(bs, dtype=np.uint8)
        if rng.random() < 0.1:
            tags[rng.integers(0, bs)] = 2
        # chain per row: read it with q25 forced (n_min=3, conf off, fork off).
        probe = np.full((bs, SLOTS), -7, dtype=np.int64)
        chain, keys = run(q25, ring, rows, ends, probe, scores, np.ones(bs, dtype=np.uint8),
                          n_min=3, conf_max=1.0, fork_max=0.0)
        # keys after the call are reset; recompute m by a second q23 run is not needed: derive from a key probe
        walk = rng.integers(10, 20, size=(bs, SLOTS)).astype(np.int64)
        for b in range(bs):
            a = int(rng.integers(0, SLOTS + 1))
            if (chain[b] >= 0).all() and chain[b, 0] != -7:
                walk[b, :a] = chain[b, :a]
        n_min = int(rng.choice([3, 5, 12]))
        conf = float(rng.choice([0.3, 0.7, 0.95, 1.0]))
        o23, b23 = run(q23, ring, rows, ends, walk, scores, tags, n_min=n_min, conf_max=conf)
        o25z, b25z = run(q25, ring, rows, ends, walk, scores, tags, n_min=n_min, conf_max=conf, fork_max=0.0)
        if not (np.array_equal(o23, o25z) and np.array_equal(b23, b25z)):
            mism_eq += 1
            print("EQUIV MISMATCH trial", t, o23, o25z)
        fmin = int(rng.choice([3, 5, 9]))
        fmax = float(rng.choice([0.5, 0.95, 0.99]))
        o25, b25 = run(q25, ring, rows, ends, walk, scores, tags, n_min=n_min, conf_max=conf,
                       fork_min=fmin, fork_max=fmax)
        # numpy reference of the union using m recovered from a dedicated key run
        m = np.zeros(bs, dtype=int)
        bestk = torch.full((len(ring),), -1, dtype=torch.int32)
        q25._lookup_tile[(bs, 1)](torch.from_numpy(ring), torch.from_numpy(rows), torch.from_numpy(ends),
                                  bestk, 1, WIDTH, 128)
        kk = bestk.numpy()[rows]
        m = np.where((rows != 0) & (kk >= 0), kk // WIDTH, 0)
        p = walk_p(scores)
        a = (chain == walk).cumprod(1).sum(1)
        valid = (rows != 0) & (m >= 3) & (chain >= 0).all(1) & (a < SLOTS) & (chain[:, 0] != -7)
        valid &= not (tags[rows != 0] != 1).any()
        armed = (m >= n_min) & ((conf >= 1) | (p[:, :3].prod(1) < conf))
        pf = p[np.arange(bs), np.minimum(a, SLOTS - 1)]
        fork = (m + a >= fmin) & (pf < fmax)
        ref = np.where((valid & (armed | fork))[:, None], chain, walk)
        if not np.array_equal(ref, o25):
            mism_ref += 1
            bad = np.nonzero((ref != o25).any(1))[0]
            print("REF MISMATCH trial", t, "rows", bad, "m", m[bad], "a", a[bad], "pf", pf[bad], "armed", armed[bad])
        assert (b25 == -1).all() and (b23 == -1).all()
        n_rows += int(((rows != 0)).sum())
        n_sub23 += int((o23 != walk).any(1).sum())
        n_sub25 += int((o25 != walk).any(1).sum())
        n_fork_only += int(((o25 != walk).any(1) & ~(o23 != walk).any(1)).sum())
    print(f"trials {trials} rows {n_rows} subs q23 {n_sub23} q25 {n_sub25} fork-only {n_fork_only} "
          f"equiv-mismatch {mism_eq} ref-mismatch {mism_ref}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
