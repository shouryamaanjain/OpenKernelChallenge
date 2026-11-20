"""CPU only: does a data-free expert-to-rank rule balance better than contiguous blocks?

    python static_placement.py routes_prompt.npy [--tokens 16384]
Busiest rank / mean routes, summed over layers and chunks, for: contiguous blocks (stock, e // 32),
interleaved (e % 8), bit-reversed interleave, and random permutations (mean and best of 50).
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("routes")
ap.add_argument("--tokens", type=int, default=16384)
args = ap.parse_args()
routes = np.load(args.routes, mmap_mode="r")
T = args.tokens
n_chunks = routes.shape[0] // T
nl = routes.shape[1]
counts = np.zeros((n_chunks, nl, 256))
for c in range(n_chunks):
    win = np.asarray(routes[c * T : (c + 1) * T]).astype(np.int64)
    for li in range(nl):
        counts[c, li] = np.bincount(win[:, li, :].ravel(), minlength=256)


def score(rank_of):
    onehot = np.zeros((256, 8))
    onehot[np.arange(256), rank_of] = 1
    load = counts @ onehot  # [chunks, layers, 8]
    return load.max(-1).sum() / load.mean(-1).sum()


e = np.arange(256)
print(f"{n_chunks} chunks of {T} tokens, {nl} layers")
print(f"contiguous e//32      {score(e // 32):.3f}")
print(f"interleaved e%8       {score(e % 8):.3f}")
rev = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)])
print(f"bit-reversed (rev%8)  {score(rev % 8):.3f}")
rng = np.random.default_rng(0)
s = []
for _ in range(50):
    p = rng.permutation(256) // 32
    s.append(score(p))
print(f"random permutations   mean {np.mean(s):.3f}  min {np.min(s):.3f}  max {np.max(s):.3f}")
# How concentrated is popularity by index block?
tot = counts.sum(0)  # [layers, 256]
blk = tot.reshape(nl, 8, 32).sum(-1)
print("layers where the busiest contiguous block exceeds 1.5x mean:", int((blk.max(-1) / blk.mean(-1) > 1.5).sum()), "of", nl)
top = np.argsort(-tot, axis=1)[:, :8]
print("index of the 8 hottest experts, first 6 layers:")
for li in range(1, 7):
    print("  layer", li, sorted(top[li].tolist()))
