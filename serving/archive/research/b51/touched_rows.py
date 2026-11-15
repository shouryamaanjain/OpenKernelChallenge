"""Batch 51 job 3 (a): how many ranks a token's routes touch (CPU only, recorded routing).

    nice -n 19 python3 -I research/b51/touched_rows.py

For every token and layer (layers 1..60 of routes_long_place1 + routes_long_gen1 + routes_prompt_night1, expert e on
rank e // 32): D = the set of ranks among its 8 experts. A row-sparse dispatch sends a row only to the ranks in D
other than its owner, and a row-sparse combine returns only those partials, so the bytes relative to today's full
all-gather / reduce-scatter (7 sends per row) are (7/8) E|D| / 7 = E|D| / 8 (owner independent of routing).
"""
import pathlib

import numpy as np

DATA = pathlib.Path(__file__).resolve().parents[2] / "rig" / "real" / "analysis"


def main():
    for name in ("routes_long_place1", "routes_long_gen1", "routes_prompt_night1"):
        routes = np.load(DATA / f"{name}.npy", mmap_mode="r")
        n = routes.shape[0]
        idx = np.random.default_rng(0).choice(n, size=min(n, 200_000), replace=False)
        idx.sort()
        blk = np.asarray(routes[idx, 1:61, :]).astype(np.int64) // 32  # [T, 60, 8] ranks
        onehot = np.zeros((blk.shape[0], blk.shape[1], 8), dtype=bool)
        for k in range(8):
            np.put_along_axis(onehot, blk[:, :, k:k + 1], True, axis=2)
        d = onehot.sum(axis=2)  # distinct ranks per token-layer
        hist = np.bincount(d.reshape(-1), minlength=9)[1:9] / d.size
        per_layer = d.mean(axis=0)
        print(f"{name}: {blk.shape[0]} tokens x 60 layers; E|D| = {d.mean():.2f} of 8 "
              f"(uniform routing would give {8 * (1 - (7 / 8) ** 8):.2f}); bytes vs full gather {d.mean() / 8:.1%}")
        print("   P(|D| = 1..8):", " ".join(f"{h:.3f}" for h in hist))
        print(f"   per-layer E|D|: min {per_layer.min():.2f} (layer {1 + per_layer.argmin()}), "
              f"max {per_layer.max():.2f} (layer {1 + per_layer.argmax()})")


if __name__ == "__main__":
    main()
