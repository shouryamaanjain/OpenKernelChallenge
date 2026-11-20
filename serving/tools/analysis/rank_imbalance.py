"""CPU only: how unevenly are the 8 EP ranks loaded in one MoE layer?

    python rank_imbalance.py routes.npy [--tokens 16384] [--windows 6]
For windows of consecutive tokens, per layer: local routes per rank and the expert-kernel pass
count per rank (64-row passes after grouping 1024-token launches by local experts). The layer
waits for its slowest rank, so max/mean is the cost of the imbalance.
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("routes")
ap.add_argument("--tokens", type=int, default=16384)
ap.add_argument("--windows", type=int, default=6)
args = ap.parse_args()
routes = np.load(args.routes, mmap_mode="r")
rng = np.random.default_rng(0)
T = args.tokens
ratios_r, ratios_p, top = [], [], np.zeros(8)
for _ in range(args.windows):
    s = int(rng.integers(0, routes.shape[0] - T))
    win = np.asarray(routes[s : s + T]).astype(np.int64)  # [T, 62, 8]
    for li in range(1, 61, 3):
        g = win[:, li, :]
        r_routes, r_pass = [], []
        for rk in range(8):
            loc = (g - 32 * rk) % 256
            cnt = np.bincount(loc[loc < 32], minlength=32)
            r_routes.append(cnt.sum())
            r_pass.append(np.ceil(cnt / 64).sum())  # lower bound: grouping makes passes nearly full
        r_routes, r_pass = np.array(r_routes), np.array(r_pass)
        ratios_r.append(r_routes.max() / r_routes.mean())
        ratios_p.append(r_pass.max() / r_pass.mean())
        top[np.argmax(r_routes)] += 1
print(f"tokens {T}: max/mean over ranks  routes: mean {np.mean(ratios_r):.2f} p90 {np.percentile(ratios_r, 90):.2f} max {np.max(ratios_r):.2f} | "
      f"passes: mean {np.mean(ratios_p):.2f} p90 {np.percentile(ratios_p, 90):.2f}")
print("busiest rank histogram:", top.astype(int).tolist())
