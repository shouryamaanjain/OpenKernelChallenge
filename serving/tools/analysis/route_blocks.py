"""CPU only: from recorded routing, count Marlin blocks and active 16-row tiles per block size.

    python route_blocks.py routes_night1.npy [--block-tokens 8]
For B requests x K consecutive tokens on one EP8 rank and one layer: distinct local experts,
blocks = sum ceil(cnt / bm), active tiles = sum over blocks of ceil(valid rows / 16).
"""
import argparse
import random

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("routes")
ap.add_argument("--block-tokens", default="8,16")
ap.add_argument("--requests", default="1,4,8,16,32")
ap.add_argument("--cases", type=int, default=400)
args = ap.parse_args()
routes = np.load(args.routes).astype(np.int64)
rng = random.Random(0)
for bt in [int(v) for v in args.block_tokens.split(",")]:
    print(f"block tokens {bt}")
    print("req    T | distinct  max | blocks at bm16 bm32 bm48 bm64 | tiles at bm16 bm32 bm48 bm64 | cnt<=16 17-32 33-64 >64")
    for nreq in [int(v) for v in args.requests.split(",")]:
        acc = np.zeros(14)
        for _ in range(args.cases):
            starts = [rng.randrange(0, routes.shape[0] - bt) for _ in range(nreq)]
            li, rk = rng.randrange(1, 61), rng.randrange(8)
            g = np.concatenate([routes[s : s + bt, li, :] for s in starts], 0)
            g = (g - 32 * rk) % 256
            cnt = np.bincount(g[g < 32], minlength=32)
            cnt = cnt[cnt > 0]
            row = [len(cnt), cnt.max() if len(cnt) else 0]
            for bm in (16, 32, 48, 64):
                row.append(np.ceil(cnt / bm).sum())
            for bm in (16, 32, 48, 64):
                full, rem = cnt // bm, cnt % bm
                row.append((full * (bm // 16) + np.ceil(rem / 16)).sum())
            row += [(cnt <= 16).sum(), ((cnt > 16) & (cnt <= 32)).sum(), ((cnt > 32) & (cnt <= 64)).sum(), (cnt > 64).sum()]
            acc += np.array(row, dtype=float)
        a = acc / args.cases
        print(f"{nreq:3d} {nreq * bt:4d} | {a[0]:7.1f} {a[1]:5.1f} |        {a[2]:6.1f} {a[3]:4.1f} {a[4]:4.1f} {a[5]:4.1f} |       {a[6]:6.1f} {a[7]:4.1f} {a[8]:4.1f} {a[9]:4.1f} | {a[10]:6.1f} {a[11]:5.1f} {a[12]:5.1f} {a[13]:4.1f}")
