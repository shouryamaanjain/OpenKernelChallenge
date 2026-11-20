"""CPU only: expert-kernel cost of a prefill chunk if one weight stream served more tokens.

    python wide_pass_sim.py routes_prompt.npy [--tokens 16384] [--launch 1024]
The kernel streams an expert's weights once per pass of at most WMAXN tokens (64 today). Its
schedule costs on H200 (nvfp4_experts.cuh, WC16..WC64, A unit = 8) fit 121 + 1.92 x tokens per
W unit, i.e. half of a 64-token pass is the weight stream. For 16384-token windows on one EP8
rank, tokens grouped by local experts and cut into launches as the op does, this prints the
total cost for WMAXN = 64 / 128 / 256 (mean rank and busiest rank over layers).
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("routes")
ap.add_argument("--tokens", type=int, default=16384)
ap.add_argument("--launch", type=int, default=1024)
ap.add_argument("--chunks", type=int, default=4)
ap.add_argument("--layers", default="1,9,17,25,33,41,49,57")
args = ap.parse_args()
routes = np.load(args.routes, mmap_mode="r")
T, L = args.tokens, args.launch
layers = [int(v) for v in args.layers.split(",")]
UNITS_PER_EXPERT = 48  # (512 + 256) m-tiles / 16 per W unit


def wcost(nv):
    if nv <= 64:
        return 152 if nv <= 16 else 182 if nv <= 32 else 208 if nv <= 48 else 244
    return 121 + 1.92 * (-(-nv // 16) * 16)


def expert_cost(n, wmax):
    if n == 0:
        return 0.0
    if n <= 8:
        return 768 * 8.0  # A path: one unit per m-tile
    full, rem = divmod(n, wmax)
    c = full * wcost(wmax)
    if rem:
        c += wcost(rem) if rem > 8 else wcost(16)
    return c * UNITS_PER_EXPERT


res = {w: [] for w in (64, 128, 256)}
routes_tot = []
rng = np.random.default_rng(0)
for _ in range(args.chunks):
    s = int(rng.integers(0, routes.shape[0] - T))
    win = np.asarray(routes[s : s + T]).astype(np.int64)
    for li in layers:
        per_rank = {w: [] for w in res}
        nroutes = []
        for rk in range(8):
            loc = win[:, li, :] - 32 * rk
            is_local = (loc >= 0) & (loc < 32)
            key = np.zeros(T, dtype=np.uint64)
            rows, cols = np.nonzero(is_local)
            np.bitwise_or.at(key, rows, np.uint64(1) << (31 - loc[rows, cols]).astype(np.uint64))
            order = np.argsort(-key.astype(np.float64), kind="stable")  # the op sorts the 32-bit mask descending
            cost = {w: 0.0 for w in res}
            for i in range(0, T, L):
                idx = order[i : i + L]
                l2 = loc[idx]
                cnt = np.bincount(l2[(l2 >= 0) & (l2 < 32)], minlength=32)
                for w in res:
                    cost[w] += sum(expert_cost(int(n), w) for n in cnt)
            for w in res:
                per_rank[w].append(cost[w])
            nroutes.append(int(is_local.sum()))
        for w in res:
            res[w].append((np.mean(per_rank[w]), np.max(per_rank[w])))
        routes_tot.append((np.mean(nroutes), np.max(nroutes)))
base_mean = np.mean([m for m, _ in res[64]])
base_max = np.mean([x for _, x in res[64]])
print(f"{args.chunks} windows x {len(layers)} layers; routes per rank: mean {np.mean([m for m, _ in routes_tot]):.0f}, busiest {np.mean([x for _, x in routes_tot]):.0f}")
for w in res:
    m = np.mean([m for m, _ in res[w]])
    x = np.mean([x for _, x in res[w]])
    print(f"WMAXN {w:3d}: mean rank {m / base_mean:.3f}  busiest rank {x / base_max:.3f}  (busiest / mean {x / m:.2f})   cost per route, busiest: {x / np.mean([r for _, r in routes_tot]):.1f} units")
