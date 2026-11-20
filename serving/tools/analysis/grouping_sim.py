"""CPU only: which token order makes the expert kernel's prefill launches cheapest?

    python grouping_sim.py routes_prompt.npy [--tokens 16384] [--launch 1024]
The op sorts a prefill batch by each token's set of local experts and cuts launches of 1024 tokens;
every (launch, expert) pair costs at least one weight stream. Orders compared with the kernel's
schedule costs (W unit: 152/182/208/244 for <=16/32/48/64 tokens, 48 units per expert pass; A path
768 units of 8 for <= 8 tokens):
  position   no sorting
  lowest-id  the op today: bitmask of local experts, lowest expert id most significant
  coldest    most significant bit = the token's local expert with the fewest routes in the batch
  hottest    ... with the most routes
Reported per order: cost per route (busiest rank and mean rank), (launch, expert) pairs per chunk.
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


def wcost(nv):
    return 152 if nv <= 16 else 182 if nv <= 32 else 208 if nv <= 48 else 244


def expert_cost(n):
    if n == 0:
        return 0.0
    if n <= 8:
        return 768 * 8.0
    P = -(-n // 64)
    nv = -(-(-(-n // P)) // 16) * 16
    return P * wcost(nv) * 48.0


def order_by_bits(loc, is_local, prio):
    """prio[e]: bit position (31 = most significant) of local expert e."""
    key = np.zeros(loc.shape[0], dtype=np.uint64)
    rows, cols = np.nonzero(is_local)
    np.bitwise_or.at(key, rows, np.uint64(1) << prio[loc[rows, cols]].astype(np.uint64))
    return np.argsort(-key.astype(np.float64), kind="stable")


names = ("position", "lowest-id", "coldest", "hottest")
cost = {n: [] for n in names}
pairs = {n: [] for n in names}
nroutes = []
rng = np.random.default_rng(0)
for _ in range(args.chunks):
    s = int(rng.integers(0, routes.shape[0] - T))
    win = np.asarray(routes[s : s + T]).astype(np.int64)
    for li in [int(v) for v in args.layers.split(",")]:
        per = {n: [] for n in names}
        ppr = {n: [] for n in names}
        rr = []
        for rk in range(8):
            loc = win[:, li, :] - 32 * rk
            is_local = (loc >= 0) & (loc < 32)
            cnt_all = np.bincount(loc[is_local], minlength=32)
            rank_cold = np.argsort(np.argsort(cnt_all, kind="stable"), kind="stable")  # 0 = coldest
            orders = {
                "position": np.arange(T),
                "lowest-id": order_by_bits(loc, is_local, 31 - np.arange(32)),
                "coldest": order_by_bits(loc, is_local, 31 - rank_cold),
                "hottest": order_by_bits(loc, is_local, rank_cold),
            }
            for n, order in orders.items():
                c = p = 0
                for i in range(0, T, L):
                    l2 = loc[order[i : i + L]]
                    cnt = np.bincount(l2[(l2 >= 0) & (l2 < 32)], minlength=32)
                    c += sum(expert_cost(int(v)) for v in cnt)
                    p += int((cnt > 0).sum())
                per[n].append(c)
                ppr[n].append(p)
            rr.append(int(is_local.sum()))
        b = int(np.argmax(rr))
        nroutes.append((np.mean(rr), rr[b]))
        for n in names:
            cost[n].append((np.mean(per[n]), per[n][b]))
            pairs[n].append((np.mean(ppr[n]), ppr[n][b]))
mr = np.mean([m for m, _ in nroutes])
br = np.mean([x for _, x in nroutes])
print(f"routes per rank: mean {mr:.0f}, busiest {br:.0f}; a full 64-token pass costs {244 * 48 / 64:.0f} units per route")
for n in names:
    cm = np.mean([m for m, _ in cost[n]])
    cb = np.mean([x for _, x in cost[n]])
    print(f"{n:10s} units/route: mean rank {cm / mr:6.1f}  busiest {cb / br:6.1f}   (launch, expert) pairs: mean {np.mean([m for m, _ in pairs[n]]):5.1f}  busiest {np.mean([x for _, x in pairs[n]]):5.1f}")
