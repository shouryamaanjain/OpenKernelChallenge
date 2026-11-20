"""CPU only: how many (launch, expert) weight streams does a prefill chunk need, by token order?

    python prefill_group.py routes_prompt_night1.npy
The expert kernel takes at most 1024 tokens per launch and streams every expert that has a route
in the launch. Position order vs tokens sorted by their local experts (tokens with no local route
dropped), for 16384-token windows on one EP8 rank.
"""
import sys

import numpy as np

routes = np.load(sys.argv[1], mmap_mode="r")
rng = np.random.default_rng(0)
T, L = 16384, 1024
print("layer rank | local routes  tokens with a local route | streams: position  sorted | passes(64 rows): position  sorted | launches: position sorted")
for _ in range(8):
    li, rk = int(rng.integers(1, 61)), int(rng.integers(8))
    s = int(rng.integers(0, routes.shape[0] - T))
    g = (np.asarray(routes[s : s + T, li, :]).astype(np.int64) - 32 * rk) % 256
    local = g < 32
    mask = np.zeros((T, 32), dtype=bool)
    rows, cols = np.nonzero(local)
    mask[rows, g[rows, cols]] = True

    def cost(order):
        streams = passes = 0
        for i in range(0, len(order), L):
            cnt = mask[order[i : i + L]].sum(0)
            streams += int((cnt > 0).sum())
            passes += int(np.ceil(cnt / 64).sum())
        return streams, passes, -(-len(order) // L)

    has = mask.any(1)
    # sort key: the token's local expert set as a bit pattern, lowest expert most significant
    key = (mask[:, ::-1] * (1 << np.arange(32, dtype=np.uint64))).sum(1)
    key = np.array([int(f"{int(k):032b}"[::-1], 2) for k in key], dtype=np.uint64)
    order_sorted = np.argsort(-key.astype(np.float64), kind="stable")
    order_sorted = order_sorted[has[order_sorted]]
    a, b = cost(np.arange(T)), cost(order_sorted)
    print(f"{li:5d} {rk:4d} | {int(mask.sum()):12d} {int(has.sum()):10d}               | {a[0]:8d} {b[0]:8d}           | {a[1]:8d} {b[1]:8d}                 | {a[2]:3d} {b[2]:3d}")
