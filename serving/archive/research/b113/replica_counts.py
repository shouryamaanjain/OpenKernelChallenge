"""b113 (CPU only): busiest-rank distinct experts per decode step with the FINAL tree's plan_replicas and kernel rule,
many windows, and the sensitivity to the table's source rows.

    OMP_NUM_THREADS=1 nice -n 19 python3 research/b113/replica_counts.py
plan_replicas is exec'd from snap-PL9q12's muse_spark_expert_replicas.py (the text between `def _decode_steps` and
`@torch.no_grad()`), so the rule is the tree's, byte for byte.
"""
import re
import sys
from types import SimpleNamespace

import numpy as np

TREE = "/home/ubuntu/okc-work/serving/snap-PL9q12/python/sglang/srt/layers/muse_spark/muse_spark_expert_replicas.py"
A = "/home/ubuntu/okc-work/serving/rig/real/analysis/"
L, G, R = 32, 256, 8

src = open(TREE).read()
body = src[src.index("def _decode_steps"): src.index("@torch.no_grad()")]
ns = {"np": np, "_LOCAL_EXPERTS": 32, "_TIE_SHARES": 840, "_WEIGHT_SCALE": 1 << 20,
      "experts_kernel": SimpleNamespace(MAX_REPLICA_TOKENS=1024)}
exec(compile("from __future__ import annotations\n" + body, TREE, "exec"), ns)
plan_replicas = ns["plan_replicas"]


def dmax_after(win, table):
    touched = np.zeros(G, dtype=bool)
    touched[win.reshape(-1)] = True
    d = touched.reshape(R, L).sum(1)
    n = 0
    for e, h, _ in table:
        o = e // L
        if touched[e] and d[h] + 1 < d[o]:
            d[o] -= 1
            d[h] += 1
            n += 1
    return d.max(), d.mean(), n


def main():
    dec = np.load(A + "routes_night1.npy", mmap_mode="r")
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    rng = np.random.default_rng(7)
    layers = list(range(1, 61, 3))  # 20 layers
    nsteps = 200
    steps = {B: [(rng.integers(0, dec.shape[0] - 8, size=B)[:, None] + np.arange(8)[None, :]).reshape(-1)
                 for _ in range(nsteps)] for B in (1, 4, 16, 32)}
    decl = {li: np.asarray(dec[:, li, :]).astype(np.int64) for li in layers}
    sources = [(0, 16384), (0, 49152), (5, 16384), (11, 49152), (17, 8192)]
    print(f"{len(layers)} layers x {nsteps} steps per load; busiest-rank distinct experts (mean rank in brackets), "
          f"experts moved per step")
    base = {}
    for B in steps:
        v = [np.bincount(np.unique(decl[li][idx]) // L, minlength=R) for li in layers for idx in steps[B]]
        base[B] = (np.mean([x.max() for x in v]), np.mean([x.mean() for x in v]))
    print("K=0: " + " | ".join(f"B={B}: {base[B][0]:.2f} ({base[B][1]:.2f})" for B in steps))
    for conv, n_rows in sources:
        lo, hi = int(bounds[conv]), int(bounds[conv + 1])
        n = min(n_rows, hi - lo)
        s_lo, s_hi = lo + max(0, n - 8192), lo + n
        for K in (1, 2, 3, 4):
            tables = {li: plan_replicas(np.asarray(place[s_lo:s_hi, li]).astype(np.int64), num_ranks=R, rows=K,
                                        step_rows=8) for li in layers}
            out = []
            for B in steps:
                v = [dmax_after(decl[li][idx], tables[li]) for li in layers for idx in steps[B]]
                out.append(f"B={B}: {np.mean([x[0] for x in v]):.2f} (-{base[B][0] - np.mean([x[0] for x in v]):.2f}),"
                           f" {np.mean([x[2] for x in v]):.1f} mv")
            print(f"source conv {conv:2d} rows [{s_lo - lo:5d},{s_hi - lo:5d}) K={K}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
