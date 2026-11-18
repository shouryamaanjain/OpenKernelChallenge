#!/usr/bin/env python3
"""Real expert-routing statistics from recorded turns, as one EP8 rank would see them.

Run in the okc-real container (CPU only):
    python -I /work/serving/rig/real/analysis/routing_stats.py /nvme/records [--runs night1,oh24k]
Builds synthetic verify batches of B requests x 8 consecutive generated tokens (each request's
block taken from a different recorded turn/position) and reports, averaged over layers, ranks
and batches: routes and distinct experts per rank, the largest per-expert route count, the share
of local routes that sit on experts with more routes than one Marlin block, and the number of
Marlin blocks per rank for each block size.
"""
import argparse
import glob
import math
import os
import random

import numpy as np
from safetensors import safe_open

RANKS, LOCAL = 8, 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--runs", default="")
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    files = sorted(glob.glob(os.path.join(args.root, "*", "*", "*", "record.safetensors")))
    if args.runs:
        keep = set(args.runs.split(","))
        files = [f for f in files if f.split(os.sep)[-4] in keep]
    turns = []
    for f in files:
        with safe_open(f, framework="np") as d:  # the bf16 hidden states cannot load as numpy
            ex = d.get_tensor("gen_experts")  # [n, 62, 8]
        if ex.shape[0] >= 16:
            turns.append(ex.astype(np.int32))
    print(f"turns with routing: {len(turns)}  generated tokens: {sum(t.shape[0] for t in turns)}")
    layers = turns[0].shape[1]
    for B in (1, 4, 16, 32):
        T = 8 * B
        acc = {k: [] for k in ("routes", "distinct", "maxper", "share_gt8", "share_gt16",
                               "b8", "b16", "b32", "b48", "b64")}
        for _ in range(args.batches):
            blocks = []
            for _ in range(B):
                t = rng.choice(turns)
                s = rng.randrange(0, t.shape[0] - 8)
                blocks.append(t[s : s + 8])
            batch = np.concatenate(blocks, 0)  # [T, layers, 8]
            for layer in range(1, layers - 1):  # NVFP4 layers (0 and 61 are BF16)
                ids = batch[:, layer, :].reshape(-1)
                for r in range(RANKS):
                    loc = ids[(ids >= r * LOCAL) & (ids < (r + 1) * LOCAL)] - r * LOCAL
                    cnt = np.bincount(loc, minlength=LOCAL)
                    n = int(cnt.sum())
                    acc["routes"].append(n)
                    acc["distinct"].append(int((cnt > 0).sum()))
                    acc["maxper"].append(int(cnt.max()))
                    acc["share_gt8"].append(cnt[cnt > 8].sum() / max(n, 1))
                    acc["share_gt16"].append(cnt[cnt > 16].sum() / max(n, 1))
                    for bm in (8, 16, 32, 48, 64):
                        acc[f"b{bm}"].append(int(np.ceil(cnt / bm).sum()))
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        p95 = float(np.percentile(acc["maxper"], 95))
        stock_bm = next((bm for bm in (8, 16, 32, 48, 64) if T * 8 / LOCAL / bm < 0.9), 64)
        mu = T * 8 / 256
        new_bm = 8 if mu < 1 else next((bm for bm in (16, 32, 48, 64) if mu / bm < 0.9), 64)
        print(f"B={B:2d} T={T:3d} | routes/rank {m['routes']:6.1f} distinct experts/rank {m['distinct']:5.1f} "
              f"| max routes on one expert mean {m['maxper']:5.1f} p95 {p95:5.1f} "
              f"| routes on experts with >8: {m['share_gt8']:5.1%}  >16: {m['share_gt16']:5.1%} "
              f"| blocks/rank bm8 {m['b8']:5.1f} bm16 {m['b16']:5.1f} bm32 {m['b32']:5.1f} bm48 {m['b48']:5.1f} "
              f"bm64 {m['b64']:5.1f} | stock picks {stock_bm}, patch picks {new_bm}")


if __name__ == "__main__":
    main()
