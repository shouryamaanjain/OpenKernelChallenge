#!/usr/bin/env python3
"""How many distinct experts per layer does one decode step need if N conversations decode in
lockstep (one token each)? From recorded turns; CPU only.
    python -I /work/serving/rig/real/analysis/union_stats.py /nvme/records/night1
"""
import glob
import os
import random
import sys

import numpy as np
from safetensors import safe_open

root = sys.argv[1]
by_conv = {}
for f in sorted(glob.glob(os.path.join(root, "*", "*", "record.safetensors"))):
    conv = f.split(os.sep)[-3]
    with safe_open(f, framework="np") as d:
        by_conv.setdefault(conv, []).append(d.get_tensor("gen_experts").astype(np.int32))
convs = sorted(by_conv)
print("conversations:", len(convs), "turns:", sum(len(v) for v in by_conv.values()))
rng = random.Random(0)
FP4 = 24.4e6 * 60 / 1e9   # GB per distinct expert-per-layer averaged over the 60 NVFP4 layers
BF16 = 100.7e6 * 2 / 1e9  # same for the 2 BF16 layers
for n in (1, 2, 4, 8):
    if n > len(convs):
        break
    fp4, bf16 = [], []
    for _ in range(300):
        toks = []
        for c in rng.sample(convs, n):
            t = rng.choice(by_conv[c])
            toks.append(t[rng.randrange(t.shape[0])])
        x = np.stack(toks)  # [n, 62, 8]
        d = [len(np.unique(x[:, layer, :])) for layer in range(62)]
        fp4.append(np.mean(d[1:61]))
        bf16.append(np.mean([d[0], d[61]]))
    u, ub = float(np.mean(fp4)), float(np.mean(bf16))
    gb = u * FP4 + ub * BF16
    print(f"N={n}: distinct experts per layer {u:5.1f} (BF16 layers {ub:5.1f}) -> {gb:5.1f} GB of expert bytes per step, "
          f"{gb / n:5.1f} GB per token ({gb / n / (8 * FP4 + 8 * BF16):.2f}x of single)")
