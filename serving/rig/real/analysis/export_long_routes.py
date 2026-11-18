#!/usr/bin/env python3
"""Export the recorded expert routing of whole prompts (routes_long.py runs): int16 [tokens, 62, 8]
plus the prompt boundaries.
    python -I /work/serving/rig/real/analysis/export_long_routes.py /nvme/records/place1 OUT.npy
Writes OUT.npy (all prompts concatenated) and OUT.bounds.npy (int64 [prompts + 1] row offsets), so a
consumer can cut windows that never straddle two prompts.
"""
import glob
import os
import sys

import numpy as np
from safetensors import safe_open

parts, bounds = [], [0]
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "*", "record.safetensors"))):
    with safe_open(f, framework="np") as d:
        e = d.get_tensor("prompt_tail_experts")
    if (e < 0).any():
        print("skipped (unfilled rows):", f)
        continue
    parts.append(e.astype(np.int16))
    bounds.append(bounds[-1] + e.shape[0])
    print(os.path.relpath(f, sys.argv[1]), e.shape)
a = np.concatenate(parts, 0)
np.save(sys.argv[2], a)
np.save(os.path.splitext(sys.argv[2])[0] + ".bounds.npy", np.asarray(bounds, dtype=np.int64))
print(a.shape, a.dtype, len(parts), "prompts")
