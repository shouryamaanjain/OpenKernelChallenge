#!/usr/bin/env python3
"""Export recorded expert routing of the last 4096 prompt tokens of every turn: int16 [turns*4096, 62, 8].
    python -I /work/serving/rig/real/analysis/export_prompt_routes.py /nvme/records/night1 OUT.npy
Turns with fewer than 4096 recorded prompt-tail rows are skipped, so every 4096-row slab is one turn.
"""
import glob
import os
import sys

import numpy as np
from safetensors import safe_open

parts = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "*", "record.safetensors"))):
    with safe_open(f, framework="np") as d:
        e = d.get_tensor("prompt_tail_experts")
    if e.shape[0] == 4096:
        parts.append(e.astype(np.int16))
a = np.concatenate(parts, 0)
np.save(sys.argv[2], a)
print(a.shape, a.dtype)
