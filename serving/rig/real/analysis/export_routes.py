#!/usr/bin/env python3
"""Export recorded per-token expert routing of generated tokens as one int16 array [N, 62, 8].
    python -I /work/serving/rig/real/analysis/export_routes.py /nvme/records/night1 /work/serving/rig/real/analysis/routes_night1.npy
"""
import glob
import os
import sys

import numpy as np
from safetensors import safe_open

parts = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "*", "record.safetensors"))):
    with safe_open(f, framework="np") as d:
        parts.append(d.get_tensor("gen_experts").astype(np.int16))
a = np.concatenate(parts, 0)
np.save(sys.argv[2], a)
print(a.shape, a.dtype, "min", a.min(), "max", a.max())
