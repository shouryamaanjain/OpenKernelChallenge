#!/usr/bin/env python3
"""Where would each recorded reply have stopped without ignore_eos, and how copy-heavy is the
text before vs after that point? (CPU only)
    python -I /work/serving/rig/real/analysis/eos_stats.py /nvme/records/night1
"""
import glob
import os
import sys

import numpy as np
from safetensors import safe_open

sys.path.insert(0, "/work/serving/rig/traces")
from pld_sim import Index  # noqa: E402

EOS = {200001, 200008}
NS = [16, 12, 8, 5, 3]
first = []
pre = [0, 0]   # [positions with a >=8 match whose next token is predicted right, positions]
post = [0, 0]
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "*", "record.safetensors"))):
    with safe_open(f, framework="np") as d:
        prompt = d.get_tensor("prompt_ids").tolist()
        reply = d.get_tensor("output_ids").tolist()
    e = next((i for i, t in enumerate(reply) if t in EOS), len(reply))
    first.append(e)
    idx = Index(NS)
    for t in prompt:
        idx.append(t)
    idx.append(reply[0])
    for p in range(1, len(reply)):
        n, draft = idx.propose(8)
        bucket = pre if p < e else post
        bucket[1] += 1
        if n and draft and draft[0] == reply[p]:
            bucket[0] += 1
        idx.append(reply[p])
a = np.array(first)
print(f"turns {len(a)}; first EOS-type token at: median {int(np.median(a))}, mean {a.mean():.0f}, "
      f"p25 {int(np.percentile(a, 25))}, p75 {int(np.percentile(a, 75))}; no EOS within 220: {(a >= 220).mean():.0%}")
print(f"share of the 220 forced tokens that come after the first EOS: {1 - a.clip(max=220).sum() / (220 * len(a)):.0%}")
print(f"next token predictable by a >=8-token lookup: before first EOS {pre[0] / max(pre[1], 1):.0%} of {pre[1]} positions, "
      f"after {post[0] / max(post[1], 1):.0%} of {post[1]} positions")
