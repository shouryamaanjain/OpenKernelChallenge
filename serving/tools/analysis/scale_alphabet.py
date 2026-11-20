"""How many distinct FP8 block-scale bytes do the real checkpoint's NVFP4 expert tensors use? (CPU only.)
A 6-bit recoding of the scales (public kernel-track entries: 33 distinct bytes in the judge's test tensors) needs
<= 64 per tensor. Reads the raw bytes through the safetensors header (numpy has no FP8 dtype).
    python3 -I scale_alphabet.py /opt/dlami/nvme/okc/muse
"""
import collections
import glob
import json
import struct
import sys

import numpy as np

files = sorted(glob.glob(sys.argv[1] + "/*.safetensors"))
print(len(files), "shards")
seen, overall, per_tensor, per_expert = 0, collections.Counter(), [], []
for f in files[:: max(1, len(files) // 16)]:
    with open(f, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
        base = 8 + n
        for k, v in header.items():
            if not k.endswith("_weight_scale") or "experts" not in k:
                continue
            start, end = v["data_offsets"]
            if end - start < 1000:
                continue
            fh.seek(base + start)
            t = np.frombuffer(fh.read(end - start), dtype=np.uint8)
            u, c = np.unique(t, return_counts=True)
            per_tensor.append(len(u))
            overall.update(dict(zip(u.tolist(), c.tolist())))
            # per expert: the leading dimension is the expert
            e = v["shape"][0]
            per_expert += [len(np.unique(x)) for x in t.reshape(e, -1)[:: max(1, e // 8)]]
            seen += 1
            if seen <= 3:
                print(k, v["shape"], v["dtype"], "distinct", len(u))
print("tensors sampled", seen, "| distinct per tensor: min", min(per_tensor), "median", sorted(per_tensor)[len(per_tensor) // 2], "max", max(per_tensor),
      "| per expert: min", min(per_expert), "median", sorted(per_expert)[len(per_expert) // 2], "max", max(per_expert))
p = np.array(sorted(overall.values(), reverse=True)) / sum(overall.values())
print("distinct overall", len(overall), "| entropy %.3f bits" % float(-(p * np.log2(p)).sum()),
      "| mass of the top 16 / 32 / 64 values: %.4f %.4f %.4f" % (p[:16].sum(), p[:32].sum(), p[:64].sum()))
