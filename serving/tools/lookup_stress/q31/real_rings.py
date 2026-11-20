#!/usr/bin/env python3
"""b125/q31: rings built from REAL recorded token ids at the judge's lengths (74-86K), for the latency of the union and
the consensus lookup on text (not the synthetic sparse / periodic extremes). Host side, CPU only.
Each row = three other conversations' prompts + one record's prompt + its reply cut at a random point (the anchor).
Writes research/b125/q31/real_rings.npz: rings [draws, 33, W] int32 (row 0 unused), anchors [draws, 32]."""
import os, sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from fresh_report import read_ids  # noqa

RECORDS = "/opt/dlami/nvme/okc/records/fresh1"
W = 131072
recs = []
for conv in sorted(os.listdir(RECORDS)):
    d = os.path.join(RECORDS, conv)
    if not os.path.isdir(d):
        continue
    for turn in sorted(os.listdir(d)):
        r = read_ids(os.path.join(d, turn, "record.safetensors"))
        recs.append((conv, turn, r["prompt_ids"].astype(np.int32), r["output_ids"].astype(np.int32)))
print("records:", [(c, t, len(p), len(o)) for c, t, p, o in recs])
rng = np.random.default_rng(31)
DRAWS = 8
rings = np.zeros((DRAWS, 33, W), dtype=np.int32)
anchors = np.zeros((DRAWS, 32), dtype=np.int64)
stats = []
for d in range(DRAWS):
    for b in range(32):
        k = (d * 32 + b) % len(recs)
        conv, turn, p, o = recs[k]
        others = [i for i, r in enumerate(recs) if r[0] != conv]
        pick = rng.choice(others, size=3, replace=False)
        cut = int(rng.integers(1, len(o) + 1))
        seq = np.concatenate([recs[i][2] for i in pick] + [p, o[:cut]])
        n = len(seq)
        assert n <= W
        rings[d, b + 1, :n] = seq
        anchors[d, b] = n - 1
        last = seq[-1]
        i = np.arange(2, n - 1)
        hit = seq[2:n - 1] == last
        tiles = np.add.reduceat(hit, np.arange(0, len(hit), 128)) > 0
        stats.append((n, hit.mean(), tiles.mean()))
s = np.array(stats)
print(f"rows {len(s)}: length median {int(np.median(s[:, 0]))} (min {int(s[:, 0].min())}, max {int(s[:, 0].max())}); positions equal to the last token: "
      f"mean {s[:, 1].mean():.4f}, median {np.median(s[:, 1]):.4f}, max {s[:, 1].max():.4f}; tiles of 128 with a hit: mean {s[:, 2].mean():.3f}, "
      f"median {np.median(s[:, 2]):.3f}, p90 {np.quantile(s[:, 2], 0.9):.3f}, max {s[:, 2].max():.3f}")
np.savez("/home/ubuntu/okc-work/serving/research/b125/q31/real_rings.npz", rings=rings, anchors=anchors)
