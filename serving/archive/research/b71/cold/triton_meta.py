"""List the Triton kernels built during the cold ladder's rungs (metadata .json in the cold cache home)."""
import json
import os
import sys

base = sys.argv[1]
for rung in ("c1", "c4"):
    for line in open(f"/work/serving/research/b71/cold/new_{rung}.txt"):
        p = line.strip()
        if "/triton/" not in p or not p.endswith(".json") or "__grp__" in p:
            continue
        d = json.load(open(os.path.join(base, p[2:])))
        keys = sorted(d.keys())
        print(rung, d.get("name"), "warps", d.get("num_warps"), "stages", d.get("num_stages"),
              "| constants", d.get("constants"), "| sig", str(d.get("signature"))[:200],
              "| other", {k: d[k] for k in keys if k in ("divisibility_16", "equal_to_1", "attrs", "specialization")})
