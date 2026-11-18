#!/usr/bin/env python3
"""Per target layer: which branch (router chain vs pooler + pre-expert norm) the experts kernel waited for."""
import collections, statistics, sys, bisect
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import census
ops = census.load(sys.argv[1])
graphs = census.group_graphs(ops)
tg = collections.Counter(g["gid"] for g in graphs if g["attn"] >= 2).most_common(1)[0][0]
res = collections.defaultdict(list)
for g in graphs:
    if g["gid"] != tg:
        continue
    tops = census.annotate(g["ops"])
    pro, layers, epi = census.split_layers(tops)
    for li, L in enumerate(layers):
        names = [o["n"] for o in L]
        try:
            b = [i for i, n in enumerate(names) if "norm_residual" in n][0]
            moe = [i for i, n in enumerate(names) if "moe_kernel" in n][0]
            rt = [i for i, n in enumerate(names) if "routing_kernel" in n][0]
            ln = [i for i, n in enumerate(names) if "layer_norm_kernel" in n][0]
        except IndexError:
            continue
        t0 = L[b]["e"]
        res["router chain end"].append((L[rt]["e"] - t0) / 1e3)
        res["pooler+norm end"].append((L[ln]["e"] - t0) / 1e3)
        res["experts start"].append((L[moe]["s"] - t0) / 1e3)
        res["router critical"].append(1.0 if L[rt]["e"] > L[ln]["e"] else 0.0)
for k, v in res.items():
    print(f"{k:20} mean {statistics.fmean(v):7.2f} us  (n={len(v)})")
