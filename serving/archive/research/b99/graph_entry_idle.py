#!/usr/bin/env python3
"""GPU idle right before each decode graph replay's first node (graph entry latency), and what ran last before it."""
import collections, statistics, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import census
ops = census.load(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
graphs = census.group_graphs(ops)
tg = collections.Counter(g["gid"] for g in graphs if g["attn"] >= 2).most_common(1)[0][0]
dg = collections.Counter(graphs[i - 1]["gid"] for i, g in enumerate(graphs) if g["gid"] == tg and i > 0).most_common(1)[0][0]
import bisect
S = [o["s"] for o in ops]
res = collections.defaultdict(list)
for g in graphs:
    if g["gid"] not in (tg, dg):
        continue
    s = g["s"]
    i = bisect.bisect_left(S, s)
    cand = [o for o in ops[max(0, i - 60):i] if o["e"] <= s]
    prev = max(cand, key=lambda o: o["e"], default=None)
    if prev is None:
        continue
    res["target" if g["gid"] == tg else "draft"].append(((s - prev["e"]) / 1e3, census.short(prev["n"], 40), prev["st"]))
for k, v in res.items():
    idl = sorted(x[0] for x in v)
    last = collections.Counter((x[1], x[2]) for x in v).most_common(3)
    print(f"{k} graph entry: n={len(v)} idle p10 {idl[len(idl)//10]:.1f} p50 {idl[len(idl)//2]:.1f} p90 {idl[9*len(idl)//10]:.1f} us; last op before: {last}")
