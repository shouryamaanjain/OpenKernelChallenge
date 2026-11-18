#!/usr/bin/env python3
"""Per-layer census of later-turn prefill clusters (see prefill_dump.py for the clustering).
Layer k = ops from its QKV GEMM (the op before its _qk_rms_norm_fwd_kernel) up to the op before layer k+1's QKV GEMM.
   prefill_layers.py DB CLUSTER [CLUSTER...] [--pid PID] [--split-us 5000]"""
import argparse, collections, statistics, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import census
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("ks", type=int, nargs="+")
ap.add_argument("--split-us", type=float, default=5000); ap.add_argument("--pid", type=int)
ap.add_argument("--anchor", default="_qk_rms_norm_fwd_kernel")
a = ap.parse_args()
ops = census.load(a.db, a.pid)
graphs = census.group_graphs(ops)
win = []
for i, g in enumerate(graphs):
    if g["attn"] >= 2 and i > 0 and graphs[i-1]["attn"] < 2 and len(graphs[i-1]["ops"]) > 60:
        win.append((graphs[i-1]["s"], g["e"]))
rest = [o for o in ops if not any(x <= o["s"] <= y for x, y in win)]
cl, cur, me = [], [], None
for o in rest:
    if me is not None and (o["s"] - me) / 1e3 > a.split_us:
        cl.append(cur); cur = []
    cur.append(o); me = o["e"] if me is None else max(me, o["e"])
cl.append(cur)
per_layer = collections.defaultdict(lambda: collections.defaultdict(list))  # layer -> name -> [dur]
parts = collections.defaultdict(lambda: collections.defaultdict(list))
walls = collections.defaultdict(list)
for k in a.ks:
    c = census.annotate(cl[k])
    anc = [i for i, o in enumerate(c) if a.anchor in o["n"]]
    starts = [i - 1 for i in anc]
    L = len(starts)
    bounds = list(zip(starts, starts[1:] + [None]))
    # the last layer ends at its 2nd boundary (norm_residual) or, unfused, before the final norm: use the moe + 1 GEMM + few
    pre = c[: starts[0]]
    parts["pre (host prep + prologue)"][k] = pre
    for li, (s, e) in enumerate(bounds):
        seg = c[s:e] if e is not None else c[s:]
        if e is None:
            # cut the last layer after its unpooler GEMM (first big nvjet after the moe kernel)
            mi = max(i for i, o in enumerate(seg) if "moe_kernel" in o["n"])
            seg, tail = seg[: mi + 2], seg[mi + 2:]
            parts["post (last-layer norm, final norm, taps, LM head, draft KV, next-step prep)"][k] = tail
        walls[li].append((max(o["e"] for o in seg) - seg[0]["s"]) / 1e3)
        for o in seg:
            per_layer[li][(census.short(o["n"], 70), "G" if o["graph"] else "e")].append(o["d"])
nk = len(a.ks)
for li in sorted(per_layer):
    rows = per_layer[li]
    tot = sum(sum(v) for v in rows.values()) / nk
    print(f"\n## layer {li}: kernel {tot:.1f} us per prefill, wall {statistics.fmean(walls[li]):.1f} us, "
          f"launches {sum(len(v) for v in rows.values()) / nk:.0f}")
    for (n, g), v in sorted(rows.items(), key=lambda kv: -sum(kv[1])):
        print(f"  {sum(v) / nk:9.1f} us {len(v) / nk:5.1f} x {statistics.fmean(v):8.2f} {g} {n}")
for name, d in parts.items():
    seqs = list(d.values())
    print(f"\n## {name}: launches {statistics.fmean(len(s) for s in seqs):.0f}, kernel "
          f"{statistics.fmean(sum(o['d'] for o in s) for s in seqs):.1f} us, wall "
          f"{statistics.fmean((max(o['e'] for o in s) - s[0]['s']) / 1e3 for s in seqs):.1f} us, GPU idle "
          f"{statistics.fmean(sum(o['idle'] for o in s) for s in seqs):.1f} us")
    agg = collections.defaultdict(list)
    for s in seqs:
        for o in s:
            agg[(census.short(o["n"], 70), "G" if o["graph"] else "e")].append(o["d"])
    for (n, g), v in sorted(agg.items(), key=lambda kv: -sum(kv[1]))[:25]:
        print(f"  {sum(v) / nk:9.1f} us {len(v) / nk:5.1f} x {statistics.fmean(v):8.2f} {g} {n}")
