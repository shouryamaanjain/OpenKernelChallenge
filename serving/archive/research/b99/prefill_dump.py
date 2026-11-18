#!/usr/bin/env python3
"""Dump one later-turn prefill cluster op by op (start offset, duration, gap, graph?, stream, CPU launch lag).
   prefill_dump.py DB CLUSTER_INDEX [--split-us 5000] [--pid PID] [--min-gap 0]"""
import argparse, sqlite3, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import census
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("k", type=int)
ap.add_argument("--split-us", type=float, default=5000); ap.add_argument("--pid", type=int)
ap.add_argument("--min-gap", type=float, default=-1e9)
a = ap.parse_args()
db = sqlite3.connect(a.db)
S = dict(db.execute("select id, value from StringIds"))
api = {c: (s, e, S[n]) for c, s, e, n in db.execute("select correlationId, start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}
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
c = cl[a.k]
t0 = c[0]["s"]; pe = None
for i, o in enumerate(c):
    gap = 0 if pe is None else (o["s"] - pe) / 1e3
    pe = o["e"] if pe is None else max(pe, o["e"])
    ap_ = api.get(o["c"])
    lag = (o["s"] - ap_[1]) / 1e3 if ap_ else float("nan")
    if gap >= a.min_gap:
        print(f"{i:4d} {(o['s']-t0)/1e3:9.1f} {(o['e']-o['s'])/1e3:8.1f} gap {gap:7.1f} {'G' if o['graph'] else 'e'} st{o['st']:<4d} lag {lag:9.1f} {census.short(o['n'], 80)}")
