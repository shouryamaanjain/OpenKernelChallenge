#!/usr/bin/env python3
"""Target verify graphs in an nsys sqlite (--cuda-graph-trace=node): per process and graphId, replays, ops, first replay
time, the attention kernels' names / grids (which tell the batch), NCCL kernels per replay.
    tgraphs.py DB [--pid PID]
"""
import argparse
import collections
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b99")
import census  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("--pid", type=int)
a = ap.parse_args()
ops = census.load(a.db, a.pid)
t0 = ops[0]["s"] if ops else 0
gl = census.group_graphs(ops)
by = collections.OrderedDict()
for g in gl:
    if g["attn"] < 2:
        continue
    by.setdefault((g["pid"], g["gid"]), []).append(g)
for (pid, gid), lst in by.items():
    g = lst[0]
    att = collections.Counter(f"{census.short(o['n'], 40)} {'x'.join(str(x) for x in o['grid'])}" for o in g["ops"]
                              if any(x in o["n"] for x in census.ATTN_ANCHORS) and "Combine" not in o["n"])
    nccl = sum("nccl" in o["n"].lower() for o in g["ops"])
    walls = sorted((x["e"] - x["s"]) / 1e3 for x in lst)
    print(f"pid {pid} graphId {gid}: {len(lst)} replays, {len(g['ops'])} ops, nccl {nccl}, first at "
          f"{(g['s'] - t0) / 1e9:.2f} s, median wall {walls[len(walls) // 2]:.0f} us | {dict(att)}")
