#!/usr/bin/env python3
"""What a later-turn pass costs the running decoders (gpu-frontier, Nov 19): in an nsys sqlite (--cuda-graph-trace=node),
for every later-turn prefill pass that sits between two decode steps (decode = draft graph -> target verify graph),
print the decode step period before it, the GPU time from the end of the last verify graph before the pass to the
start of the first draft graph after it (= the interruption), split into: host gap before the pass's first op, the
pass (first op .. last op, its own kernels and idle), host gap after it.
    interleave.py DB [--pid PID] [--min-moe 5]
"""
import argparse
import statistics
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b99")
import census  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("--pid", type=int)
ap.add_argument("--min-moe", type=int, default=5)
a = ap.parse_args()
ops = census.load(a.db, a.pid)
graphs = census.group_graphs(ops)
tg = [g for g in graphs if g["attn"] >= 2]
drafts = [g for i, g in enumerate(graphs) if g["attn"] < 2 and len(g["ops"]) > 60]
# eager moe kernels or prefill-graph moe kernels outside verify graphs = prefill passes
in_tg = set()
for g in tg:
    for o in g["ops"]:
        in_tg.add((o["s"], o["c"]))
moe = [o for o in ops if "moe_kernel" in o["n"] and (o["s"], o["c"]) not in in_tg]
# group moe kernels into passes (gap < 20 ms between consecutive ones)
passes, cur = [], []
for o in moe:
    if cur and o["s"] - cur[-1]["e"] > 20e6:
        passes.append(cur)
        cur = []
    cur.append(o)
if cur:
    passes.append(cur)
tg_ends = sorted(g["e"] for g in tg)
dr_starts = sorted(g["s"] for g in drafts)
import bisect

gaps = []
for e in tg_ends:
    j = bisect.bisect_right(dr_starts, e)
    if j < len(dr_starts) and dr_starts[j] - e < 5e6:
        gaps.append((dr_starts[j] - e) / 1e6)
normal = statistics.median(gaps) if gaps else float("nan")
print(f"# {len(tg)} verify graphs, {len(drafts)} draft graphs, {len(passes)} prefill passes (moe groups)")
for p in passes:
    if len(p) < a.min_moe:
        continue
    s0, s1 = p[0]["s"], p[-1]["e"]
    i = bisect.bisect_left(tg_ends, s0) - 1
    j = bisect.bisect_right(dr_starts, s1)
    if i < 0 or j >= len(dr_starts):
        continue
    prev_end, next_start = tg_ends[i], dr_starts[j]
    if (s0 - prev_end) > 100e6:  # not between decode steps
        continue
    mine = sorted((o for o in ops if prev_end < o["s"] < next_start), key=lambda o: o["s"])
    busy, be = 0, prev_end
    for o in mine:
        e = min(o["e"], next_start)
        if e > be:
            busy += e - max(o["s"], be)
            be = e
    win = next_start - prev_end
    k = bisect.bisect_left(dr_starts, prev_end)
    per = [(dr_starts[x + 1] - dr_starts[x]) / 1e6 for x in range(max(0, k - 8), k - 1)]
    print(f"pass at {(s0 - ops[0]['s']) / 1e9:.3f} s: {len(p)} moe launches; verify end -> next draft start "
          f"{win / 1e6:.2f} ms: GPU busy {busy / 1e6:.2f}, idle {(win - busy) / 1e6:.2f} ({len(mine)} ops, "
          f"{sum(not o['graph'] for o in mine)} eager); normal verify end -> draft start {normal:.2f} ms; "
          f"decode period before {statistics.median(per) if per else float('nan'):.2f} ms")
