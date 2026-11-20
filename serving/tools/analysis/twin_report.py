"""Judge twin report: per-rank segment logs of a multi-rank server on one GPU (shim RIG_TWIN=<dir>) -> what a node
with one GPU per rank would spend computing.

    python3 rig/analysis/twin_report.py <dir> [--min-rows 4096] [--layers 5] [--pass N]
A segment is what one rank computes alone on the GPU between two collectives. For a pass (one forward of all ranks):
  path  = sum over collective intervals of the SLOWEST rank's segment: the node's time with free collectives
  mean  = the same with the mean rank: what perfect balance between ranks would give
  total = sum over ranks: GPU-ms of all ranks' shares, i.e. what one GPU needs to do every rank's work
Intervals are labelled by the collective that ends them and its caller, so the table reads as the layer's stages.
"""
import argparse
import collections
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--min-rows", type=int, default=4096)
ap.add_argument("--layers", type=int, default=5)
ap.add_argument("--pass", dest="only", type=int, default=0)
ap.add_argument("--wall", action="store_true", help="use wall-clock segment times (include the process switch) instead of GPU events")
args = ap.parse_args()
ranks = {}
for f in sorted(glob.glob(os.path.join(args.dir, "rank*.jsonl"))):
    r = int(os.path.basename(f)[4:-6])
    ranks[r] = [json.loads(line) for line in open(f)]
    if not args.wall:
        for x in ranks[r]:
            x["ms"] = x.get("gpu", x["ms"])
if not ranks:
    raise SystemExit("no rank*.jsonl in " + args.dir)
world = len(ranks)
by = collections.defaultdict(dict)  # (pass, seq) -> rank -> record
for r, recs in ranks.items():
    for x in recs:
        by[(x["p"], x["s"])][r] = x
passes = collections.defaultdict(list)
for (p, s), d in sorted(by.items()):
    if len(d) == world:
        passes[p].append((s, d))
print(f"{world} ranks, {len(passes)} passes with protected segments in {args.dir}")
for p, items in sorted(passes.items()):
    rows = items[0][1][0]["rows"]
    if rows < args.min_rows or (args.only and p != args.only):
        continue
    path = sum(max(d[r]["ms"] for r in d) for _, d in items)
    mean = sum(sum(d[r]["ms"] for r in d) / world for _, d in items)
    total = sum(sum(d[r]["ms"] for r in d) for _, d in items)
    print(f"\npass {p}: {rows} rows ({items[0][1][0]['m']}), {len(items)} intervals; per layer (/{args.layers}): "
          f"path {path / args.layers:.2f} ms, mean rank {mean / args.layers:.2f} ms, all ranks' work {total / args.layers:.1f} GPU-ms")
    stages = collections.OrderedDict()
    for _, d in items:
        x = d[0]
        key = (x["k"], x["w"].split(":")[1] if ":" in x["w"] else x["w"], x["b"] >> 20)
        st = stages.setdefault(key, [0, 0.0, 0.0, 0.0, [0.0] * world])
        st[0] += 1
        st[1] += max(d[r]["ms"] for r in d)
        st[2] += sum(d[r]["ms"] for r in d) / world
        st[3] += min(d[r]["ms"] for r in d)
        for r in d:
            st[4][r] += d[r]["ms"]
    print(f"  {'interval ends at':46s} {'n':>3s} {'slowest':>9s} {'mean':>8s} {'fastest':>8s}   per layer: slowest / mean (ms)")
    for (k, w, mb), (n, mx, mn, lo, _) in stages.items():
        print(f"  {(k + ' <- ' + w + f' ({mb} MiB)')[:46]:46s} {n:3d} {mx:9.2f} {mn:8.2f} {lo:8.2f}   {mx / args.layers:7.3f} / {mn / args.layers:.3f}")
    per_rank = [sum(d[r]["ms"] for _, d in items) for r in range(world)]
    print("  whole pass per rank (ms): " + " ".join(f"{v:.1f}" for v in per_rank))
