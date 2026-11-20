"""Judge twin, pipelined passes: per-rank segment logs (shim RIG_TWIN=<dir>) -> estimated time of each large pass on a
node with one GPU per rank, (a) as the tree ran it in the twin and (b) replayed as a pipeline.

    python3 rig/analysis/twin_pipeline.py <dir> [--min-rows 4096] [--layers 5] [--bw-sync 350] [--fixed-sync 0.15]
                                          [--bw-pull 300] [--fence 0.05] [--parts 2]
A segment is what one rank computes alone between two collectives; `b` is the collective's largest tensor in bytes.
  sync       sum over intervals of the slowest rank's segment + each collective at bytes * (R-1)/R / bw-sync + fixed
  pipelined  the pass's intervals alternate between its parts (part = (seq - 1) % parts: every part hands over at
             each exchange). One compute stream per rank runs the segments in that order; a part's segment starts
             when the rank is free and the part's exchange has arrived: the slowest peer through the segment before
             it + fence + bytes * (R-1)/R / bw-pull. No collective time on the compute stream.
A pass that the tree did NOT pipeline is also replayed as if consecutive passes of the same prompt were its parts
(`--pair-passes`): what pipelining two 16K chunks would give, from a synchronous twin run.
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
ap.add_argument("--bw-sync", type=float, default=350.0)
ap.add_argument("--fixed-sync", type=float, default=0.15)
ap.add_argument("--bw-pull", type=float, default=300.0)
ap.add_argument("--fence", type=float, default=0.05)
ap.add_argument("--parts", type=int, default=2)
ap.add_argument("--pair-passes", action="store_true")
ap.add_argument("--lag", type=int, default=0, help="intervals part j stays behind part j - 1")
ap.add_argument("--group", type=int, default=0, help="replay N consecutive equal-sized passes as the parts of one pass")
ap.add_argument("--scale", type=float, default=1.0, help="multiply every segment (H100 -> H200)")
args = ap.parse_args()
ranks = {}
for f in sorted(glob.glob(os.path.join(args.dir, "rank*.jsonl"))):
    r = int(os.path.basename(f)[4:-6])
    ranks[r] = [json.loads(line) for line in open(f)]
world = len(ranks)
by = collections.defaultdict(dict)
for r, recs in ranks.items():
    for x in recs:
        by[(x["p"], x["s"])][r] = x
passes = collections.defaultdict(list)
for (p, s), d in sorted(by.items()):
    if len(d) == world:
        passes[p].append(d)


def seg(d):
    return [args.scale * d[r].get("gpu", d[r]["ms"]) for r in range(world)]


def comm(d, bw):
    return d[0]["b"] * (world - 1) / world / (bw * 1e9) * 1e3


def sync_ms(items):
    return sum(max(seg(d)) + (comm(d, args.bw_sync) + args.fixed_sync if d[0]["k"] != "pass_end" else 0.0) for d in items)


def pipelined_ms(parts, lag=0):
    """parts: list of interval lists (one per part, same length up to the tail). Static interleave; part j runs
    `lag` * j intervals behind part 0."""
    free = [0.0] * world
    done = [None] * len(parts)  # per part: the ranks' end of its last segment, and the exchange that follows it
    n = max(len(p) for p in parts)
    for step in range(n + lag * (len(parts) - 1)):
        for j, items in enumerate(parts):
            i = step - lag * j
            if i < 0 or i >= len(items):
                continue
            d = items[i]
            work = seg(d)
            if done[j] is None:
                ready = [0.0] * world
            else:
                prev, pull = done[j]
                ready = []
                for r in range(world):
                    peers = max(prev[q] for q in range(world) if q != r)
                    ready.append(max(prev[r], peers + args.fence + pull))
            end = [max(free[r], ready[r]) + work[r] for r in range(world)]
            free = end
            done[j] = (end, comm(d, args.bw_pull) if d[0]["k"] != "pass_end" else 0.0)
    return max(free)


print(f"{world} ranks, {len(passes)} passes in {args.dir}; links: sync {args.bw_sync:.0f} GB/s + {args.fixed_sync} ms, "
      f"pull {args.bw_pull:.0f} GB/s + {args.fence} ms fence")
big = [(p, items) for p, items in sorted(passes.items()) if items[0][0]["rows"] >= args.min_rows]
for p, items in big:
    rows = items[0][0]["rows"]
    body, tail = items[:-1], items[-1:]
    parts = [body[j::args.parts] for j in range(args.parts)]
    s, q = sync_ms(items), pipelined_ms(parts, args.lag) + max(seg(tail[0]))
    busiest = max(sum(seg(d)[r] for d in items) for r in range(world))
    per = 16384 / rows / args.layers
    print(f"pass {p}: {rows} rows, {len(items)} intervals; per layer per 16,384 rows: as synchronous {s * per:.2f} ms, "
          f"as {args.parts} alternating parts {q * per:.2f} ms (x{s / q:.3f}), busiest rank's compute {busiest * per:.2f} ms")
if args.pair_passes:
    for (p1, a), (p2, b) in zip(big[::2], big[1::2]):
        if a[0][0]["rows"] != b[0][0]["rows"]:
            continue
        rows = 2 * a[0][0]["rows"]
        s = sync_ms(a) + sync_ms(b)
        q = pipelined_ms([a[:-1], b[:-1]], args.lag) + max(seg(a[-1])) + max(seg(b[-1]))
        per = 16384 / rows / args.layers
        print(f"passes {p1}+{p2} as one pipelined pass of {rows} rows: synchronous {s * per:.2f} ms, pipelined {q * per:.2f} ms "
              f"per layer per 16,384 rows (x{s / q:.3f})")
if args.group:
    n = args.group
    for i in range(0, len(big) - n + 1):
        grp = big[i:i + n]
        if len({items[0][0]["rows"] for _, items in grp}) != 1 or [p for p, _ in grp] != list(range(grp[0][0], grp[0][0] + n)):
            continue
        rows = n * grp[0][1][0][0]["rows"]
        s = sum(sync_ms(items) for _, items in grp)
        busiest = max(sum(seg(d)[r] for _, items in grp for d in items) for r in range(world))
        per = 16384 / rows / args.layers
        out = []
        for lag in range(0, 5):
            q = pipelined_ms([items[:-1] for _, items in grp], lag) + sum(max(seg(items[-1])) for _, items in grp)
            out.append(f"lag {lag}: {q * per:.2f} (x{s / q:.3f})")
        print(f"passes {grp[0][0]}..{grp[-1][0]} as one pass of {n} parts ({rows} rows), per layer per 16,384 rows: synchronous "
              f"{s * per:.2f} ms, busiest rank {busiest * per:.2f} ms; pipelined " + ", ".join(out))
        break
