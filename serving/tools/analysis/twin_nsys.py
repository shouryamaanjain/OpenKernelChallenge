"""Kernel-level view of the judge twin's segments from an Nsight Systems trace (tests/twin_run.sh with NSYS=1).

    python3 rig/analysis/twin_nsys.py <twin dir> [--pass N] [--top 12]
Every protected segment of a rank is an NVTX range "tw <pass> <seq>" in that rank's process. For each interval
kind (the collective that ends it, from the twin's own log) this prints, per layer and averaged over ranks: the
range's length, the GPU-busy time inside it (union of kernel and memcpy intervals), the kernel launches, and the
kernels that take the time. Range length minus busy time is what the GPU waited for the host between launches.
"""
import argparse
import collections
import glob
import json
import os
import sqlite3

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--pass", dest="only", type=int, default=0)
ap.add_argument("--top", type=int, default=12)
ap.add_argument("--layers", type=int, default=5)
args = ap.parse_args()
db = sqlite3.connect(os.path.join(args.dir, "trace.sqlite"))
names = dict(db.execute("SELECT id, value FROM StringIds"))
label = {}
for f in glob.glob(os.path.join(args.dir, "rank*.jsonl")):
    for line in open(f):
        x = json.loads(line)
        label[(x["p"], x["s"])] = (x["k"], x["b"] >> 20, x["rows"])
cols = [r[1] for r in db.execute("PRAGMA table_info(NVTX_EVENTS)")]
text = "text" if "text" in cols else None
rows = db.execute(f"SELECT start, end, globalTid, {'text' if text else 'NULL'}, {'textId' if 'textId' in cols else 'NULL'} FROM NVTX_EVENTS WHERE end IS NOT NULL").fetchall()
ranges = collections.defaultdict(list)  # pid -> [(start, end, pass, seq)]
for start, end, gtid, t, tid in rows:
    t = t if t else names.get(tid, "")
    if t.startswith("tw "):
        _, p, s = t.split()
        ranges[gtid >> 24].append((start, end, int(p), int(s)))
kern = collections.defaultdict(list)
for start, end, gpid, short in db.execute("SELECT start, end, globalPid, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"):
    kern[gpid >> 24].append((start, end, names.get(short, "?")))
try:
    for start, end, gpid in db.execute("SELECT start, end, globalPid FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
        kern[gpid >> 24].append((start, end, "[memcpy]"))
except sqlite3.OperationalError:
    pass
for pid in kern:
    kern[pid].sort()
passes = sorted({p for rs in ranges.values() for _, _, p, _ in rs})
print(f"{len(ranges)} rank processes with twin ranges; passes {passes}")
import bisect

for p in passes:
    if args.only and p != args.only:
        continue
    agg = collections.OrderedDict()
    nproc = 0
    for pid, rs in ranges.items():
        ks = kern.get(pid, [])
        starts = [k[0] for k in ks]
        mine = sorted(r for r in rs if r[2] == p)
        if not mine:
            continue
        nproc += 1
        for start, end, _, s in mine:
            key = label.get((p, s), ("?", 0, 0))
            a = agg.setdefault(key, {"n": 0, "len": 0.0, "busy": 0.0, "launches": 0, "by": collections.Counter()})
            i = bisect.bisect_left(starts, start)
            busy_end = start
            busy = 0
            while i < len(ks) and ks[i][0] < end:
                ks0, ks1, name = ks[i]
                ks1 = min(ks1, end)
                if ks1 > busy_end:
                    busy += ks1 - max(ks0, busy_end)
                    busy_end = ks1
                a["launches"] += 1
                a["by"][name] += ks[i][1] - ks[i][0]
                i += 1
            a["n"] += 1
            a["len"] += end - start
            a["busy"] += busy
    if not agg:
        continue
    rows_ = next(iter(agg))[2]
    print(f"\npass {p} ({rows_} rows), mean over {nproc} ranks, per layer (/{args.layers}):")
    print(f"  {'interval ends at':34s} {'range ms':>9s} {'GPU busy':>9s} {'gap':>7s} {'launches':>9s}   kernels by time (ms per layer)")
    tl = tb = tn = 0
    for (k, mb, _), a in agg.items():
        d = nproc * args.layers * 1e6
        top = ", ".join(f"{n[:28]} {t / d:.3f}" for n, t in a["by"].most_common(args.top) if t / d >= 0.004)
        print(f"  {(k + f' ({mb} MiB)')[:34]:34s} {a['len'] / d:9.3f} {a['busy'] / d:9.3f} {(a['len'] - a['busy']) / d:7.3f} {a['launches'] / (nproc * args.layers):9.1f}   {top}")
        tl += a["len"]; tb += a["busy"]; tn += a["launches"]
    d = nproc * args.layers * 1e6
    print(f"  {'all intervals':34s} {tl / d:9.3f} {tb / d:9.3f} {(tl - tb) / d:7.3f} {tn / (nproc * args.layers):9.1f}")
