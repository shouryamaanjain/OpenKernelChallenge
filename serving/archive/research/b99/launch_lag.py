#!/usr/bin/env python3
"""Is the GPU waiting for the CPU between and after the decode graphs?

For every op of a steady decode step (census.py's step split), lag = GPU start - end of the CPU API call that
launched it. A small lag (a few us) on an op that also has GPU idle before it = the GPU waited for the CPU
(CPU-bound). A large lag = the launch was queued well ahead (GPU-bound).

    launch_lag.py DB.sqlite [--pid PID]
"""
import argparse
import collections
import sqlite3
import statistics
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import census  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db"); ap.add_argument("--pid", type=int)
    args = ap.parse_args()
    db = sqlite3.connect(args.db)
    S = dict(db.execute("select id, value from StringIds"))
    api = {c: (s, e, S[n]) for c, s, e, n in db.execute(
        "select correlationId, start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}
    ops = census.load(args.db, args.pid)
    graphs = census.group_graphs(ops)
    tg = collections.Counter(g["gid"] for g in graphs if g["attn"] >= 2).most_common(1)[0][0]
    rows = collections.defaultdict(list)
    for idx, g in enumerate(graphs):
        if g["gid"] != tg or idx < 1 or idx + 1 >= len(graphs):
            continue
        d, nx = graphs[idx - 1], graphs[idx + 1]
        if d["attn"] >= 2 or nx["attn"] >= 2:
            continue
        # graph launches: lag of the first node
        for name, gg in (("draft graph launch", d), ("target graph launch", g)):
            a = api.get(gg["ops"][0]["c"])
            if a:
                rows[name].append(((gg["ops"][0]["s"] - a[1]) / 1e3, (a[1] - a[0]) / 1e3))
        eager = [o for o in ops if not o["graph"] and d["e"] <= o["s"] < nx["s"] and o["st"] == d["ops"][0]["st"]]
        for o in eager:
            a = api.get(o["c"])
            if not a:
                continue
            seg = "mid (draft end -> target start)" if o["s"] < g["s"] else "tail (target end -> next draft)"
            rows[seg].append(((o["s"] - a[1]) / 1e3, (a[1] - a[0]) / 1e3))
        a = api.get(nx["ops"][0]["c"])
        # the next draft launch's API call end relative to the target graph's end
        if a:
            rows["next draft launch API end - target graph end"].append(((a[1] - g["e"]) / 1e3, 0.0))
    for k, v in rows.items():
        lags = sorted(x[0] for x in v)
        q = lambda p: lags[min(len(lags) - 1, int(p * len(lags)))]
        print(f"{k:48} n={len(v):5d}  lag p10 {q(0.1):9.1f}  p50 {q(0.5):9.1f}  p90 {q(0.9):9.1f} us   "
              f"API call mean {statistics.fmean(x[1] for x in v):6.1f} us")


if __name__ == "__main__":
    main()
