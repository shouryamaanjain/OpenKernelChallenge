"""b113: slowest rank's expert kernel per decode layer inside the rig server (nsys_pair.sh traces): the k-th
moe_kernel graph node of every rank process is the same (step, layer) (same seeds, same accepted tokens), so per k
the max over ranks is that layer's expert stage on the slowest rank. Also the grid size of those calls (=SMs used).
    python3 research/b113/nsys_slowest.py TRACE.sqlite [...]
"""
import sqlite3
import statistics
import sys

for path in sys.argv[1:]:
    db = sqlite3.connect(path)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    moe = [k for k, v in names.items() if v == "moe_kernel"]
    rows = db.execute(f"SELECT globalPid, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId != 0 AND shortName IN ({','.join(map(str, moe))}) ORDER BY start").fetchall()
    per = {}
    for pid, a, b in rows:
        per.setdefault(pid, []).append((b - a) / 1e3)
    n = min(len(v) for v in per.values())
    mx = [max(v[k] for v in per.values()) for k in range(n)]
    mean = [statistics.mean(v[k] for v in per.values()) for k in range(n)]
    sd = statistics.pstdev(mx)
    print(f"{path}: {len(per)} ranks x {n} graph calls; slowest rank per call: mean {statistics.mean(mx):.1f} us "
          f"(SE {sd / n ** 0.5:.1f}), median {statistics.median(mx):.1f}; mean rank: mean {statistics.mean(mean):.1f} us")
