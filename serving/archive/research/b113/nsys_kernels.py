"""b113: per-kernel view of a rig server's traced window (nsys_pair.sh): where the GPU time goes per rank process.
    python3 research/b113/nsys_kernels.py rig/logs/b113-nsys-r1N/trace.sqlite [rig/logs/b113-nsys-r0/trace.sqlite ...]
Per trace: per process (rank), the expert kernel (moe_kernel) inside CUDA graphs (decode verify) and outside, NCCL
kernels, everything else: count, median and total; and the traced span. On the time-sliced rig a NCCL kernel spins
until its peers (other processes) get the GPU, so NCCL time measures the sharing, not work.
"""
import sqlite3
import statistics
import sys


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else 0.0


for path in sys.argv[1:]:
    db = sqlite3.connect(path)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    rows = db.execute("SELECT globalPid, shortName, start, end, graphId FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    t0 = min(r[2] for r in rows)
    t1 = max(r[3] for r in rows)
    print(f"== {path}: {len(rows)} kernels over {(t1 - t0) / 1e9:.1f} s")
    pids = sorted({r[0] for r in rows})
    for i, pid in enumerate(pids):
        cat = {"moe graph": [], "moe eager": [], "nccl": [], "other": []}
        for g, s, a, b, gid in rows:
            if g != pid:
                continue
            n = names[s]
            d = (b - a) / 1e3  # us
            if n == "moe_kernel":
                cat["moe graph" if gid else "moe eager"].append(d)
            elif n.startswith("nccl"):
                cat["nccl"].append(d)
            else:
                cat["other"].append(d)
        parts = []
        for k, v in cat.items():
            if v:
                parts.append(f"{k}: n={len(v)} med {statistics.median(v):.1f} us p90 {q(v, 0.9):.1f} total {sum(v) / 1e3:.0f} ms")
        print(f"  process {i}: " + " | ".join(parts))
    # decode verify graph moe kernels across all ranks
    mg = [(b - a) / 1e3 for g, s, a, b, gid in rows if names[s] == "moe_kernel" and gid]
    nc = [(b - a) / 1e3 for g, s, a, b, gid in rows if names[s].startswith("nccl")]
    print(f"  all ranks: moe_kernel in graphs n={len(mg)} median {statistics.median(mg) if mg else 0:.1f} us "
          f"(p10 {q(mg, 0.1):.1f}, p90 {q(mg, 0.9):.1f}); nccl n={len(nc)} median {statistics.median(nc) if nc else 0:.0f} us, "
          f"total {sum(nc) / 1e6:.1f} s")
