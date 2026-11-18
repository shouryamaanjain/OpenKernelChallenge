#!/usr/bin/env python3
"""Aggregate GPU kernels from an nsys capture (run inside okc-serve).

    python3 prof_report.py NAME [--top 40] [--steps-from SUBSTR --per-step K]
Exports prof/NAME.nsys-rep to sqlite if needed, then prints per-kernel count, total ms and
mean us, sorted by total time. With --steps-from, the number of decode steps in the window is
taken as count(kernels whose name contains SUBSTR) / K and a per-step column is added.
"""
import argparse
import os
import re
import sqlite3
import subprocess


def short(name):
    name = re.sub(r"\(.*", "", name)          # drop argument list
    name = re.sub(r"<.*", "", name)           # drop template args
    return name[-70:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--top", type=int, default=45)
    ap.add_argument("--steps-from", default=None)
    ap.add_argument("--per-step", type=float, default=1.0)
    ap.add_argument("--full-names", action="store_true")
    args = ap.parse_args()
    base = f"/work/serving/rig/prof/{args.name}"
    if not os.path.exists(base + ".sqlite"):
        subprocess.run(["nsys", "export", "--type", "sqlite", "-o", base + ".sqlite", base + ".nsys-rep"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    db = sqlite3.connect(base + ".sqlite")
    cols = [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
    name_col = "demangledName" if "demangledName" in cols else "shortName"
    rows = db.execute(
        f"SELECT s.value, COUNT(*), SUM(k.end - k.start), MIN(k.start), MAX(k.end) "
        f"FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.{name_col} = s.id GROUP BY s.value"
    ).fetchall()
    agg = {}
    t0, t1 = min(r[3] for r in rows), max(r[4] for r in rows)
    for name, cnt, tot, _, _ in rows:
        key = name if args.full_names else short(name)
        c, t = agg.get(key, (0, 0))
        agg[key] = (c + cnt, t + tot)
    total = sum(t for _, t in agg.values())
    steps = None
    if args.steps_from:
        cnt = sum(c for k, (c, _) in agg.items() if args.steps_from in k)
        steps = cnt / args.per_step
    span_ms = (t1 - t0) / 1e6
    print(f"{args.name}: window {span_ms:.0f} ms, kernel time {total / 1e6:.0f} ms "
          f"({100 * total / (t1 - t0):.0f}% busy), {len(agg)} kernel names"
          + (f", steps {steps:.0f}, {span_ms / steps:.2f} ms wall/step, "
             f"{total / 1e6 / steps:.2f} ms kernel/step" if steps else ""))
    print(f"{'kernel':72s} {'count':>8s} {'tot ms':>8s} {'mean us':>8s} {'%':>5s}" + ("  us/step" if steps else ""))
    for key, (cnt, tot) in sorted(agg.items(), key=lambda kv: -kv[1][1])[: args.top]:
        line = f"{key:72s} {cnt:8d} {tot / 1e6:8.1f} {tot / cnt / 1e3:8.1f} {100 * tot / total:5.1f}"
        if steps:
            line += f" {tot / 1e3 / steps:8.1f}"
        print(line)


if __name__ == "__main__":
    main()
