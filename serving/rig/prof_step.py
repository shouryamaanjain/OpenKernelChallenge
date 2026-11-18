#!/usr/bin/env python3
"""Print the ordered kernel sequence of one decode step from an nsys capture (inside okc-serve).

    python3 prof_step.py NAME [--marker SUBSTR] [--skip 20] [--stream]
A step is the span between two consecutive kernels whose name contains --marker
(default: the lm_head GEMM of the target verify). Consecutive identical names are collapsed.
"""
import argparse
import re
import sqlite3


def short(name):
    name = re.sub(r"\(.*", "", name)
    name = re.sub(r"<.*", "", name)
    return name[-64:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--marker", default="tss_512x8")
    ap.add_argument("--skip", type=int, default=20)
    ap.add_argument("--raw", action="store_true", help="do not collapse repeats")
    args = ap.parse_args()
    db = sqlite3.connect(f"/work/serving/rig/prof/{args.name}.sqlite")
    cols = [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
    name_col = "demangledName" if "demangledName" in cols else "shortName"
    rows = db.execute(
        f"SELECT k.start, k.end, s.value, k.streamId, k.gridX, k.blockX FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        f"JOIN StringIds s ON k.{name_col} = s.id ORDER BY k.start"
    ).fetchall()
    marks = [i for i, r in enumerate(rows) if args.marker in r[2]]
    a, b = marks[args.skip], marks[args.skip + 1]
    step = rows[a + 1 : b + 1]
    t0 = step[0][0]
    print(f"step: {len(step)} kernels, {(step[-1][1] - t0) / 1e3:.0f} us wall, "
          f"{sum(r[1] - r[0] for r in step) / 1e3:.0f} us kernel time")
    out = []
    for start, end, name, stream, gx, bx in step:
        key = (short(name), stream)
        dur = (end - start) / 1e3
        if out and out[-1][0] == key and not args.raw:
            out[-1][1].append(dur)
        else:
            out.append([key, [dur], (start - t0) / 1e3, gx, bx])
    for (name, stream), durs, at, gx, bx in out:
        d = " ".join(f"{x:.1f}" for x in durs[:6]) + (" ..." if len(durs) > 6 else "")
        print(f"{at:9.1f} s{stream:<3d} g{gx:<5d} b{bx:<4d} x{len(durs):<3d} {sum(durs):8.1f}  {name}  [{d}]")


if __name__ == "__main__":
    main()
