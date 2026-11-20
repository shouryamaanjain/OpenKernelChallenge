#!/usr/bin/env python3
"""Series of the shim's 'rig: seg map' lines of one rank (RIG_SEG_MAP=1): how torch's allocator cache moves over
the large prefill passes of a run.

  seg_map.py SERVER_LOG [--every N] [--rank I]
"""
import argparse
import collections
import re

LINE = re.compile(
    r"pid=(\d+)\] rig: seg map (\d+): (\d+) rows: reserved ([\d.]+) GiB \(peak ([\d.]+)\), allocated ([\d.]+); "
    r"new segments (\d+) = ([\d.]+) GiB: wholly free (\d+) = ([\d.]+), pinned (\d+) = ([\d.]+) with ([\d.]+) free inside, "
    r"full (\d+) = ([\d.]+); first-pass segments (\d+) = ([\d.]+) GiB with ([\d.]+) free inside; streams (\d+): ([\d.,]*); "
    r"largest holes: (.*)"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--holes", action="store_true")
    args = ap.parse_args()
    by_pid = collections.defaultdict(list)
    for line in open(args.log, errors="replace"):
        m = LINE.search(line)
        if m:
            by_pid[m.group(1)].append(m.groups())
    pids = sorted(by_pid)
    if not pids:
        print("no seg map lines")
        return
    rows = by_pid[pids[args.rank]]
    print(f"{len(pids)} ranks, {len(rows)} passes on pid {pids[args.rank]}")
    print("  pass   rows  reserved   peak  alloc | new segs   GiB | free GiB | pinned  GiB  holes | base holes")
    for i, r in enumerate(rows):
        if i % args.every and i != len(rows) - 1:
            continue
        print(
            f"  {int(r[1]):4d} {int(r[2]):6d}  {float(r[3]):7.2f} {float(r[4]):6.2f} {float(r[5]):6.2f} | {int(r[6]):5d} {float(r[7]):8.2f} |"
            f" {float(r[9]):7.2f}  | {int(r[10]):4d} {float(r[11]):6.2f} {float(r[12]):6.2f} | {float(r[17]):6.2f}"
            + (f"   {r[20][:200]}" if args.holes else "")
        )
    first, last = rows[0], rows[-1]
    print(f"reserved {first[3]} -> {last[3]} GiB, peak {last[4]}, allocated {first[5]} -> {last[5]}")
    print(f"last pass: largest holes: {last[20][:600]}")


if __name__ == "__main__":
    main()
