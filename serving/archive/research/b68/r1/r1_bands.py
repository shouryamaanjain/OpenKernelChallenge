#!/usr/bin/env python3
"""R1 of research/b68/hang.md: prefill pass sizes per rung of the rig's judge-shaped runs, in the row bands where the
SP / lending / pipelining paths change (U1 and V7 thresholds). Reads rig/logs/shape-*/server.log (TP0 lines only) and
splits rungs by the load-c*.json mtime minus its 'wall'. Read-only. Usage: r1_bands.py DIR..."""
import datetime as dt
import json
import os
import re
import sys

LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP0 EP0\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), "
                  r"#cached-token: (\d+).*cuda graph: (True|False)")
# (label, lo, hi) on real rows; padding: U1 to 32 (pipelining selected), V7 to 8
U1 = [("<=2048 graph", 1, 2048), ("2049-4095 eager repl.", 2049, 4095), ("4096-8160 SP 1 part, no lend", 4096, 8160),
      ("8161-16383 SP 2 parts + lend v1 + a2a 2p", 8161, 16383), ("16384 SP 4 parts + lend", 16384, 10**9)]
V7 = [("<=2048 graph", 1, 2048), ("2049-4095 eager repl.", 2049, 4095), ("4096-5112 SP, no lend", 4096, 5112),
      ("5113-16384 SP 1 part + lend v2", 5113, 10**9)]


def rungs(d):
    out = []
    for f in sorted(os.listdir(d)):
        m = re.fullmatch(r"load-c(\d+)\.json", f)
        if not m:
            continue
        p = os.path.join(d, f)
        end = dt.datetime.utcfromtimestamp(os.path.getmtime(p))
        try:
            wall = json.load(open(p)).get("wall") or 0
        except ValueError:
            wall = 0
        out.append((int(m.group(1)), end - dt.timedelta(seconds=wall), end, json.load(open(p)).get("args", {})))
    return out


def table(passes, bands):
    n = len(passes) or 1
    rows = sum(p[1] for p in passes) or 1
    lines = []
    for lab, lo, hi in bands:
        sel = [p for p in passes if lo <= p[1] <= hi]
        lines.append(f"    {lab:42s} {len(sel):5d} passes ({100 * len(sel) / n:5.1f}%)  {100 * sum(p[1] for p in sel) / rows:5.1f}% of rows"
                     f"  mixed(>1 seq) {sum(1 for p in sel if p[0] > 1):4d}")
    return lines


for d in sys.argv[1:]:
    log = os.path.join(d, "server.log")
    if not os.path.exists(log):
        print(f"== {d}: no server.log yet")
        continue
    ev = []
    for line in open(log, errors="replace"):
        m = LINE.match(line)
        if m:
            ev.append((dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), int(m.group(2)), int(m.group(3)), m.group(5)))
    print(f"== {d}: {len(ev)} TP0 prefill passes in the log")
    for c, start, end, args in rungs(d):
        ps = [(s, n) for t, s, n, g in ev if start - dt.timedelta(seconds=1) <= t <= end + dt.timedelta(seconds=1)]
        print(f"  rung c{c} ({args.get('conversations')} conversations, first turn {args.get('first_tokens')}, "
              f"{start:%H:%M:%S}-{end:%H:%M:%S}): {len(ps)} passes")
        tag = "V7" if "V" in os.path.basename(d) or "W" in os.path.basename(d) else "U1"
        for l in table(ps, V7 if tag == "V7" else U1):
            print(l)
