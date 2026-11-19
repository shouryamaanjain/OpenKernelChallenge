"""b113: decode step time from a rig server log: the time between consecutive "Decode batch" lines of TP0 (one line
per --decode-log-interval = 40 decode forwards) at the same batch, after the "b113-soak-start" marker ("pure": no
prefill batch in between; "all": prefills in between allowed, they take ~1 s of a ~30-40 s interval on the rig).
    python3 research/b113/decode_intervals.py SERVER_LOG
Prints per #running-req: count, median and mean seconds per decode forward, mean accept length; then one summary line.
"""
import re
import statistics
import sys
from datetime import datetime

INTERVAL = 40
lines = open(sys.argv[1], errors="replace").read().splitlines()
# optional second argument "YYYY-MM-DD HH:MM:SS": only lines from then on (the soak rounds)
since = sys.argv[2] if len(sys.argv) > 2 else ""
start = next((i for i, l in enumerate(lines) if since and l[1:20] >= since), 0) if since else 0
ts_re = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP0[^\]]*\] (Decode|Prefill) batch")
prev = None
by_req = {}
for l in lines[start:]:
    m = ts_re.match(l)
    if not m:
        continue
    t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    if m.group(2) == "Prefill":
        if prev is not None:
            prev = (prev[0], prev[1], True)
        continue
    req = int(re.search(r"#running-req: (\d+)", l).group(1))
    acc = float(re.search(r"accept len: ([\d.]+)", l).group(1))
    if prev is not None and prev[1] == req:
        by_req.setdefault(req, []).append(((t - prev[0]).total_seconds() / INTERVAL, acc, prev[2]))
    prev = (t, req, False)
parts = []
pure_all = [x for v in by_req.values() for x, _, pf in v if not pf]
all_all = [x for v in by_req.values() for x, _, _ in v]
for req in sorted(by_req):
    v = [x for x, _, _ in by_req[req]]
    a = [y for _, y, _ in by_req[req]]
    print(f"running-req {req}: {len(v)} intervals, median {1e3 * statistics.median(v):.0f} ms per forward, "
          f"mean {1e3 * statistics.mean(v):.0f}, accept {statistics.mean(a):.2f}")
    parts.append(f"req{req}: n={len(v)} med {1e3 * statistics.median(v):.0f} ms")
print(f"decode ms/forward (consecutive decode lines, same batch; prefill between allowed): all n={len(all_all)} med "
      f"{1e3 * statistics.median(all_all) if all_all else 0:.0f}; pure n={len(pure_all)} med "
      f"{1e3 * statistics.median(pure_all) if pure_all else 0:.0f}; " + ", ".join(parts))
