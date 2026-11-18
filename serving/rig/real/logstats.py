#!/usr/bin/env python3
"""Summarise the pager's per-forward statistics from a server log (rig diagnostic).
    python3 logstats.py rig/real/logs/server-<time>.log
Prints every prefill forward and the decode averages per token (from the 'decode x16' lines)."""

import ast
import re
import sys

ext, dec = [], []
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"\[rig-pager pid=\d+\] (extend T=(\d+) forward [\d.]+s|decode x(\d+) \(last T=1\)): (\{.*\})", line)
    if not m:
        continue
    d = ast.literal_eval(m.group(4))
    if m.group(2):
        ext.append((int(m.group(2)), d))
    else:
        dec.append((int(m.group(3)), d))
for T, d in ext:
    print(f"prefill T={T:6d}: {d['wall_s']:6.1f}s  read-wait {d['read_s']:5.1f}  h2d {d['h2d_s']:4.1f}  compute {d['compute_s']:4.1f}  "
          f"requested {d['bytes_requested_GB']:6.1f} GB  from disk {d['bytes_from_disk_GB']:6.1f} GB  "
          f"ram-cache hits {d.get('ram_cache_hits', 0)}  experts paged {d['experts_paged']}")
if dec:
    n = sum(k for k, _ in dec)
    keys = ["wall_s", "read_s", "h2d_s", "compute_s", "host_s", "bytes_requested_GB", "bytes_from_disk_GB", "bytes_from_ram_cache_GB"]
    tot = {k: sum(d.get(k, 0) for _, d in dec) for k in keys}
    print(f"decode: {n} tokens; per token: " + ", ".join(f"{k} {tot[k] / n:.3f}" for k in keys))
    for k, d in dec[-4:]:
        print(f"  last blocks: {d['wall_s'] / k:.2f} s/token, page-cache hit {d['page_cache_hit']}, ram hits {d.get('ram_cache_hits', 0)}/{d['experts_paged']}")
