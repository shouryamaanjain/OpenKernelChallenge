#!/usr/bin/env python3
"""CPU-only: what the full passes of a recording allocate, sizes scaled to the judge's rows.
   trace_stats2.py DIR RANK SCALE FULL_ROWS"""
import collections, glob, pickle, sys
d, rank, scale, full = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
paths = sorted(glob.glob(d + "/alloc-*.pkl"))
chunks = []
with open(paths[rank], "rb") as f:
    while True:
        try: chunks.append(pickle.load(f))
        except EOFError: break
M = 2.0**20; G = 2.0**30
done = 0
for ci, (kind, rows, _a, _r, events) in enumerate(chunks):
    if kind != "pass" or rows != full: continue
    live = {}; tot = 0; best = 0
    sizes = collections.Counter(); conc = collections.Counter(); concpk = collections.Counter(); seq = []
    for action, addr, size, stream, _pool in events:
        if action == "alloc":
            s2 = size * scale if size >= 262144 else size
            live[addr] = s2; tot += s2; best = max(best, tot)
            if s2 >= 16 * M:
                key = round(s2 / M); sizes[key] += 1; conc[key] += 1; concpk[key] = max(concpk[key], conc[key])
            if s2 >= 500 * M: seq.append(f"+{round(s2 / M)}")
        elif action == "free_requested" and addr in live:
            s2 = live.pop(addr); tot -= s2
            if s2 >= 16 * M: conc[round(s2 / M)] -= 1
            if s2 >= 500 * M: seq.append(f"-{round(s2 / M)}")
    print(f"chunk {ci} rows {rows} (x{scale:g}): live peak {best / G:.2f} GiB = {best / (rows * scale) / 1024:.0f} KiB a row; {sum(sizes.values())} blocks of 16 MiB+ in {len(sizes)} sizes")
    for mb, n in sorted(sizes.items(), key=lambda kv: -kv[0] * concpk[kv[0]])[:14]:
        print(f"    {mb:6d} MiB x{n:4d}, max concurrent {concpk[mb]}  ({mb * M / (rows * scale) / 1024:.1f} KiB a pass row)")
    print("   500 MiB+ blocks in order: " + " ".join(seq)[:500])
    done += 1
    if done == 2: break
