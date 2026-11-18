#!/usr/bin/env python3
"""CPU-only: what a full pass of a recording allocates (sizes x2 = the judge's rows): per stream, by size class."""
import collections, glob, pickle, sys
d, rank = sys.argv[1], int(sys.argv[2])
paths = sorted(glob.glob(d + "/alloc-*.pkl"))
chunks = []
with open(paths[rank], "rb") as f:
    while True:
        try: chunks.append(pickle.load(f))
        except EOFError: break
M = 2.0**20
for ci, (kind, rows, _a, _r, events) in enumerate(chunks):
    if kind != "pass" or rows != 24576: continue
    live = {}; cur = collections.Counter(); peak = collections.Counter(); tot = 0; best = 0; best_by = None
    per_stream_live = collections.Counter(); per_stream_peak = collections.Counter()
    sizes = collections.Counter(); conc = collections.Counter(); concpk = collections.Counter()
    for action, addr, size, stream, _pool in events:
        if action == "alloc":
            s2 = size * 2 if size >= 262144 else size
            live[addr] = (s2, stream); tot += s2; per_stream_live[stream] += s2
            per_stream_peak[stream] = max(per_stream_peak[stream], per_stream_live[stream])
            if s2 >= 16 * M:
                key = (stream, round(s2 / M)); sizes[key] += 1; conc[key] += 1; concpk[key] = max(concpk[key], conc[key])
            if tot > best:
                best = tot; best_by = dict(per_stream_live)
        elif action == "free_requested" and addr in live:
            s2, st = live.pop(addr); tot -= s2; per_stream_live[st] -= s2
            if s2 >= 16 * M: conc[(st, round(s2 / M))] -= 1
    print(f"chunk {ci} rows {rows}: live peak {best / 2**30:.2f} GiB at judge rows; by stream at that moment: " + ", ".join(f"{k}: {v / 2**30:.2f}" for k, v in sorted(best_by.items(), key=lambda kv: -kv[1]) if v > 2**26))
    print("  per-stream own peaks (GiB): " + ", ".join(f"{k}: {v / 2**30:.2f}" for k, v in sorted(per_stream_peak.items(), key=lambda kv: -kv[1]) if v > 2**26), "| sum", round(sum(per_stream_peak.values()) / 2**30, 2))
    slab = sum(k[1] * v for k, v in concpk.items()) / 1024
    print(f"  16 MiB+ blocks: {sum(sizes.values())} allocs in {len(sizes)} (stream, size) classes; sum over classes of size x max concurrent = {slab:.2f} GiB")
    for (st, mb), n in sorted(sizes.items(), key=lambda kv: -kv[0][1] * concpk[kv[0]])[:22]:
        print(f"    stream {st}: {mb:6d} MiB x{n:4d}, max concurrent {concpk[(st, mb)]}")
    break
