#!/usr/bin/env python3
"""CPU-only: for each full pass of a recording (sizes x2 = judge rows), the peak of live bytes in blocks of >= T MiB and
in smaller ones separately (what two perfectly packed regions would need), for several T; and what is live when the
largest blocks are allocated."""
import collections, glob, pickle, sys
d, rank = sys.argv[1], int(sys.argv[2])
paths = sorted(glob.glob(d + "/alloc-*.pkl"))
chunks = []
with open(paths[rank], "rb") as f:
    while True:
        try: chunks.append(pickle.load(f))
        except EOFError: break
M = 2.0**20; G = 2.0**30
for ci, (kind, rows, _a, _r, events) in enumerate(chunks):
    if kind != "pass" or rows < 8000: continue
    sc = 2 if True else 1
    out = []
    for T in (192, 512, 900, 1500):
        live = {}; big = small = 0; pb = ps = pt = 0
        for action, addr, size, stream, _pool in events:
            if action == "alloc":
                s2 = size * 2 if size >= 262144 else size
                live[addr] = s2
                if s2 >= T * M: big += s2
                else: small += s2
                pb = max(pb, big); ps = max(ps, small); pt = max(pt, big + small)
            elif action == "free_requested" and addr in live:
                s2 = live.pop(addr)
                if s2 >= T * M: big -= s2
                else: small -= s2
        out.append(f"T={T}: big {pb / G:.2f} + small {ps / G:.2f} = {(pb + ps) / G:.2f}")
    print(f"chunk {ci} rows {rows} (x2): live peak {pt / G:.2f} GiB | two regions: " + "; ".join(out))
    # timeline of the blocks of 700 MiB+: order of allocs and frees
    seq = []; live = {}
    for action, addr, size, stream, _pool in events:
        s2 = size * 2 if size >= 262144 else size
        if action == "alloc":
            live[addr] = s2
            if s2 >= 700 * M: seq.append(f"+{round(s2 / M)}")
        elif action == "free_requested" and addr in live:
            s2 = live.pop(addr)
            if s2 >= 700 * M: seq.append(f"-{round(s2 / M)}")
    print("   700 MiB+ blocks in order: " + " ".join(seq)[:420])
