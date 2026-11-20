import sys, glob, os, pickle, collections
sys.path.insert(0, '/work/serving/rig/analysis')
G = 2.0**30; M = 2.0**20
d, rank = sys.argv[1], int(sys.argv[2])
paths = sorted(glob.glob(os.path.join(d, "alloc-*.pkl")))
chunks = []
with open(paths[rank], "rb") as f:
    while True:
        try: chunks.append(pickle.load(f))
        except EOFError: break
n = 0
for index, (kind, rows, allocated, reserved, events) in enumerate(chunks):
    if kind != "pass": continue
    n += 1
    live = collections.Counter(); high = collections.Counter(); tot = peak = 0; sizes = {}
    big = collections.defaultdict(collections.Counter)
    for action, addr, size, stream, pool in events:
        if action == "alloc":
            sizes[addr] = (size, stream)
            live[stream] += size; high[stream] = max(high[stream], live[stream]); tot += size; peak = max(peak, tot)
            if size >= 64 * M: big[stream][round(size / M)] += 1
        elif action == "free_requested" and addr in sizes:
            s, st = sizes.pop(addr); live[st] -= s; tot -= s
    hw = sum(high.values())
    print(f"pass {n} rows {rows}: live peak {peak / G:.2f} GiB ({peak / rows / 1024:.0f} KB/row); per-stream high-water sum {hw / G:.2f} GiB ({hw / rows / 1024:.0f} KB/row); streams: " + ", ".join(f"{k}: {v / G:.2f}" for k, v in sorted(high.items(), key=lambda kv: -kv[1])[:5]))
    if n in (2,):
        for st, c in big.items():
            print(f"   stream {st}: blocks of 64 MiB+ (MiB x count): " + " ".join(f"{k}x{v}" for k, v in sorted(c.items(), reverse=True)[:14]))
