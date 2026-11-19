#!/usr/bin/env python3
"""b125: compare the per-buffer lattice digests of shim2 across TP ranks. python3 cmp_scores2.py <dir>
A buffer is LIVE at a step if its digest on rank 0 changed since the previous step (the step's graph replay rewrote
it). Verdict: at every step, every live buffer must have one digest on all ranks."""
import collections, glob, os, re, sys
d = sys.argv[1]
paths = sorted(glob.glob(os.path.join(d, "rank*.txt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
R = [[l.split() for l in open(p) if l.strip()] for p in paths]
if len(R) < 2:
    print(f"ranks found: {len(R)}: NOTHING TO COMPARE"); sys.exit(1)
meta = [l.split(None, 2) for l in open(paths[0][:-4] + ".meta")] if os.path.exists(paths[0][:-4] + ".meta") else []
n = min(len(r) for r in R)
nb = int(R[0][0][2])
print("ranks", len(R), "steps per rank", [len(r) for r in R], "buffers", nb)
live_bad = live_ok = stale_bad = nolive = 0
by_bs = collections.defaultdict(lambda: [0, 0, 0])   # bs -> [steps, live buffers differing, stale buffers differing]
live_hist = collections.Counter(); first_bad = None; bad_bufs = collections.Counter(); live_bufs = collections.Counter()
for i in range(n):
    bs = int(R[0][i][1])
    same_bs = len({r[i][1] for r in R}) == 1
    by_bs[bs][0] += 1
    nlive = 0
    for b in range(nb):
        vals = {r[i][3 + b] for r in R}
        live = i > 0 and R[0][i][3 + b] != R[0][i - 1][3 + b]
        if live:
            nlive += 1; live_bufs[b] += 1
            if len(vals) > 1 or not same_bs:
                live_bad += 1; by_bs[bs][1] += 1; bad_bufs[b] += 1
                if first_bad is None: first_bad = (i, b)
            else:
                live_ok += 1
        elif len(vals) > 1:
            stale_bad += 1; by_bs[bs][2] += 1
    live_hist[nlive] += 1; nolive += nlive == 0 and i > 0
print(f"steps compared {n}; live buffers per step (count: steps): {dict(sorted(live_hist.items()))}; steps after the first with no live buffer: {nolive}")
print(f"live buffer digests equal on all ranks: {live_ok}; DIFFERING: {live_bad} (first at step, buffer: {first_bad}); stale buffers differing: {stale_bad}")
print("by batch size (steps, live differing, stale differing):", {k: tuple(v) for k, v in sorted(by_bs.items())})
if meta:
    top = [(b, c) for b, c in live_bufs.most_common(8)]
    print("most often live buffers (index: captured bs, num_tokens; times live):", [(b, meta[b][1], meta[b][2].split()[0], c) for b, c in top if b < len(meta)])
    if bad_bufs:
        print("differing live buffers:", [(b, meta[b][1], meta[b][2].split()[0], c) for b, c in bad_bufs.most_common(8) if b < len(meta)])
# The buffers a step's gates can read: those captured for exactly this batch size (one per graph variant). If the graph
# memory of different keys overlaps, other keys' views also change at a step without being read by anything.
ex_ok = ex_bad = ex_changed = ex_steps_nochange = 0
ex_bad_by_bs = collections.Counter(); ex_first = None
if meta:
    cbs = [int(m[1]) for m in meta]
    for i in range(n):
        bs = int(R[0][i][1])
        idx = [b for b in range(nb) if cbs[b] == bs]
        ch = 0
        for b in idx:
            vals = {r[i][3 + b] for r in R}
            if i > 0 and R[0][i][3 + b] != R[0][i - 1][3 + b]:
                ch += 1
            if len(vals) > 1:
                ex_bad += 1; ex_bad_by_bs[bs] += 1
                if ex_first is None: ex_first = (i, b)
            else:
                ex_ok += 1
        ex_changed += ch; ex_steps_nochange += (ch == 0 and i > 0)
    print(f"buffers captured for exactly the step's batch size: equal on all ranks {ex_ok}, DIFFERING {ex_bad} (first at step, buffer: {ex_first}; by bs {dict(ex_bad_by_bs)}); "
          f"changed since the previous step {ex_changed} (steps where none changed: {ex_steps_nochange})")
print("LIVE SCORES ACROSS RANKS: " + ("ALL BIT-IDENTICAL" if live_bad == 0 and live_ok > 0 else "DIFFER" if live_bad else "NO LIVE BUFFER SEEN")
      + " | EXACT-BS BUFFERS: " + ("ALL BIT-IDENTICAL" if meta and ex_bad == 0 and ex_ok > 0 else "DIFFER" if ex_bad else "no meta"))
