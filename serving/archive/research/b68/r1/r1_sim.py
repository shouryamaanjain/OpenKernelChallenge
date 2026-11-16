#!/usr/bin/env python3
"""R1 (estimate): prefill pass sizes the judge's ladder would produce, by a small event simulation of chunked prefill.
Model (all E): c users, each running CONV conversations back to back (2 at 1/4/16 users, 1 at 32: /api/v1/serving
ladder); 13 turns; first turn uniform in [FIRST_LO, FIRST_HI] (judge: mean 74,160, 'varied'); later turns 973 new
tokens (753 new + 220 previous output); 220 output tokens per turn. One prefill pass takes up to 16,384 tokens FIFO
(the request being chunked first) whenever any request waits; else one decode step for every decoding request, 4.1
tokens each (DFlash accept length), step time 8 ms + 3 ms x min(n, 14) (fits M's decode p50 385 / 199 / 82 / 84 tok/s
at 1 / 4 / 16 / 32 users); a pass takes 20 ms + 36 us per row (16K ~ 0.61 s: 32-user TTFT first). Bands as hang.md
section 2. Usage: r1_sim.py [SEEDS]"""
import random
import sys

CHUNK = 16384
U1 = [("<=2048 graph", 1, 2048), ("2049-4095 eager repl.", 2049, 4095), ("4096-8160 SP 1p, no lend (U1)", 4096, 8160),
      ("8161-16383 SP 2p + lend v1 + a2a 2p (U1)", 8161, 16383), ("16384 SP 4p + lend", 16384, 16384)]
V7X = [("4096-5112 SP, no lend (V7)", 4096, 5112), ("5113-16384 SP + lend v2 (V7)", 5113, 16384)]


def simulate(c, seed, first_lo=60000, first_hi=88000, turns=13):
    rng = random.Random(seed)
    conv = 2 if c < 32 else 1
    t = 0.0
    users = [{"conv": 0, "turn": 0, "state": "wait", "left": rng.randint(first_lo, first_hi), "out": 0, "arr": 0.0}
             for _ in range(c)]
    queue = list(range(c))  # FIFO of users with prompt tokens left (head may be partially chunked)
    passes = []
    while True:
        if queue:
            budget, rows, seqs, i = CHUNK, 0, 0, 0
            while budget and i < len(queue):
                u = users[queue[i]]
                take = min(budget, u["left"])
                u["left"] -= take
                budget -= take
                rows += take
                seqs += 1
                i += 1
            t += 0.020 + 36e-6 * rows
            passes.append((seqs, rows))
            done = [q for q in queue if users[q]["left"] == 0]
            queue = [q for q in queue if users[q]["left"] > 0]
            for q in done:
                users[q]["state"] = "decode"
                users[q]["out"] = 220
        else:
            dec = [u for u in users if u["state"] == "decode"]
            if not dec:
                break
            n = len(dec)
            t += 0.008 + 0.003 * min(n, 14)
            for k, u in enumerate(users):
                if u["state"] != "decode":
                    continue
                u["out"] -= 4.1
                if u["out"] <= 0:
                    u["turn"] += 1
                    if u["turn"] == turns:
                        u["conv"] += 1
                        u["turn"] = 0
                        if u["conv"] == conv:
                            u["state"] = "done"
                            continue
                        u["left"] = rng.randint(first_lo, first_hi)
                    else:
                        u["left"] = 973
                    u["state"] = "wait"
                    queue.append(k)
    return passes, t


def table(passes, bands):
    n = len(passes) or 1
    rows = sum(r for _, r in passes) or 1
    out = []
    for lab, lo, hi in bands:
        sel = [p for p in passes if lo <= p[1] <= hi]
        out.append(f"    {lab:44s} {len(sel) / n * 100:5.1f}% of passes  {sum(r for _, r in sel) / rows * 100:5.1f}% of rows"
                   f"  ({len(sel) / max(1, len(SEEDS)):6.1f} passes per slot)")
    return out


SEEDS = range(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
for c in (1, 4, 16, 32):
    allp, tt = [], 0.0
    for s in SEEDS:
        p, t = simulate(c, s)
        allp += p
        tt += t
    print(f"c{c}: {len(allp) / len(SEEDS):.0f} passes per slot, simulated slot {tt / len(SEEDS):.0f} s")
    for l in table(allp, U1 + V7X):
        print(l)
