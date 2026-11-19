#!/usr/bin/env python3
"""Bootstrap over records (assistant spans: 20 records; pooled agentic: 25; fresh: 9 turns) of the step change v union."""
import numpy as np
import wide_size as W

recs = W.load_all()
D = W.datasets(recs)
pols = {"K=15 g>=7": W.make_policy("w1", 15, 16, 7), "K=23 g>=7": W.make_policy("w1", 23, 16, 7),
        "K=31 g>=7": W.make_policy("w1", 31, 16, 7), "ADAPT": W.make_policy("adapt", 31, 16),
        "LAG ADAPT": W.make_policy("adapt", 31, 16, lag=True), "LAG K=15": W.make_policy("w1", 15, 16, 7, lag=True)}
base = W.make_policy("none")
rng = np.random.default_rng(1)
for dn in ("assistant spans", "pooled agentic text", "unclipped fresh replies"):
    items = D[dn]
    keys = sorted(set(id(r) for r, *_ in items))
    idx = {k: i for i, k in enumerate(keys)}
    nrec = len(keys)
    b = np.zeros(nrec)
    for r, k0, L, mode in items:
        b[idx[id(r)]] += W.run(r, base, k0, L, mode)[0]
    line = f"{dn} ({nrec} records):"
    for pn, pol in pols.items():
        s = np.zeros(nrec)
        for r, k0, L, mode in items:
            s[idx[id(r)]] += W.run(r, pol, k0, L, mode)[0]
        pt = 100 * (s.sum() / b.sum() - 1)
        bs = []
        for _ in range(2000):
            j = rng.integers(0, nrec, nrec)
            bs.append(100 * (s[j].sum() / b[j].sum() - 1))
        lo, hi = np.percentile(bs, [5, 95])
        worse = int((s > b).sum())
        line += f"\n   {pn:<10} {pt:+6.2f}% [90% CI {lo:+.2f}, {hi:+.2f}], records worse {worse}/{nrec}"
    print(line)
