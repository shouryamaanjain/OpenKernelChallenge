#!/usr/bin/env python3
"""Score of pooled verify rows (Astra X1) v per-request lanes, same model as score_wide.py.
Pooled rows keep the expert bank's rows per step; they still pay attention TILES: each extra 8-query tile of a request
reads the request's whole KV once more. Attention cost per extra tile, of a step (from the fused kernel's per-layer
times, INVENTORY VA0: full 21.2 us at 1 request .. 259 us at 32, sliding 5.0 .. 18.8; judge contexts 74-86K):
~2.2% at 1 user (the plan halves the CTAs per request), 1.3% at 4, 0.5% at 12, 0.4% at 20 requests.
Lanes (bought rows) cost the full lane cost c_n (set A: 15 / 10 / 1.5 / 1%).
Replay batch per load: 1 -> B=1, 4 -> B=4, 16 -> B=16, 32 -> B=32."""
import numpy as np
import pool as P
import wide_size as W
from score_wide import LOADS, SHARE, ELAST, NEFF, COSTS

ATT = dict(zip(LOADS, (0.022, 0.013, 0.005, 0.004)))
THETA = dict(zip(LOADS, (0.09, 0.23, 0.17, 0.12)))
BATCH = dict(zip(LOADS, (1, 4, 16, 32)))


def thr(G, s):
    return 1 / (1 - s + s / (1 + G)) - 1


recs = W.load_all()
D = W.datasets(recs)
for dn in ("assistant spans", "pooled agentic text", "unclipped fresh replies", "clipped fresh replies"):
    items = D[dn]
    b = P.replay(items, 1, "none", 0)
    tps0 = b["toks"] / b["req_steps"]
    print(f"\n== {dn}")
    for label, elig, priced in (("pool astra-eligible", "astra", False), ("pool consensus-eligible", "cons", False),
                                ("priced pool (lanes + pool), cons", "cons", True)):
        Gs, Gi = {}, {}
        for n in LOADS:
            rs = [P.replay(items, BATCH[n], elig, sd, theta=THETA[n] if priced else None) for sd in range(6)]
            R = np.mean([x["toks"] / x["req_steps"] for x in rs]) / tps0
            tiles = np.mean([x["tiles"] / x["req_steps"] for x in rs])
            lam = np.mean([x["extra_lanes"] / x["req_steps"] for x in rs])
            extra_tiles = max(0.0, tiles - 1 - lam)
            M = 1 + COSTS["A"][n] * NEFF[n] * lam + ATT[n] * NEFF[n] * extra_tiles
            Gs[n] = R / M - 1
            Gi[n] = R / (1 + COSTS["A"][n] * NEFF[n] * lam) - 1
        sc = 100 * sum(ELAST[n] * thr(Gs[n], SHARE[n]) for n in LOADS)
        si = 100 * sum(ELAST[n] * thr(Gi[n], SHARE[n]) for n in LOADS)
        g = " ".join(f"{100 * Gs[n]:+5.1f}" for n in LOADS)
        print(f"   {label:<36} decode {g} | score {sc:+5.2f}% (tiles free: {si:+5.2f}%)")
