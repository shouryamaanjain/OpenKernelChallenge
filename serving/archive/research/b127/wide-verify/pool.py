#!/usr/bin/env python3
"""b127 wide-verify: replay of Astra's POOLED verify rows (X1, Nov 19 18:37) next to per-request lanes. CPU only.

Each step, B active requests share 8 * active rows: one anchor each plus 7 * active proposal rows, given to the
(request, depth) prefixes with the highest survival score (prefix-closed per request: scores fall with depth).
Scores: walk rows = cumulative drafter pick probability prod pw[0..j]; copy rows = exp(-j/m) (Astra), j = depth,
m = suffix-match length. A request may take more than 7 proposals only when ELIGIBLE:
  astra : the union's 7 proposals equal the chain on all 7 (union substitutes, or walk == chain), any m
  cons  : m >= 16 and the two latest occurrences agree on >= 7 (chain forced for all rows)
  both  : astra & cons
Accepted = min(leading correct proposals, rows given). Batches: shuffled order of the data set's items, B slots,
a finished item's slot takes the next one; rows per step = 8 x active. tokens per request-step = sum L / steps.
Also: lanes (per-request extra 8-row lanes by consensus length, no pooling) for the same items, and a PRICED pool:
rows beyond 8 x active may be bought at a price theta per row (survival score > theta), cost counted in lanes.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/wide-verify")
import wide_size as W  # noqa: E402

DMAX = 31


def cand_rows(r, k, elig):
    """(scores[depth], lead, eligible) for anchor k of record r."""
    m = int(r["m"][k])
    U = bool(r["U"][k])
    a7 = int(r["agree"][k]) == 7
    cons = m >= 16 and int(r["g"][k]) >= 7
    astra = U or a7
    e = {"astra": astra, "cons": cons, "both": astra and cons, "none": False}[elig]
    if e:
        j = np.arange(DMAX)
        return np.exp(-j / max(m, 1)), int(r["lc"][k]), True
    if U or (a7 and m >= 1):
        j = np.arange(7)
        return np.exp(-j / max(m, 1)), min(int(r["lc"][k]), 7), False
    return np.cumprod(r["pw"][k]), int(r["walk"][k]), False


def replay(items, B, elig, seed, theta=None, lanes_mode=False):
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(items)))
    slots = [None] * B
    steps = toks = rows_total = tiles = req_steps = extra_lanes = 0
    width_hist = np.zeros(33, dtype=np.int64)

    def refill():
        for s in range(B):
            if slots[s] is None and order:
                it = items[order.pop()]
                slots[s] = [it, 0]
    refill()
    while any(x is not None for x in slots):
        act = [s for s in range(B) if slots[s] is not None]
        C = []
        for s in act:
            (r, k0, L, mode), q = slots[s]
            sc, lead, e = cand_rows(r, k0 + q, elig)
            C.append((sc, lead, e))
        n = len(act)
        if lanes_mode:
            # per-request lanes by consensus length (no pooling): 7 + 8 * lanes rows
            d = []
            for (sc, lead, e), s in zip(C, act):
                (r, k0, L, mode), q = slots[s]
                k = k0 + q
                g = int(r["g"][k])
                nl = (1 + (g >= 15) + (g >= 23)) if e else 0
                d.append(min(len(sc), 7 + 8 * nl))
                extra_lanes += nl
        else:
            flat = []
            for i, (sc, lead, e) in enumerate(C):
                for j, v in enumerate(sc):
                    flat.append((-float(v), j, i))
            flat.sort()
            budget = 7 * n
            d = [0] * n
            taken = 0
            for v, j, i in flat:
                if taken < budget:
                    if d[i] == j:
                        d[i] += 1
                        taken += 1
                elif theta is not None and -v > theta and d[i] == j:
                    d[i] += 1
                    taken += 1
            if theta is not None:
                extra_rows = max(0, taken - budget)
                extra_lanes += -(-extra_rows // 8)
        for (sc, lead, e), s, di in zip(C, act, d):
            a = min(lead, di)
            width_hist[1 + di] += 1
            tiles += -(-(1 + di) // 8)
            req_steps += 1
            slots[s][1] += 1 + a
            (r, k0, L, mode), q = slots[s]
            stop = L if mode == "span" else L - 1
            if q >= stop:
                toks += L
                slots[s] = None
        steps += 1
        rows_total += 8 * n
        refill()
    return dict(req_steps=req_steps, toks=toks, steps=steps, tiles=tiles, extra_lanes=extra_lanes, hist=width_hist)


def main():
    recs = W.load_all()
    D = W.datasets(recs)
    for dn in ("assistant spans", "clipped fresh replies", "unclipped fresh replies", "pooled agentic text"):
        items = D[dn]
        base = replay(items, 1, "none", 0)
        tps0 = base["toks"] / base["req_steps"]
        print(f"\n== {dn}: union {base['req_steps']} request-steps, {tps0:.3f} tokens per request-step")
        for elig in ("astra", "cons", "both"):
            for B in (1, 4, 16, 32):
                rs = [replay(items, B, elig, sd) for sd in range(8)]
                tps = np.mean([x["toks"] / x["req_steps"] for x in rs])
                tl = np.mean([x["tiles"] / x["req_steps"] for x in rs])
                h = sum(x["hist"] for x in rs)
                wide = h[9:].sum() / h.sum()
                short = h[:8].sum() / h.sum()
                print(f"   pool {elig:<5} B={B:<2}: {tps:.3f} tok/req-step ({100 * (tps / tps0 - 1):+5.1f}%), "
                      f"tiles/req {tl:.3f}, wider than 8: {100 * wide:4.1f}%, narrower than 8: {100 * short:4.1f}%")
        rs = [replay(items, 4, "cons", sd, lanes_mode=True) for sd in range(4)]
        tps = np.mean([x["toks"] / x["req_steps"] for x in rs])
        lam = np.mean([x["extra_lanes"] / x["req_steps"] for x in rs])
        print(f"   lanes (adaptive, cons, no pooling): {tps:.3f} ({100 * (tps / tps0 - 1):+5.1f}%), lanes/req-step {lam:.3f}")
        for B, theta in ((1, 0.09), (4, 0.23), (16, 0.17), (32, 0.12)):
            rs = [replay(items, B, "cons", sd, theta=theta) for sd in range(8)]
            tps = np.mean([x["toks"] / x["req_steps"] for x in rs])
            lam = np.mean([x["extra_lanes"] / x["req_steps"] for x in rs])
            tl = np.mean([x["tiles"] / x["req_steps"] for x in rs])
            print(f"   priced pool cons B={B:<2} theta {theta}: {tps:.3f} ({100 * (tps / tps0 - 1):+5.1f}%), "
                  f"bought lanes/req-step {lam:.3f}, tiles/req {tl:.3f}")


if __name__ == "__main__":
    main()
