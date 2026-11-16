"""Batch 77 job C: pass / unit / stage / byte counts of the route-row build at 16,384-row calls, today (X13: passes of
65-128 tokens run 8-m-tile wide units) against the candidate (every W pass runs 16-m-tile units through run_w).

    python3 research/b77/wpath/fill_sim.py   (CPU, numpy; reads rig/real/analysis/routes_long_place1*.npy)

Recorded routing of 25 whole first-turn prompts (physical ids after placement 1; rank = id // 32), cut into
16,384-row calls (full calls only), layers 1..60. Per rank and layer, one launch (route rows v2):
  expert count n_e; W path if n_e >= WMIN = 9: P = ceil(n_e / 128) passes of nv = roundup16(ceil(n_e / P)) tokens
  (X13 build_order, nvfp4_experts.cuh:610-612); units per pass = 512 / wmt + 256 / wmt, wmt = 16 (nv <= 64) or 8
  (nv > 64) today, 16 always in the candidate; 32 stages per unit.
Per stage: weights wmt x 1,152 B, token tile nv x 256 B (both L2 -> SM), tensor cycles wmt x nv (floor at 4,096 flop
per clock per SM: 2 x 16 wmt x 128 x nv / 4096).
"""

import numpy as np

A = "/home/ubuntu/okc-work/serving/rig/real/analysis/"
NR, NE, PER = 8, 256, 32
WMIN, WMAXN, GRAN = 9, 128, 1152


def calls(bounds, size=16384):
    out = []
    for k in range(len(bounds) - 1):
        lo, hi = int(bounds[k]), int(bounds[k + 1])
        p = 0
        while lo + (p + 1) * size <= hi:
            out.append((k, lo + p * size, lo + (p + 1) * size))
            p += 1
    return out


def per_rank(cnt, cand):
    """cnt: [256] routes per expert in one call and layer -> per-rank dict of counts."""
    res = []
    for r in range(NR):
        c = cnt[r * PER:(r + 1) * PER]
        w = c[c >= WMIN]
        a = c[(c > 0) & (c < WMIN)]
        P = (w + WMAXN - 1) // WMAXN
        nv = ((w + P - 1) // P + 15) // 16 * 16
        wide = nv > 64
        wmt = np.where(wide & (not cand), 8, 16)
        units = P * (512 // wmt + 256 // wmt)
        stages = units * 32
        res.append(dict(
            routes=int(c.sum()), wroutes=int(w.sum()), aroutes=int(a.sum()), aexp=int(len(a)),
            padded=int((P * nv).sum()), passes=int(P.sum()), wide_passes=int((P * wide).sum()),
            wide_routes=int(w[wide].sum()), units=int(units.sum()), stages=int(stages.sum()),
            tensor=int((stages * wmt * nv).sum()),
            wbytes=int((stages * wmt * GRAN).sum()), xbytes=int((stages * nv * 256).sum()),
            nv_hist=np.bincount(nv // 16, weights=P, minlength=9)))
    return res


def main():
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    cs = calls(bounds)
    acc = {False: [], True: []}
    for (k, a, b) in cs:
        blk = np.asarray(place[a:b, 1:61, :]).astype(np.int64)  # rows x 60 x 8
        for li in range(blk.shape[1]):
            cnt = np.bincount(blk[:, li, :].ravel(), minlength=NE)
            for cand in (False, True):
                acc[cand].append(per_rank(cnt, cand))
    print(f"calls of 16,384 rows: {len(cs)} from {len(bounds) - 1} prompts; x 60 layers = {len(acc[False])} (call, layer)")
    keys = ["routes", "wroutes", "aroutes", "aexp", "padded", "passes", "wide_passes", "wide_routes", "units", "stages",
            "tensor", "wbytes", "xbytes"]
    for cand in (False, True):
        rows = acc[cand]
        mean = {k: np.mean([np.mean([r[k] for r in rr]) for rr in rows]) for k in keys}
        busi = []
        for rr in rows:
            i = int(np.argmax([r["routes"] for r in rr]))
            busi.append(rr[i])
        bmean = {k: np.mean([r[k] for r in busi]) for k in keys}
        hist = np.sum([np.sum([r["nv_hist"] for r in rr], axis=0) for rr in rows], axis=0)
        print(f"\n== {'candidate: 16 m-tiles for every W pass' if cand else 'today (X13): wide = 8 m-tiles for nv > 64'}")
        for lab, m in (("mean rank", mean), ("busiest rank", bmean)):
            R = m["routes"]
            print(f"{lab}: routes {R:.0f} (W {m['wroutes']:.0f}, A {m['aroutes']:.1f} in {m['aexp']:.2f} experts); "
                  f"W fill {m['wroutes'] / m['padded']:.4f}; passes {m['passes']:.1f} (wide {m['wide_passes']:.1f}, "
                  f"routes in wide passes {m['wide_routes'] / m['wroutes']:.3f})")
            print(f"   units {m['units']:.0f} ({1000 * m['units'] / R:.2f} per 1,000 routes), stages {m['stages']:.0f}, "
                  f"tensor cycles per route {m['tensor'] / R:.1f} (floor at full fill {2 * 4096 * 12288 / 4096 / 1:.0f}), "
                  f"L2->SM per route: weights {m['wbytes'] / R / 1024:.0f} KB + tokens {m['xbytes'] / R / 1024:.0f} KB "
                  f"= {(m['wbytes'] + m['xbytes']) / R / 1024:.0f} KB")
        print("   pass widths (nv: passes, all ranks):",
              ", ".join(f"{16 * i}: {int(hist[i])}" for i in range(1, 9) if hist[i]))


if __name__ == "__main__":
    main()
