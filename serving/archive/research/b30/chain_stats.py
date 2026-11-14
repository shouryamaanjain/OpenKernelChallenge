"""Batch 30: how often is a CTA's next W unit overlappable? Emulates the route-row build's schedule (build_order's W
classification, wb prefixes, get_item's snake over CTAs) on recorded routing, per launch, and counts, for every
CTA's consecutive W units within a phase, the pairs with the same NV (wide) and kind. CPU only.
Run: nice -n 19 python3 -I chain_stats.py [--windows 8] [--tokens 16384] [--G 132]"""
import argparse

import numpy as np

NEXP, TOPK, MAXM = 32, 8, 8192
FILL = MAXM - (TOPK - 1)
WMIN, WMAXN, NMT1, NMT2 = 9, 128, 512, 256


def wmt(nv):
    return 8 if nv > 64 else 16


def launch_units(counts, G):
    """Per phase: the W unit list (expert order, passes, m-tile groups) with each unit's NV; CTA b's units by snake."""
    order = sorted((e for e in range(NEXP) if counts[e] > 0), key=lambda e: (-int(counts[e]), e))
    w = [e for e in order if counts[e] >= WMIN]
    out = []
    for ph, nmt in ((0, NMT1), (1, NMT2)):
        nvs = []
        for e in w:
            ne = int(counts[e])
            P = -(-ne // WMAXN)
            nv = ((ne + P - 1) // P + 15) // 16 * 16
            nvs += [nv] * ((nmt // wmt(nv)) * P)
        nvs = np.array(nvs)
        per_cta = []
        for b in range(G):
            seq, kw = [], 0
            while True:
                i = kw * G + (G - 1 - b if kw & 1 else b)
                if i >= len(nvs):
                    break
                seq.append(nvs[i])
                kw += 1
            per_cta.append(seq)
        out.append(per_cta)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="/home/ubuntu/okc-work/serving/rig/real/analysis/routes_prompt_night1.npy")
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--G", type=int, default=132)
    a = ap.parse_args()
    routes = np.load(a.routes, mmap_mode="r")
    rng = np.random.default_rng(30)
    tot = dict(pairs=0, wide_pairs=0, same_nv=0, same_nv_wide=0, units=0, wide_units=0)
    hist = {}
    for _ in range(a.windows):
        s = int(rng.integers(0, routes.shape[0] - a.tokens))
        li = int(rng.integers(1, routes.shape[1] - 1))
        rk = int(rng.integers(8))
        g = (np.asarray(routes[s:s + a.tokens, li, :]).astype(np.int64) - 32 * rk) % 256
        loc = g < NEXP
        n = loc.sum(1)
        lid = (np.cumsum(n) - n) // FILL
        for launch in sorted(set(lid[n > 0].tolist())):
            sel = (lid == launch) & (n > 0)
            counts = np.bincount(g[sel][loc[sel]], minlength=NEXP)
            for per_cta in launch_units(counts, a.G):
                for seq in per_cta:
                    for x in seq:
                        tot["units"] += 1
                        tot["wide_units"] += x > 64
                        hist[int(x)] = hist.get(int(x), 0) + 1
                    for x, y in zip(seq, seq[1:]):
                        tot["pairs"] += 1
                        tot["same_nv"] += x == y
                        if x > 64:
                            tot["wide_pairs"] += 1
                            tot["same_nv_wide"] += x == y
    print(f"{a.windows} windows of {a.tokens} tokens (random layer, rank), G = {a.G}")
    print("units by NV:", {k: hist[k] for k in sorted(hist)})
    print(f"wide units {tot['wide_units'] / tot['units']:.1%} of W units; consecutive pairs in a CTA's phase: "
          f"{tot['pairs']}; a wide unit followed by one of the same NV: {tot['same_nv_wide'] / max(1, tot['wide_pairs']):.1%}"
          f" of wide units that have a successor; any NV equal: {tot['same_nv'] / max(1, tot['pairs']):.1%}")
    last = tot["wide_units"] - tot["wide_pairs"]
    print(f"wide units with no successor in their phase (phase ends): {last / max(1, tot['wide_units']):.1%}")


if __name__ == "__main__":
    main()
