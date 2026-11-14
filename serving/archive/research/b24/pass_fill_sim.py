"""CPU-only: pass geometry of route-row launches on recorded prefill routing, WMAXN 128 vs 256.
Windows of 16,384 consecutive recorded prompt tokens (routes_prompt_night1.npy, int16 [rows, 62 layers, 8]),
random layer, busiest EP8 rank (32 local experts). Route-row layout: rows in (token, slot) order, a launch opens at
packed row l * 8185 (no token split). Per launch and local expert with ne routes: A path below 9, else
P = ceil(ne / WMAXN) passes of nv = roundup16(ceil(ne / P)); units of 8 m-tiles above 64 tokens (W13 64 + W2 32
per pass), of 16 m-tiles at <= 64 (W13 32 + W2 16).
Prints per-route padded tensor work (in token-rows), passes, W units and weight streams, for both WMAXN.
Run: python3 -I pass_fill_sim.py /path/routes_prompt_night1.npy [windows]"""
import sys

import numpy as np

G, MAXM, NEXP, TOK = 8185, 8192, 32, 16384


def passes(ne, wmaxn):
    P = -(-ne // wmaxn)
    nv = -(-(-(-ne // P)) // 16) * 16
    return P, nv


def main():
    routes = np.load(sys.argv[1], mmap_mode="r")
    nwin = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    rng = np.random.default_rng(3)
    agg = {w: dict(routes=0, a_routes=0, rows=0, passes=0, units=0, streams=0, full=0, launches=0)
           for w in (128, 256)}
    per_launch = []
    for _ in range(nwin):
        s = int(rng.integers(0, routes.shape[0] - TOK))
        li = int(rng.integers(routes.shape[1]))
        win = np.asarray(routes[s:s + TOK, li, :]).astype(np.int64)
        rank = int(np.argmax(np.bincount(win.ravel() // NEXP, minlength=8)))
        local = (win // NEXP) == rank
        cnt = local.sum(1)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        launch = start // G
        for l in np.unique(launch):
            tok = launch == l
            ids = win[tok][local[tok]] - rank * NEXP
            ne_all = np.bincount(ids, minlength=NEXP)
            per_launch.append(int(ne_all.sum()))
            for w in (128, 256):
                a = agg[w]
                a["launches"] += 1
                for ne in ne_all:
                    if ne == 0:
                        continue
                    a["routes"] += ne
                    a["streams"] += 1 if ne < 9 else passes(ne, w)[0]
                    if ne < 9:
                        a["a_routes"] += ne
                        continue
                    P, nv = passes(ne, w)
                    a["rows"] += P * nv
                    a["passes"] += P
                    a["units"] += P * (96 if nv > 64 else 48)
                    if nv == w:
                        a["full"] += ne
    print(f"{nwin} windows of {TOK} tokens, busiest rank; routes per launch: mean {np.mean(per_launch):.0f}, "
          f"min {min(per_launch)}, max {max(per_launch)}; launches per window {len(per_launch) / nwin:.2f}")
    for w in (128, 256):
        a = agg[w]
        wr = a["routes"] - a["a_routes"]
        print(f"WMAXN {w}: W routes {wr / a['routes']:.3f} of all; fill (routes / padded rows) {wr / a['rows']:.3f}; "
              f"routes in passes at the full width {a['full'] / wr:.3f}; passes per 1k routes {1e3 * a['passes'] / wr:.2f}; "
              f"W units per route {a['units'] / wr:.3f}; weight streams per 1k routes {1e3 * a['streams'] / a['routes']:.2f}")


main()
