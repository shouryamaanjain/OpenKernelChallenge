"""CPU-only: static per-CTA work of route-row launches under the kernel's schedule (snake rows of W units, A units
cost-balanced by cta_range), on recorded routing. Reports max / mean CTA cost per phase (the tail the slowest CTA
adds) and what a dynamic W-unit queue would leave (one unit). Cost units are the kernel's (CA = 8 per A unit,
wcost(nv) per W unit); a launch's time is set by its slowest CTA.
Run: python3 -I sched_sim.py /path/routes_prompt_night1.npy [windows]"""
import sys

import numpy as np

G_FILL, NEXP, TOK, NCTA, CA, WMIN, WMAXN = 8185, 32, 16384, 132, 8, 9, 128
WC = {16: 152, 32: 182, 48: 208, 64: 244, 80: 145, 96: 162, 112: 173, 128: 192}


def wcost(nv):
    return WC[min(k for k in WC if k >= nv)]


def phase_costs(counts, ph):
    order = sorted([e for e in range(NEXP) if counts[e] > 0], key=lambda e: (-counts[e], e))
    units = []  # W unit costs in unit-index order (expert-major as wb)
    a_units = 0
    for e in order:
        ne = counts[e]
        if ne < WMIN:
            a_units += 512 if ph == 0 else 256
            continue
        P = -(-ne // WMAXN)
        nv = -(-(-(-ne // P)) // 16) * 16
        wm = 8 if nv > 64 else 16
        U = (512 if ph == 0 else 256) // wm
        units += [wcost(nv)] * (P * U)
    w = np.zeros(NCTA)
    for i, c in enumerate(units):
        r, b = divmod(i, NCTA)
        w[b if r % 2 == 0 else NCTA - 1 - b] += c
    atot = a_units * CA
    tau = (atot + w.sum()) / NCTA
    tot = np.maximum(w, tau) if atot > 0 else w  # A units fill CTAs up to tau
    return tot.max() / tot.mean(), max(units) / tot.mean() if units else 0.0, len(units) / NCTA


def main():
    routes = np.load(sys.argv[1], mmap_mode="r")
    nwin = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    rng = np.random.default_rng(5)
    res = {0: [], 1: []}
    for _ in range(nwin):
        s = int(rng.integers(0, routes.shape[0] - TOK))
        li = int(rng.integers(routes.shape[1]))
        win = np.asarray(routes[s:s + TOK, li, :]).astype(np.int64)
        rank = int(np.argmax(np.bincount(win.ravel() // NEXP, minlength=8)))
        local = (win // NEXP) == rank
        cnt = local.sum(1)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        launch = start // G_FILL
        for l in np.unique(launch):
            tok = launch == l
            ids = win[tok][local[tok]] - rank * NEXP
            counts = np.bincount(ids, minlength=NEXP)
            if counts.sum() < 2000:
                continue  # skip the short last launch of a window
            for ph in (0, 1):
                res[ph].append(phase_costs(counts, ph))
    for ph in (0, 1):
        a = np.array(res[ph])
        print(f"phase {ph} ({'W13' if ph == 0 else 'W2'}): {len(a)} full launches; static max/mean "
              f"{a[:, 0].mean():.3f} (p90 {np.percentile(a[:, 0], 90):.3f}); one unit / mean CTA cost "
              f"{a[:, 1].mean():.3f}; W units per CTA {a[:, 2].mean():.1f}")


main()
