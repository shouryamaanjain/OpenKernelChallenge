"""Exact worst-case padding rows of the expert kernel's packed W-pass tiles (xp / ip), per launch.

Pass rule (nvfp4_experts.cuh build_order): an expert with ne >= WMIN routes runs P = ceil(ne / WMAXN) passes of
nv = roundup16(ceil(ne / P)) rows each; its tile region is P * nv rows (wqoff: bytes = P * nv * 8192).
Padding of a launch = sum over W experts of (P * nv - ne). Maximised by DP over at most NEXP W experts with
sum(ne) <= MAXPAIRS and ne <= cap (a token routes to an expert at most once: cap = tokens per launch for the
8-slot build, = rows per launch for the 1-slot build).  Run: python3 -I tile_bound.py
"""

import numpy as np

NEXP, WMIN, WMAXN = 32, 9, 128


def pad(ne):
    P = -(-ne // WMAXN)
    nv = -(-(-(-ne // P)) // 16) * 16
    return P * nv - ne, P, nv


def worst(maxpairs, cap):
    # candidates: for each (P, nv) the smallest ne that yields it (largest padding for that shape)
    cand = {}
    for ne in range(WMIN, min(cap, maxpairs) + 1):
        p, P, nv = pad(ne)
        if (P, nv) not in cand:
            cand[(P, nv)] = (ne, p)
    cands = sorted(cand.values())
    NEG = -(10**9)
    best = np.full(maxpairs + 1, NEG, dtype=np.int64)
    best[0] = 0
    arg = []
    for _ in range(NEXP):
        new = best.copy()
        choice = np.full(maxpairs + 1, -1, dtype=np.int64)
        for ci, (ne, p) in enumerate(cands):
            shifted = np.full(maxpairs + 1, NEG, dtype=np.int64)
            shifted[ne:] = best[:-ne] + p
            better = shifted > new
            new[better] = shifted[better]
            choice[better] = ci
        arg.append(choice)
        best = new
    # reconstruct one optimum
    r = int(np.argmax(best))
    total = int(best[r])
    picks = []
    for choice in reversed(arg):
        ci = int(choice[r])
        if ci >= 0:
            ne, p = cands[ci]
            picks.append(ne)
            r -= ne
    return total, sorted(picks)


def main():
    for name, maxpairs, cap in (("8 slots x 1,024 tokens", 8192, 1024), ("1 slot x 8,192 rows", 8192, 8192)):
        total, picks = worst(maxpairs, cap)
        sumP = sum(pad(ne)[1] for ne in picks)
        print(f"{name}: worst padding {total} rows with {len(picks)} W experts, routes {sum(picks)}, passes {sumP}")
        vals, counts = np.unique(picks, return_counts=True)
        print("   expert sizes:", ", ".join(f"{c} x {v} (P={pad(v)[1]}, nv={pad(v)[2]}, pad {pad(v)[0]})"
                                          for v, c in zip(vals, counts)))
    # closed-form bounds for a static_assert
    for maxpairs in (8192,):
        sumP = (maxpairs + NEXP * (WMAXN - 1)) // WMAXN
        print(f"MAXPAIRS={maxpairs}: sum P <= {sumP}; bound 16 * (MAXPAIRS / WMAXN + NEXP) = "
              f"{16 * (maxpairs // WMAXN + NEXP)}; 16 * sumP - NEXP = {16 * sumP - NEXP}")
    # per-expert maximum padding by passes (for the record)
    mx = {}
    for ne in range(WMIN, 8193):
        p, P, nv = pad(ne)
        mx[P] = max(mx.get(P, 0), p)
    print("max padding of one expert by passes P:", {P: mx[P] for P in (1, 2, 3, 4, 8, 16, 32, 63, 64)})


if __name__ == "__main__":
    main()
