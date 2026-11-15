"""Batch 46 job 3: wt-g's lending plan constants on recorded routing (CPU only).

    nice -n 19 python3 -I research/b46/plan_grid.py

Plan rule: a copy of wt-g's plan_loans (muse_spark_expert_lending.py, Nov 15) with its constants as parameters:
max_loans, max_lent (per donor), min_moved, P (= _BORROWED_CALL_ROUTES, the borrower's charge in the plan).
Evaluation uses the routes the split really moves (row % 8 < split, as wt-g's kernels do) and charges every borrower
a true fixed cost c (routes) for its extra call: busiest_r(load_r + c * borrower_r) / mean load, summed over
(pass, layer). Stream: routes_long_place1 + routes_long_gen1 cut into 16,384-token passes, remainders >= 4,096
kept, layers 1..60; trivial placement (expert e on rank e // 32).
"""
import itertools
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parents[1] / "rig" / "real" / "analysis"
E, R, PER, UNITS = 256, 8, 32, 8
CHUNK, MIN_TOKENS = 16384, 4096


def plan_loans(counts, max_loans, max_lent, min_moved, P):
    per_rank = counts.reshape(R, -1)
    load = [int(x) for x in per_rank.sum(axis=1)]
    lends, hosts, lent, loans = [0] * R, [False] * R, set(), []
    for _ in range(max_loans):
        donors = [r for r in range(R) if lends[r] < max_lent]
        if not donors:
            break
        donor = max(donors, key=lambda r: (load[r], -r))
        borrowers = [r for r in range(R) if not hosts[r] and r != donor]
        if not borrowers:
            break
        borrower = min(borrowers, key=lambda r: (load[r], r))
        gap = load[donor] - load[borrower] - P
        best = None
        for local in range(PER):
            expert = donor * PER + local
            count = int(per_rank[donor, local])
            if count == 0 or expert in lent:
                continue
            split = min(UNITS, (UNITS * gap + count) // (2 * count))
            moved = count * split // UNITS
            error = abs(gap - 2 * moved)
            if split > 0 and (best is None or error < best[0]):
                best = (error, expert, split, moved)
        if best is None or best[3] < min_moved:
            break
        _, expert, split, moved = best
        loans.append((expert, donor, borrower, split))
        lent.add(expert)
        lends[donor] += 1
        hosts[borrower] = True
        load[donor] -= moved
        load[borrower] += moved + P
    return loans


def passes():
    for name in ("routes_long_place1", "routes_long_gen1"):
        routes = np.load(DATA / f"{name}.npy", mmap_mode="r")
        bounds = np.load(DATA / f"{name}.bounds.npy")
        for p in range(len(bounds) - 1):
            for s in range(int(bounds[p]), int(bounds[p + 1]), CHUNK):
                e = min(s + CHUNK, int(bounds[p + 1]))
                if e - s < MIN_TOKENS:
                    continue
                blk = np.asarray(routes[s:e, 1:61, :]).astype(np.int64)
                unit = (np.arange(e - s) % UNITS)[:, None]
                c8 = np.stack(
                    [np.bincount((blk[:, li, :] * UNITS + unit).reshape(-1), minlength=E * UNITS)[: E * UNITS]
                     .reshape(E, UNITS) for li in range(60)])
                yield e - s, c8


def main():
    grid = {
        "max_loans": (4, 6, 8),
        "max_lent": (2, 3),
        "min_moved": (128, 256, 512),
        "P": (0, 128, 256, 512),
    }
    true_costs = (0, 128, 256, 512)
    combos = list(itertools.product(*grid.values()))
    # acc[combo][c] = sum of busiest with true cost c; plus loans and harmed counts
    acc = {k: np.zeros(len(true_costs)) for k in combos}
    loans_n = {k: 0 for k in combos}
    harmed = {k: np.zeros(len(true_costs), np.int64) for k in combos}
    pull_two = {k: 0 for k in combos}
    base_max = base_mean = 0.0
    n_layers = 0
    by_size = {}
    for tokens, c8 in passes():
        size = "16K" if tokens == CHUNK else "4K-16K"
        bs = by_size.setdefault(size, [0.0, 0.0, {k: np.zeros(len(true_costs)) for k in combos}])
        for li in range(60):
            counts8 = c8[li]
            counts = counts8.sum(axis=1)
            load = counts.reshape(R, PER).sum(axis=1)
            before, mean = load.max(), load.mean()
            base_max += before
            base_mean += mean
            bs[0] += before
            bs[1] += mean
            n_layers += 1
            cache = {}
            for k in combos:
                max_loans, max_lent, min_moved, P = k
                key = (max_loans, max_lent, min_moved, P)
                if key not in cache:
                    cache[key] = plan_loans(counts, max_loans, max_lent, min_moved, P)
                loans = cache[key]
                new = load.astype(np.int64).copy()
                borrower = np.zeros(R, np.int64)
                donors = {}
                for expert, d, b, split in loans:
                    moved = int(counts8[expert, :split].sum())
                    new[d] -= moved
                    new[b] += moved
                    borrower[b] = 1
                    donors[d] = donors.get(d, 0) + 1
                loans_n[k] += len(loans)
                pull_two[k] += sum(1 for v in donors.values() if v >= 2)
                for ci, c in enumerate(true_costs):
                    m = (new + c * borrower).max()
                    acc[k][ci] += m
                    bs[2][k][ci] += m
                    harmed[k][ci] += m > before
    print(f"layer-passes {n_layers}; busiest / mean without lending {base_max / base_mean:.3f}")
    print("columns: busiest / mean after lending when each borrower's extra call really costs c routes "
          f"(c = {', '.join(map(str, true_costs))}); loans/layer; donors with >=2 loans per layer; harmed layers at c=256")
    rows = []
    for k in combos:
        r = acc[k] / base_mean
        rows.append((r[2], k, r))
    rows.sort()
    print(f"{'max_loans':>9} {'max_lent':>8} {'min_moved':>9} {'P':>4} | " + " ".join(f"c={c:<4}" for c in true_costs)
          + " | loans  2-lend harmed")
    for _, k, r in rows:
        print(f"{k[0]:>9} {k[1]:>8} {k[2]:>9} {k[3]:>4} | " + " ".join(f"{v:6.3f}" for v in r)
              + f" | {loans_n[k] / n_layers:5.2f} {pull_two[k] / n_layers:5.2f} {harmed[k][2]:6d}")
    cur = (4, 2, 512, 512)
    print("\nby pass size (c = 256):")
    for size, (bm, mn, a) in by_size.items():
        best = min(combos, key=lambda k: a[k][2])
        print(f"  {size}: none {bm / mn:.3f}; current {cur} {a[cur][2] / mn:.3f}; best {best} {a[best][2] / mn:.3f}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
