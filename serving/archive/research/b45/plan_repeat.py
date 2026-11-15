"""Batch 45 job 2 (d): how often a layer's lending plan repeats between consecutive passes (CPU only).

    nice -n 19 python3 -I research/b45/plan_repeat.py

Plan rule: a copy of wt-e's plan_loans (muse_spark_expert_lending.py, Nov 15 10:00), trivial placement
(expert e on rank e // 32). Stream: routes_long_place1 + routes_long_gen1 cut into 16,384-token passes,
remainders >= 4,096 kept, layers 1..60 (the same stream as research/b44/plan/plan_study.py).
Reports loans per layer, donors lending two, and for consecutive passes of one prompt:
  same-borrower hit: the borrower borrows the same expert from the same donor as in the previous pass, same layer;
  any-loan hit: the expert was lent (to anyone) in the previous pass, same layer.
"""
import pathlib
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parents[1] / "rig" / "real" / "analysis"
E, R = 256, 8
CHUNK, MIN_TOKENS = 16384, 4096
SPLIT_UNITS, MAX_LOANS, MAX_LENT, MIN_MOVED, BORROWED_CALL = 8, 4, 2, 512, 512


def plan_loans(counts):
    per_rank = counts.reshape(R, -1)
    epr = per_rank.shape[1]
    load = [int(x) for x in per_rank.sum(axis=1)]
    lends, hosts, lent, loans = [0] * R, [False] * R, set(), []
    for _ in range(MAX_LOANS):
        donors = [r for r in range(R) if lends[r] < MAX_LENT]
        donor = max(donors, key=lambda r: (load[r], -r))
        borrowers = [r for r in range(R) if not hosts[r] and r != donor]
        if not borrowers:
            break
        borrower = min(borrowers, key=lambda r: (load[r], r))
        gap = load[donor] - load[borrower] - BORROWED_CALL
        best = None
        for local in range(epr):
            expert = donor * epr + local
            count = int(per_rank[donor, local])
            if count == 0 or expert in lent:
                continue
            split = min(SPLIT_UNITS, (SPLIT_UNITS * gap + count) // (2 * count))
            moved = count * split // SPLIT_UNITS
            error = abs(gap - 2 * moved)
            if split > 0 and (best is None or error < best[0]):
                best = (error, expert, split, moved)
        if best is None or best[3] < MIN_MOVED:
            break
        _, expert, split, moved = best
        loans.append((expert, donor, borrower, split))
        lent.add(expert)
        lends[donor] += 1
        hosts[borrower] = True
        load[donor] -= moved
        load[borrower] += moved + BORROWED_CALL
    return loans


def passes():
    """Yields (prompt key, pass index in prompt, tokens, counts [60, 256])."""
    for name in ("routes_long_place1", "routes_long_gen1"):
        routes = np.load(DATA / f"{name}.npy", mmap_mode="r")
        bounds = np.load(DATA / f"{name}.bounds.npy")
        for p in range(len(bounds) - 1):
            k = 0
            for s in range(int(bounds[p]), int(bounds[p + 1]), CHUNK):
                e = min(s + CHUNK, int(bounds[p + 1]))
                if e - s < MIN_TOKENS:
                    continue
                blk = np.asarray(routes[s:e, 1:61, :]).astype(np.int64)
                counts = np.stack([np.bincount(blk[:, li, :].reshape(-1), minlength=E)[:E] for li in range(60)])
                yield (name, p), k, e - s, counts
                k += 1


def main():
    n_layers = n_loans = 0
    per_layer = Counter()
    donor_two = 0
    same_b = same_b_total = any_hit = any_total = 0
    prev_key, prev_plans = None, None
    n_pass = 0
    for key, k, tokens, counts in passes():
        n_pass += 1
        plans = [plan_loans(counts[li]) for li in range(60)]
        for li, loans in enumerate(plans):
            n_layers += 1
            n_loans += len(loans)
            per_layer[len(loans)] += 1
            donors = Counter(d for _, d, _, _ in loans)
            donor_two += sum(1 for c in donors.values() if c == 2)
            if prev_key == key and prev_plans is not None:
                prev = prev_plans[li]
                prev_by_b = {b: (x, d) for x, d, b, _ in prev}
                prev_experts = {x for x, _, _, _ in prev}
                for x, d, b, _ in loans:
                    same_b_total += 1
                    same_b += prev_by_b.get(b) == (x, d)
                    any_total += 1
                    any_hit += x in prev_experts
        prev_key, prev_plans = key, plans
    print(f"passes {n_pass}, layer-passes {n_layers}, loans/layer {n_loans / n_layers:.2f}")
    print("loans per layer histogram:", dict(sorted(per_layer.items())))
    print(f"donors lending two, per layer: {donor_two / n_layers:.2f}")
    if same_b_total:
        print(f"consecutive passes: same-borrower hit {same_b / same_b_total:.1%} of {same_b_total} loans; "
              f"expert lent in previous pass {any_hit / any_total:.1%}")


if __name__ == "__main__":
    main()
