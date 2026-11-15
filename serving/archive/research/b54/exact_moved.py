"""Batch 54 job 2 (CPU): what exact moved-route counts buy the lending plan, padding of per-row packing, free slots.

Recorded routing (routes_prompt_night1, 8 ranks x 32 experts), windows of T rows in SHARD order (the block-cyclic
layout the server's gathered rows have: parts 4 / 2 / 1 at 16K / 8K / 6K), layers 1..60. wt-g's greedy with the v2
limits (hosts 2, lent per donor 4, loans 8, smallest loan 512, borrower charge 512 counted once):
  est     wt-g today: split = min(8, (8 gap + c) // (2 c)), moved = c * split // 8 (plan and accounting)
  acct    same split rule, but moved = exact routes of the rows with row % 8 < split (from the (expert, row % 8)
          histogram) in the error, the 512 floor and the load update
  search  exact moved, and the split chosen by trying all 8 splits (smallest |gap - 2 moved|)
Outcomes are always evaluated with the EXACT routes each loan moves.
Time model (coordinator's fit, H100): rank = 148 us + 219.7 ns x routes, + 100 us once if it borrows (second call).
Also: per-row packing (one slot per taken row, up to 2 routes) with exact per-loan counts: the slot bound is the sum
of the loans' exact taken routes, so the padding is the rows holding both loans' routes; and how many borrowers have
1 / 2 local experts with no route (single-call lending needs one free slot per hosted expert).
"""
import sys

import numpy as np

R, PER, E = 8, 32, 256
SPLIT, MAX_LOANS, MAX_LENT, MAX_HOSTED, MIN_MOVED, CHARGE = 8, 8, 4, 2, 512, 512
T0, T1, T_BORROW = 148.0, 0.2197, 100.0


def plan(count, prefix, mode):
    """count[e], prefix[e][s] = exact routes of rows with row % 8 < s (s = 0..8). Returns [(e, donor, borrower, s)]."""
    per_rank = count.reshape(R, PER).tolist()
    load = [sum(r) for r in per_rank]
    lends, hosts, lent, loans = [0] * R, [0] * R, set(), []
    for _ in range(MAX_LOANS):
        donors = [r for r in range(R) if lends[r] < MAX_LENT]
        if not donors:
            break
        donor = max(donors, key=lambda r: (load[r], -r))
        borrowers = [r for r in range(R) if hosts[r] < MAX_HOSTED and r != donor]
        if not borrowers:
            break
        borrower = min(borrowers, key=lambda r: (load[r], r))
        charge = 0 if hosts[borrower] else CHARGE
        gap = load[donor] - load[borrower] - charge
        best = None
        for local, c in enumerate(per_rank[donor]):
            e = donor * PER + local
            if c == 0 or e in lent:
                continue
            if mode == "search":
                cands = range(1, SPLIT + 1)
            else:
                cands = [min(SPLIT, (SPLIT * gap + c) // (2 * c))]
            for s in cands:
                if s <= 0:
                    continue
                moved = c * s // SPLIT if mode == "est" else int(prefix[e][s])
                err = abs(gap - 2 * moved)
                if best is None or err < best[0]:
                    best = (err, e, s, moved)
        if best is None or best[3] < MIN_MOVED:
            break
        _, e, s, moved = best
        loans.append((e, donor, borrower, s))
        lent.add(e)
        lends[donor] += 1
        hosts[borrower] += 1
        load[donor] -= moved
        load[borrower] += moved + charge
    return loans


def shard_order(T, parts):
    rows = T // (parts * R)  # rows of one (part, rank) block
    g = np.arange(T)
    r, rem = g // (T // R), g % (T // R)
    p, i = rem // rows, rem % rows
    return p * (T // parts) + r * rows + i  # token of gathered row g


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    for T, parts in ((16384, 4), (8192, 2), (6144, 1)):
        tok = shard_order(T, parts)
        unit = np.arange(T) % SPLIT
        acc = {m: dict(bm=0.0, slow=0.0, loans=0) for m in ("none", "est", "acct", "search")}
        mean_sum = 0.0
        pad = {1: [0, 0], 2: [0, 0]}  # hosted -> [padding slots, slots]
        free = {1: [0, 0], 2: [0, 0]}  # hosted -> [borrowers with >= hosted free local experts, borrowers]
        est_err = []
        for _ in range(n):
            s0 = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            ids = np.asarray(routes[s0:s0 + T, li, :]).astype(np.int64)[tok]  # gathered (shard) order
            hist = np.bincount((ids * SPLIT + unit[:, None]).reshape(-1), minlength=E * SPLIT).reshape(E, SPLIT)
            count = hist.sum(1)
            prefix = np.concatenate([np.zeros((E, 1), np.int64), np.cumsum(hist, 1)], 1)
            base = count.reshape(R, PER).sum(1).astype(float)
            mean = base.mean()
            mean_sum += mean
            acc["none"]["bm"] += base.max()
            acc["none"]["slow"] += (T0 + T1 * base).max()
            for mode in ("est", "acct", "search"):
                loans = plan(count, prefix, mode)
                load = base.copy()
                borrows = np.zeros(R, bool)
                for e, d, b, s in loans:
                    moved = prefix[e][s]
                    load[d] -= moved
                    load[b] += moved
                    borrows[b] = True
                    if mode == "est":
                        est_err.append(count[e] * s // SPLIT - moved)
                acc[mode]["bm"] += load.max()
                acc[mode]["slow"] += (T0 + T1 * load + T_BORROW * borrows).max()
                acc[mode]["loans"] += len(loans)
                if mode == "search":
                    for b in range(R):
                        mine = [(e, s) for e, d, bb, s in loans if bb == b]
                        if not mine:
                            continue
                        h = len(mine)
                        taken = [((ids == e).any(1) & (unit < s)) for e, s in mine]
                        routes_taken = sum(int(t.sum()) for t in taken)
                        rows_taken = int(np.logical_or.reduce(taken).sum())
                        pad[h][0] += routes_taken - rows_taken
                        pad[h][1] += routes_taken
                        free[h][0] += int((count[b * PER:(b + 1) * PER] == 0).sum() >= h)
                        free[h][1] += 1
        print(f"T={T} (parts {parts}), {n} layer-passes:")
        none_slow = acc["none"]["slow"]
        for mode in ("none", "est", "acct", "search"):
            a = acc[mode]
            print(f"  {mode:6s}: busiest / mean {a['bm'] / mean_sum:.4f} | slowest rank (model) "
                  f"{a['slow'] / n:7.1f} us = {a['slow'] / none_slow:.4f} of no lending | loans per layer {a['loans'] / n:.2f}")
        ee = np.array(est_err)
        print(f"  est: estimated - exact moved routes per loan: mean {ee.mean():+.1f}, mean |.| {np.abs(ee).mean():.1f}, "
              f"p90 |.| {np.percentile(np.abs(ee), 90):.0f}")
        for h in (1, 2):
            p_, s_ = pad[h]
            f_, b_ = free[h]
            print(f"  borrowers hosting {h}: {b_} | per-row packing padding {p_} of {s_} slots ({100 * p_ / max(s_, 1):.2f}%)"
                  f" | with >= {h} route-free local experts: {100 * f_ / max(b_, 1):.1f}%")


if __name__ == "__main__":
    main()
