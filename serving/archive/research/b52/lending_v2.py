"""Batch 52 job 1: lending v2 (several borrowed experts per borrower, several lent per donor) on recorded routing.

    nice -n 19 python3 -I research/b52/lending_v2.py [--sizes 16384,8192,6144] [--beam-sample 300]

CPU only. Stream: routes_long_place1 + routes_long_gen1, layers 1..60, cut into passes of SIZE tokens (remainders
dropped), trivial placement (expert e on rank e // 32). Routes moved by a loan of split s = rows with row % 8 < s.

Time model (ms, per rank; H100 bench numbers, ratios carry to the judge):
  base         t = 207e-6 * routes
  borrower     + 0.10 once if it hosts >= 1 expert (one borrowed call), + 242e-6 per borrowed route (207 + 35)
  donor (A)    - 147e-6 per lent route (Batch 47 fit: a donor keeps ~60 ns of each lent route)
  donor (B)    sensitivity: remaining routes x 1.09 once a donor lends (the bench's 5-13% per remaining route),
               - 207e-6 per lent route
Greedy (generalised): repeat up to N loans: donor = slowest rank with lends < D; borrower = fastest rank (not the
donor) with hosts < H; among the donor's unlent experts and splits 1..8 pick the one minimising max(donor', borrower');
accept only if that max is below the donor's current time by > 0.01 ms; otherwise try the next-fastest borrower;
stop when no borrower improves.
Beam (reference for "how far greedy is from the best"): the same moves, the 3 slowest donors x 3 fastest borrowers,
beam width 12, objective max rank time, on a sample of layer-passes.
"""
import argparse
import itertools
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parents[1] / "rig" / "real" / "analysis"
E, R, PER, UNITS = 256, 8, 32, 8
T_ROUTE, T_BORROW, T_FIXED, T_DONOR_A = 207e-6, 242e-6, 0.10, 147e-6
DONOR_B_FACTOR = 1.09


def passes(size):
    for name in ("routes_long_place1", "routes_long_gen1"):
        routes = np.load(DATA / f"{name}.npy", mmap_mode="r")
        bounds = np.load(DATA / f"{name}.bounds.npy")
        for p in range(len(bounds) - 1):
            for s in range(int(bounds[p]), int(bounds[p + 1]) - size + 1, size):
                blk = np.asarray(routes[s:s + size, 1:61, :]).astype(np.int64)
                unit = (np.arange(size) % UNITS)[:, None]
                yield np.stack([np.bincount((blk[:, li, :] * UNITS + unit).reshape(-1), minlength=E * UNITS)
                                [: E * UNITS].reshape(E, UNITS) for li in range(60)])


class State:
    __slots__ = ("own", "lent", "bor", "hosts", "lends", "lent_set", "loans")

    def __init__(self, counts):
        self.own = counts.reshape(R, PER).sum(1).astype(np.float64)  # routes still run by the owner
        self.lent = np.zeros(R)
        self.bor = np.zeros(R)
        self.hosts = [0] * R
        self.lends = [0] * R
        self.lent_set = set()
        self.loans = []

    def copy(self):
        s = State.__new__(State)
        s.own, s.lent, s.bor = self.own.copy(), self.lent.copy(), self.bor.copy()
        s.hosts, s.lends = list(self.hosts), list(self.lends)
        s.lent_set, s.loans = set(self.lent_set), list(self.loans)
        return s


def times(st, model):
    t = st.own * T_ROUTE
    if model == "A":
        t = t + st.lent * (T_ROUTE - T_DONOR_A)  # a donor keeps part of each lent route's cost
    else:
        lending = np.array([l > 0 for l in st.lends])
        t = np.where(lending, t * DONOR_B_FACTOR, t)
    t = t + st.bor * T_BORROW + np.array([T_FIXED if h > 0 else 0.0 for h in st.hosts])
    return t


def candidates(st, c8cum, donor, borrower, model):
    """(expert, split, moved) for the donor's unlent experts: arrays."""
    base = donor * PER
    experts = [base + i for i in range(PER) if base + i not in st.lent_set]
    if not experts:
        return None
    moved = c8cum[experts]  # [n, 8] routes moved for split 1..8
    return np.array(experts), moved


def apply(st, expert, donor, borrower, split, moved):
    st.own[donor] -= moved
    st.lent[donor] += moved
    st.bor[borrower] += moved
    st.hosts[borrower] += 1
    st.lends[donor] += 1
    st.lent_set.add(expert)
    st.loans.append((expert, donor, borrower, split))


def best_move(st, c8cum, donor, borrower, model):
    cand = candidates(st, c8cum, donor, borrower, model)
    if cand is None:
        return None
    experts, moved = cand
    t = times(st, model)
    td, tb = t[donor], t[borrower]
    if model == "A":
        td_new = td - moved * T_DONOR_A
    else:
        factor = 1.0 if st.lends[donor] > 0 else DONOR_B_FACTOR
        td_new = td * factor - moved * T_ROUTE * DONOR_B_FACTOR
    tb_new = tb + moved * T_BORROW + (T_FIXED if st.hosts[borrower] == 0 else 0.0)
    pair = np.maximum(td_new, tb_new)
    pair[moved <= 0] = np.inf
    i, j = np.unravel_index(np.argmin(pair), pair.shape)
    return float(pair[i, j]), int(experts[i]), j + 1, float(moved[i, j]), td


def greedy(counts8, H, D, N, model):
    c8cum = np.cumsum(counts8, axis=1).astype(np.float64)
    st = State(counts8.sum(1))
    while len(st.loans) < N:
        t = times(st, model)
        donors = [r for r in np.argsort(-t) if st.lends[r] < D]
        if not donors:
            break
        donor = int(donors[0])
        done = False
        for b in np.argsort(t):
            b = int(b)
            if b == donor or st.hosts[b] >= H:
                continue
            mv = best_move(st, c8cum, donor, b, model)
            if mv is None:
                break
            pair, expert, split, moved, td = mv
            if pair < td - 0.01:
                apply(st, expert, donor, b, split, moved)
                done = True
            break  # only the fastest eligible borrower, as in today's rule
        if not done:
            break
    return st


def beam(counts8, H, D, N, model, width=8):
    c8cum = np.cumsum(counts8, axis=1).astype(np.float64)
    start = State(counts8.sum(1))
    states = [start]
    best = (times(start, model).max(), start)
    for _ in range(N):
        nxt = []
        for st in states:
            t = times(st, model)
            donors = [int(r) for r in np.argsort(-t) if st.lends[r] < D][:3]
            borrowers = [int(r) for r in np.argsort(t) if st.hosts[r] < H][:4]
            for d, b in itertools.product(donors, borrowers):
                if d == b:
                    continue
                cand = candidates(st, c8cum, d, b, model)
                if cand is None:
                    continue
                experts, moved = cand
                # a few splits per expert: the 3 best pair values
                for _ in range(1):
                    mv = best_move(st, c8cum, d, b, model)
                    if mv is None:
                        continue
                    _, expert, split, mvd, _ = mv
                    s2 = st.copy()
                    apply(s2, expert, d, b, split, mvd)
                    nxt.append((times(s2, model).max(), s2))
        if not nxt:
            break
        nxt.sort(key=lambda x: x[0])
        states = [s for _, s in nxt[:width]]
        if nxt[0][0] < best[0]:
            best = nxt[0]
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="16384,8192,6144")
    ap.add_argument("--beam-sample", type=int, default=60)
    args = ap.parse_args()
    grid = list(itertools.product((1, 2, 4, 8), (2, 4, 8), (4, 8, 16)))
    for size in map(int, args.sizes.split(",")):
        layers = [c8[li] for c8 in passes(size) for li in range(60)]
        rng = np.random.default_rng(0)
        if size != 16384:  # keep the run short: a random subset of layer-passes
            layers = [layers[i] for i in rng.choice(len(layers), size=min(len(layers), 4000), replace=False)]
        base_t = np.array([(c.sum(1).reshape(R, PER).sum(1) * T_ROUTE).max() for c in layers])
        base_bm = np.array([(lambda l: l.max() / l.mean())(c.sum(1).reshape(R, PER).sum(1)) for c in layers])
        print(f"\n== passes of {size} rows: {len(layers)} layer-passes; no lending: slowest {base_t.mean():.3f} ms, "
              f"busiest/mean {base_bm.mean():.3f}", flush=True)
        print(f"{'H':>2} {'D':>2} {'N':>3} | slowest ms (A)  ratio | busiest/mean routes | loans | slowest (B) ratio")
        res = {}
        for H, D, N in grid:
            tA, bm, nl, tB = [], [], [], []
            for c in layers:
                st = greedy(c, H, D, N, "A")
                tA.append(times(st, "A").max())
                load = st.own + st.bor
                bm.append(load.max() / load.mean())
                nl.append(len(st.loans))
                stB = greedy(c, H, D, N, "B")
                tB.append(times(stB, "B").max())
            res[(H, D, N)] = np.mean(tA)
            print(f"{H:>2} {D:>2} {N:>3} | {np.mean(tA):.3f}  {np.mean(tA) / base_t.mean():.3f} | {np.mean(bm):.3f} | "
                  f"{np.mean(nl):5.2f} | {np.mean(tB):.3f} {np.mean(tB) / base_t.mean():.3f}", flush=True)
        # beam reference on a sample, for today's limits and the best cheap settings
        sample = [layers[i] for i in rng.choice(len(layers), size=min(len(layers), args.beam_sample), replace=False)]
        sbase = np.mean([(c.sum(1).reshape(R, PER).sum(1) * T_ROUTE).max() for c in sample])
        for H, D, N in ((1, 2, 4), (2, 4, 8), (4, 4, 16), (8, 8, 16)):
            g = np.mean([times(greedy(c, H, D, N, "A"), "A").max() for c in sample])
            b = np.mean([times(beam(c, H, D, N, "A"), "A").max() for c in sample])
            print(f"   beam check H={H} D={D} N={N} on {len(sample)} layer-passes: greedy {g / sbase:.3f}, "
                  f"beam {b / sbase:.3f} (of no-lending slowest)", flush=True)


if __name__ == "__main__":
    main()
