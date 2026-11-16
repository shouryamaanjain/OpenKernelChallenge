"""Decode replica TABLE study (CPU only): which popularity source and host assignment, at which R.

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 okc-serve bash -c \
        "cd /tmp && nice -n 19 python3 -I /work/serving/research/b68/table/table_study.py --part all"

Rule (FIXED, reused): rig/analysis/decode_replica_rule.py::assign_reference -- one pass over the table, most popular
first, a touched entry (x, owner o, host h) moves iff D[h] + 1 < D[o] (D updated after each move). The "free slot"
condition is always true there (every host holds exactly its R table entries), so it is not modelled either.
Round-robin table: decode_replica_rule.py::build_table (reused). This file adds a numba kernel of the same rule (checked
bit-exact against assign_reference on random steps before use), host-assignment variants and the sources.

Steps: as decode_replica_rule.py -- each of the B requests is 8 consecutive generated tokens starting at a uniform
random row of routes_night1.npy (layers 1..60); here S steps per B, all 60 layers; the metric is the mean over steps
and layers of the largest per-rank distinct-expert count. SE = std over steps of the step's layer-mean / sqrt(S)
(step-sampling error only; the steps are common to every table, so differences are paired).

Data facts used (from rig/real/logs/server-night1.log): routes_night1.npy = 65 turns x 219 rows in sorted order
(t00001..t00004 x 16 turns, t00005 turn 0; export 10:03, the 66th turn was written 10:05); routes_prompt_night1.npy =
66 turns x 4096 rows (the LAST 4096 prompt tokens of each turn; same order, plus t00005 turn 1).
routes_long_place1.npy: 25 whole first-turn-shaped prompts of other OpenHands trajectories (rows 10-45), bounds file.
"""
import argparse
import json
import sys
import time

import numba as nb
import numpy as np

sys.dont_write_bytecode = True  # never write a __pycache__ into rig/analysis
sys.path.insert(0, "/work/serving/rig/analysis")
from decode_replica_rule import assign_reference, build_table  # noqa: E402  (reused: the rule and the RR builder)

A = "/work/serving/rig/real/analysis/"
OUT = "/work/serving/research/b68/table/"
NR, L, NE, NL = 8, 32, 256, 60
BS = (1, 4, 16, 32)
DEC_BOUNDS = np.array([0, 3504, 7008, 10512, 14016, 14235])  # decode rows per night1 conversation
TURN = 219
PT = 4096  # rows per prompt tail (night1)


# ------------------------------------------------------------------------------------------------ kernels
@nb.njit(parallel=True, cache=False)
def busiest_kernel(touched, d0, te, th):
    S = touched.shape[0]
    out = np.empty(S, np.int32)
    for s in nb.prange(S):
        d = np.empty(NR, np.int32)
        for r in range(NR):
            d[r] = d0[s, r]
        for k in range(te.shape[0]):
            e = te[k]
            h = th[k]
            o = e // L
            if touched[s, e] != 0 and d[h] + 1 < d[o]:
                d[o] -= 1
                d[h] += 1
        m = d[0]
        for r in range(1, NR):
            if d[r] > m:
                m = d[r]
        out[s] = m
    return out


@nb.njit(cache=False)
def d_kernel(touched_row, d0_row, te, th):
    d = d0_row.copy()
    for k in range(te.shape[0]):
        e = te[k]
        h = th[k]
        o = e // L
        if touched_row[e] != 0 and d[h] + 1 < d[o]:
            d[o] -= 1
            d[h] += 1
    return d


def tab_arrays(table):
    te = np.array([e for e, _ in table], dtype=np.int64)
    th = np.array([h for _, h in table], dtype=np.int64)
    return te, th


# ------------------------------------------------------------------------------------------------ steps
class Steps:
    """S verify steps of B requests: touched [NL, S, 256] uint8, d0 [NL, S, 8] int32, idx [S, 8B] rows."""

    def __init__(self, routes, lo, hi, B, S, rng):
        starts = rng.integers(lo, hi - 8, size=(S, B))
        self.idx = (starts[:, :, None] + np.arange(8)[None, None, :]).reshape(S, -1)
        self.B, self.S = B, S
        nl = routes.shape[1]
        self.touched = np.zeros((nl, S, NE), np.uint8)
        rows = np.repeat(np.arange(S), self.idx.shape[1] * 8)
        for li in range(nl):
            self.touched[li, rows, routes[self.idx, li].reshape(-1)] = 1
        self.d0 = self.touched.reshape(nl, S, NR, L).sum(3, dtype=np.int32)


def evaluate(st, tables, layers=None):
    """Per-step mean over layers of the busiest rank's count. tables: list over layers of (te, th) or None."""
    layers = range(st.touched.shape[0]) if layers is None else layers
    acc = np.zeros(st.S)
    for li in layers:
        if tables is None or len(tables[li][0]) == 0:
            acc += st.d0[li].max(1)
        else:
            te, th = tables[li]
            acc += busiest_kernel(st.touched[li], st.d0[li], te, th)
    return acc / len(layers)


def ms(x):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))


# ------------------------------------------------------------------------------------------------ sources
def load_rows(arr, lo, hi):
    return np.asarray(arr[lo:hi, 1:61]).astype(np.int64)


def pops_of(rows):
    return np.stack([np.bincount(rows[:, li].reshape(-1), minlength=NE) for li in range(rows.shape[1])])


class Source:
    """Popularity per layer + training steps from the source rows (for the variants' load estimates / search)."""

    def __init__(self, name, rows, rng, s_train=1000, train=True):
        self.name = name
        self.pop = pops_of(rows)
        self.train = None
        if train:
            self.train = {B: Steps(rows, 0, rows.shape[0], B, s_train, rng) for B in BS}
            # expected per-rank load (distinct experts touched) and per-expert touch prob, mean over B
            self.Lr = np.mean([self.train[B].d0.mean(1) for B in BS], axis=0)  # [NL, 8]
            self.te = np.mean([self.train[B].touched.mean(1) for B in BS], axis=0)  # [NL, 256]


# ------------------------------------------------------------------------------------------------ host assignments
def order_pop(pop):
    return np.argsort(-pop, kind="stable")


def sort_table(table, pop):
    rank = np.empty(NE, np.int64)
    rank[order_pop(pop)] = np.arange(NE)
    return sorted(table, key=lambda t: rank[t[0]])


def table_rr(pop, R):
    return build_table(pop, R)  # reused, round-robin hosts 0..7, never the owner


def table_rr_idle(pop, R, Lr):
    """V1: round-robin, but the deal goes over hosts idlest first (the most popular expert of each round of 8 goes
    to the idlest rank)."""
    hosts = np.argsort(Lr, kind="stable")
    table, free, nxt = [], [R] * NR, 0
    for e in order_pop(pop):
        if sum(free) == 0:
            break
        for _ in range(NR):
            h = int(hosts[nxt % NR])
            nxt += 1
            if free[h] and h != e // L:
                table.append((int(e), h))
                free[h] -= 1
                break
    return table


def table_greedy(pop, R, Lr, te, f=0.5):
    """V2: water-fill -- the most popular experts first, each to the non-owner rank with a free slot whose expected
    load (incl. the expected work already moved in) is lowest; then host += f*P(touched), owner -= f*P(touched)."""
    table, free, w = [], [R] * NR, Lr.astype(float).copy()
    for e in order_pop(pop):
        if sum(free) == 0:
            break
        o = e // L
        cands = [h for h in range(NR) if free[h] and h != o]
        if not cands:
            continue
        h = min(cands, key=lambda x: (w[x], x))
        table.append((int(e), h))
        free[h] -= 1
        w[h] += f * te[e]
        w[o] -= f * te[e]
    return table


def table_pair(pop, R, Lr):
    """V3: rank pairs by expected load (busiest with idlest, 2nd with 2nd idlest, ...); each rank hosts its partner's
    R most popular experts."""
    order = np.argsort(-Lr, kind="stable")
    partner = {}
    for i in range(NR // 2):
        a, b = int(order[i]), int(order[NR - 1 - i])
        partner[a], partner[b] = b, a
    table = []
    for o in range(NR):
        mine = np.arange(o * L, (o + 1) * L)
        top = mine[np.argsort(-pop[mine], kind="stable")][:R]
        table += [(int(e), partner[o]) for e in top]
    return sort_table(table, pop)


def table_search(pop, R, train, base, init, sweeps=3, extra=32, moves="both"):
    """V4: hill-climb the table (host swaps, expert substitutions) on the SOURCE's own steps; objective = sum over B of
    mean busiest / no-replica mean. train: {B: (touched [S,256], d0 [S,8])} of this layer. moves: both / swap / sub."""
    cand_pool = [int(e) for e in order_pop(pop)[: NR * R + extra]] if moves != "swap" else []

    def obj(tab):
        te, th = tab_arrays(sort_table(tab, pop))
        return sum(busiest_kernel(t, d, te, th).mean() / base[B] for B, (t, d) in train.items())

    cur = list(init)
    best = obj(cur)
    for _ in range(sweeps):
        improved = False
        n = len(cur)
        for i in range(n if moves != "sub" else 0):
            for j in range(i + 1, n):
                (ei, hi), (ej, hj) = cur[i], cur[j]
                if hi == hj or hj == ei // L or hi == ej // L:
                    continue
                trial = list(cur)
                trial[i], trial[j] = (ei, hj), (ej, hi)
                v = obj(trial)
                if v < best - 1e-9:
                    cur, best, improved = trial, v, True
        for i in range(n):
            for c in cand_pool:
                ei, hi = cur[i]
                if c == ei or c // L == hi or any(c == e for e, _ in cur):
                    continue
                trial = list(cur)
                trial[i] = (c, hi)
                v = obj(trial)
                if v < best - 1e-9:
                    cur, best, improved = trial, v, True
        if not improved:
            break
    return sort_table(cur, pop)


def build_tables(src, R, variant, layers=range(NL)):
    out = []
    for li in layers:
        p = src.pop[li]
        if R == 0:
            t = []
        elif variant == "rr":
            t = table_rr(p, R)
        elif variant == "idle":
            t = table_rr_idle(p, R, src.Lr[li])
        elif variant == "greedy":
            t = table_greedy(p, R, src.Lr[li], src.te[li])
        elif variant == "pair":
            t = table_pair(p, R, src.Lr[li])
        elif variant == "search":
            train = {B: (src.train[B].touched[li], src.train[B].d0[li]) for B in BS}
            base = {B: src.train[B].d0[li].max(1).mean() for B in BS}
            t = table_search(p, R, train, base, table_rr(p, R))
        else:
            raise ValueError(variant)
        out.append(tab_arrays(t))
    return out


# ------------------------------------------------------------------------------------------------ parts
def verify(dec, rng):
    """numba kernel == assign_reference on random steps/layers/tables (all variants)."""
    src_rows = load_rows(np.load(A + "routes_long_place1.npy", mmap_mode="r"), 0, 8192)
    src = Source("check", src_rows, rng, s_train=200)
    n_bad = n = 0
    for B in BS:
        st = Steps(dec, 0, dec.shape[0], B, 60, rng)
        for R in (1, 2, 4):
            for v in ("rr", "idle", "greedy", "pair"):
                for li in rng.choice(NL, 6, replace=False):
                    te, th = build_tables(src, R, v, layers=[li])[0]
                    table = list(zip(te.tolist(), th.tolist()))
                    for s in range(st.S):
                        _, dref = assign_reference(dec[st.idx[s], li], table)
                        dk = d_kernel(st.touched[li, s], st.d0[li, s], te, th)
                        mk = busiest_kernel(st.touched[li, s : s + 1], st.d0[li, s : s + 1], te, th)[0]
                        n += 1
                        n_bad += int(not (np.array_equal(dref, dk) and mk == dref.max()))
    print(f"[verify] numba rule vs assign_reference: {n - n_bad}/{n} (step, layer, table) cases identical", flush=True)
    assert n_bad == 0


def repro(dec, place, bounds):
    """The coordinator's exact sampling (decode_replica_rule.py main: seed 5, 12 layers, 300 steps)."""
    T, nl, _ = dec.shape
    rng = np.random.default_rng(5)
    layers = np.sort(rng.choice(nl, size=12, replace=False))
    steps = {}
    for B in BS:
        st = Steps.__new__(Steps)
        starts = rng.integers(0, T - 8, size=(300, B))
        idx = (starts[:, :, None] + np.arange(8)[None, None, :]).reshape(300, -1)
        st.idx, st.B, st.S = idx, B, 300
        st.touched = np.zeros((nl, 300, NE), np.uint8)
        rows = np.repeat(np.arange(300), idx.shape[1] * 8)
        for li in layers:
            st.touched[li, rows, dec[idx, li].reshape(-1)] = 1
        st.d0 = st.touched.reshape(nl, 300, NR, L).sum(3, dtype=np.int32)
        steps[B] = st
    print("[repro] none:            " + " ".join(f"B={B}: {evaluate(steps[B], None, layers).mean():5.2f}" for B in BS))
    for n in (4096, 16384):
        pop = pops_of(load_rows(place, int(bounds[0]), int(bounds[0]) + n))
        tabs = [tab_arrays(build_table(pop[li], 2)) for li in range(nl)]
        print(f"[repro] R=2 conv0 {n:5d}:   " + " ".join(f"B={B}: {evaluate(steps[B], tabs, layers).mean():5.2f}"
                                                         for B in BS), flush=True)


def fmt_row(label, vals, w=46):
    return label.ljust(w) + " ".join(f"{m:6.2f}±{s:.2f}" for m, s in vals)


def part1_2(dec, place, bounds, S, n_search, res):
    rng = np.random.default_rng(68)
    t0 = time.time()
    test = {B: Steps(dec, 0, dec.shape[0], B, S, rng) for B in BS}
    print(f"[steps] {S} steps per B x {NL} layers built in {time.time() - t0:.0f}s", flush=True)
    base = {B: evaluate(test[B], None) for B in BS}
    ideal = {B: np.mean([np.ceil(test[B].d0[li].sum(1) / NR) for li in range(NL)], axis=0) for B in BS}
    res["none"] = {B: ms(base[B]) for B in BS}
    res["ideal"] = {B: ms(ideal[B]) for B in BS}
    print(fmt_row("R=0 (no replicas)", [ms(base[B]) for B in BS]))
    print(fmt_row("ideal ceil(distinct/8), any expert anywhere", [ms(ideal[B]) for B in BS]), flush=True)

    nconv = len(bounds) - 1
    srcs = {}
    srng = np.random.default_rng(681)
    t0 = time.time()
    for c in range(nconv):
        lo = int(bounds[c])
        rows = load_rows(place, lo, lo + 16384)
        srcs[("first8192", c)] = Source(f"c{c} first 8192", rows[:8192], srng)
        srcs[("next8192", c)] = Source(f"c{c} rows 8192-16383", rows[8192:], srng, train=False)
        srcs[("first16384", c)] = Source(f"c{c} first 16384", rows, srng, train=False)
        srcs[("first4096", c)] = Source(f"c{c} first 4096", rows[:4096], srng, train=False)
    srcs[("oracle", 0)] = Source("oracle (decode recording)", dec, srng)
    pooled = np.zeros((NL, NE), np.int64)
    for c in range(nconv):
        pooled += pops_of(load_rows(place, int(bounds[c]), int(bounds[c + 1])))
    s = Source("25 conversations pooled", dec[:16], srng, train=False)
    s.pop = pooled
    srcs[("pooled", 0)] = s
    print(f"[sources] built in {time.time() - t0:.0f}s", flush=True)

    # similarity of the first-8192 tables across conversations (top-16 sets per layer)
    tops = np.array([[set(order_pop(srcs[("first8192", c)].pop[li])[:16].tolist()) for li in range(NL)]
                     for c in range(nconv)], dtype=object)
    orc = [set(order_pop(srcs[("oracle", 0)].pop[li])[:16].tolist()) for li in range(NL)]
    jac = [np.mean([len(tops[a, li] & tops[b, li]) / 16 for li in range(NL)])
           for a in range(nconv) for b in range(a + 1, nconv)]
    jo = [np.mean([len(tops[a, li] & orc[li]) / 16 for li in range(NL)]) for a in range(nconv)]
    nxt = [np.mean([len(set(order_pop(srcs[("next8192", c)].pop[li])[:16].tolist()) & orc[li]) / 16
                    for li in range(NL)]) for c in range(nconv)]
    print(f"[overlap] top-16 experts per layer shared: first-8192 conv vs conv {np.mean(jac):.2f} (min {np.min(jac):.2f}),"
          f" first-8192 vs decode oracle {np.mean(jo):.2f} (min {np.min(jo):.2f} max {np.max(jo):.2f}),"
          f" rows 8192-16383 vs oracle {np.mean(nxt):.2f}", flush=True)
    res["overlap"] = dict(conv_conv=float(np.mean(jac)), first_vs_oracle=float(np.mean(jo)), next_vs_oracle=float(np.mean(nxt)))

    # common prefix (system prompt) of the conversations: rows whose 60-layer routing equals conversation 0's
    r0 = load_rows(place, 0, 8192)
    same = []
    for c in range(1, nconv):
        rc = load_rows(place, int(bounds[c]), int(bounds[c]) + 8192)
        eq = (np.sort(r0, 2) == np.sort(rc, 2)).all(2).mean(1)  # fraction of layers with the same top-8 set, per row
        first_diff = int(np.argmax(eq < 0.9)) if (eq < 0.9).any() else 8192
        same.append((first_diff, float((eq >= 0.9).mean())))
    print(f"[prefix] rows shared with conversation 0 at the same position (>=90% of layers same top-8): first divergence"
          f" at row min {min(f for f, _ in same)} median {int(np.median([f for f, _ in same]))} max {max(f for f, _ in same)};"
          f" fraction of the first 8192 rows identical: median {np.median([q for _, q in same]):.2f}", flush=True)
    res["prefix_first_diff"] = [f for f, _ in same]

    # ---- task 1: sources x R (round-robin hosts)
    print("\n== Task 1: busiest-rank distinct experts, round-robin hosts (mean ± SE over steps; B = 1 / 4 / 16 / 32)")
    curves = {}
    t0 = time.time()
    for key, src in srcs.items():
        for R in (1, 2, 3, 4):
            tabs = build_tables(src, R, "rr")
            curves[(key, R, "rr")] = {B: evaluate(test[B], tabs) for B in BS}
    print(f"[task1] evaluated in {time.time() - t0:.0f}s", flush=True)
    res["t1"] = {}
    for kind in ("first4096", "first8192", "next8192", "first16384"):
        print(f"\n-- {kind}: per-conversation means over {nconv} conversations: min / median / max (SE of one entry)")
        for R in (1, 2, 3, 4):
            cells = []
            for B in BS:
                m = np.array([curves[((kind, c), R, "rr")][B].mean() for c in range(nconv)])
                se = np.mean([ms(curves[((kind, c), R, "rr")][B])[1] for c in range(nconv)])
                cells.append((m.min(), np.median(m), m.max(), se))
                res["t1"][f"{kind} R={R} B={B}"] = dict(min=m.min(), median=float(np.median(m)), max=m.max(), se=se,
                                                        per_conv=m.tolist())
            print(f"R={R}".ljust(6) + "  ".join(f"B={B}: {a:5.2f} / {b:5.2f} / {c:5.2f} (±{d:.2f})"
                                                for B, (a, b, c, d) in zip(BS, cells)))
    print()
    for key in (("oracle", 0), ("pooled", 0)):
        for R in (1, 2, 3, 4):
            v = [ms(curves[(key, R, "rr")][B]) for B in BS]
            res["t1"][f"{key[0]} R={R}"] = v
            print(fmt_row(f"{srcs[key].name}, R={R}", v))
    # paired: first8192 vs first16384 / oracle (median conversation by first8192 R=2 B=16)
    print("\n-- paired differences (mean over the 25 conversations of the per-step difference; ± paired SE)")
    for R in (2, 4):
        for a, b in (("first8192", "first16384"), ("first8192", "next8192"), ("first8192", "first4096")):
            v = []
            for B in BS:
                d = np.mean([curves[((a, c), R, "rr")][B] - curves[((b, c), R, "rr")][B] for c in range(nconv)], axis=0)
                v.append(ms(d))
            print(fmt_row(f"R={R}: {a} - {b}", v))
        v = []
        for B in BS:
            d = np.mean([curves[(("first8192", c), R, "rr")][B] for c in range(nconv)], axis=0) - curves[(("oracle", 0), R, "rr")][B]
            v.append(ms(d))
        print(fmt_row(f"R={R}: first8192 (conv mean) - oracle", v))

    # ---- task 2: host-assignment variants
    print("\n== Task 2: host assignment (rule fixed); table source = first 8192 rows of each conversation")
    t0 = time.time()
    for c in range(nconv):
        for R in (1, 2, 3, 4):
            for v in ("idle", "greedy", "pair"):
                curves[(("first8192", c), R, v)] = {B: evaluate(test[B], build_tables(srcs[("first8192", c)], R, v))
                                                    for B in BS}
    for R in (1, 2, 3, 4):
        for v in ("idle", "greedy", "pair"):
            curves[(("oracle", 0), R, v)] = {B: evaluate(test[B], build_tables(srcs[("oracle", 0)], R, v)) for B in BS}
    print(f"[task2] heuristic variants evaluated in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    search_convs = list(range(min(n_search, nconv)))
    for c in search_convs:
        for R in (1, 2, 3, 4):
            curves[(("first8192", c), R, "search")] = {B: evaluate(test[B], build_tables(srcs[("first8192", c)], R, "search"))
                                                       for B in BS}
        print(f"[task2] search conv {c} done ({time.time() - t0:.0f}s)", flush=True)
    for R in (2, 4):
        curves[(("oracle", 0), R, "search")] = {B: evaluate(test[B], build_tables(srcs[("oracle", 0)], R, "search"))
                                                for B in BS}
    print(f"[task2] search evaluated in {time.time() - t0:.0f}s", flush=True)
    res["t2"] = {}
    for R in (1, 2, 3, 4):
        print(f"\n-- R={R}: absolute (median over conversations) and variant - round-robin (mean over conversations, paired SE;"
              f" wins = conversations where the variant is lower)")
        for v in ("rr", "idle", "greedy", "pair", "search"):
            convs = search_convs if v == "search" else list(range(nconv))
            cells = []
            for B in BS:
                med = float(np.median([curves[(("first8192", c), R, v)][B].mean() for c in convs]))
                d = np.mean([curves[(("first8192", c), R, v)][B] - curves[(("first8192", c), R, "rr")][B] for c in convs], axis=0)
                wins = sum(curves[(("first8192", c), R, v)][B].mean() < curves[(("first8192", c), R, "rr")][B].mean() for c in convs)
                cells.append((med, *ms(d), wins, len(convs)))
                res["t2"][f"{v} R={R} B={B}"] = dict(median=med, diff=ms(d), wins=wins, n=len(convs))
            print(f"{v:7s}" + "  ".join(f"B={B}: {a:5.2f} ({b:+.3f}±{c:.3f}, {w}/{n})" for B, (a, b, c, w, n) in zip(BS, cells)))
        for v in ("rr", "idle", "greedy", "pair", "search"):
            if (("oracle", 0), R, v) in curves:
                vals = [ms(curves[(("oracle", 0), R, v)][B]) for B in BS]
                res["t2"][f"oracle {v} R={R}"] = vals
                print(fmt_row(f"   oracle popularity, {v}", vals))
    return test, srcs, curves


def part3(dec, place, bounds, S, res):
    """Staleness: decode split by night1 conversation; sources from the night1 prompt tails (same conversations)."""
    print("\n== Task 3: staleness (decode steps drawn within ONE night1 conversation; R=2 and 4, round-robin hosts)")
    rng = np.random.default_rng(683)
    srng = np.random.default_rng(684)
    ptail = np.load(A + "routes_prompt_night1.npy", mmap_mode="r")
    nc = 4  # t00001..t00004 have 16 decode turns each
    tests = {c: {B: Steps(dec, int(DEC_BOUNDS[c]), int(DEC_BOUNDS[c + 1]), B, S, rng) for B in BS} for c in range(nc)}
    late = {c: {B: Steps(dec, int(DEC_BOUNDS[c]) + 8 * TURN, int(DEC_BOUNDS[c + 1]), B, S, rng) for B in BS} for c in range(nc)}

    def tail_rows(c, t0, t1):
        lo = c * 16 * PT
        return load_rows(ptail, lo + t0 * PT, lo + t1 * PT)

    src_t0 = {c: Source(f"n1 c{c} turn-0 prompt tail", tail_rows(c, 0, 1), srng, train=False) for c in range(nc)}
    src_t8 = {c: Source(f"n1 c{c} turn-8 prompt tail", tail_rows(c, 8, 9), srng, train=False) for c in range(nc)}
    src_all = {c: Source(f"n1 c{c} all 16 tails", tail_rows(c, 0, 16), srng, train=False) for c in range(nc)}
    src_orc = {c: Source(f"n1 c{c} decode", dec[int(DEC_BOUNDS[c]):int(DEC_BOUNDS[c + 1])], srng, train=False) for c in range(nc)}
    src_pl = [Source(f"place c{c} first 8192", load_rows(place, int(bounds[c]), int(bounds[c]) + 8192), srng, train=False)
              for c in range(len(bounds) - 1)]
    src_pl4 = [Source(f"place c{c} first 4096", load_rows(place, int(bounds[c]), int(bounds[c]) + 4096), srng, train=False)
               for c in range(len(bounds) - 1)]
    res["t3"] = {}
    for R in (2, 4):
        tabs = lambda s: build_tables(s, R, "rr")  # noqa: E731
        T0 = {c: tabs(src_t0[c]) for c in range(nc)}
        TO = {c: tabs(src_orc[c]) for c in range(nc)}
        TP = [tabs(s) for s in src_pl]
        TP4 = [tabs(s) for s in src_pl4]
        rows = {k: {B: [] for B in BS} for k in ("none", "same conv turn-0 tail (4096)", "other night1 conv turn-0 tail (4096)",
                                                   "place1 first 4096 (25, mean)", "place1 first 8192 (25, mean)",
                                                   "oracle: same conv decode", "oracle: other conv decode")}
        for c in range(nc):
            for B in BS:
                st = tests[c][B]
                rows["none"][B].append(evaluate(st, None))
                rows["same conv turn-0 tail (4096)"][B].append(evaluate(st, T0[c]))
                rows["other night1 conv turn-0 tail (4096)"][B].append(np.mean([evaluate(st, T0[o]) for o in range(nc) if o != c], 0))
                rows["place1 first 4096 (25, mean)"][B].append(np.mean([evaluate(st, t) for t in TP4], 0))
                rows["place1 first 8192 (25, mean)"][B].append(np.mean([evaluate(st, t) for t in TP], 0))
                rows["oracle: same conv decode"][B].append(evaluate(st, TO[c]))
                rows["oracle: other conv decode"][B].append(np.mean([evaluate(st, TO[o]) for o in range(nc) if o != c], 0))
        print(f"\n-- R={R}: decode of conversation c, mean over the 4 conversations (± SE)")
        for k, v in rows.items():
            vals = [ms(np.concatenate(v[B])) for B in BS]
            res["t3"][f"R={R} {k}"] = vals
            print(fmt_row(k, vals, 40))
        # time staleness: decode turns 8-15 of conv c
        trows = {k: {B: [] for B in BS} for k in ("none", "turn-0 tail (early)", "turn-8 tail (concurrent)", "all 16 tails")}
        for c in range(nc):
            T8, TA = tabs(src_t8[c]), tabs(src_all[c])
            for B in BS:
                st = late[c][B]
                trows["none"][B].append(evaluate(st, None))
                trows["turn-0 tail (early)"][B].append(evaluate(st, T0[c]))
                trows["turn-8 tail (concurrent)"][B].append(evaluate(st, T8))
                trows["all 16 tails"][B].append(evaluate(st, TA))
        print(f"-- R={R}: decode turns 8-15 of conversation c (time staleness within a conversation)")
        for k, v in trows.items():
            vals = [ms(np.concatenate(v[B])) for B in BS]
            res["t3"][f"R={R} late {k}"] = vals
            print(fmt_row(k, vals, 40))
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("verify", "repro", "t12", "t3", "all"))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--steps3", type=int, default=3000)
    ap.add_argument("--search", type=int, default=8, help="conversations for the local-search variant")
    args = ap.parse_args()
    t00 = time.time()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    assert dec.shape[0] == DEC_BOUNDS[-1] == 65 * TURN
    print(f"decode {dec.shape}, place1 {place.shape} in {len(bounds) - 1} conversations; numba threads {nb.get_num_threads()}",
          flush=True)
    res = {}
    if args.part in ("verify", "all", "t12"):
        verify(dec, np.random.default_rng(7))
    if args.part in ("repro", "all"):
        repro(dec, place, bounds)
    if args.part in ("t12", "all"):
        part1_2(dec, place, bounds, args.steps, args.search, res)
    if args.part in ("t3", "all"):
        part3(dec, place, bounds, args.steps3, res)

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    if res:
        with open(OUT + f"results_{args.part}.json", "w") as f:
            json.dump(conv(res), f, indent=1)
    print(f"\ntotal {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
