"""Batch 77 job A: can the STATIC replica rows balance prefill passes by per-pass splits (one launch), instead of lending?

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 -e OMP_NUM_THREADS=1 okc-serve bash -c \
        "cd /tmp && nice -n 19 python3 /work/serving/research/b77/static_split.py"

Data (rig/real/analysis): routes_long_place1.npy + .bounds.npy (25 whole first-turn prompts, the prefill passes),
routes_prompt_night1.npy (66 turn tails of 4,096 rows: the later-turn batches), routes_night1.npy (decode steps).
Layers 1..60 (0 and 61 have BF16 experts: no lending, no replicas).

Model, per pass and layer: counts[e][u] = routes of expert e in rows with row % 8 == u (the mask's 1/8 units).
Table = up to R entries per host rank: (expert, host), every expert at most once, host != owner.
SPLIT PLAN (plan_splits, integers, identical on every rank from the all-gathered counts): repeat: the busiest rank
(time model T, ties lowest rank) moves ONE more unit of one of its replicated experts to that expert's host, the move
that leaves max(T_owner, T_host) smallest (ties: table order), if that max is below the busiest's T; else stop.
Time model per rank: T = routes + SLOT * (expert slots touched), SLOT = 64 route-equivalents (H100 route-row launch:
about 220 ns per row plus about half a 128-route pass of streaming per expert slot touched). A host's moved share
runs inside its own launch: its slot count grows by one when an entry's split becomes > 0; the owner's drops by one
when the split reaches 8 units.
Reported per scheme: busiest / mean routes and T_max / T_max(no moves), distribution over (pass, layer).
Tables per R in 2, 3, 4, built from the source rows = the last 8,192 rows of conversation 0's first 16,384-row pass
(what the server fills once, at its first lending pass):
  decode   : X13's plan_replicas (decode credit), unchanged
  prefill  : greedy for the source pass's busiest rank under plan_splits
  mixed    : rows filled alternately from the decode order and the prefill greedy
Decode side: busiest-rank distinct experts per verify step at 1 / 4 / 16 / 32 requests (b68 table_study steps and rule).
"""

import sys
import time
import types

import numba as nb
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/work/serving/research/b68/table")
from table_study import Steps, evaluate  # noqa: E402

A = "/work/serving/rig/real/analysis/"
NR, L, NE = 8, 32, 256
LAYERS = range(1, 61)
SLOT = 64
UNITS = 8

# ------------------------------------------------------------------------ X13's decode table, unchanged
src = open("/work/serving/snap-X13/python/sglang/srt/layers/muse_spark/muse_spark_expert_replicas.py").read()
body = src[src.index("def _decode_steps("):src.index("@torch.no_grad()\ndef fill")]
NS = {"np": np, "experts_kernel": types.SimpleNamespace(MAX_REPLICA_TOKENS=1024), "_LOCAL_EXPERTS": 32,
      "_TIE_SHARES": 840, "_WEIGHT_SCALE": 1 << 20}
exec(body, NS)
plan_replicas = NS["plan_replicas"]

# ------------------------------------------------------------------------ X13's lending plan (reference)
lsrc = open("/work/serving/snap-X13/python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py").read()
lhead = lsrc[lsrc.index("_SPLIT_UNITS = "):lsrc.index("class _Scratch")]
lhead = (lhead.replace("lending_ops.SPLIT_UNITS", "8").replace("lending_ops.MAX_LENT_EXPERTS", "4")
         .replace("lending_ops.MAX_BORROWED_EXPERTS", "2"))
LNS = {"Optional": __import__("typing").Optional, "msgspec": __import__("msgspec"), "np": np}
exec(lhead, LNS)
plan_loans = LNS["plan_loans"]


# ------------------------------------------------------------------------ kernels
@nb.njit(cache=False)
def t_of(counts8, te, th, split):
    """Per-rank T (routes + SLOT * slots) and routes for a table with splits."""
    routes = np.zeros(NR, np.int64)
    slots = np.zeros(NR, np.int64)
    moved = np.zeros(NE, np.int64)
    host_of = -np.ones(NE, np.int64)
    sp = np.zeros(NE, np.int64)
    for k in range(te.shape[0]):
        e = te[k]
        s = split[k]
        m = 0
        for u in range(s):
            m += counts8[e, u]
        moved[e] = m
        host_of[e] = th[k]
        sp[e] = s
    for e in range(NE):
        c = 0
        for u in range(UNITS):
            c += counts8[e, u]
        o = e // L
        own = c - moved[e]
        routes[o] += own
        if own > 0:
            slots[o] += 1
        if host_of[e] >= 0 and moved[e] > 0:
            routes[host_of[e]] += moved[e]
            slots[host_of[e]] += 1
    return routes + SLOT * slots, routes


@nb.njit(cache=False)
def plan_splits(counts8, te, th):
    """Greedy unit moves from the busiest rank to its replicated experts' hosts (see the module docstring)."""
    split = np.zeros(te.shape[0], np.int64)
    while True:
        T, _ = t_of(counts8, te, th, split)
        r = 0
        for i in range(1, NR):
            if T[i] > T[r]:
                r = i
        best_k = -1
        best_v = T[r]
        for k in range(te.shape[0]):
            if te[k] // L != r or split[k] >= UNITS:
                continue
            split[k] += 1
            T2, _ = t_of(counts8, te, th, split)
            split[k] -= 1
            v = max(T2[r], T2[th[k]])
            if v < best_v:
                best_v = v
                best_k = k
        if best_k < 0:
            break
        split[best_k] += 1
    return split


@nb.njit(cache=False)
def counts8_of(ids):
    c = np.zeros((NE, UNITS), np.int64)
    for i in range(ids.shape[0]):
        u = i % UNITS
        for j in range(ids.shape[1]):
            c[ids[i, j], u] += 1
    return c


# ------------------------------------------------------------------------ tables
def table_decode(src_ids, R):
    return [(e, h) for e, h, _ in plan_replicas(src_ids, num_ranks=NR, rows=R, step_rows=8)]


def table_prefill(c8, R, start=None, alt=None):
    """Greedy for the source pass: the busiest rank under plan_splits gives its most routed unreplicated expert to
    the least loaded rank with a free row. alt: an ordered expert list to interleave (mixed table)."""
    entries = list(start or [])
    free = [R] * NR
    for _, h in entries:
        free[h] -= 1
    chosen = {e for e, _ in entries}
    tot = c8.sum(1)
    turn = 0
    while sum(free) > 0:
        if alt is not None and turn % 2 == 0:
            e = next((x for x in alt if x not in chosen and any(free[r] > 0 for r in range(NR) if r != x // L)), None)
            if e is None:
                alt = None
                continue
        else:
            te, th = arrays(entries)
            split = plan_splits(c8, te, th) if len(entries) else np.zeros(0, np.int64)
            T, _ = t_of(c8, te, th, split) if len(entries) else t_of(c8, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
            r = int(np.argmax(T))
            cand = [e for e in range(r * L, (r + 1) * L) if e not in chosen and tot[e] > 0]
            if not cand:
                break
            e = max(cand, key=lambda x: (tot[x], -x))
        hosts = [h for h in range(NR) if free[h] > 0 and h != e // L]
        if not hosts:
            break
        te, th = arrays(entries)
        if len(entries):
            T, _ = t_of(c8, te, th, plan_splits(c8, te, th))
        else:
            T, _ = t_of(c8, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
        h = min(hosts, key=lambda x: (T[x], x))
        entries.append((e, h))
        chosen.add(e)
        free[h] -= 1
        turn += 1
    # decode rule order: most routed first (source counts), ties by id
    return sorted(entries, key=lambda p: (-tot[p[0]], p[0]))


def table_balance(c8, R):
    """Prefill table (b2): most routed experts of over-mean owners first, each to the least loaded rank with a
    free row (estimated loads after half-moves), then decode-rule order."""
    tot = c8.sum(1)
    load = tot.reshape(NR, L).sum(1).astype(float)
    mean = load.mean()
    free = [R] * NR
    entries = []
    for e in sorted(range(NE), key=lambda x: (-tot[x], x)):
        if sum(free) == 0:
            break
        o = e // L
        if load[o] <= mean or tot[e] == 0:
            continue
        hosts = [h for h in range(NR) if free[h] > 0 and h != o]
        if not hosts:
            continue
        h = min(hosts, key=lambda x: (load[x], x))
        m = min(tot[e] / 2, (load[o] - load[h]) / 2)
        if m <= 0:
            continue
        load[o] -= m
        load[h] += m
        free[h] -= 1
        entries.append((e, h))
    # rows left over: most routed remaining experts, least loaded hosts
    for e in sorted(range(NE), key=lambda x: (-tot[x], x)):
        if sum(free) == 0:
            break
        if any(e == x for x, _ in entries):
            continue
        hosts = [h for h in range(NR) if free[h] > 0 and h != e // L]
        if hosts:
            h = min(hosts, key=lambda x: (load[x], x))
            free[h] -= 1
            entries.append((e, h))
    return sorted(entries, key=lambda p: (-tot[p[0]], p[0]))


def arrays(entries):
    return (np.array([e for e, _ in entries], np.int64), np.array([h for _, h in entries], np.int64))


# ------------------------------------------------------------------------ passes
def passes_of(place, bounds, size, conv_filter):
    out = []
    for k in range(len(bounds) - 1):
        if not conv_filter(k):
            continue
        lo, hi = int(bounds[k]), int(bounds[k + 1])
        p = 0
        while lo + p * size < hi:
            a, b = lo + p * size, min(hi, lo + (p + 1) * size)
            if b - a >= size // 2:
                out.append((k, p, a, b))
            p += 1
    return out


def stats(x):
    x = np.asarray(x)
    return (f"mean {x.mean():.3f} p50 {np.percentile(x, 50):.3f} p90 {np.percentile(x, 90):.3f} "
            f"p99 {np.percentile(x, 99):.3f} max {x.max():.3f}")


def evaluate_passes(place_rows_fn, passes, tables, label):
    """tables: {name: per-layer (te, th)} -> distributions of busiest/mean routes and T ratio."""
    res = {name: {"routes": [], "tratio": []} for name in tables}
    res["none"] = {"routes": [], "tratio": [], "t": []}
    res["lending"] = {"routes": []}
    for (k, p, a, b) in passes:
        rows = place_rows_fn(a, b)
        for li_i, li in enumerate(LAYERS):
            c8 = counts8_of(rows[:, li_i])
            mean = c8.sum() / NR
            T0, r0 = t_of(c8, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
            res["none"]["routes"].append(r0.max() / mean)
            for name, tab in tables.items():
                te, th = tab[li_i]
                split = plan_splits(c8, te, th)
                T, r = t_of(c8, te, th, split)
                res[name]["routes"].append(r.max() / mean)
                res[name]["tratio"].append(T.max() / T0.max())
            loans = plan_loans(c8, num_ranks=NR)
            lr = c8.sum(1).reshape(NR, L).sum(1).astype(float)
            # lending's moves in the same time model, as if a borrower ran them inside its own launch: its slot
            # count grows by one per borrowed expert; a donor keeps the slot unless it lent every unit
            own = c8.sum(1).copy()
            slots = np.zeros(NR)
            for ln in loans:
                lr[ln.donor] -= ln.routes
                lr[ln.borrower] += ln.routes
                own[ln.expert] -= ln.routes
                slots[ln.borrower] += 1
            for e in range(NE):
                if own[e] > 0:
                    slots[e // L] += 1
            res["lending"]["routes"].append(lr.max() / mean)
            res["lending"].setdefault("tratio", []).append((lr + SLOT * slots).max() / T0.max())
            res["none"].setdefault("tbal", []).append((T0.sum() / NR) / T0.max())
    print(f"\n### {label}: {len(passes)} passes x {len(LAYERS)} layers")
    print(f"  no moves        busiest/mean routes {stats(res['none']['routes'])}")
    print(f"  lending (X13)   busiest/mean routes {stats(res['lending']['routes'])}")
    print(f"  {'':14s}  T_max / T_max(none), as if in one launch {stats(res['lending']['tratio'])}")
    print(f"  {'':14s}  bound: mean T / T_max(none) {stats(res['none']['tbal'])}")
    for name in tables:
        print(f"  {name:14s}  busiest/mean routes {stats(res[name]['routes'])}")
        print(f"  {'':14s}  T_max / T_max(none) {stats(res[name]['tratio'])}")
    return res


def main():
    t0 = time.time()
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    prompt = np.load(A + "routes_prompt_night1.npy", mmap_mode="r")
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)

    def place_rows(a, b):
        return np.asarray(place[a:b, 1:61]).astype(np.int64)

    # source: last 8,192 rows of conversation 0's first 16,384-row pass
    lo = int(bounds[0])
    src_rows = place_rows(lo + 8192, lo + 16384)
    src_pass = place_rows(lo, lo + 16384)
    tables = {}
    for R in (2, 3, 4):
        tdec, tpre, tmix, tbal = [], [], [], []
        for li_i in range(len(LAYERS)):
            ids = src_rows[:, li_i]
            c8 = counts8_of(src_pass[:, li_i])
            d = table_decode(ids, R)
            tdec.append(arrays(d))
            tpre.append(arrays(table_prefill(c8, R)))
            order = [e for e, _ in d]
            tmix.append(arrays(table_prefill(c8, R, alt=order)))
            tbal.append(arrays(table_balance(c8, R)))
        tables[R] = {f"decode R={R}": tdec, f"prefill R={R}": tpre, f"mixed R={R}": tmix, f"balance R={R}": tbal}
        print(f"tables R={R} built ({time.time() - t0:.0f} s)", flush=True)

    # prefill passes: conversation 0 (same prompt, the table's own first pass excluded) and the other 24
    for size in (16384, 8192):
        same = [p for p in passes_of(place, bounds, size, lambda k: k == 0) if not (p[1] == 0 and size == 16384)]
        other = passes_of(place, bounds, size, lambda k: k > 0)
        for R in (2, 3, 4):
            evaluate_passes(place_rows, same, tables[R], f"{size}-row passes, conversation 0 after its first pass, R={R}")
            evaluate_passes(place_rows, other, tables[R], f"{size}-row passes, other 24 conversations, R={R}")
        print(f"({time.time() - t0:.0f} s)", flush=True)

    # later-turn batches: the last 753 rows of 8 turn tails (6,024 rows), 120 batches
    rng = np.random.default_rng(77)
    nt = prompt.shape[0] // 4096
    lt = []
    for i in range(120):
        turns = rng.choice(nt, 8, replace=False)
        lt.append(np.concatenate([np.asarray(prompt[t * 4096 + 4096 - 753:(t + 1) * 4096, 1:61]) for t in turns]).astype(np.int64))
    for R in (2, 3, 4):
        evaluate_passes(lambda a, b: lt[a], [(0, i, i, i + 1) for i in range(len(lt))], tables[R],
                        f"later-turn batches of 6,024 rows (8 turns x 753), R={R}")

    # decode side
    print("\n### decode: busiest-rank distinct experts per verify step (mean over 60 layers), 2,000 steps per B")
    steps = {B: Steps(dec, 0, dec.shape[0], B, 2000, np.random.default_rng(68)) for B in (1, 4, 16, 32)}
    print("  none          " + "  ".join(f"B{B} {evaluate(steps[B], None).mean():.3f}" for B in steps))
    for R in (2, 3, 4):
        for name, tab in tables[R].items():
            print(f"  {name:14s}" + "  ".join(f"B{B} {evaluate(steps[B], tab).mean():.3f}" for B in steps))
    print(f"\ndone ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
