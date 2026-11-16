"""Batch 69 job 1: replica table v2 (gsim experts, round-robin hosts, integer arithmetic) -- CPU test and evaluation.

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        okc-serve bash -c "cd /tmp && nice -n 19 python3 -I /work/serving/research/b69/table/table_v2_check.py [N_CONV]"

1. Loads the in-tree candidate `tree/muse_spark_expert_replicas.py` (plan_replicas, numpy) with stub sglang imports.
2. An independent numba reference (loops, same definition) must give the identical plan for every (conversation,
   layer, source, R): the CPU test.
3. Times the numpy build per layer (single thread).
4. Busiest-rank experts per verify step on the night1 decode steps (table_study.py's steps and kernel: seed 68,
   8000 steps per B, 60 layers), for sources: v1 (first 16,384-row pass, popularity, round-robin = wt-s plan_replicas),
   p1last8k (rows 8,192-16,383 = the last 8,192 rows of the first 16,384-row lending pass), pass2 (rows 16,384-32,767
   = the second lending pass), pass2_8k (rows 16,384-24,575).
"""
import importlib.util
import sys
import time
import types

import numba as nb
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/work/serving/research/b68/table")
from table_study import A, BS, Steps, evaluate, ms  # noqa: E402

NR, L, NE, NL = 8, 32, 256, 60
HERE = "/work/serving/research/b69/table/"


def load_candidate():
    fake_kernel = types.SimpleNamespace(NUM_LOCAL_EXPERTS=32, REPLICA_TABLE_INTS=1 + 8 * 4)
    mods = {
        "sglang": types.ModuleType("sglang"),
        "sglang.kernels": types.ModuleType("sglang.kernels"),
        "sglang.kernels.ops": types.ModuleType("sglang.kernels.ops"),
        "sglang.kernels.ops.moe": types.ModuleType("sglang.kernels.ops.moe"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.runtime_context": types.ModuleType("sglang.srt.runtime_context"),
    }
    mods["sglang.kernels.ops.moe"].muse_spark_nvfp4_experts = fake_kernel
    mods["sglang.srt.runtime_context"].get_parallel = lambda: None
    sys.modules.update(mods)
    spec = importlib.util.spec_from_file_location("cand", HERE + "tree/muse_spark_expert_replicas.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_v1():
    spec = importlib.util.spec_from_file_location("v1", HERE + "tree/muse_spark_expert_replicas.orig.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ numba reference
@nb.njit(cache=False)
def ref_plan(ids, R, rows):
    E = R * L
    n = ids.shape[0]
    routes = np.zeros(E, np.int64)
    for i in range(n):
        for k in range(ids.shape[1]):
            routes[ids[i, k]] += 1
    # position in the rule order: most routed first, ties by id
    key = np.empty(E, np.int64)
    mx = routes.max()
    for e in range(E):
        key[e] = (mx - routes[e]) * E + e
    order = np.argsort(key)
    position = np.empty(E, np.int64)
    for i in range(E):
        position[order[i]] = i
    nreq = n // 8
    req = np.zeros((nreq, E), np.bool_)
    for q in range(nreq):
        for i in range(q * 8, q * 8 + 8):
            for k in range(ids.shape[1]):
                req[q, ids[i, k]] = True
    # steps
    tot = 0
    for b in (1, 4, 16, 32):
        tot += nreq // b
    routed = np.zeros((tot, E), np.bool_)
    weight = np.zeros(tot, np.int64)
    s0 = 0
    for b in (1, 4, 16, 32):
        ns = nreq // b
        if ns == 0:
            continue
        busy_sum = 0
        for j in range(ns):
            for kk in range(b):
                q = kk * ns + j
                for e in range(E):
                    if req[q, e]:
                        routed[s0 + j, e] = True
            cnt = np.zeros(R, np.int64)
            for e in range(E):
                if routed[s0 + j, e]:
                    cnt[e // L] += 1
            busy_sum += cnt.max()
        w = (1 << 20) * ns // busy_sum
        for j in range(ns):
            weight[s0 + j] = w
        s0 += ns
    S = tot
    base = np.zeros((S, R), np.int64)
    for s in range(S):
        for e in range(E):
            if routed[s, e]:
                base[s, e // L] += 1
    chosen = np.zeros(E, np.bool_)
    free = np.full(R, rows, np.int64)
    pe = np.empty(R * rows, np.int64)
    ph = np.empty(R * rows, np.int64)
    npk = 0
    turn = 0
    d = np.empty(R, np.int64)
    for _ in range(R * rows):
        # table in rule order
        te = pe[:npk].copy()
        th = ph[:npk].copy()
        o2 = np.argsort(position[te]) if npk else np.empty(0, np.int64)
        value = np.zeros(E, np.int64)
        for s in range(S):
            for r in range(R):
                d[r] = base[s, r]
            for t in range(npk):
                e = te[o2[t]]
                h = th[o2[t]]
                o = e // L
                if routed[s, e] and d[h] + 1 < d[o]:
                    d[o] -= 1
                    d[h] += 1
            m = d.max()
            nk = 0
            for r in range(R):
                if d[r] == m:
                    nk += 1
            sh = weight[s] * (840 // nk)
            for e in range(E):
                if routed[s, e] and d[e // L] == m:
                    value[e] += sh
        best = -1
        for e in range(E):
            if chosen[e]:
                continue
            ok = False
            for h in range(R):
                if h != e // L and free[h] > 0:
                    ok = True
            if not ok:
                continue
            if best < 0 or value[e] > value[best] or (value[e] == value[best] and (
                    routes[e] > routes[best] or (routes[e] == routes[best] and e < best))):
                best = e
        if best < 0:
            break
        host = -1
        for _ in range(R):
            h = turn % R
            turn += 1
            if free[h] > 0 and h != best // L:
                host = h
                break
        pe[npk] = best
        ph[npk] = host
        npk += 1
        chosen[best] = True
        free[host] -= 1
    te = pe[:npk]
    th = ph[:npk]
    o2 = np.argsort(position[te])
    out = np.empty((npk, 3), np.int64)
    taken = np.zeros(R, np.int64)
    for t in range(npk):
        e = te[o2[t]]
        h = th[o2[t]]
        out[t, 0] = e
        out[t, 1] = h
        out[t, 2] = L + taken[h]
        taken[h] += 1
    return out


def tab(plan):
    return (np.array([p[0] for p in plan], np.int64), np.array([p[1] for p in plan], np.int64))


def main():
    nconv = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    cand = load_candidate()
    v1 = load_v1()
    t0 = time.time()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    rng = np.random.default_rng(68)
    test = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}
    none = {B: evaluate(test[B], None) for B in BS}
    print("no replicas:", " ".join(f"{none[B].mean():.2f}" for B in BS), flush=True)
    # warm the numba reference
    ref_plan(np.asarray(place[:800, 1, :]).astype(np.int64), NR, 2)
    srcs = {"p1last8k": (8192, 16384), "pass2": (16384, 32768), "pass2_8k": (16384, 24576)}
    res, mism, checked, times = {}, 0, 0, {R: [] for R in (2, 4)}
    for c in range(nconv):
        lo = int(bounds[c])
        rows = np.asarray(place[lo:lo + 32768, 1:61]).astype(np.int64)  # [32768, 60, 8]
        for R in (2, 4):
            # v1: wt-s plan_replicas on the first 16,384-row pass's counts
            tt = []
            for li in range(NL):
                cnt = np.bincount(rows[:16384, li].reshape(-1), minlength=NE)
                tt.append(tab(v1.plan_replicas(cnt.tolist(), num_ranks=NR, rows=R)))
            res[("v1", c, R)] = {B: evaluate(test[B], tt) for B in BS}
            for name, (a, b) in srcs.items():
                tt = []
                for li in range(NL):
                    ids = np.ascontiguousarray(rows[a:b, li])
                    t1 = time.perf_counter()
                    plan = cand.plan_replicas(ids, num_ranks=NR, rows=R)
                    times[R].append((time.perf_counter() - t1, b - a))
                    ref = ref_plan(ids, NR, R)
                    checked += 1
                    if [tuple(map(int, x)) for x in ref] != [tuple(map(int, x)) for x in plan]:
                        mism += 1
                        if mism <= 3:
                            print("MISMATCH", c, R, name, li, plan[:4], ref[:4].tolist())
                    tt.append(tab(plan))
                res[(name, c, R)] = {B: evaluate(test[B], tt) for B in BS}
        print(f"[v2] conv {c} {time.time() - t0:.0f}s checked {checked} mismatches {mism}", flush=True)
    print(f"\nCPU TEST: numpy plan == numba reference in {checked - mism} / {checked} builds -> "
          f"{'PASS' if mism == 0 else 'FAIL'}")
    for R in (2, 4):
        for rows_ in (8192, 16384):
            ts = np.array([t for t, n in times[R] if n == rows_]) * 1e3
            if ts.size:
                print(f"numpy build R={R}, {rows_} source rows: median {np.median(ts):.1f} ms, p95 "
                      f"{np.percentile(ts, 95):.1f} ms, max {ts.max():.1f} ms per layer ({ts.size} layers)")
    for R in (2, 4):
        print(f"\n-- R={R}: busiest-rank experts per verify step, B = 1 / 4 / 16 / 32 (mean over {nconv} conversations;"
              f" (x - v1) ± paired SE; wins vs v1)")
        print(f"{'none':9s}" + "  ".join(f"{none[B].mean():6.2f}" for B in BS))
        for name in ["v1"] + list(srcs):
            cells = []
            for B in BS:
                m = np.mean([res[(name, c, R)][B] for c in range(nconv)], 0)
                d = m - np.mean([res[("v1", c, R)][B] for c in range(nconv)], 0)
                wins = sum(res[(name, c, R)][B].mean() < res[("v1", c, R)][B].mean() for c in range(nconv))
                cells.append(f"{m.mean():6.2f} ({ms(d)[0]:+.3f}±{ms(d)[1]:.3f} {wins:2d}/{nconv})")
            print(f"{name:9s}" + "  ".join(cells))
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
