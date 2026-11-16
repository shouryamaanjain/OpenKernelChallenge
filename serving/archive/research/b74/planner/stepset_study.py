"""b74 planner: how much does plan_replicas depend on its hard-coded step set _STEP_REQUESTS = (1, 4, 16, 32)?
CPU only.

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        okc-serve bash -c "cd /tmp && nice -n 19 python3 -I /work/serving/research/b74/planner/stepset_study.py [N_CONV] [WORKERS]"

Planner: snap-X10 muse_spark_expert_replicas.py, loaded with stub sglang imports (as b69/table_v2_check.py).
- S0 / S1 / S2 are built with the snap-X10 module itself, its module global _STEP_REQUESTS patched (what the
  coordinator's change does). Every other rule is `plan_general`, a parametrised copy of plan_replicas; it is checked
  to give the identical plan to the patched module for every S0 / S1 / S2 build.
- Source (b69 "p1last8k"): rows 8,192-16,383 of each routes_long_place1 conversation (= last 8,192 rows of the first
  16,384-row pass), layers 1..60.
- Evaluation (b69 / b68 table_study.py): busiest-rank expert count per verify step, mean over 60 layers, on 8,000
  night1 decode steps per B (seed 68, B = 1/4/16/32: the exact b69 steps) plus B = 2/8/24 (seed 74, off-benchmark
  loads). The kernel rule is a serial copy of table_study.busiest_kernel (checked equal to table_study.evaluate).

Rules (per-step weight w of a load b with n_b steps, Sum busiest count M_b over its steps, 1024 requests):
  steps : w = 2^20 n_b // M_b                (current: per-load total ~ 1/(b mean_b))
  equal : w = 2^20 1024 // M_b               (each load's relative gain counts equally)
  graph : w = 2^20 1024 (b - b_prev) // M_b  (pow2 b stands for the graph sizes (b_prev, b], uniform over 1..max)
  plain : w = 2^20                            (no inverse-mean weighting)
Null replicates (noise of the planner's own arbitrary choices, rule = S0):
  rgK   : requests randomly grouped into steps (seed K) instead of spread evenly
  shK   : source window moved K rows earlier (rows 8,192-K .. 16,383-K): other 8-row request boundaries
"""
import importlib.util
import json
import multiprocessing as mp
import sys
import time
import types

import numba as nb
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/work/serving/research/b68/table")
from table_study import A, Steps, ms  # noqa: E402  (reused: the b68/b69 decode steps)

NR, L, NE, NL = 8, 32, 256, 60
PLANNER = "/work/serving/snap-X10/python/sglang/srt/layers/muse_spark/muse_spark_expert_replicas.py"
OUT = "/work/serving/research/b74/planner/"
BS = (1, 4, 16, 32)  # benchmark loads: b69's seed-68 steps
BX = (2, 8, 24)  # off-benchmark loads
BALL = (1, 2, 4, 8, 16, 24, 32)
RS = (2, 3, 4)
S0 = (1, 4, 16, 32)
S1 = (1, 2, 4, 8, 16, 32)
S2 = (1, 2, 4, 8, 16, 32, 64)
GRAPH = tuple(list(range(1, 9)) + list(range(10, 33, 2)))  # snap-X10 spec-decode capture sizes <= 32

CONFIGS = {
    # Q1
    "S0": dict(reqs=S0, mode="steps", module=True),
    "S1": dict(reqs=S1, mode="steps", module=True),
    "S2": dict(reqs=S2, mode="steps", module=True),
    # Q2 candidates
    "S1-graph": dict(reqs=S1, mode="graph"),
    "S1-equal": dict(reqs=S1, mode="equal"),
    "G20-equal": dict(reqs=GRAPH, mode="equal"),
    "S0-plain": dict(reqs=S0, mode="plain"),
    "S1-plain": dict(reqs=S1, mode="plain"),
    # null replicates of S0
    "S0-rg1": dict(reqs=S0, mode="steps", group=1),
    "S0-rg2": dict(reqs=S0, mode="steps", group=2),
    "S0-rg3": dict(reqs=S0, mode="steps", group=3),
    "S0-sh2": dict(reqs=S0, mode="steps", shift=2),
    "S0-sh4": dict(reqs=S0, mode="steps", shift=4),
}
NULLS = ("S0-rg1", "S0-rg2", "S0-rg3", "S0-sh2", "S0-sh4")


def load_planner():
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
    spec = importlib.util.spec_from_file_location("x10_replicas", PLANNER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ general planner
_STEP_ROWS = 8
_TIE_SHARES = 840
_WEIGHT_SCALE = 1 << 20


def _apply_moves(routed, counts, table):
    counts = counts.copy()
    for expert, host in table:
        owner = expert // L
        move = routed[expert] & (counts[host] + 1 < counts[owner])
        counts[owner] -= move
        counts[host] += move
    return counts


def plan_general(ids, *, num_ranks, rows, reqs, mode="steps", group=None):
    """plan_replicas with the step set, the per-load weights and the request grouping as parameters."""
    num_experts = num_ranks * L
    routes = np.bincount(ids.reshape(-1), minlength=num_experts)[:num_experts]
    position = np.empty(num_experts, dtype=np.int64)
    position[np.lexsort((np.arange(num_experts), -routes))] = np.arange(num_experts)
    # decode steps
    requests = ids.shape[0] // _STEP_ROWS
    blocks = ids[: requests * _STEP_ROWS].reshape(requests, -1)
    req = np.zeros((requests, num_experts), dtype=bool)
    req[np.arange(requests)[:, None], blocks] = True
    if group is not None:
        req = req[np.random.default_rng(group).permutation(requests)]
    steps, weight, prev = [], [], 0
    for per_step in reqs:
        num_steps = requests // per_step
        if not num_steps:
            continue
        step = req[: num_steps * per_step].reshape(per_step, num_steps, -1).any(axis=0).T
        busy = int(step.reshape(num_ranks, L, -1).sum(axis=1).max(axis=0).sum())
        if mode == "steps":
            w = _WEIGHT_SCALE * num_steps // busy
        elif mode == "equal":
            w = _WEIGHT_SCALE * requests // busy
        elif mode == "graph":
            w = _WEIGHT_SCALE * requests * (per_step - prev) // busy
        elif mode == "plain":
            w = _WEIGHT_SCALE
        else:
            raise ValueError(mode)
        prev = per_step
        steps.append(step)
        weight.append(np.full(num_steps, w, dtype=np.int64))
    weight = np.concatenate(weight)
    routed = np.concatenate(steps, axis=1)
    base = routed.reshape(num_ranks, L, -1).sum(axis=1, dtype=np.int64)
    routed_by_rank = routed.reshape(num_ranks, L, -1).astype(np.float64)

    def credit(counts, weights):
        busiest = counts == counts.max(axis=0)
        return busiest * (weights * (_TIE_SHARES // busiest.sum(axis=0)))

    per_rank = credit(base, weight)
    value = (routed_by_rank @ per_rank[:, :, None].astype(np.float64)).reshape(-1).astype(np.int64)
    owner = np.arange(num_experts) // L
    chosen = np.zeros(num_experts, dtype=bool)
    free = [rows] * num_ranks
    picks = []
    turn = 0
    for _ in range(num_ranks * rows):
        open_hosts = sum(slots > 0 for slots in free) - (np.array(free) > 0)
        candidate = ~chosen & (open_hosts[owner] > 0)
        if not candidate.any():
            break
        ranked = np.lexsort((np.arange(num_experts), -routes, -value))
        expert = int(ranked[candidate[ranked]][0])
        for _ in range(num_ranks):
            host = turn % num_ranks
            turn += 1
            if free[host] and host != owner[expert]:
                break
        picks.append((expert, host))
        chosen[expert] = True
        free[host] -= 1
        changed = np.flatnonzero(routed[expert])
        table = sorted(picks, key=lambda pick: position[pick[0]])
        counts = _apply_moves(routed[:, changed], base[:, changed], table)
        per_rank_now = credit(counts, weight[changed])
        delta = (per_rank_now - per_rank[:, changed]).astype(np.float64)
        value += (routed_by_rank[:, :, changed] @ delta[:, :, None]).reshape(-1).astype(np.int64)
        per_rank[:, changed] = per_rank_now
    plan = []
    taken = [0] * num_ranks
    for expert, host in sorted(picks, key=lambda pick: position[pick[0]]):
        plan.append((expert, host, L + taken[host]))
        taken[host] += 1
    return plan


# ------------------------------------------------------------------------------------------------ evaluation
@nb.njit(cache=False)
def busiest_serial(touched, d0, te, th):
    """table_study.busiest_kernel without prange (safe in forked workers)."""
    S = touched.shape[0]
    out = np.empty(S, np.int32)
    for s in range(S):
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


def evaluate_serial(st, tables):
    acc = np.zeros(st.S)
    for li in range(st.touched.shape[0]):
        if tables is None:
            acc += st.d0[li].max(1)
        else:
            te, th = tables[li]
            acc += busiest_serial(st.touched[li], st.d0[li], te, th)
    return acc / st.touched.shape[0]


def tab(plan):
    return (np.array([p[0] for p in plan], np.int64), np.array([p[1] for p in plan], np.int64))


# ------------------------------------------------------------------------------------------------ worker
MOD = None
TEST = None
PLACE = None
BOUNDS = None


def run_conv(c):
    nb.set_num_threads(1)
    t0 = time.time()
    lo = int(BOUNDS[c])
    full = np.asarray(PLACE[lo:lo + 16384, 1:61]).astype(np.int64)
    out = dict(conv=c, curves={}, plans={}, mism=0, checked=0, btime={})
    for name, cfg in CONFIGS.items():
        sh = cfg.get("shift", 0)
        src = full[8192 - sh:16384 - sh]
        for R in RS:
            tt, plans, bt = [], [], 0.0
            for li in range(NL):
                ids = np.ascontiguousarray(src[:, li])
                t1 = time.perf_counter()
                if cfg.get("module"):
                    MOD._STEP_REQUESTS = cfg["reqs"]
                    plan = MOD.plan_replicas(ids, num_ranks=NR, rows=R)
                else:
                    plan = plan_general(ids, num_ranks=NR, rows=R, reqs=cfg["reqs"], mode=cfg["mode"],
                                        group=cfg.get("group"))
                bt += time.perf_counter() - t1
                if cfg.get("module"):
                    ref = plan_general(ids, num_ranks=NR, rows=R, reqs=cfg["reqs"], mode=cfg["mode"])
                    out["checked"] += 1
                    out["mism"] += int([tuple(map(int, p)) for p in ref] != [tuple(map(int, p)) for p in plan])
                plans.append(np.array([(int(e), int(h)) for e, h, _ in plan], np.int64))
                tt.append(tab(plan))
            out["btime"][(name, R)] = bt
            out["plans"][(name, R)] = plans
            for B in BALL:
                out["curves"][(name, R, B)] = evaluate_serial(TEST[B], tt).astype(np.float64)
    MOD._STEP_REQUESTS = S0
    out["secs"] = time.time() - t0
    return out


def main():
    global MOD, TEST, PLACE, BOUNDS
    nconv = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    t0 = time.time()
    MOD = load_planner()
    assert MOD._STEP_REQUESTS == S0 and MOD._STEP_ROWS == 8 and MOD.SOURCE_ROWS == 8192
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    PLACE = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    BOUNDS = np.load(A + "routes_long_place1.bounds.npy")
    rng = np.random.default_rng(68)
    TEST = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}  # b69's steps
    rngx = np.random.default_rng(74)
    TEST.update({B: Steps(dec, 0, dec.shape[0], B, 8000, rngx) for B in BX})
    none = {B: evaluate_serial(TEST[B], None) for B in BALL}
    print(f"steps built {time.time() - t0:.0f}s; no replicas: "
          + " ".join(f"B={B}: {none[B].mean():.2f}" for B in BALL), flush=True)

    results = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for r in pool.imap_unordered(run_conv, range(nconv)):
            results[r["conv"]] = r
            print(f"conv {r['conv']} done in {r['secs']:.0f}s (wall {time.time() - t0:.0f}s), module vs plan_general "
                  f"{r['checked'] - r['mism']}/{r['checked']}", flush=True)
    convs = sorted(results)
    n = len(convs)
    mism = sum(results[c]["mism"] for c in convs)
    checked = sum(results[c]["checked"] for c in convs)
    print(f"\nCHECK plan_general == patched snap-X10 module (S0/S1/S2): {checked - mism}/{checked} -> "
          f"{'PASS' if mism == 0 else 'FAIL'}")

    # serial kernel == table_study's parallel kernel (b69 numbers for conv 0 S0 R=2 must reproduce)
    from table_study import evaluate
    c0 = convs[0]
    tt = [(p[:, 0].copy(), p[:, 1].copy()) for p in results[c0]["plans"][("S0", 2)]]
    same = all(np.allclose(evaluate(TEST[B], tt), results[c0]["curves"][("S0", 2, B)]) for B in BS)
    print(f"CHECK serial kernel == table_study.evaluate (conv {c0}, S0, R=2): {'PASS' if same else 'FAIL'}")

    def curve(name, R, B):  # [n_conv, steps]
        return np.stack([results[c]["curves"][(name, R, B)] for c in convs])

    summary = {"n_conv": n, "none": {B: float(none[B].mean()) for B in BALL}, "rows": {}}
    hdr = "".join(f"{'B=' + str(B):>24s}" for B in BALL)
    for R in RS:
        print(f"\n== R={R}: busiest-rank experts per verify step (mean over {n} conversations). Cells: mean "
              f"[x - S0 ± paired SE over steps | SD over conversations of the per-conversation diff | wins/losses vs S0]")
        print(f"{'':10s}{hdr}")
        print(f"{'none':10s}" + "".join(f"{none[B].mean():24.3f}" for B in BALL))
        for name in CONFIGS:
            cells = []
            for B in BALL:
                x, s0 = curve(name, R, B), curve("S0", R, B)
                d = (x - s0)  # [n_conv, steps]
                dm = d.mean(0)
                per_conv = d.mean(1)
                wins = int((per_conv < -1e-12).sum())
                loss = int((per_conv > 1e-12).sum())
                summary["rows"][f"{name} R={R} B={B}"] = dict(
                    mean=float(x.mean()), diff=float(dm.mean()), se_steps=ms(dm)[1],
                    sd_conv=float(per_conv.std(ddof=1)), wins=wins, losses=loss, per_conv=per_conv.tolist())
                if name == "S0":
                    cells.append(f"{x.mean():24.3f}")
                else:
                    cells.append(f"{x.mean():7.3f} {dm.mean():+.3f}±{ms(dm)[1]:.3f}|{per_conv.std(ddof=1):.3f}|{wins}/{loss}"
                                 .rjust(24))
            print(f"{name:10s}" + "".join(cells))

    # Q1(b): table entries that differ from S0
    print(f"\n== Table entries (expert, host) differing from S0, summed over {NL} layers x {n} conversations "
          f"[count / entries = fraction; expert-set differences; layers with an identical table]")
    summary["entries"] = {}
    for name in CONFIGS:
        if name == "S0":
            continue
        cells = []
        for R in RS:
            tot = d_eh = d_e = ident = 0
            for c in convs:
                for a, b in zip(results[c]["plans"][(name, R)], results[c]["plans"][("S0", R)]):
                    sa = set(map(tuple, a.tolist()))
                    sb = set(map(tuple, b.tolist()))
                    tot += len(sb)
                    d_eh += len(sb - sa)
                    d_e += len(set(b[:, 0].tolist()) - set(a[:, 0].tolist()))
                    ident += int(sa == sb)
            summary["entries"][f"{name} R={R}"] = dict(entries=tot, diff_expert_host=d_eh, diff_expert=d_e,
                                                       identical_layers=ident)
            cells.append(f"R={R}: {d_eh:5d}/{tot} = {d_eh / tot:5.1%}, experts {d_e:5d} ({d_e / tot:5.1%}), "
                         f"same {ident:4d}/{NL * n}")
        print(f"{name:10s}" + "   ".join(cells))

    # build time (under the parallel pool: indicative only; stepset_timing.py measures it alone)
    print("\n== Build time per layer under the pool (indicative; mean ms)")
    for name in CONFIGS:
        print(f"{name:10s}" + "  ".join(
            f"R={R}: {np.mean([results[c]['btime'][(name, R)] for c in convs]) / NL * 1e3:6.1f}" for R in RS))
    with open(OUT + "stepset_study.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
