"""CPU check of plan_replicas (wt-codex-q12) at TP8, R = 1 and R = 4: invariants, table size, timing.
Extracts the module's pure-numpy functions with ast (no torch / sglang import)."""
import ast, sys, time, types
import numpy as np
SRC = "/home/ubuntu/okc-work/serving/wt-codex-q12/python/sglang/srt/layers/muse_spark/muse_spark_expert_replicas.py"
tree = ast.parse(open(SRC).read())
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_decode_steps", "_apply_moves", "plan_replicas")
        or isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("_TIE_SHARES", "_WEIGHT_SCALE", "SOURCE_ROWS") for t in n.targets)]
ek = types.SimpleNamespace(NUM_LOCAL_EXPERTS=32, MAX_REPLICA_TOKENS=1024, MAX_REPLICA_ROWS=4)
ns = {"np": np, "experts_kernel": ek, "_LOCAL_EXPERTS": 32}
mod = ast.Module(body=keep, type_ignores=[])
exec(compile(mod, SRC, "exec"), ns)
plan_replicas = ns["plan_replicas"]
NUM_RANKS, NE, TOPK = 8, 256, 8
TABLE_INTS = 1 + 8 * ek.MAX_REPLICA_ROWS

def routing(rng, n, skew):
    # n tokens x top-8 distinct experts, Zipf-like popularity (skew 0 = uniform)
    p = 1.0 / np.arange(1, NE + 1) ** skew
    p = p[rng.permutation(NE)]; p /= p.sum()
    ids = np.empty((n, TOPK), dtype=np.int64)
    for i in range(n):
        ids[i] = rng.choice(NE, size=TOPK, replace=False, p=p)
    return ids

def check(plan, rows):
    assert len(plan) <= NUM_RANKS * rows, len(plan)
    assert 1 + len(plan) <= TABLE_INTS
    experts = [e for e, _, _ in plan]
    assert len(set(experts)) == len(experts), "expert replicated twice"
    per_host = {}
    for e, h, r in plan:
        assert 0 <= e < NE and 0 <= h < NUM_RANKS
        assert h != e // 32, f"host {h} is the owner of {e}"
        assert 32 <= r < 32 + rows, f"row {r}"
        per_host.setdefault(h, []).append(r)
    for h, rs in per_host.items():
        assert sorted(rs) == list(range(32, 32 + len(rs))), (h, rs)
    for e, h, r in plan:
        v = e | h << 8 | r << 16
        assert v < 2**31 and (v & 255) == e and (v >> 8 & 255) == h and (v >> 16) == r

rng = np.random.default_rng(20261120)
worst = {1: 0.0, 4: 0.0}
for trial in range(12):
    skew = [0.0, 0.6, 1.0, 1.4][trial % 4]
    n = [8192, 8192, 3000, 101][trial % 4] if trial >= 4 else 8192
    ids = routing(rng, n, skew)
    for rows in (1, 4):
        t = time.perf_counter()
        plan = plan_replicas(ids, num_ranks=NUM_RANKS, rows=rows, step_rows=8)
        dt = time.perf_counter() - t
        worst[rows] = max(worst[rows], dt)
        check(plan, rows)
        plan2 = plan_replicas(ids.copy(), num_ranks=NUM_RANKS, rows=rows, step_rows=8)
        assert plan2 == plan, "not deterministic"
        print(f"trial {trial} skew {skew} tokens {n} R={rows}: {len(plan)} entries, hosts {sorted(set(h for _, h, _ in plan))}, {dt*1000:.0f} ms")
print("worst planner time per layer (s):", worst, "-> x60 layers:", {k: round(v * 60, 1) for k, v in worst.items()})
print("ALL INVARIANTS HOLD")
