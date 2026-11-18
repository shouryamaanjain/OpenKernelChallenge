# CPU-only: exercise plan_replicas from the patched tree at 8 ranks with R = 1..4.
import ast, sys, types, numpy as np
src = open(sys.argv[1]).read()
tree = ast.parse(src)
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('_decode_steps', '_apply_moves', 'plan_replicas')
        or (isinstance(n, ast.Assign) and any(getattr(t, 'id', '') in ('_TIE_SHARES', '_WEIGHT_SCALE', 'SOURCE_ROWS') for t in n.targets))]
mod = ast.Module(body=keep, type_ignores=[])
ns = {'np': np, '_LOCAL_EXPERTS': 32, 'experts_kernel': types.SimpleNamespace(MAX_REPLICA_TOKENS=1024)}
exec(compile(mod, 'replicas', 'exec'), ns)
plan = ns['plan_replicas']
rng = np.random.default_rng(0)
def zipf_ids(n, a=1.2):
    p = 1.0 / np.arange(1, 257) ** a; p = rng.permutation(p); p /= p.sum()
    return np.stack([rng.choice(256, 8, replace=False, p=p) for _ in range(n)]).astype(np.int32)
cases = {
  'zipf8192': zipf_ids(8192),
  'uniform8192': np.stack([rng.choice(256, 8, replace=False) for _ in range(8192)]).astype(np.int32),
  'zipf5120': zipf_ids(5120),
  'rank0only': np.tile(np.arange(8, dtype=np.int32), (8192, 1)),
  'two_ranks': np.stack([rng.choice(64, 8, replace=False) for _ in range(8192)]).astype(np.int32),
}
for name, ids in cases.items():
    for rows in (1, 2, 4):
        p = plan(ids, num_ranks=8, rows=rows, step_rows=8)
        hosts = [h for _, h, _ in p]; rws = [r for *_, r in p]
        ok_owner = all(h != e // 32 for e, h, _ in p)
        per_host = np.bincount(hosts, minlength=8)
        print(f'{name:12s} R={rows} n={len(p):2d} max_row={max(rws) if rws else None} per_host={per_host.tolist()} host!=owner={ok_owner} rows_in_range={all(32 <= r < 32 + rows for r in rws)} unique_experts={len(set(e for e,_,_ in p))==len(p)}')
# determinism
ids = cases['zipf8192']
assert plan(ids, num_ranks=8, rows=1, step_rows=8) == plan(ids.copy(), num_ranks=8, rows=1, step_rows=8)
print('deterministic: True')
