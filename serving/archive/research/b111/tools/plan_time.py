import ast, sys, types, time, numpy as np
src = open(sys.argv[1]).read(); tree = ast.parse(src)
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('_decode_steps', '_apply_moves', 'plan_replicas') or (isinstance(n, ast.Assign) and any(getattr(t, 'id', '') in ('_TIE_SHARES', '_WEIGHT_SCALE') for t in n.targets))]
ns = {'np': np, '_LOCAL_EXPERTS': 32, 'experts_kernel': types.SimpleNamespace(MAX_REPLICA_TOKENS=1024)}
exec(compile(ast.Module(body=keep, type_ignores=[]), 'r', 'exec'), ns)
rng = np.random.default_rng(1)
p = 1.0 / np.arange(1, 257) ** 1.1; p = rng.permutation(p); p /= p.sum()
ids = np.stack([rng.choice(256, 8, replace=False, p=p) for _ in range(8192)]).astype(np.int32)
for rows in (1, 2, 4):
    t = time.perf_counter()
    for _ in range(5): ns['plan_replicas'](ids, num_ranks=8, rows=rows, step_rows=8)
    print(f'R={rows}: {1e3*(time.perf_counter()-t)/5:.1f} ms per layer -> x60 layers {0.06*(time.perf_counter()-t)/5*1e3:.2f} s')
