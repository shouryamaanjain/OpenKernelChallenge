# qkv m=16 (and m=12 / m=1 / m=8 sanity): BQ MT=2 vs the H200 m=16 picks, read-flush cold + warm, exactness vs FP64 / base.
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
w = W["qkv_gate"]
flush = torch.ones(256 << 20, dtype=torch.uint8, device="cuda"); fs = torch.zeros(1, dtype=torch.int64, device="cuda")
def mkg(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(g, cold, reps=300):
    ts = []
    for i in range(reps):
        if cold: fs.copy_(flush.view(torch.int64).sum(dim=0, keepdim=True))
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts)
empty = mkg(lambda: None); ec, ew = tm(empty, True), tm(empty, False)
B1 = 137447342193; BQB = 1 << 24; U2L = (1 << 52) | (1 << 53)
V1, V8 = (8389221 & ~4) | BQB, (8389349 & ~4) | BQB
sets = {16: [('pick16', ('rd', 2, 1, 4, 4, 13511073768457315)), ('pick16b', ('rd', 2, 1, 4, 4, 274886345827)),
             ('BQX2 v1 u2l', ('rd', 2, 1, 16, 1, V1 | U2L)), ('BQX2 v8 u2l', ('rd', 2, 1, 16, 1, V8 | U2L)), ('BQX2 v8 lean', ('rd', 2, 1, 16, 1, V8 | (1 << 53)))],
        12: [('pick16', ('rd', 2, 1, 4, 4, 13511073768457315)), ('BQX2 v8 u2l', ('rd', 2, 1, 16, 1, V8 | U2L))],
        8: [('pick8', ('rd', 1, 1, 16, 1, 8389349)), ('BQX v8 u2l', ('rd', 1, 1, 16, 1, V8 | U2L)), ('BQX v8 lean', ('rd', 1, 1, 16, 1, V8 | (1 << 53)))]}
for m, lst in sets.items():
    x = torch.randn(m, 8192, device='cuda').to(torch.bfloat16)
    x[1].zero_() if m > 1 else None
    if m > 1: x[1, 777] = 2.0 ** -2       # a probe row
    refo = x.double() @ w.double().t()
    row, outs = [], {}
    for nm, ch in lst:
        if ('qkv_gate', ch) not in st["plans"]:
            row.append(f'{nm} n/a'); continue
        out = torch.empty(m, 2304, device='cuda', dtype=torch.bfloat16)
        fn = lambda ch=ch, out=out: M._run(st, 'qkv_gate', ch, x, out)
        fn(); fn(); torch.cuda.synchronize()
        err = float((out.double() - refo).norm() / refo.norm())
        pr = float((out[1].double() - refo[1]).abs().max()) if m > 1 else 0.0
        outs[nm] = out.clone()
        g = mkg(fn)
        row.append(f'{nm} c {tm(g, True) - ec:.2f} w {tm(g, False) - ew:.2f} err {err:.1e} probe {pr:.0e}')
        del g
    print(f'm={m}: ' + ' | '.join(row), flush=True)
