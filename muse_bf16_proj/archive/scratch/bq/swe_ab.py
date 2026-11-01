# H100 A/B of rd picks vs their SWE twins (read flush = judge-like cold, and warm), exactness via the probe-row test.
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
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
SW = 1 << 37
for (layer, m), cands in sorted(M.CANDS.items()):
    if layer in ('router', 'qkv_gate') or m > 16: continue
    tw = [c for c in cands if c[0] == 'rd' and len(c) > 5 and (c[5] >> 37) & 1]
    N, K = W[layer].shape
    n = 1024 if (layer == 'unpooler' and m <= 8) else N
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    for t in tw:
        base = [c for c in cands if c[0] == 'rd' and len(c) > 5 and c[1:5] == t[1:5] and (c[5] & ~(1 << 22) & ~(1 << 33)) == (t[5] & ~SW)]
        row = []
        for nm, ch in [('base', base[0] if base else None), ('SWE', t)]:
            if ch is None: row.append(f'{nm} -'); continue
            out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
            fn = lambda ch=ch, out=out: M._run(st, layer, ch, x, out)
            g = mkg(fn)
            row.append(f'{nm} c {tm(g, True) - ec:.2f} w {tm(g, False) - ew:.2f}')
            del g
        print(f'{layer} m={m} {t[5]}: ' + ' | '.join(row), flush=True)
