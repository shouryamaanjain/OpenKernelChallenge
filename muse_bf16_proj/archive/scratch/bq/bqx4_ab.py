# BQX3 vs BQX4 vs the VE picks (H100, read-flush cold only; warm columns are CPU-bound and dropped)
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED); st = M.prepare(W); w = W["qkv_gate"]
flush = torch.ones(256 << 20, dtype=torch.uint8, device="cuda"); fs = torch.zeros(1, dtype=torch.int64, device="cuda")
def mkg(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tall(gs, reps=400):
    ts = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            fs.copy_(flush.view(torch.int64).sum(dim=0, keepdim=True))
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); gs[i].replay(); e1.record(); ts[i].append((e0, e1))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in t) for t in ts]
BQB, U2L, X4 = 1 << 24, (1 << 52) | (1 << 53), 1 << 26
V1, V8 = (8389221 & ~4) | BQB, (8389349 & ~4) | BQB
sets = {1: [('pick1', 4503599635759717), ('BQX3 v1', V1 | U2L), ('BQX4 v1', V1 | U2L | X4), ('BQX3 v8', V8 | U2L), ('BQX4 v8', V8 | U2L | X4)],
        8: [('pick8', 8389349), ('BQX3 v8', V8 | U2L), ('BQX4 v8', V8 | U2L | X4), ('BQX3 v1', V1 | U2L), ('BQX4 v1', V1 | U2L | X4)]}
for m, lst in sets.items():
    x = torch.randn(m, 8192, device='cuda').to(torch.bfloat16)
    refo = x.double() @ w.double().t()
    names, gs, errs = [], [], []
    for nm, code in lst:
        ch = ('rd', 1, 1, 16, 1, code)
        if ('qkv_gate', ch) not in st["plans"]: print('missing', nm, hex(code)); continue
        out = torch.empty(m, 2304, device='cuda', dtype=torch.bfloat16)
        fn = lambda ch=ch, out=out: M._run(st, 'qkv_gate', ch, x, out)
        fn(); torch.cuda.synchronize()
        errs.append(float((out.double() - refo).norm() / refo.norm())); names.append(nm); gs.append(mkg(fn))
    ts = tall(gs)
    print(f"m={m}: " + " | ".join(f"{n} {t:.2f} (err {e:.1e})" for n, t, e in zip(names, ts, errs)), flush=True)
