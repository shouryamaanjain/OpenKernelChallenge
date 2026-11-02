# TL2 A/B (H100): rd pick vs its FE twin (code bit 25: warp-parallel CTA reduction), read-flush cold graph timings
# (alternating, median), error vs FP64 and bitwise vs the pick.
import importlib.util, sys, json, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
picks = json.load(open(sys.argv[2]))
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
def tpair(gs, reps=400):
    ts = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            fs.copy_(flush.view(torch.int64).sum(dim=0, keepdim=True))
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); gs[i].replay(); e1.record(); ts[i].append((e0, e1))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in t) for t in ts]
FEB = 1 << 25   # TL2 bit (same code bit as the dropped FE)
for key, lst in picks.items():
    layer, m = key.split('|')[0], int(key.split('|')[1])
    N, K = W[layer].shape
    n = 1024 if (layer == 'unpooler' and m <= 8) else N
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    refo = x.double() @ W[layer][:n].double().t()
    for t in lst:
        base = ('rd',) + tuple(t); tw = base[:5] + (base[5] | FEB,)
        st["plans"][(layer, tw)] = st["plans"][(layer, base)]
        outs, gs = [], []
        for ch in (base, tw):
            o = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
            fn = lambda ch=ch, o=o: M._run(st, layer, ch, x, o)
            fn(); torch.cuda.synchronize(); outs.append(o); gs.append(mkg(fn))
        err = [float((o.double() - refo).norm() / refo.norm()) for o in outs]
        same = torch.equal(outs[0], outs[1])
        tb, tf = tpair(gs)
        print(f"{layer} m={m} {base[1:5]} {base[5]}: base {tb:.2f} FE {tf:.2f} ({tf - tb:+.2f}) | err {err[0]:.1e} / {err[1]:.1e} | bitwise {same}", flush=True)
        del gs
