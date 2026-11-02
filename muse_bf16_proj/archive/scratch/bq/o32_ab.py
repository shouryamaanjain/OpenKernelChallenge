# o m=32 (and m=16): pinned candidates vs one-shot compressed wq configs (all 16 k-blocks resident), H100 read-flush cold
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
extra = {32: [('wq', 32, 1, 1, 16, 16, 1, 4, 1), ('wq', 32, 1, 1, 12, 16, 1, 4, 1), ('wq', 32, 1, 1, 16, 8, 1, 4, 1)],
         16: [('wq', 32, 1, 1, 16, 16, 1, 4, 1)]}
for mb, lst in extra.items():
    M.CANDS[('o', mb)] = list(M.CANDS[('o', mb)]) + [c for c in lst if c not in M.CANDS[('o', mb)]]
W = ref.generate_weights(ref.WEIGHTS_SEED); st = M.prepare(W)
flush = torch.ones(256 << 20, dtype=torch.uint8, device="cuda"); fs = torch.zeros(1, dtype=torch.int64, device="cuda")
def mkg(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tall(gs, reps=300):
    ts = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            fs.copy_(flush.view(torch.int64).sum(dim=0, keepdim=True))
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); gs[i].replay(); e1.record(); ts[i].append((e0, e1))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in t) for t in ts]
w = W["o"]
for m in (32, 16):
    x = torch.randn(m, 1024, device='cuda').to(torch.bfloat16)
    refo = x.double() @ w.double().t()
    names, gs, errs = [], [], []
    for ch in M.CANDS[('o', m)]:
        out = torch.empty(m, 8192, device='cuda', dtype=torch.bfloat16)
        fn = lambda ch=ch, out=out: M._run(st, 'o', ch, x, out)
        try:
            fn(); torch.cuda.synchronize()
        except Exception as e:
            print('fail', ch, str(e)[:80]); continue
        errs.append(float((out.double() - refo).norm() / refo.norm())); names.append(ch); gs.append(mkg(fn))
    ts = tall(gs)
    print(f"o m={m} pick {st['choice'].get(('o', m))}", flush=True)
    for n, t, e in sorted(zip(names, ts, errs), key=lambda z: z[1]):
        print(f"   {t:7.2f}  err {e:.1e}  {n}", flush=True)
