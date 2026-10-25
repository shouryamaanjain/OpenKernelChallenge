# cg timelines (cold L2): start / first unit / loop end / reduced / end per CTA, plus graph time, vs cuBLAS
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', os.environ.get('SUB', '/work/muse_bf16_proj/sub_v36.py')); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
dbg = torch.zeros(8192, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=25):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep = []
for spec_ in sys.argv[1:]:
    layer, m, MT, CL, XS, R = spec_.split(':'); m, MT, CL, XS, R = int(m), int(MT), int(CL), int(XS), int(R)
    w = W[layer]; n = w.shape[0]
    cn = sub.compress_nat(w); cb = sub.compress_bf16(w)
    S, KB = cn["S"], cn["KB"]
    esc = sub.plan_cg(S, KB, CL, cb["rows"].cpu(), cb["cols"].cpu(), cb["hb"].cpu(), cb["lb"].cpu()).cuda()
    x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16)
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc, cn]
    f = lambda d: ext.cg_run(cn["units"], x, o, esc, KB, S, cn["base"], MT, CL, XS, R, d)
    f(nodbg); torch.cuda.synchronize()
    refo = x.double() @ w.double().t()
    err = float((o.double() - refo).norm() / refo.norm())
    G = S // 4 * CL
    runs = []
    for rep in range(7):
        dbg.zero_(); FL.sum(); torch.cuda.synchronize()
        f(dbg); torch.cuda.synchronize()
        d = dbg.view(-1, 8)[:G, :8].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
    d = torch.stack(runs).median(dim=0).values
    ob = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(ob)
    ts = tg([graph(lambda: f(nodbg)), graph(lambda: torch.mm(x, w.t(), out=ob)), gfix])
    print(f"{layer} m={m} cg{(MT, CL, XS, R)} G={G} err={err:.1e} t={ts[0]-ts[2]:.2f} cublas={ts[1]-ts[2]:.2f}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}" for k, nm in enumerate(["start", "first", "loopend", "reduced", "end", "pushed", "waited", "stored"])), flush=True)
