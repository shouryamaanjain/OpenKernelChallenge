# A/B: dg in two submission builds (old fenced cluster barrier vs relaxed), graph timing cold L2
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
A = load(os.environ.get('SA', '/work/muse_bf16_proj/sub_v28.py'), 'a'); B = load(os.environ.get('SB', '/work/muse_bf16_proj/sub_v31.py'), 'b')
ea, eb = A._get_ext(), B._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=40):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep = []
for layer, m, cfg in [tuple([l, int(mm)] + [tuple(int(v) for v in c.split("-"))]) for l, mm, c in (t.split(":") for t in os.environ["CFGS"].split(","))]:
    w = W[layer].contiguous(); x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16)
    oa = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); ob = torch.empty_like(oa); keep += [oa, ob, x]
    ea.dg_run(w, x, oa, *cfg, nodbg); eb.dg_run(w, x, ob, *cfg, nodbg); torch.cuda.synchronize()
    refo = x.double() @ w.double().t()
    err = float((ob.double() - refo).norm() / refo.norm())
    gs = [graph(lambda: ea.dg_run(w, x, oa, *cfg, nodbg)), graph(lambda: eb.dg_run(w, x, ob, *cfg, nodbg)), gfix]
    ts = tg(gs)
    print(f"{layer} m={m} {cfg}: fenced {ts[0] - ts[2]:.2f} | relaxed {ts[1] - ts[2]:.2f} (err {err:.1e})", flush=True)
