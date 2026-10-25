# timeline of mk configs (cold L2): start / first / loopend / reduced / clustered / end, min/median/max over CTAs
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', os.environ.get('SUB', '/work/muse_bf16_proj/sub_v27.py')); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
dbg = torch.zeros(8192, dtype=torch.int64, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tgraphs(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
cache = {}
for spec_ in sys.argv[1:]:
    layer, m, *cfg = spec_.split(':'); m = int(m); cfg = tuple(int(v) for v in cfg)
    MT, SPC, CL = cfg[:3]; R = cfg[3] if len(cfg) > 3 else 3; abl = cfg[4] if len(cfg) > 4 else 0
    if layer not in cache:
        comp = sub.compress_bf16(W[layer]); cache[layer] = comp
    comp = cache[layer]
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
    wg = bool(abl & 32)
    esc = sub.plan_mk(S, KB, SPC, CL, rows, cols, hb, lb, natural=wg).cuda()
    if wg:
        if layer + "_nat" not in cache:
            cn = sub.compress_nat(W[layer]); assert cn["base"] == comp["base"]; cache[layer + "_nat"] = cn["units"]
        units = cache[layer + "_nat"]
    else:
        units = comp["units"]
    n = W[layer].shape[0]
    x = torch.randn((m, W[layer].shape[1]), device='cuda').to(torch.bfloat16)
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    f = lambda d: ext.mk_run(units, x, o, esc, KB, S, comp["base"], MT, SPC, CL, R, comp["base"], 0, abl, d)
    f(nodbg); torch.cuda.synchronize()
    refo = x.double() @ W[layer].double().t()
    err = float((o.double() - refo).norm() / refo.norm())
    G = S // SPC * CL
    runs = []
    for rep in range(9):
        dbg.zero_(); FL.sum(); torch.cuda.synchronize()
        f(dbg); torch.cuda.synchronize()
        d = dbg.view(-1, 8)[:G, :8].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
    d = torch.stack(runs).median(dim=0).values
    ts = tgraphs([graph(lambda: f(nodbg)), gfix])
    print(f"{layer} m={m} {cfg} G={G} err={err:.1e} t={ts[0]-ts[1]:.2f}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}" for k, nm in enumerate(["start", "first", "loopend", "reduced", "clustered", "end", "summed", "dsmem"])), flush=True)
