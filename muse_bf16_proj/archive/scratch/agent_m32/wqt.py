# wq correctness (rel L2 vs fp64 + exact probe rows at escape columns) + cold-L2 CUDA-graph timing (interleaved,
# median) + per-CTA timelines and SM placement.
# usage: python3 wqt.py [--reps N] [--src file.cu] spec ...
#   spec = layer:m:NT:NWG:CL:WS:XS:DPX:KQ:SO[:abl[:xpf]]   (DPX as candidate field 6: DP + 10 (UB-1) + 20 WC + 40 MC + 80 AL)
import os, sys, statistics, torch, importlib.util, fcntl, collections
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v72.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
args = sys.argv[1:]
reps, srcf, name, tl = 61, '/work/muse_bf16_proj/scratch/agent_m32/wq_body.cu', 'wqt_m32', True
while args and args[0].startswith('--'):
    a = args.pop(0)
    if a == '--reps': reps = int(args.pop(0))
    elif a == '--src': srcf = args.pop(0)
    elif a == '--name': name = args.pop(0)
    elif a == '--notl': tl = False
specs = []
for s in args:
    assert len(s.split(':')) <= 10 or (int(s.split(':')[10]) & 48) == 0, 'producer-less ablations (16/32) are not allowed'
    p = s.split(':')
    layer, m, NT, NWG, CL, WS, XS, DPX, KQ, SO = p[0], *[int(v) for v in p[1:10]]
    abl = int(p[10]) if len(p) > 10 else 0
    xpf = int(p[11]) if len(p) > 11 else 0
    nr = int(p[12]) if len(p) > 12 else 0      # rows actually computed (0 = all): fewer CTAs, per-SM-bound regime
    specs.append((layer, m, NT, NWG, CL, WS, XS, DPX, KQ, SO, abl, xpf, nr))
inst = []
for (layer, m, NT, NWG, CL, WS, XS, DPX, KQ, SO, abl, xpf, nr) in specs:
    t = (NT, NWG, CL, WS, XS, abl, DPX, KQ)
    if t not in inst: inst.append(t)
body = open(srcf).read().replace('// @@WGRS@@', open('/work/muse_bf16_proj/scratch/agent_m32/wgrs.inc').read())
pre = "#define WQ_LIST(X)\n#define WQ_ABL\n#define WQ_ABL_LIST(X) " + " ".join(f"X({a}, {b}, {c}, {d}, {e}, {f}, {g}, {h})" for (a, b, c, d, e, f, g, h) in inst) + "\n"
ext = load_inline(name, cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                  cuda_sources=pre + body, functions=["wq_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"] + os.environ.get("WQFLAGS", "").split(),
                  extra_ldflags=["-lcuda"], verbose=False)
# GPU lock: taken outside (timeout 300 flock /work/.gpu.lock python wqt.py ...)
if os.environ.get('COMPILE_ONLY'): sys.exit(0)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
dbg = torch.zeros(8 * 8192, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep, cache, runs = [], {}, []
for (layer, m, NT, NWG, CL, WS, XS, DPX, KQ, SO, abl, xpf, nr) in specs:
    w = W[layer]
    n, K = w.shape
    if nr: n = nr
    if layer not in cache: cache[layer] = sub.compress_nat(w.contiguous())
    cn = cache[layer]
    S, KB = cn["S"], cn["KB"]
    key = (layer, NWG, CL, SO, n)
    if key not in cache:
        un = sub.wg_units(cn["units"], NWG)[:n // (64 * NWG)].contiguous()
        if SO: un = sub.wq_stream(un, KB, CL)
        cache[key] = un
    un = cache[key]
    kp_ = cn["rows"] < n
    esc = sub.plan_wq(n // 16, KB, NWG, CL, cn["rows"][kp_], cn["cols"][kp_], cn["hb"][kp_], KQ).cuda()
    torch.manual_seed(0)
    x = torch.randn((m, K), device='cuda').to(torch.bfloat16)
    ecols = cn["cols"][kp_].cpu().tolist()
    prow = list(range(0, m, 8)) + [m - 1]
    for i, r in enumerate(prow):   # probe rows: one power-of-two entry at an escape column -> output = exact weight column
        x[r] = 0; x[r, ecols[(7 * i) % len(ecols)]] = 2.0 ** (i % 3 - 1)
    abl_dp = abl | ((DPX % 20) << 16) | (KQ << 20) | (SO << 24) | ((DPX // 20) << 25) | (xpf << 28)
    o = torch.full((m, n), float('nan'), dtype=torch.bfloat16, device='cuda'); keep += [o, esc, x]
    f = lambda d, un=un, x=x, o=o, esc=esc, KB=KB, base=cn["base"], c=(NT, NWG, CL, WS, XS), a=abl_dp: ext.wq_run(un, x, o, esc, KB, base, *c, d, a)
    f(nodbg); torch.cuda.synchronize()
    refo = x.double() @ w[:n].double().t()
    err = float((o.double() - refo).norm() / refo.norm())
    exact = all(torch.equal(o[r].float(), refo[r].to(torch.bfloat16).float()) for r in prow)
    nan = bool(torch.isnan(o.float()).any())
    G = (n // (64 * NWG)) * CL * ((m + NT - 1) // NT) * (2 if (DPX % 80) >= 40 else 1) // (2 if (DPX % 80) >= 40 else 1)
    runs.append(dict(spec=(layer, m, NT, NWG, CL, WS, XS, DPX, KQ, SO, abl, xpf, nr), f=f, err=err, exact=exact, nan=nan, G=G))
try:
    for r in runs:
        if not tl: continue
        G = r["G"]; ds = []
        for rep in range(5):
            dbg.zero_(); FL.sum(); torch.cuda.synchronize()
            r["f"](dbg); torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G].cpu().double(); ds.append(d)
        d = torch.stack(ds).median(dim=0).values
        t0 = d[:, 0].min()
        r["tl"] = {k: ((d[:, i] - t0) / 1e3) for i, k in ((0, 'start'), (1, 'first'), (2, 'loopend'), (4, 'end'))}
        sm = ds[-1][:, 5].long()
        same = all(torch.equal(ds[i][:, 5], ds[0][:, 5]) for i in range(len(ds)))
        cnt = collections.Counter(sm.tolist())
        r["sm"] = f"SMs {len(cnt)} max/SM {max(cnt.values())} min/SM {min(cnt.values())} det={same}"
        if os.environ.get("SMSTAT"):   # loop end by CTAs per SM
            le = r["tl"]["loopend"]; byc = collections.defaultdict(list)
            for i in range(G): byc[cnt[int(sm[i])]].append(float(le[i]))
            r["sm"] += " | " + " ".join(f"{c}/SM: n={len(v)} le {statistics.median(v):.2f} max {max(v):.2f}" for c, v in sorted(byc.items()))
    gs = [graph(lambda r=r: r["f"](nodbg)) for r in runs] + [gfix]
    ts = tg(gs, reps)
finally:
    pass
for r, t in zip(runs, ts):
    s = f"{r['spec']} G={r['G']} err={r['err']:.1e} exact={r['exact']} nan={r['nan']} t={t - ts[-1]:.2f}"
    if 'tl' in r:
        def col(v):
            v = v[(v > -1e3) & (v < 1e3)]
            return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}" if v.numel() else "-"
        s += " | " + " | ".join(f"{k} {col(v)}" for k, v in r['tl'].items()) + " | " + r['sm']
    print(s, flush=True)
