# wqq (src/wqq_body.cu) correctness + judge-style timing on the local GPU (agent_m256)
# usage (in the container): python scratch/agent_m256/wqqtest.py layer:m:WS:XS:NT:S[:ABL] ... [dg:layer:m:MT:NC:CL:STG ...]
#   ABL: see src/wqq_body.cu (exact unless a diagnostic bit is set); env TL=1 per-CTA timelines; REPS / ROUNDS;
#   NOCUBLAS=1 skips torch.mm; WQQFLAGS extra nvcc flags (e.g. -DWQQ_ECLK)
# Exactness: one-hot probe rows at the escape columns must equal the bf16-rounded FP64 reference bit for bit; judge-like
# inputs (normal + outliers) pass reference.check_implementation; 3 replays each (the split-K counters / epochs advance).
import os, sys, statistics, torch, importlib.util, fcntl, time
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m256')
import wqy_host as yh
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ROOT = '/work/muse_bf16_proj'
DIAG = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256
specs, dgs = [], []
for s in sys.argv[1:]:
    p = s.split(':')
    if p[0] == "dg":
        dgs.append((p[1], int(p[2]), *map(int, p[3:7])))
        continue
    layer, m, WS, XS, NT, S = p[0], *map(int, p[1:6])
    ABL = int(p[6]) if len(p) > 6 else 0
    specs.append((layer, m, WS, XS, NT, S, ABL))
lst = sorted({f"X({WS}, {XS}, {NT}, {ABL})" for (_, _, WS, XS, NT, S, ABL) in specs})
pre = "#define WQQ_LIST(X) " + " ".join(lst) + "\n"
src = open(ROOT + '/src/wqq_body.cu').read()
name = "wqq_" + str(abs(hash(pre + src + os.environ.get("WQQFLAGS", ""))) % 10**10)
t0 = time.time()
ext = load_inline(name, cpp_sources="void wqq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t NT, torch::Tensor dbg, int64_t abl, torch::Tensor rk, torch::Tensor stg, torch::Tensor cnt, torch::Tensor tick);",
                  cuda_sources=pre + src, functions=["wqq_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"] + os.environ.get("WQQFLAGS", "").split(),
                  extra_ldflags=["-lcuda"], verbose=os.environ.get("VERB") == "1")
dgx = None
if dgs:
    dgx = load_inline("wqq_dg", cpp_sources="void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);",
                      cuda_sources=open(ROOT + '/src/dg.cu').read(), functions=["dg_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
print(f"compiled in {time.time() - t0:.0f}s", flush=True)
_lk = open('/work/.gpu.lock', 'w')
if not os.environ.get('NOLOCK'):
    fcntl.flock(_lk, fcntl.LOCK_EX)
print('gpu lock acquired', time.strftime('%H:%M:%S'), flush=True)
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
def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
cache = {}
def comp(layer):
    if layer not in cache: cache[layer] = sub.compress_nat(W[layer].contiguous())
    return cache[layer]
def probe_x(layer, m):
    w = W[layer]; K = w.shape[1]
    cols = (torch.argsort(w.float().abs().flatten())[:4 * m] % K).tolist()
    g = torch.Generator(device='cuda').manual_seed(7)
    x = torch.zeros((m, K), device='cuda')
    for i in range(m):
        cidx = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device='cuda'))
        x[i, cidx] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)
def tlcols(dd, k):
    v = dd[:, k]; v = v[(v > 0) & (v < 1e3)]
    return "-" if v.numel() == 0 else f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
def timeline(run, G, x, o, DW=32):
    dbg = torch.zeros(G * DW, dtype=torch.int64, device='cuda')
    runs = []
    for r in range(7):
        dbg.zero_(); FL.sum(); torch.cuda.synchronize()
        run(x, o, dbg); torch.cuda.synchronize()
        raw = dbg.view(G, DW).cpu().double()
        d = raw.clone(); t0_ = d[:, 0].min()
        d = torch.where(raw > 0, (d - t0_) / 1e3, torch.full_like(d, float('nan')))
        d[:, 5] = raw[:, 5]; d[:, 16:22] = raw[:, 16:22]
        d[:, 8] = (raw[:, 9] - raw[:, 8]) / (raw[:, 2] - raw[:, 1]).clamp(min=1)
        d[:, 9] = raw[:, 9] - raw[:, 8]
        runs.append(d)
    return torch.stack(runs).nanmedian(dim=0).values
keep, gs, names, tls = [], [], [], []
for (layer, m, WS, XS, NT, S, ABL) in specs:
    w = W[layer]; n, K = w.shape
    cn = comp(layer); KB = cn["KB"]; RT = n // 128
    ranks, orders = yh.wqq_orders(KB, S, RT)
    key = ("q", layer, S)
    if key not in cache:
        if ("un", layer) not in cache: cache[("un", layer)] = sub.wg_units(cn["units"], 2)
        un = cache[("un", layer)]
        cache[key] = (yh.wqy_stream2(un, orders), yh.plan_wqy2(cn["S"], KB, orders, cn["rows"], cn["cols"], cn["hb"]).cuda(),
                      torch.tensor(ranks, dtype=torch.int64))
    ust, esc, rk = cache[key]
    G = RT * S
    stg = torch.zeros(RT * S * (NT // 8) * 256 * 8, dtype=torch.float32, device='cuda')
    cnt = torch.zeros(RT, dtype=torch.int32, device='cuda')
    tick = torch.zeros(G, dtype=torch.int32, device='cuda')
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    run = (lambda x, o, dbg=nodbg, ust=ust, esc=esc, KB=KB, base=cn["base"], WS=WS, XS=XS, NT=NT, ABL=ABL, rk=rk, stg=stg, cnt=cnt, tick=tick:
           ext.wqq_run(ust, x, o, esc, KB, base, WS, XS, NT, dbg, ABL, rk, stg, cnt, tick))
    tag = f"wqq {layer} m={m} (WS{WS},XS{XS},NT{NT},S{S}) abl={ABL}"
    msg = ""
    if not (ABL & DIAG):
        xp = probe_x(layer, m)
        rp = (xp.double() @ w.double().t()).to(torch.bfloat16)
        worst = 0.0
        for rep in range(3):
            o.fill_(float('nan')); run(xp, o); torch.cuda.synchronize()
            worst = max(worst, float((o.double() - rp.double()).abs().nan_to_num(1e30).max()))
        errs = []
        for dist in ("normal", "outliers"):
            d = ref.generate_input(m, layer, seed=11 if dist == "normal" else 13, dist=dist)
            for rep in range(3):
                o.fill_(float('nan')); run(d["x"], o); torch.cuda.synchronize()
                ok, cm = ref.check_implementation(d, o, W)
                r64 = d["x"].double() @ w.double().t()
                errs.append(float((o.double() - r64).norm() / r64.norm()))
                if not ok: msg += f" CHECK-FAIL({dist}: {cm[:80]})"
        msg += f" probe|diff|max={worst:.1e} relL2={max(errs):.2e}" + ("" if worst == 0 else " PROBE-MISMATCH")
    x = ref.generate_input(m, layer, seed=3)["x"]
    run(x, o); torch.cuda.synchronize()
    keep += [ust, esc, o, x, stg, cnt, tick]
    if os.environ.get("TL"):
        dd = timeline(run, G, x, o)
        nsm = len(set(int(s) for s in dd[:, 5].tolist()))
        tls.append(f"TL {tag}: SMs {nsm} | first {tlcols(dd, 1)} | loopend {tlcols(dd, 2)} wg1 {tlcols(dd, 7)} | staged {tlcols(dd, 3)} | synced {tlcols(dd, 4)} | end {tlcols(dd, 6)}")
        tls.append(f"CLK {tag}: SM clock {float(dd[:, 8].median()):.3f} GHz; loop clk med {float(dd[:, 9].median()):.0f} max {float(dd[:, 9].max()):.0f}")
        if "WQQ_ECLK" in os.environ.get("WQQFLAGS", ""):
            nm_ = ["stores", "sync", "loads+adds", "tile", "store"]
            tls.append(f"ECLK {tag}: " + " | ".join(f"{a} {float(dd[:, 16 + i].median()):.0f}" for i, a in enumerate(nm_)) + f" | total {float(dd[:, 16:21].sum(dim=1).median()):.0f} (max CTA {float(dd[:, 16:21].sum(dim=1).max()):.0f})")
    gs.append(graph(lambda run=run, x=x, o=o: run(x, o))); names.append(tag + msg)
for (layer, m, MT, NC, CL, STG) in dgs:
    w = W[layer]; x = ref.generate_input(m, layer, seed=3)["x"]
    ob = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); keep += [x, ob]
    f = (lambda x=x, w=w, ob=ob, MT=MT, NC=NC, CL=CL, STG=STG: dgx.dg_run(w, x, ob, MT, NC, CL, STG, nodbg))
    f(); torch.cuda.synchronize()
    r64 = x.double() @ w.double().t()
    err = float((ob.double() - r64).norm() / r64.norm())
    gs.append(graph(f)); names.append(f"dg {layer} m={m} ({MT},{NC},{CL},{STG}) relL2={err:.1e}")
if not os.environ.get("NOCUBLAS"):
    for (layer, m) in sorted({(sp[0], sp[1]) for sp in specs}):
        w = W[layer]; x = ref.generate_input(m, layer, seed=3)["x"]
        ob = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); keep += [x, ob]
        gs.append(graph(lambda x=x, w=w, ob=ob: torch.mm(x, w.t(), out=ob))); names.append(f"cuBLAS {layer} m={m}")
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
REPS, ROUNDS = int(os.environ.get("REPS", 41)), int(os.environ.get("ROUNDS", 5))
tg(gs + [gfix], 3)
res = [tg(gs + [gfix], REPS) for _ in range(ROUNDS)]
for line in tls: print(line, flush=True)
for i, nm in enumerate(names):
    v = [r[i] - r[-1] for r in res]
    print(f"{statistics.median(v):7.2f} us [{min(v):6.2f}..{max(v):6.2f}]  {nm}", flush=True)
print(f"(gfix {statistics.median(r[-1] for r in res):.2f} us)")
