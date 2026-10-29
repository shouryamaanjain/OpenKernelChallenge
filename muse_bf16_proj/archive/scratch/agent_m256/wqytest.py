# wqy (src/wqy_body.cu) correctness + judge-style timing on the local GPU (agent_m256; adapted from agent_m128b/wqxtest.py)
# usage (in the container): python scratch/agent_m256/wqytest.py layer:m:WS:XS:S[:ABL[:TAIL]] ...
#   TAIL = d (AT, ABL 4096): both ranks of a pair share the tail k-blocks [KB/2 - d, KB/2 + d) (m64n128, own half)
#   ABL: see src/wqy_body.cu (exact options only are checked; diagnostics are timed only)
#   env TL=1 prints per-CTA timelines (globaltimer) of every spec; env REPS (default 41), ROUNDS (default 5)
#   env NOCUBLAS=1 skips torch.mm, env LT=1 adds the pinned cuBLASLt configs of sub_v98 (src/lts.cu)
#   env WQYBODY=path uses another kernel source, env WQYFLAGS adds nvcc flags
# Exactness: (1) one-hot probe rows aimed at the escape columns (smallest |w|) must equal the bf16-rounded FP64
# reference bit for bit (max |diff| == 0), (2) judge-like inputs (reference.generate_input, normal + outliers): rel L2
# vs FP64 and the judge's per-row check, each replayed 3x.
# Timing: CUDA graph of one launch, cold L2 (a 256 MB read before every replay), alternating order, median over REPS,
# median over ROUNDS, minus a trivial-kernel graph (t = judge-like time without the graph launch overhead).
import os, sys, statistics, torch, importlib.util, fcntl, time
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m256')
import wqy_host as yh
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ROOT = '/work/muse_bf16_proj'
BODY = os.environ.get("WQYBODY", ROOT + '/src/wqy_body.cu')
DIAG = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256 | 16384 | 1048576
specs = []
for s in sys.argv[1:]:
    p = s.split(':')
    layer, m, WS, XS, S = p[0], *map(int, p[1:5])
    ABL = int(p[5]) if len(p) > 5 else 0
    SK = int(p[6]) if len(p) > 6 else 0
    ROT = int(p[7]) if len(p) > 7 else 1
    specs.append((layer, m, WS, XS, S, ABL, SK, ROT))
lst = sorted({f"X({WS}, {XS}, {S}, {ABL})" for (_, _, WS, XS, S, ABL, SK, ROT) in specs})
pre = "#define WQY_LIST(X) " + " ".join(lst) + "\n"
src = open(BODY).read()
name = "wqy_" + str(abs(hash(pre + src + os.environ.get("WQYFLAGS", ""))) % 10**10)
t0 = time.time()
ext = load_inline(name, cpp_sources="void wqy_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor rk, int64_t rot);",
                  cuda_sources=pre + src, functions=["wqy_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"] + os.environ.get("WQYFLAGS", "").split(),
                  extra_ldflags=["-lcuda"], verbose=os.environ.get("VERB") == "1")
print(f"compiled in {time.time() - t0:.0f}s", flush=True)
ltx = None
LTC = {'o': [(1, (66, 21, 1, 0, 0, 4, 35, 0, 2))],
       'pooler': [(1, (66, 18, 1, 0, 0, 0, 35, 0, 2)), (3, (66, 18, 1, 0, 0, 0, 35, 0, 2))],
       'qkv_gate': [(0, (66, 124, 1, 0, 0, 0, 35, 0, 2))],
       'unpooler': [(1, (66, 20, 1, 0, 0, 0, 35, 0, 2)), (0, (66, 20, 1, 0, 0, 5, 35, 0, 2))]}
if os.environ.get("LT"):
    ltx = load_inline("wqy_lts", cpp_sources="int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);",
                      cuda_sources=open(ROOT + '/src/lts.cu').read(), functions=["lts_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
_lk = open('/work/.gpu.lock', 'w')
if not os.environ.get('NOLOCK'):
    fcntl.flock(_lk, fcntl.LOCK_EX)   # held for all GPU work (timelines + timing); released at exit
print('gpu lock acquired', time.strftime('%H:%M:%S'), flush=True)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')   # 256 MB: cold L2 before every replay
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
    """candcheck rows: one-hot at the columns of the smallest |w| (escapes) and random columns, powers of two."""
    w = W[layer]; K = w.shape[1]
    a = w.float().abs()
    cols = (torch.argsort(a.flatten())[:4 * m] % K).tolist()
    g = torch.Generator(device='cuda').manual_seed(7)
    x = torch.zeros((m, K), device='cuda')
    for i in range(m):
        cidx = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device='cuda'))
        x[i, cidx] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)
def tlcols(dd, k):
    v = dd[:, k]; v = v[(v > 0) & (v < 1e3)] if k else v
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
        # SM clock over the loop (thread 0): clock64 delta / globaltimer delta (GHz); loop clocks
        d[:, 8] = (raw[:, 9] - raw[:, 8]) / (raw[:, 2] - raw[:, 1]).clamp(min=1)
        d[:, 9] = raw[:, 9] - raw[:, 8]
        runs.append(d)
    return torch.stack(runs).nanmedian(dim=0).values
def arrivals(dd, base, n):
    """median over CTAs of the chunk arrival times (us) at a few chunk indices + the median per-chunk slope"""
    a = dd[:, base:base + n]
    med = a.nanmedian(dim=0).values
    idx = [c for c in (0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 15, 20, 24, 28, 31) if c < n]
    sl = float(((med[n - 1] - med[min(4, n - 1)]) / max(1, n - 1 - min(4, n - 1))))
    return " ".join(f"c{c}:{float(med[c]):.2f}" for c in idx) + f" | slope {sl * 1e3:.0f} ns/chunk"
keep, gs, names, tls = [], [], [], []
for (layer, m, WS, XS, S, ABL, SK, ROT) in specs:
    w = W[layer]; n, K = w.shape
    cn = comp(layer); KB = cn["KB"]; RT = n // 128
    ranks, orders = yh.wqy_orders(KB, S, RT, SK, ROT)
    key = ("y", layer, tuple(ranks), ROT)
    if key not in cache:
        if ("un", layer) not in cache: cache[("un", layer)] = sub.wg_units(cn["units"], 2)
        un = cache[("un", layer)]
        cache[key] = (yh.wqy_stream2(un, orders), yh.plan_wqy2(cn["S"], KB, orders, cn["rows"], cn["cols"], cn["hb"]).cuda(),
                      torch.tensor(ranks, dtype=torch.int64))
        if ROT == 1:   # self-check: per-(row tile, rank) builders == per-rank builders without rotation
            assert torch.equal(cache[key][0], yh.wqy_stream(un, ranks)), "wqy_stream2 != wqy_stream"
            assert torch.equal(cache[key][1].cpu(), yh.plan_wqy(cn["S"], KB, ranks, cn["rows"], cn["cols"], cn["hb"])), "plan_wqy2 != plan_wqy"
    ust, esc, kbs = cache[key]
    G = RT * S
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    run = (lambda x, o, dbg=nodbg, ust=ust, esc=esc, KB=KB, base=cn["base"], WS=WS, XS=XS, S=S, ABL=ABL, kbs=kbs, ROT=ROT:
           ext.wqy_run(ust, x, o, esc, KB, base, WS, XS, S, dbg, ABL, kbs, ROT))
    tag = f"wqy {layer} m={m} (WS{WS},XS{XS},S{S}) abl={ABL} tail={SK} rot={ROT}"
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
    keep += [ust, esc, o, x]
    if os.environ.get("TL"):
        DW = 160 if ABL & 1048576 else 32
        dd = timeline(run, G, x, o, DW)
        nsm = len(set(int(s) for s in dd[:, 5].tolist()))
        if os.environ.get("DUMPTL"):
            torch.save({"tag": tag, "dd": dd}, os.environ["DUMPTL"] + f".{len(tls)}.pt")
        tls.append(f"TL {tag}: SMs {nsm} | first {tlcols(dd, 1)} | tail {tlcols(dd, 10)} | loopend {tlcols(dd, 2)} wg1 {tlcols(dd, 7)} | sent {tlcols(dd, 3)} | recvd {tlcols(dd, 4)} | end {tlcols(dd, 6)}")
        tls.append(f"CLK {tag}: SM clock over the loop min/med/max {float(dd[:, 8].min()):.3f}/{float(dd[:, 8].median()):.3f}/{float(dd[:, 8].max()):.3f} GHz; loop clk med {float(dd[:, 9].median()):.0f} max {float(dd[:, 9].max()):.0f}")
        if "WQY_ECLK" in os.environ.get("WQYFLAGS", ""):
            nm_ = ["clwait", "sends", "recvwait", "adds", "tile+bar", "store"]
            tls.append(f"ECLK {tag}: epilogue clk (thread 0, median CTA): " + " | ".join(f"{a} {float(dd[:, 16 + i].median()):.0f}" for i, a in enumerate(nm_)) + f" | total {float(dd[:, 16:22].sum(dim=1).median()):.0f} (max CTA {float(dd[:, 16:22].sum(dim=1).max()):.0f})")
        if ABL & 1048576:
            nch = (KB // S) // (2 if ABL & 262144 else 1)
            tls.append(f"ARR-W {tag}: " + arrivals(dd, 32, min(nch, 64)))
            tls.append(f"ARR-x {tag}: " + arrivals(dd, 96, min(nch, 64)))
    gs.append(graph(lambda run=run, x=x, o=o: run(x, o))); names.append(tag + msg)
for (layer, m) in sorted({(sp[0], sp[1]) for sp in specs}):
    w = W[layer]; x = ref.generate_input(m, layer, seed=3)["x"]
    if not os.environ.get("NOCUBLAS"):
        ob = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); keep += [x, ob]
        gs.append(graph(lambda x=x, w=w, ob=ob: torch.mm(x, w.t(), out=ob))); names.append(f"cuBLAS {layer} m={m}")
    if ltx is not None and m == 256:
        lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device='cuda'); keep.append(lt_ws)
        for lay, cfg in LTC[layer]:
            wl = w.t().contiguous() if lay & 1 else w
            ob = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda')
            ct = torch.tensor(list(cfg) + [32 << 20], dtype=torch.int64)
            keep += [wl, ob, ct]
            f = (lambda x=x, wl=wl, ob=ob, ct=ct, lay=lay, lw=lt_ws: ltx.lts_run(x, wl, ob, ct, lw, lay))
            f(); torch.cuda.synchronize()
            r64 = x.double() @ w.double().t()
            err = float((ob.double() - r64).norm() / r64.norm())
            gs.append(graph(f)); names.append(f"lt {layer} m={m} L{lay} {cfg} relL2={err:.1e}")
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
if os.environ.get("NOTIME"):
    for line in tls: print(line, flush=True)
    for nm in names: print("  -   ", nm, flush=True)
    sys.exit(0)
REPS, ROUNDS = int(os.environ.get("REPS", 41)), int(os.environ.get("ROUNDS", 5))
tg(gs + [gfix], 3)
res = [tg(gs + [gfix], REPS) for _ in range(ROUNDS)]
for line in tls: print(line, flush=True)
for i, nm in enumerate(names):
    v = [r[i] - r[-1] for r in res]
    print(f"{statistics.median(v):7.2f} us [{min(v):6.2f}..{max(v):6.2f}]  {nm}", flush=True)
print(f"(gfix {statistics.median(r[-1] for r in res):.2f} us)")
