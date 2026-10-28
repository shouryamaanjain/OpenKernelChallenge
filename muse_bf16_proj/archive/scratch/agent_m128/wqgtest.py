# wqg (src/wqg_body.cu) correctness + judge-style timing on the local GPU.
# usage (in the container): python scratch/agent_m128/wqgtest.py layer:m:WS:XS:CL:S[:ABL[:SKEW]] ...
#   ABL: diagnostics 1 no wgmma, 2 no x data, 4 fake decode, 8 no W data, 16 no K-split reduction; options (exact)
#   64 early x wait, 128 split commit; SKEW: k-blocks moved from writer ranks to owner ranks (uneven K split)
#   env WQ="layer:m:NT:NWG:CL:WS:XS:DP:KQ[:ABL];..." also times wq configs (src/wq.cu, SO=1) for comparison
#   env TL=1 prints per-CTA timelines (globaltimer) of every wqg spec; env REPS (default 41), ROUNDS (default 5)
# Exactness: (1) one-hot probe rows aimed at the escape columns (smallest |w|) must equal the bf16-rounded FP64
# reference bit for bit (max |diff| == 0), (2) judge-like inputs (reference.generate_input, normal + outliers): rel L2
# vs FP64 and per-row check, each replayed 3x (counters / staging reuse across calls).
# Timing: CUDA graph of one launch, cold L2 (a 256 MB read before every replay), alternating order, median over REPS,
# median over ROUNDS, minus a trivial-kernel graph (t = judge-like time without the ~1.2 us launch overhead).
import os, sys, statistics, torch, importlib.util, fcntl, time
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128')
import wqg_host as wh
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ROOT = '/work/muse_bf16_proj'
specs = []
for s in sys.argv[1:]:
    p = s.split(':')
    layer, m, WS, XS, CL, S = p[0], *map(int, p[1:6])
    ABL = int(p[6]) if len(p) > 6 else 0
    SK = int(p[7]) if len(p) > 7 else 0
    specs.append((layer, m, WS, XS, CL, S, ABL, SK))
lst = sorted({f"X(2, {WS}, {XS}, {CL}, {S}, {ABL})" for (_, _, WS, XS, CL, S, ABL, SK) in specs})
pre = "#define WQG_LIST(X) " + " ".join(lst) + "\n"
name = "wqg_" + str(abs(hash(pre + open(ROOT + '/src/wqg_body.cu').read() + os.environ.get("WQGFLAGS", ""))) % 10**10)
t0 = time.time()
ext = load_inline(name, cpp_sources="void wqg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor stg, torch::Tensor sync, int64_t KB, int64_t base, int64_t KQ, int64_t WS, int64_t XS, int64_t CL, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);",
                  cuda_sources=pre + open(ROOT + '/src/wqg_body.cu').read(), functions=["wqg_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-Xptxas=-v"] + os.environ.get("WQGFLAGS", "").split(),
                  extra_ldflags=["-lcuda"], verbose=os.environ.get("VERB") == "1")
print(f"compiled in {time.time() - t0:.0f}s", flush=True)
wqspecs = [s for s in os.environ.get("WQ", "").split(';') if s]
wqext = None
if wqspecs:
    wl, wa = set(), set()
    for s in wqspecs:
        p = list(map(int, s.split(':')[1:]))
        NT, NWG, CL, WS, XS, DP, KQ = p[1:8]
        ab = p[8] if len(p) > 8 else 0
        (wa if ab else wl).add(f"X({NT}, {NWG}, {CL}, {WS}, {XS}, {ab}, {DP}, {KQ})" if ab else f"X({NT}, {NWG}, {CL}, {WS}, {XS}, {DP}, {KQ})")
    wpre = "#define WQ_LIST(X) " + (" ".join(sorted(wl)) if wl else "X(32, 1, 2, 4, 4, 2, 1)") + "\n"
    if wa: wpre += "#define WQ_ABL\n#define WQ_ABL_LIST(X) " + " ".join(sorted(wa)) + "\n"
    wqext = load_inline("wqcmp_" + str(abs(hash(wpre)) % 10**8), cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                        cuda_sources=wpre + open(ROOT + '/src/wq.cu').read(), functions=["wq_run"],
                        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"], extra_ldflags=["-lcuda"], verbose=False)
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
keep, gs, names, tls = [], [], [], []
for (layer, m, WS, XS, CL, S, ABL, SK) in specs:
    w = W[layer]; n, K = w.shape
    cn = comp(layer); KB = cn["KB"]; RT = n // 128
    starts = wh.wqg_starts(KB, S, CL, SK)
    GW = 1 << ((ABL >> 13) & 3)
    key = (layer, tuple(starts), GW, bool(ABL & 65536))
    if key not in cache:
        un = sub.wg_units(cn["units"], 2)
        cache[key] = (wh.wqg_stream(un, starts, GW), wh.plan_wqg(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"], KQ=1 if ABL & 65536 else 2).cuda(),
                      torch.tensor(starts, dtype=torch.int64))
    ust, esc, kbs = cache[key]
    G = RT * S
    NWR = wh.nwr(S, CL)
    stg = torch.empty(max(1, RT * NWR * 8 * 2048), dtype=torch.float32, device='cuda')
    sync = torch.zeros(G + RT * 8 * 32, dtype=torch.int32, device='cuda')
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    run = (lambda x, o, dbg=nodbg, ust=ust, esc=esc, stg=stg, sync=sync, KB=KB, base=cn["base"], WS=WS, XS=XS, CL=CL, S=S, ABL=ABL, kbs=kbs:
           ext.wqg_run(ust, x, o, esc, stg, sync, KB, base, 2, WS, XS, CL, S, dbg, ABL, kbs))
    tag = f"wqg {layer} m={m} (WS{WS},XS{XS},CL{CL},S{S}) abl={ABL} sk={SK}"
    msg = ""
    if ABL & 31 == 0:
        # (1) bitwise probe rows at the escape columns
        xp = probe_x(layer, m)
        rp = (xp.double() @ w.double().t()).to(torch.bfloat16)
        worst = 0.0
        for rep in range(3):
            o.fill_(float('nan')); run(xp, o); torch.cuda.synchronize()
            worst = max(worst, float((o.double() - rp.double()).abs().nan_to_num(1e30).max()))
        # (2) judge-like inputs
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
    keep += [ust, esc, stg, sync, o, x]
    if os.environ.get("TL"):
        dbg = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
        runs = []
        for r in range(7):
            dbg.zero_(); FL.sum(); torch.cuda.synchronize()
            run(x, o, dbg); torch.cuda.synchronize()
            d = dbg.view(G, 16).cpu().double(); t0_ = d[:, 0].min(); d = (d - t0_) / 1e3; d[:, 5] = dbg.view(G, 16)[:, 5].cpu().double(); runs.append(d)
        dd = torch.stack(runs).median(dim=0).values
        def col(k):
            v = dd[:, k]; v = v[(v > 0) & (v < 1e3)] if k else v
            return "-" if v.numel() == 0 else f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
        nsm = len(set(int(s) for s in dd[:, 5].tolist()))
        if os.environ.get("DUMPTL"):
            torch.save({"tag": tag, "dd": dd}, os.environ["DUMPTL"] + f".{len(tls)}.pt")
        tls.append(f"TL {tag}: SMs {nsm} | first {col(1)} | loopend {col(2)} wg3 {col(10)} | clbar {col(7)} | sent {col(8)} | recvd {col(9)} | xchg {col(3)} | glob {col(4)} | end {col(6)}")
    gs.append(graph(lambda run=run, x=x, o=o: run(x, o))); names.append(tag + msg)
# wq comparison configs
for s in wqspecs:
    pp = s.split(':'); layer = pp[0]; v = list(map(int, pp[1:]))
    m, NT, NWG, CL, WS, XS, DP, KQ = v[:8]; ab = v[8] if len(v) > 8 else 0
    w = W[layer]; n, K = w.shape; cn = comp(layer); KB = cn["KB"]
    key = ("wq", layer, NWG, CL, KQ)
    if key not in cache:
        un = sub.wg_units(cn["units"], NWG)
        cache[key] = (sub.wq_stream(un, KB, CL), sub.plan_wq(cn["S"], KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], KQ).cuda())
    ust, esc = cache[key]
    x = ref.generate_input(m, layer, seed=3)["x"]
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    ad = ab | ((DP % 20) << 16) | (KQ << 20) | (1 << 24)
    f = lambda dbg=nodbg, ust=ust, esc=esc, x=x, o=o, KB=KB, base=cn["base"], NT=NT, NWG=NWG, CL=CL, WS=WS, XS=XS, ad=ad: wqext.wq_run(ust, x, o, esc, KB, base, NT, NWG, CL, WS, XS, dbg, ad)
    f(); torch.cuda.synchronize()
    if os.environ.get("TL"):
        G = (n // (64 * NWG)) * CL
        dbg = torch.zeros(G * 8, dtype=torch.int64, device='cuda')
        runs = []
        for r in range(7):
            dbg.zero_(); FL.sum(); torch.cuda.synchronize()
            f(dbg); torch.cuda.synchronize()
            d = dbg.view(G, 8).cpu().double(); t0_ = d[:, 0].min(); d = (d - t0_) / 1e3; d[:, 5] = dbg.view(G, 8)[:, 5].cpu().double(); runs.append(d)
        dd = torch.stack(runs).median(dim=0).values
        def colw(k):
            v = dd[:, k]; v = v[(v > 0) & (v < 1e3)] if k else v
            return "-" if v.numel() == 0 else f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
        nsm = len(set(int(s_) for s_ in dd[:, 5].tolist()))
        tls.append(f"TL wq {layer} m={m} ({NT},{NWG},{CL},{WS},{XS},dp{DP},kq{KQ}) abl={ab}: SMs {nsm} | start {colw(0)} | first {colw(1)} | loopend {colw(2)} | red {colw(3)} | end {colw(4)}")
    r64 = x.double() @ w.double().t()
    err = float((o.double() - r64).norm() / r64.norm())
    keep += [x, o]
    gs.append(graph(f)); names.append(f"wq  {layer} m={m} ({NT},{NWG},{CL},{WS},{XS},dp{DP},kq{KQ}) abl={ab} relL2={err:.1e}")
# cuBLAS per (layer, m)
for (layer, m) in sorted({(sp[0], sp[1]) for sp in specs} | {(s.split(':')[0], int(s.split(':')[1])) for s in wqspecs}):
    w = W[layer]; x = ref.generate_input(m, layer, seed=3)["x"]
    ob = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); keep += [x, ob]
    gs.append(graph(lambda x=x, w=w, ob=ob: torch.mm(x, w.t(), out=ob))); names.append(f"cuBLAS {layer} m={m}")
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
