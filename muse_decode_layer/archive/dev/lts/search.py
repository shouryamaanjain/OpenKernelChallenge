"""cuBLASLt config search (adapted from muse_bf16_proj/scratch/ltsearch.py) for the layer's T = 128 / 256 GEMMs.
usage: python search.py name:T[,name:T...]   names: qkv (bf16 out), o / pr / unp (fp32 out), ob / unpb (bf16 out)"""
import os, sys, time, statistics, torch
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
CPP = """torch::Tensor lts_enum(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t clusters, int64_t odt);
torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs, int64_t odt);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
int64_t lts_version();"""
ext = load_inline("lts_search_layer", cpp_sources=CPP, cuda_sources=open('/work/muse_decode_layer/dev/lts/lts.cu').read(),
                  functions=["lts_enum", "lts_expand", "lts_run", "lts_version"], extra_cuda_cflags=["-O3"],
                  extra_ldflags=["-lcublasLt"], verbose=False)
import fcntl
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
dev = torch.device('cuda')
W = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
router = W["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
MATS = {"qkv": (W["qkv_gate"].contiguous(), 0), "o": (W["o"].contiguous(), 1), "ob": (W["o"].contiguous(), 0),
        "pr": (torch.cat([W["pooler"], hi, lo], 0).contiguous(), 1), "unp": (W["unpooler"].contiguous(), 1),
        "unpb": (W["unpooler"].contiguous(), 0)}
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
WS = 32 << 20
ws = torch.empty(WS, dtype=torch.uint8, device=dev)
print("cublasLt version", ext.lts_version(), flush=True)

def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g

def tg(gs, reps=15):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

def eager_times(fns, reps=3):
    ev = [[] for _ in fns]
    for r in range(reps):
        for i, f in enumerate(fns):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); f(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

z = torch.zeros(1, device=dev); gfix = graph(lambda: z.add_(1))
budget = float(os.environ.get("BUDGET", "1e9"))
t_start = time.time()
shapes = [s.split(':') for s in sys.argv[1].split(',')]
layouts = [int(v) for v in os.environ.get("LAYOUTS", "0,1,2,3").split(',')]
keep = []
for name, m in shapes:
    m = int(m)
    if time.time() - t_start > budget: print("budget exhausted"); break
    w, odt = MATS[name]; n, k = w.shape
    odtype = torch.float32 if odt else torch.bfloat16
    wt = w.t().contiguous()
    x = torch.randn((m, k), device=dev).to(torch.bfloat16)
    refo = (x.double() @ w.double().t())
    ob = torch.empty((m, n), dtype=odtype, device=dev)
    gcub = graph(lambda: torch.mm(x, w.t(), out=ob) if odt == 0 else torch.mm(x, w.t(), out_dtype=torch.float32, out=ob))
    keep += [wt, x, ob]
    res = []
    t0 = time.time()
    for L in layouts:
        cands = ext.lts_enum(m, n, k, L, WS, 1, odt)
        o = torch.empty((m, n), dtype=odtype, device=dev); keep.append(o)
        wl = wt if L & 1 else w
        fns = [(lambda c=c, o=o, wl=wl, L=L: ext.lts_run(x, wl, o, c, ws, L)) for c in cands]
        ok = []
        for c, f in zip(cands, fns):
            try:
                if f() == 0: ok.append((c, f))
            except Exception:
                pass
        torch.cuda.synchronize()
        ts = eager_times([f for _, f in ok])
        best = sorted(zip(ts, range(len(ok))))[:6]
        if not best:
            print(f"  {name} m={m} layout {L}: {len(cands)} configs, none ran", flush=True); continue
        exp = ext.lts_expand(m, n, k, L, WS, torch.stack([ok[i][0] for _, i in best]), odt)
        efns = [(lambda c=c, o=o, wl=wl, L=L: ext.lts_run(x, wl, o, c, ws, L)) for c in exp]
        eok = []
        for c, f in zip(exp, efns):
            try:
                if f() == 0: eok.append((c, f))
            except Exception:
                pass
        torch.cuda.synchronize()
        ets = eager_times([f for _, f in eok])
        for t, (c, f) in zip(ts, ok): res.append((t, L, c))
        for t, (c, f) in zip(ets, eok): res.append((t, L, c))
        print(f"  {name} m={m} layout {L}: {len(cands)} configs, {len(ok)} ran, {len(eok)} expanded; best eager {min(ts + ets) if ts else -1:.2f}", flush=True)
    res.sort(key=lambda r: r[0])
    top = res[:12]
    gs, outs = [], []
    for t, L, c in top:
        o = torch.empty((m, n), dtype=odtype, device=dev); outs.append(o)
        wl = wt if L & 1 else w
        gs.append(graph(lambda c=c, o=o, wl=wl, L=L: ext.lts_run(x, wl, o, c, ws, L)))
    keep += outs
    tt = tg(gs + [gcub, gfix])
    fix = tt[-1]
    print(f"{name} m={m}: cuBLAS {tt[-2] - fix:.2f} us (graph - fixed); search {time.time() - t0:.0f}s", flush=True)
    order = sorted(range(len(top)), key=lambda i: tt[i])
    for i in order[:5]:
        t, L, c = top[i]
        err = float((outs[i].double() - refo).norm() / refo.norm())
        print(f"   {tt[i] - fix:6.2f} us  layout {L}  cfg {c.tolist()}  err {err:.1e}", flush=True)
