"""Split-K cuBLASLt candidates for the layer's T = 128 / 256 GEMMs (the in-prepare tuner on the judge's H200 picks among
them; the H100 search never kept split-K configs because the H100 runs these GEMMs near its DRAM bound, while the H200's
72-CTA pooler at T = 128 is per-SM L2-bandwidth bound). Enumerates base configs (lts_enum), expands the best 12 per layout
with split-K / swizzle / custom options (lts_expand), keeps split-K > 1 configs that run and are numerically exact,
graph-times them (cold L2) and prints the best per shape.
usage (container): python dev/lts/splitk_cands.py pr:128,unp:128,pr:256,unp:256"""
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
keep = []
for spec in sys.argv[1].split(','):
    name, m = spec.split(':'); m = int(m)
    w, odt = MATS[name]; n, k = w.shape
    odtype = torch.float32 if odt else torch.bfloat16
    wt = w.t().contiguous()
    x = torch.randn((m, k), device=dev).to(torch.bfloat16)
    refo = (x.double() @ w.double().t())
    ob = torch.empty((m, n), dtype=odtype, device=dev)
    gcub = graph(lambda: torch.mm(x, w.t(), out=ob) if odt == 0 else torch.mm(x, w.t(), out_dtype=torch.float32, out=ob))
    keep += [wt, x, ob]
    sk = []
    t0 = time.time()
    for L in (0, 1, 2, 3):
        cands = ext.lts_enum(m, n, k, L, WS, 1, odt)
        o = torch.empty((m, n), dtype=odtype, device=dev); keep.append(o)
        wl = wt if L & 1 else w
        ok = []
        for c in cands:
            try:
                if ext.lts_run(x, wl, o, c, ws, L) == 0: ok.append(c)
            except Exception:
                pass
        torch.cuda.synchronize()
        ts = eager_times([(lambda c=c: ext.lts_run(x, wl, o, c, ws, L)) for c in ok])
        best = [ok[i] for _, i in sorted(zip(ts, range(len(ok))))[:12]]
        if not best:
            continue
        exp = ext.lts_expand(m, n, k, L, WS, torch.stack(best), odt)
        for c in exp:
            if int(c[2]) <= 1:
                continue
            try:
                if ext.lts_run(x, wl, o, c, ws, L) != 0: continue
                torch.cuda.synchronize()
                err = float((o.double() - refo).norm() / refo.norm())
                if err < (1e-2 if odt == 0 else 1e-4): sk.append((L, c, err))
            except Exception:
                pass
    # graph-time every valid split-K config (and cuBLAS) in one alternating batch
    gs, outs = [], []
    for L, c, err in sk:
        o = torch.empty((m, n), dtype=odtype, device=dev); outs.append(o)
        wl = wt if L & 1 else w
        gs.append(graph(lambda c=c, o=o, wl=wl, L=L: ext.lts_run(x, wl, o, c, ws, L)))
    keep += outs
    tt = tg(gs + [gcub, gfix], reps=11)
    fix = tt[-1]
    print(f"{name} m={m}: cuBLAS {tt[-2] - fix:.2f} us; {len(sk)} split-K configs ({time.time() - t0:.0f}s)", flush=True)
    order = sorted(range(len(sk)), key=lambda i: tt[i])
    seen_tiles = set()
    for i in order:
        L, c, err = sk[i]
        key = (L, int(c[1]), int(c[2]))
        if key in seen_tiles:
            continue
        seen_tiles.add(key)
        print(f"   {tt[i] - fix:6.2f} us  layout {L}  cfg {[int(v) for v in c.tolist()]}  err {err:.1e}", flush=True)
        if len(seen_tiles) >= 10:
            break
