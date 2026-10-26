# wr (compressed RS-wgmma, weights global -> registers) correctness + cold-L2 graph timing vs cuBLAS + per-CTA timelines.
# usage: python3 wrtest.py layer:m:NT:NWG:CL:XS:D[:DP[:abl]] ...
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, '/work/muse_bf16_proj/scratch')
from plan_wq import plan_wq
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v40.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline(os.environ.get("WRNAME", "wrt1"),
                  cpp_sources="void wr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t XS, int64_t D, int64_t DP, torch::Tensor dbg, int64_t abl);",
                  cuda_sources=os.environ.get("WRPRE", "").replace("\\n", "\n") + open(os.environ.get("WRSRC", '/work/muse_bf16_proj/src/wr.cu')).read(), functions=["wr_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-Xptxas=-v"] + os.environ.get("WRFLAGS", "").split(), extra_ldflags=["-lcuda"], verbose=os.environ.get("WRVERB") == "1")
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
dbg = torch.zeros(8 * 4096, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=31):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep = []
cache = {}
for spec_ in sys.argv[1:]:
    parts = spec_.split(':')
    layer = parts[0]
    m, NT, NWG, CL, XS, D = (int(v) for v in parts[1:7])
    DP = int(parts[7]) if len(parts) > 7 else 2
    abl = int(parts[8]) if len(parts) > 8 else 0
    w = W[layer]
    if layer == 'unpooler' and m <= 8: w = w[:1024]
    n, K = w.shape
    if layer not in cache: cache[layer] = sub.compress_nat(w.contiguous())
    cn = cache[layer]
    S, KB = cn["S"], cn["KB"]
    un = sub.wg_units(cn["units"], NWG)
    esc = plan_wq(S, KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], sub.nat_lane_elem, 1).cuda()
    torch.manual_seed(0)
    x = torch.randn((m, K), device='cuda').to(torch.bfloat16)
    x[::8] = 0; x[::8, 3] = 2.0   # probe rows: a weight column, must be exact
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc, un]
    f = lambda d: ext.wr_run(un, x, o, esc, KB, cn["base"], NT, NWG, CL, XS, D, DP, d, abl)
    f(nodbg); torch.cuda.synchronize()
    refo = x.double() @ w.double().t()
    err = float((o.double() - refo).norm() / refo.norm())
    probe = float((o[::8].double() - refo[::8]).abs().max())
    G = (n // (64 * NWG)) * CL * ((m + NT - 1) // NT)
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        runs = []
        for rep in range(7):
            dbg.zero_(); FL.sum(); torch.cuda.synchronize()
            f(dbg); torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G, :8].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        ob = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(ob)
        ts = tg([graph(lambda: f(nodbg)), graph(lambda: torch.mm(x, w.t(), out=ob)), gfix])
    def col(k):
        v = d[:, k]; v = v[(v > -1e3) & (v < 1e3)]
        if v.numel() == 0: return "-"
        return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
    print(f"{layer} m={m} wr{(NT, NWG, CL, XS, D, DP)} abl={abl} G={G} err={err:.1e} probe={probe:.1e} t={ts[0]-ts[2]:.2f} cublas={ts[1]-ts[2]:.2f}"
          f" | first {col(1)} | loopend {col(2)} | red {col(3)} | end {col(4)}", flush=True)
