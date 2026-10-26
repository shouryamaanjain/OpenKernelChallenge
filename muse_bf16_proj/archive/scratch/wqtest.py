# wq (compressed RS-wgmma GEMM) correctness + cold-L2 graph timing vs cuBLAS + per-CTA timelines.
# usage: python3 wqtest.py layer:m:NT:NWG:CL:WS:XS ...
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, '/work/muse_bf16_proj/scratch')
from plan_wq import plan_wq
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v40.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline(os.environ.get("WQNAME", "wqt1"),
                  cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);\nint64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);",
                  cuda_sources=os.environ.get("WQPRE", "").replace("\\n", "\n") + open(os.environ.get("WQSRC", '/work/muse_bf16_proj/src/wq.cu')).read(), functions=["wq_run", "wq_maxclusters"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"] + os.environ.get("WQFLAGS", "").split(), extra_ldflags=["-lcuda"], verbose=False)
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
LOCKALL = os.environ.get("WQLOCKALL") == "1"   # hold the GPU lock for the whole batch (a few seconds per spec)
if LOCKALL:
    _lk = open('/work/.gpu.lock', 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)
for spec_ in sys.argv[1:]:
    parts = spec_.split(':')
    kq = int(parts[9]) if len(parts) > 9 else 1
    layer, m, NT, NWG, CL, WS, XS = parts[:7]; m, NT, NWG, CL, WS, XS = int(m), int(NT), int(NWG), int(CL), int(WS), int(XS)
    abl = int(parts[7]) if len(parts) > 7 else 0
    dp = int(parts[8]) if len(parts) > 8 else 2
    kq = int(parts[9]) if len(parts) > 9 else 1
    so = int(parts[10]) if len(parts) > 10 else 0
    xpf = int(parts[11]) if len(parts) > 11 else 0
    dk = dp >= 160; dks0 = int(parts[12]) if len(parts) > 12 else 0; dp = dp % 160
    abl = abl | ((dp % 20) << 16) | (kq << 20) | (so << 24) | (((dp // 20) % 2) << 25) | (((dp // 40) % 2) << 26) | ((dp // 80) << 27) | (xpf << 28) | (int(dk) << 32) | (dks0 << 33)   # dp >= 20: per-warp cp.async W (WC); >= 40: x multicast; >= 80: aliased receive buffer; >= 160: dynamic K
    w = W[layer]
    if layer == 'unpooler' and m <= 8: w = w[:1024]
    n, K = w.shape
    if layer not in cache: cache[layer] = sub.compress_nat(w.contiguous())
    cn = cache[layer]
    S, KB = cn["S"], cn["KB"]
    un = sub.wg_units(cn["units"], NWG)
    if so:   # stream order: [step j][row group * CL + rank] (k-block kb0(rank) + j of that row group; padded)
        RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.view(RG, KB, WB)
        KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
        st = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
        for kp in range(CL):
            kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
            st[:kb1 - kb0, kp::CL] = u3[:, kb0:kb1].permute(1, 0, 2)
        un = st.contiguous()
    esc = plan_wq(S, KB, NWG, 1 if dk else CL, cn["rows"], cn["cols"], cn["hb"], sub.nat_lane_elem, kq).cuda()   # DK: whole-K records
    torch.manual_seed(0)
    x = torch.randn((m, K), device='cuda').to(torch.bfloat16)
    x[::8] = 0; x[::8, 3] = 2.0   # probe rows: a weight column, must be exact
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc, un]
    f = lambda d: ext.wq_run(un, x, o, esc, KB, cn["base"], NT, NWG, CL, WS, XS, d, abl)
    f(nodbg); torch.cuda.synchronize()
    refo = x.double() @ w.double().t()
    err = float((o.double() - refo).norm() / refo.norm())
    probe = float((o[::8].double() - refo[::8]).abs().max())
    G = (n // (64 * NWG)) * CL * ((m + NT - 1) // NT)
    with (open('/dev/null', 'w') if LOCKALL else open('/work/.gpu.lock', 'w')) as lk:
        if not LOCKALL: fcntl.flock(lk, fcntl.LOCK_EX)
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
    mc = ext.wq_maxclusters(NT, NWG, CL, WS, XS)
    print(f"{layer} m={m} wq{(NT, NWG, CL, WS, XS)} abl={abl & 0xFFFF} dp={(abl >> 16) & 15} kq={(abl >> 20) & 15} so={so} dk={int(dk)}/{dks0} G={G} maxcl={mc} err={err:.1e} probe={probe:.1e} t={ts[0]-ts[2]:.2f} cublas={ts[1]-ts[2]:.2f}"
          f" | start {col(0)} | first {col(1)} | loopend {col(2)} | red {col(3)} | end {col(4)}", flush=True)
