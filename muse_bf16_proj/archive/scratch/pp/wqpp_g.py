# wq A/B on the local GPU: correctness + cold-L2 graph timing (judge-like: replay after an L2 flush, fixed cost removed).
# usage: python3 wqpp_g.py layer:m:NT:NWG:CL:WS:XS:DPX:KQ[:SO[:ABL[:GS]]] ...   (GS: 2^GS k-blocks per W bulk copy / slot)   (DPX = DP + 10 (UB-1) + 20 WC + 80 AL + 160 PP)
# env WQLIST: extra "X(...)" instantiations are derived from the specs automatically (ABL != 0 goes to WQ_ABL_LIST)
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v82.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
specs = []
for s in sys.argv[1:]:
    p = s.split(':')
    layer, m, NT, NWG, CL, WS, XS, DPX, KQ = p[0], *map(int, p[1:9])
    SO = int(p[9]) if len(p) > 9 else 1
    ABL = int(p[10]) if len(p) > 10 else 0
    GS = int(p[11]) if len(p) > 11 else 0
    specs.append((layer, m, NT, NWG, CL, WS, XS, DPX + 1280 * GS, KQ, SO, ABL))
lst = sorted({f"X({NT}, {NWG}, {CL}, {WS}, {XS}, {DPX}, {KQ})" for (_, _, NT, NWG, CL, WS, XS, DPX, KQ, _, ABL) in specs if ABL == 0})
abl = sorted({f"X({NT}, {NWG}, {CL}, {WS}, {XS}, {ABL}, {DPX}, {KQ})" for (_, _, NT, NWG, CL, WS, XS, DPX, KQ, _, ABL) in specs if ABL != 0})
pre = "#define WQ_LIST(X) " + (" ".join(lst) if lst else "X(32, 1, 2, 4, 4, 2, 1)") + "\n"
if abl: pre += "#define WQ_ABL\n#define WQ_ABL_LIST(X) " + " ".join(abl) + "\n"
name = "wqpp_" + str(abs(hash(pre + os.environ.get("WQFLAGS", ""))) % 10**8)
ext = load_inline(name, cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                  cuda_sources=pre + open('/work/muse_bf16_proj/src/wq.cu').read(), functions=["wq_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"] + os.environ.get("WQFLAGS", "").split(), extra_ldflags=["-lcuda"], verbose=False)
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
def tg(gs, reps=41):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
cache, keep, gs, names = {}, [], [], []
for (layer, m, NT, NWG, CL, WS, XS, DPX, KQ, SO, ABL) in specs:
    w = W[layer]
    n, K = w.shape
    if layer not in cache: cache[layer] = sub.compress_nat(w.contiguous())
    cn = cache[layer]
    KB = cn["KB"]
    un = sub.wg_units(cn["units"], NWG)
    if SO: un = sub.wq_stream(un, KB, CL)
    GW = 1 << ((DPX // 1280) % 4)
    if SO and GW > 1:   # chunked stream order: [KBm / GW][G][GW][WB] (a CTA's GW k-blocks contiguous)
        KBm, G_, WB_ = un.shape
        un = un.view(KBm // GW, GW, G_, WB_).permute(0, 2, 1, 3).contiguous()
    esc = sub.plan_wq(cn["S"], KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], KQ).cuda()
    torch.manual_seed(0)
    x = torch.randn((m, K), device='cuda').to(torch.bfloat16)
    x[::8] = 0; x[::8, 3] = 2.0
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    ad = (((DPX // 1280) % 4) << 33) | ABL | ((DPX % 20) << 16) | (KQ << 20) | (SO << 24) | (((DPX // 20) % 8) << 25) | (((DPX // 160) % 2) << 29) | (((DPX // 320) % 2) << 30) | (((DPX // 640) % 2) << 31)
    f = (lambda un=un, x=x, o=o, esc=esc, KB=KB, base=cn["base"], NT=NT, NWG=NWG, CL=CL, WS=WS, XS=XS, ad=ad: ext.wq_run(un, x, o, esc, KB, base, NT, NWG, CL, WS, XS, nodbg, ad))
    f(); torch.cuda.synchronize()
    refo = x.double() @ w.double().t()
    err = float((o.double() - refo).norm() / refo.norm())
    probe = float((o[::8].double() - refo[::8]).abs().max())
    keep += [un, esc, x, o]
    if os.environ.get("TL"):   # per-CTA timeline (globaltimer): start / first unit / loop end / red / end
        dbg = torch.zeros(8 * 4096, dtype=torch.int64, device='cuda'); G = (n // (64 * NWG)) * CL * ((m + NT - 1) // NT)
        runs = []
        with open('/work/.gpu.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            for r in range(9):
                dbg.zero_(); FL.sum(); torch.cuda.synchronize()
                ext.wq_run(un, x, o, esc, KB, cn["base"], NT, NWG, CL, WS, XS, dbg, ad); torch.cuda.synchronize()
                d = dbg.view(-1, 8)[:G].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        def col(k):
            v = d[:, k]; v = v[(v > -1e3) & (v < 1e3) & (v != 0) | (k == 0)]
            return "-" if v.numel() == 0 else f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
        if "WQ_CLK" in os.environ.get("WQFLAGS", ""):
            ck8 = dbg[32000:32000 + 16 * 16].view(16, 16).cpu(); ck = ck8[:, :6]
            for wi in (0, 4): print(f"   warp {wi}: dec0 {int(ck8[wi, 8])} dec1 {int(ck8[wi, 9])} (prep stage = fin + pre-dec)")
            for wi in (0, 4):
                if int(ck8[wi, 7]) > 0: print(f"   warp {wi}: LDS probe latency {int(ck8[wi, 6]) / int(ck8[wi, 7]):.0f} clk over {int(ck8[wi, 7])} probes")
            for wi in range(16):
                if int(ck[wi].sum()) > 0: print(f"   warp {wi}: xwait {int(ck[wi,0])} issue {int(ck[wi,1])} depbar {int(ck[wi,2])} ldw {int(ck[wi,3])} prep {int(ck[wi,4])} rest {int(ck[wi,5])}  (sum {int(ck[wi].sum())}, per kb {int(ck[wi].sum()) // max(1, KB // CL)})")
        print(f"TL {layer} m={m} dpx{DPX} kq{KQ} abl{ABL}: start {col(0)} | first {col(1)} | loopend {col(2)} | red {col(3)} | end {col(4)}", flush=True)
    names.append(f"{layer} m={m} ({NT},{NWG},{CL},{WS},{XS},dpx{DPX},kq{KQ},so{SO}) abl={ABL} err={err:.1e} probe={probe:.1e}")
    if os.environ.get("NOTIME"):
        print("CHK", names[-1], flush=True); continue
    gs.append(graph(f))
if os.environ.get("NOTIME"): sys.exit(0)
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    ts = tg(gs + [gfix])
for nm, t in zip(names, ts[:-1]): print(f"{t - ts[-1]:7.2f} us  {nm}", flush=True)
