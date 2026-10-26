# rr (one-shot register-direct router) correctness + timing vs the cuBLAS hi/lo fallback, m = 1..32
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v39.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("rrt5", cpp_sources="""void rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t baseb, int64_t MT, int64_t CS, int64_t WK);
void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);""",
                  cuda_sources=open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rr_run", "rrb_run", "rrt_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
r = W["router"].contiguous()
hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
ch_, cl_ = sub.compress_bf16(hi), sub.compress_bf16(lo)
S, KB = ch_["S"], ch_["KB"]
runits = torch.stack([ch_["units"], cl_["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
rows = torch.cat([ch_["rows"], cl_["rows"]]).cpu(); cols = torch.cat([ch_["cols"], cl_["cols"]]).cpu()
hb = torch.cat([ch_["hb"], cl_["hb"]]).cpu(); lb = torch.cat([ch_["lb"], cl_["lb"]]).cpu()
part = torch.cat([torch.zeros_like(ch_["rows"]), torch.ones_like(cl_["rows"])]).cpu()
def bf16_units(wb):
    N, K = wb.shape
    S_, KB_ = N // 16, K // 64
    rr_ = torch.arange(N).repeat_interleave(K); cc_ = torch.arange(K).repeat(N)
    ln_, el_ = sub.perm_lane_elem(rr_, cc_)
    u = torch.zeros(S_, KB_, 32, 32, dtype=torch.int16)
    u[rr_ // 16, cc_ // 64, ln_, el_] = wb.contiguous().view(torch.int16).cpu().flatten()
    return u.view(torch.uint8).view(S_, KB_, 2048)
bunits = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).cuda()
def plan_rr(CS, WK):
    KU = 128 // CS // WK
    strip, kb = rows // 16, cols // 64
    rank = kb // (WK * KU); w = (kb // KU) % WK; n = 2 * (kb % KU) + part
    return sub._records(strip * CS + rank, w, n, rows, cols, hb, lb, 16 * CS, WK)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=25):
    ev = [[] for _ in gs]
    for rr_ in range(reps):
        for i in (range(len(gs)) if rr_ % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
hit, lot = hi.t().contiguous(), lo.t().contiguous()
keep = []
for m in [int(v) for v in sys.argv[1].split(',')]:
    x = ref.generate_input(m, "router", seed=5)["x"]
    refo = x.double() @ r.double().t()
    MT = 1 if m <= 8 else 2 if m <= 16 else 4
    gs, names = [], []
    for cfg in sys.argv[2:]:
        if cfg.startswith('t'):   # rrt: tCS,WK,P (per-warp contiguous [16 CS WK][2 KU][2048])
            CS, WK, P = [int(v) for v in cfg[1:].split(',')]
            KU = 128 // CS // WK
            ubt = bunits.view(16, CS, WK, 2 * KU, 32, 4, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(16 * CS * WK, 2 * KU, 2048).contiguous()   # plane-major
            o = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep += [o, ubt]
            f = lambda o=o, ubt=ubt, CS=CS, WK=WK, P=P: ext.rrt_run(ubt, x, o, MT, CS, WK, P)
            f(); torch.cuda.synchronize()
            err = float((o.double() - refo).norm() / refo.norm())
            names.append(f"rrt{(MT, CS, WK, P)} err {err:.1e}"); gs.append(graph(f))
            continue
        if cfg.startswith('b'):
            CS, WK = [int(v) for v in cfg[1:].split(',')]
            KU = 128 // CS // WK
            ubt = bunits.view(16, CS, WK, 2 * KU, 2048).permute(3, 0, 1, 2, 4).reshape(2 * KU, 16 * CS * WK, 2048).contiguous()
            o = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep += [o, ubt]
            f = lambda o=o, ubt=ubt, CS=CS, WK=WK: ext.rrb_run(ubt, x, o, MT, CS, WK)
            f(); torch.cuda.synchronize()
            err = float((o.double() - refo).norm() / refo.norm())
            names.append(f"rrb{(MT, CS, WK)} err {err:.1e}"); gs.append(graph(f))
            continue
        CS, WK = [int(v) for v in cfg.split(',')]
        KU = 128 // CS // WK
        ust = runits.view(16, CS, WK, 2 * KU, 1536).permute(3, 0, 1, 2, 4).reshape(2 * KU, 16 * CS * WK, 1536).contiguous()
        esc = plan_rr(CS, WK).cuda()
        o = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep += [o, esc, ust]
        f = lambda o=o, esc=esc, ust=ust, CS=CS, WK=WK: ext.rr_run(ust, x, o, esc, ch_["base"], cl_["base"], MT, CS, WK)
        f(); torch.cuda.synchronize()
        err = float((o.double() - refo).norm() / refo.norm())
        names.append(f"rr{(MT, CS, WK)} err {err:.1e}"); gs.append(graph(f))
    o2 = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep.append(o2)
    def cb():
        torch.mm(x, hit, out_dtype=torch.float32, out=o2); o2.add_(torch.mm(x, lot, out_dtype=torch.float32))
    gs.append(graph(cb)); names.append("cublas2")
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = tg(gs + [gfix])
    print(f"router m={m}: " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
