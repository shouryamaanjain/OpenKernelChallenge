# rt2 (router, all SMs, red.add into the output) vs the current router kernels: judge checks + graph timing, cold L2
import os, sys, importlib.util, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v20.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext2 = load_inline("rt2test", cpp_sources="void rt2_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor tick, torch::Tensor ready, int64_t base, int64_t baseb, int64_t MT, int64_t RG, int64_t S, torch::Tensor dbg);",
                   cuda_sources=open('/work/muse_bf16_proj/src/rt2.cu').read(), functions=["rt2_run"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=40):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

def plan_rt2(RG, S, rows, cols, hb, lb, part):
    XKB = 128 // S; XSTEP = 16 // RG
    strip, xk = rows // 16, cols // 64
    rg, s = strip // RG, strip % RG
    ks, jl = xk // XKB, xk % XKB
    j0, i = jl % XSTEP, jl // XSTEP
    warp = j0 * RG + s
    u = 2 * i + part
    return sub._records(rg * S + ks, warp, u, rows, cols, hb, lb, 16 // RG * S)

r = W['router']; hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
ch_, cl_ = sub.compress_bf16(hi), sub.compress_bf16(lo)
units = torch.stack([ch_['units'], cl_['units']], dim=2).reshape(16, 256, 1536).contiguous()
rows = torch.cat([ch_['rows'], cl_['rows']]).cpu(); cols = torch.cat([ch_['cols'], cl_['cols']]).cpu()
hb = torch.cat([ch_['hb'], cl_['hb']]).cpu(); lb = torch.cat([ch_['lb'], cl_['lb']]).cpu()
part = torch.cat([torch.zeros_like(ch_['rows']), torch.ones_like(cl_['rows'])]).cpu()
tick = torch.zeros(64 * 256, dtype=torch.int32, device='cuda'); ready = torch.zeros(64 * 16, dtype=torch.int32, device='cuda')
plans = {cfg: plan_rt2(cfg[0], cfg[1], rows, cols, hb, lb, part).cuda() for cfg in ((4, 32),)}
hT, lT = hi.t().contiguous(), lo.t().contiguous()
mkplan = sub.plan_mk(16, 256, 1, 4, rows, cols, hb, lb, part=part).cuda()
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
dbg = torch.zeros(256 * 8, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
ci = 0
for m in [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "1,8,16,32").split(',')]:
    mt = 8 if m <= 8 else (16 if m <= 16 else 32)
    data = ref.generate_input(m, 'router', seed=21 + m)
    x = data['x']
    fns, names = [], []
    for cfg, esc in plans.items():
        o = torch.empty((m, 256), dtype=torch.float32, device='cuda')
        tk, rd = tick[ci * 256:(ci + 1) * 256], ready[ci * 16:(ci + 1) * 16]; ci += 1
        f = (lambda o=o, esc=esc, cfg=cfg, tk=tk, rd=rd: ext2.rt2_run(units, x, o, esc, tk, rd, ch_['base'], cl_['base'], mt, cfg[0], cfg[1], nodbg))
        ok = True
        for rep in range(4):
            o.fill_(float('nan')); f(); torch.cuda.synchronize()
            okr, msg = ref.check_implementation(data, o, W); ok = ok and okr
        g = graph(f)
        for rep in range(3):
            o.fill_(1e9); g.replay(); torch.cuda.synchronize()
            okr, msg2 = ref.check_implementation(data, o, W); ok = ok and okr
        if not ok: print('  FAIL', m, cfg, msg, msg2)
        fns.append(f); names.append(f"rt2 rg{cfg[0]} s{cfg[1]}" + ("" if ok else "!!"))
    if m <= 8:
        o2 = torch.empty((m, 256), dtype=torch.float32, device='cuda')
        fns.append(lambda o2=o2: ext.rt14_run(r, x, o2)); names.append("rt14")
    else:
        o3 = torch.empty((m, 256), dtype=torch.float32, device='cuda')
        fns.append(lambda o3=o3: ext.mk_run(units, x, o3, mkplan, 256, 16, ch_['base'], mt, 1, 4, 3, cl_['base'], 1)); names.append("mkr")
    fns.append(lambda: torch.mm(x, hT, out_dtype=torch.float32) + torch.mm(x, lT, out_dtype=torch.float32)); names.append("cublas2")
    ts = tm([graph(f) for f in fns] + [gfix])
    print(f"router m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)

# timeline (cold L2), m = 32
for m in (8, 32):
    x = ref.generate_input(m, 'router', seed=5)['x']; mt = 8 if m <= 8 else 32
    o = torch.empty((m, 256), dtype=torch.float32, device='cuda')
    tk, rd = tick[60 * 256:61 * 256], ready[60 * 16:61 * 16]
    rows_ = []
    for rep in range(9):
        FL.sum(); torch.cuda.synchronize()
        ext2.rt2_run(units, x, o, plans[(4, 32)], tk, rd, ch_['base'], cl_['base'], mt, 4, 32, dbg); torch.cuda.synchronize()
        cks = dbg.view(256, 8)[:128, 6:8].cpu().double()
        d = dbg.view(256, 8)[:128, :6].cpu().double()
        d = (d - d[:, 0].min()) / 1e3
        rows_.append(d)
    d = torch.stack(rows_).median(dim=0).values
    print(f"timeline m={m} (us from first CTA start; min / median / max over CTAs); warp0 clocks rec {float(cks[:, 0].median()):.0f} units {float(cks[:, 1].median()):.0f}")
    for k, nm in enumerate(["start", "epoch", "data", "mma", "spin", "end"]):
        print(f"  {nm:6s} {float(d[:, k].min()):6.2f} {float(d[:, k].median()):6.2f} {float(d[:, k].max()):6.2f}")
