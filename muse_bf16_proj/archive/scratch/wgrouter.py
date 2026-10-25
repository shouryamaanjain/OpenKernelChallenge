# Router at m = 33..256 through the wg kernel (ROUTER mode): hi/lo interleaved natural-layout units, split K.
import os, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
exec(open('/work/muse_bf16_proj/src/wgpy.py').read())
ext = load_inline("wgrouter", cpp_sources="void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa);",
                  cuda_sources=open('/work/muse_bf16_proj/src/wg.cu').read(), functions=["wg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
r = W['router']
hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
ch, cl = compress_nat(hi), compress_nat(lo)
S, KB = ch['S'], ch['KB']
units = torch.stack([ch['units'], cl['units']], dim=2).reshape(S, 2 * KB, 1536).contiguous()
rows = torch.cat([ch['rows'], cl['rows']]); cols = torch.cat([ch['cols'], cl['cols']]); hb = torch.cat([ch['hb'], cl['hb']])
part = torch.cat([torch.zeros_like(ch['rows']), torch.ones_like(cl['rows'])])
colsp = (cols // 64) * 128 + part * 64 + (cols % 64)   # column in the interleaved K' space (kb' = 2 kb + part)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
ws = torch.zeros(8192 * 256, dtype=torch.float32, device='cuda'); cnt = torch.zeros(4096, dtype=torch.int32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
hi_t, lo_t = hi.t().contiguous(), lo.t().contiguous()
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=25):
    ev = [[] for _ in gs]
    for rr in range(reps):
        for i in (range(len(gs)) if rr % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
un1 = wg_units(units, 1)
plans = {spl: plan_wg(S, 2 * KB, 1, spl, rows, colsp, hb).cuda() for spl in (8, 16, 32, 64)}
for m in (33, 64, 128, 256):
    x = ref.generate_input(m, 'router', seed=7)['x']
    out = torch.empty((m, 256), dtype=torch.float32, device='cuda')
    refo = x.double() @ r.double().t()
    fns, names = [], []
    nt = 64 if m <= 64 else 128
    for spl in (8, 16, 32, 64):
        TT = (m + nt - 1) // nt
        if 4 * spl * TT > 264: continue
        f = (lambda spl=spl: ext.wg_run(un1, x, out, plans[spl], ws, cnt, 2 * KB, spl, ch['base'], cl['base'], nt, 1, 1, 0, nodbg, 2))
        f(); torch.cuda.synchronize()
        err = float((out.double() - refo).norm() / refo.norm())
        fns.append(f); names.append(f"s{spl}{'' if err < 1e-5 else '!!err%.1e' % err}")
    def cub():
        acc = torch.mm(x, hi_t, out_dtype=torch.float32); acc += torch.mm(x, lo_t, out_dtype=torch.float32); return acc
    fns.append(cub); names.append("cublas2")
    ts = tm([graph(f) for f in fns] + [gfix])
    print(f"router m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
