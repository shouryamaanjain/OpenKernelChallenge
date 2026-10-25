# sk17 vs v19 choices at m = 16, 32: correctness + timing (local)
import os, sys, importlib.util, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v19.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("sk17t", cpp_sources="void sk17_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb, int64_t MT, int64_t SPC, int64_t R, int64_t NWa, int64_t CL, int64_t router);",
                  cuda_sources=open('/work/muse_bf16_proj/src/sk17.cu').read(), functions=["sk17_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=25):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
def plan17(S, KB, SPC, CL, NW, rows, cols, hb, lb):
    KBc = KB // CL
    strip, kb = rows // 16, cols // 64
    grp, s = strip // SPC, strip % SPC
    kp, kbl = kb // KBc, kb % KBc
    w = kbl % NW
    n = (kbl // NW) * SPC + s
    return sub._records(grp * CL + kp, w, n, rows, cols, hb, lb, S // SPC * CL, NW)
st = sub.prepare(W)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
cfgs = {16: [(16, 4, 2, 8, 2), (16, 2, 2, 16, 2), (16, 4, 3, 8, 2), (16, 2, 2, 16, 1)], 32: [(32, 4, 2, 8, 2), (32, 2, 3, 8, 2), (32, 4, 2, 8, 1), (32, 2, 3, 8, 1)]}
for name in ['pooler', 'unpooler', 'qkv_gate', 'o']:
    comp = sub.compress_bf16(W[name]); S, KB, K, N = comp['S'], comp['KB'], comp['K'], comp['N']
    rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
    for m in (16, 32):
        x = ref.generate_input(m, name, seed=9)['x']
        o = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        refo = x.double() @ W[name].double().t()
        fns, names = [lambda: sub.kernel_fn({'x': x, 'config': {'m': m, 'n': N, 'k': K, 'layer': name}}, st)], ['v19']
        for (mt, spc, r, nw, cl) in cfgs[m]:
            if S % spc or (S // spc * cl) > 264 or (KB // cl) % nw: continue
            esc = plan17(S, KB, spc, cl, nw, rows, cols, hb, lb).cuda()
            f = lambda mt=mt, spc=spc, r=r, nw=nw, cl=cl, esc=esc: ext.sk17_run(comp['units'], x, o, esc, KB, comp['base'], comp['base'], mt, spc, r, nw, cl, 0)
            f(); torch.cuda.synchronize()
            err = float((o.double() - refo).norm() / refo.norm())
            fns.append(f); names.append(f"s{spc}r{r}w{nw}c{cl}" + ("" if err < 5e-3 else f"!!{err:.1e}"))
        fns.append(lambda: torch.mm(x, W[name].t())); names.append('cublas')
        ts = tm([graph(f) for f in fns] + [gfix])
        print(f"{name} m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
