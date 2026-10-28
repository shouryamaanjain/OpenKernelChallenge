# r8 A/B on the local GPU (unpooler slice): judge-like cold-L2 graph timing, fixed cost removed
import os, sys, statistics, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v92c.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
cu = open('/work/muse_bf16_proj/src/r8.cu').read()
ext = load_inline("r8t_" + str(abs(hash(cu)) % 10**8), cpp_sources="void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB);",
                  cuda_sources=cu, functions=["r8_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)["unpooler"][:1024].contiguous()
c8 = sub.compress_r8(W, sub._d9)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=61):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
gs, names, keep = [], [], []
for m in (1, 8):
    x = torch.randn((m, 4096), device='cuda').to(torch.bfloat16)
    for nw, ob in ((16, 9), (16, 73), (32, 9), (32, 73), (32, 105)):
        pl = sub.plan_r8_ve(c8["S8"], c8["KH"], nw, c8["rows"], c8["cols"], c8["hb"], c8["lb"]).cuda()
        u = c8["units"].cuda()
        if (ob >> 5) & 1:
            u = torch.cat([u.view(c8["S8"], nw, -1), pl.contiguous().view(torch.uint8).view(c8["S8"], nw, 64)], dim=2).contiguous()
        o = torch.empty((m, 1024), dtype=torch.bfloat16, device='cuda'); keep += [u, pl, o, x]
        f = (lambda u=u, x=x, o=o, pl=pl, nw=nw, ob=ob: ext.r8_run(u, x, o, pl, c8["base"], nw, ob))
        f(); torch.cuda.synchronize()
        r = (x.double() @ W.double().t()); err = float((o.double() - r).norm() / r.norm())
        gs.append(graph(f)); names.append(f"m={m} r8({nw},{ob}) err={err:.1e}")
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    tg(gs + [gfix], 9)
    res = [tg(gs + [gfix]) for _ in range(3)]
for i, n_ in enumerate(names):
    v = sorted(r[i] - r[-1] for r in res)
    print(f"{v[1]:6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  {n_}", flush=True)
