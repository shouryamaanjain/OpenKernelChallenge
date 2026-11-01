# stream-probe kernels on this GPU (judge-style: graph replays, cold L2, minus a trivial graph)
import os, sys, statistics, torch, fcntl
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, os.path.dirname(__file__))
from sp_cfgs_at import CFGS, sp_list, RCFGS, rp_lists
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = "#define SP_LIST(X) " + sp_list() + "\n" + rp_lists() + open('/work/muse_bf16_proj/probe/sp_kernels_at.cu').read()
ext = load_inline("spk_at1", cpp_sources="void sp_run(torch::Tensor w, torch::Tensor rec, torch::Tensor out, int64_t U, int64_t MODE, int64_t NW, int64_t ctas, int64_t CL);\nvoid rp_run(torch::Tensor w, torch::Tensor out, int64_t kind, int64_t A, int64_t B, int64_t C, int64_t ctas, int64_t nper, int64_t so);",
                  cuda_sources=src, functions=["sp_run", "rp_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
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
W = torch.zeros(64 << 20, dtype=torch.uint8, device='cuda')
rec = torch.zeros(1 << 17, dtype=torch.int32, device='cuda')
out = torch.zeros(1 << 17, dtype=torch.int32, device='cuda')
gs = [graph(lambda c=c: ext.sp_run(W, rec, out, c[3], c[4], c[2], c[1], c[5])) for c in CFGS]
gr = [graph(lambda c=c: ext.rp_run(W, out, c[1], c[2], c[3], c[4], c[5], c[6], c[7])) for c in RCFGS]
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    ts = tg(gs + [gfix])
    tr = tg(gr + [gfix])
for c, t in zip(CFGS, ts[:-1]):
    nb = c[1] * c[2] * c[3] * 512
    print(f"SP {c[0]:4s} ctas={c[1]:5d} NW={c[2]:2d} U={c[3]:2d} mode={c[4]:2d} CL={c[5]} t={t - ts[-1]:6.2f}us eff={nb / (t - ts[-1]) / 1e6:5.2f}TB/s")
print(f"SP gfix {ts[-1]:.2f}")
for c, t in zip(RCFGS, tr[:-1]):
    nb = c[5] * c[6] * (c[2] if c[1] == 0 else c[3] * 512)
    print(f"RP {c[0]:4s} {'tma' if c[1] == 0 else 'ldg'} A={c[2]:5d} B={c[3]:2d} C={c[4]} ctas={c[5]:4d} nper={c[6]:3d} so={c[7]} MB={nb/1e6:6.2f} t={t - tr[-1]:6.2f}us eff={nb / (t - tr[-1]) / 1e6:5.2f}TB/s")
