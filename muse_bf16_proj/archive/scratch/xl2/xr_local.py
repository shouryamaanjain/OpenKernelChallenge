# local (H100) run of the probe49 xr configs: graph replays after an L2 flush, t = graph - trivial graph
import os, sys, statistics, time, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, os.path.dirname(__file__))
from cfgs49 import CFGS, xr_list
src = xr_list() + open(os.path.join(os.path.dirname(__file__), 'xr_kernels.cu')).read()
ext = load_inline("xr49", cpp_sources="void xr_run(torch::Tensor w, torch::Tensor xg, torch::Tensor out, int64_t S, int64_t XS, int64_t R, int64_t NC, int64_t MC, int64_t RD, int64_t WR, int64_t ctas, int64_t nch, int64_t xtot, int64_t rot);",
                  cuda_sources=src, functions=["xr_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
dev = torch.device('cuda')
W = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device=dev)
X = torch.randint(0, 255, (1 << 20,), dtype=torch.uint8, device=dev)
out = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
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
z = torch.zeros(1, device=dev); gfix = graph(lambda: z.add_(1))
gs = [graph(lambda c=c: ext.xr_run(W, X, out, c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11])) for c in CFGS]
for rnd in range(2):
    ts = tg(gs + [gfix])
    for c, t in zip(CFGS, ts[:-1]):
        nb = c[8] * c[9] * c[1]
        print(f"XR{rnd} {c[0]:16s} t={t - ts[-1]:6.2f} W={nb / 1e6:5.1f}MB eff={nb / (t - ts[-1]) / 1e6:5.2f}", flush=True)
