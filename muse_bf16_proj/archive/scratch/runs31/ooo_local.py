# local H100 run of the ooo probe (same timing protocol as the tuner: graph replay after a 256 MB read flush, median)
import torch, statistics, sys
from torch.utils.cpp_extension import load_inline
src = open('/work/muse_bf16_proj/scratch/runs31/ooo_probe.cu').read()
ext = load_inline("ooo_probe_v1", cpp_sources="int64_t ooo_run(torch::Tensor w, torch::Tensor out, int64_t ctas, int64_t nw, int64_t cp, int64_t mode, int64_t alu, int64_t ku);",
                  cuda_sources=src, functions=["ooo_run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
W = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device='cuda')
OUT = torch.empty(4096 * 32 * 4, dtype=torch.int32, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=101):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for (name, ctas, nw) in (("qkv28MB", 144, 16), ("pool50MB", 128, 32)):
    cfgs = [(cp, mode, alu) for (cp, mode, alu) in ((2, 0, 0), (2, 0, 10), (2, 1, 0), (2, 1, 10), (2, 2, 0), (2, 2, 10), (4, 1, 0), (4, 1, 10), (4, 2, 0), (4, 2, 10))]
    gs = []
    for (cp, mode, alu) in cfgs:
        assert ext.ooo_run(W, OUT, ctas, nw, cp, mode, alu, 8) == 0
        gs.append(graph(lambda cp=cp, mode=mode, alu=alu: ext.ooo_run(W, OUT, ctas, nw, cp, mode, alu, 8)))
    ts = tg(gs + [gfix])
    fix = ts[-1]
    print(name, ' '.join(f"{('REG', 'IO', 'OOO')[mode]}{cp}a{alu}:{t - fix:.2f}" for (cp, mode, alu), t in zip(cfgs, ts[:-1])), flush=True)
