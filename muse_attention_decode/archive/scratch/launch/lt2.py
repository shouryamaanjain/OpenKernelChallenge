import torch, random
from torch.utils.cpp_extension import load_inline
src = open("lt.py").read().split("src = r'''")[1].split("'''")[0]
m = load_inline("lt_mod", cpp_sources="void launch(int64_t grid, int64_t block, int64_t cl, int64_t smem, torch::Tensor t);",
                cuda_sources=src, functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
t = torch.zeros(4, dtype=torch.int32, device="cuda")
flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
def graph_of(n, cfg):
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(2): [m.launch(*cfg, t) for _ in range(n)]
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for _ in range(n): m.launch(*cfg, t)
    return g
cfgs = {"plain": (32, 256, 0, 0), "cl2": (32, 256, 2, 0), "cl4": (32, 256, 4, 0), "cl8": (32, 256, 8, 0), "cl16": (32, 256, 16, 0),
        "cl16_s100K": (32, 256, 16, 100 << 10), "plain_s100K": (32, 256, 0, 100 << 10), "plain132x512": (132, 512, 0, 0), "cl2_132x512": (132, 512, 2, 0)}
gs = {k: (graph_of(1, c), graph_of(2, c)) for k, c in cfgs.items()}
res = {k: ([], []) for k in cfgs}
ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
for rep in range(60):
    keys = list(cfgs); random.shuffle(keys)
    for k in keys:
        for j in range(2):
            flush.zero_(); ev[0].record(); gs[k][j].replay(); ev[1].record(); torch.cuda.synchronize()
            res[k][j].append(ev[0].elapsed_time(ev[1]) * 1000)
for k in cfgs:
    a = sorted(res[k][0]); b = sorted(res[k][1])
    print(f"{k:14s} one p50 {a[30]:5.2f} two p50 {b[30]:5.2f} incr {b[30]-a[30]:5.2f}  overhead(2*one-two) {2*a[30]-b[30]:5.2f}")
