# Does a kernel's dynamic smem / carveout request add time after the harness flush (_FLUSH.sum())? Trivial kernels,
# 132 CTAs x 128 threads, judge-style: flush, event, graph replay, event; median of 401; minus a 1-CTA no-smem kernel.
import os, fcntl, statistics, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <ATen/cuda/CUDAContext.h>
__global__ void triv(float* o) { extern __shared__ float sm[]; if (threadIdx.x == 0 && o[0] == 12345.f) { sm[0] = 1.f; o[1] = sm[0]; } }
void run(torch::Tensor o, int64_t smem, int64_t carve, int64_t grid) {
  static int last = -2;
  if (smem > 48 * 1024) cudaFuncSetAttribute(triv, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (carve != last) { cudaFuncSetAttribute(triv, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve); last = (int)carve; }
  triv<<<(unsigned)grid, 128, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>(o.data_ptr<float>());
}
'''
M = load_inline("bf16proj_carve", cpp_sources="void run(torch::Tensor o, int64_t smem, int64_t carve, int64_t grid);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
o = torch.zeros(4, device='cuda'); fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def span(g, reps=401):
    ts = []
    for _ in range(reps):
        fl.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(x.elapsed_time(y) * 1e3 for x, y in ts)
cfgs = [(0, -1, 132), (0, 0, 132), (16 << 10, -1, 132), (100 << 10, -1, 132), (200 << 10, -1, 132), (200 << 10, 100, 132), (227 << 10, 100, 132), (0, 100, 132)]
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    gs = {}
    for c in cfgs:
        M.run(o, *c); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): M.run(o, *c)
        gs[c] = g
    res = {c: [] for c in cfgs}
    for rnd in range(4):
        for c in cfgs: res[c].append(span(gs[c]))
    b0 = statistics.median(res[cfgs[0]])
    for c in cfgs:
        print(f"smem {c[0] >> 10:4d} KB carve {c[1]:4d}: {statistics.median(res[c]):7.3f} us ({statistics.median(res[c]) - b0:+.3f} vs no-smem default)")
