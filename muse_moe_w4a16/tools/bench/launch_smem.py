"""Graph-replay cost of an (almost) empty persistent kernel vs its dynamic shared memory size, judge-style: a big
buffer is read (L2 flush, a different kernel with its own carveout) before every replay. Prints the median replay
time (event to event) per smem size. usage: python bench/launch_smem.py"""
import os, fcntl, statistics
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void __launch_bounds__(384, 1) k_empty(int* out) {
  extern __shared__ int sm[];
  if (threadIdx.x == 0 && blockIdx.x == 1000000) out[0] = sm[0];
}
void run(torch::Tensor o, int64_t smem) {
  cudaFuncSetAttribute(k_empty, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  k_empty<<<132, 384, (int)smem, at::cuda::getCurrentCUDAStream()>>>((int*)o.data_ptr());
}
'''
m = load_inline('launch_smem1', 'void run(torch::Tensor o, int64_t smem);', cuda_sources=[CU], functions=['run'],
                verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                extra_include_paths=[], with_cuda=True)
o = torch.zeros(4, dtype=torch.int32, device='cuda')
flush = torch.ones(256 << 20, dtype=torch.float32, device='cuda')  # 1 GB
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
graphs = {}
for smem in (0, 16 << 10, 64 << 10, 100 << 10, 160 << 10, 200 << 10, 227 << 10):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): m.run(o, smem)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m.run(o, smem)
    graphs[smem] = g
torch.cuda.synchronize()
res = {k: [] for k in graphs}
for rep in range(60):
    for smem, g in graphs.items():
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        torch.cuda.synchronize()
        res[smem].append(a.elapsed_time(b) * 1e3)
for smem, v in res.items():
    print(f"smem {smem >> 10:4d} KB: replay median {statistics.median(v):6.2f} us  p10 {sorted(v)[6]:6.2f}  p90 {sorted(v)[54]:6.2f}", flush=True)
