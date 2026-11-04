# Param-fetch cost microbenchmark: is the cold constant-bank (kernel params) fetch a separate round trip?
# K0 empty | KP chain via params | KI chain via immediate addresses (compiled with the addresses baked in)
import torch, statistics, sys, os
from torch.utils.cpp_extension import load_inline
torch.cuda.init()
N = 1 << 20
src = torch.arange(N, dtype=torch.int32, device="cuda")          # chain: idx = src[0]; v = src[idx]; dst = v
src[0] = 12345; 
dst = torch.zeros(16, dtype=torch.int32, device="cuda")
sa, da = src.data_ptr(), dst.data_ptr()
cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
__global__ void k0(int* a, int* b) {}
__global__ void kp(const int* __restrict__ s, int* __restrict__ d, int depth) {
  if (threadIdx.x == 0) { int i = 0; for (int k = 0; k < DEPTH; k++) i = __ldcg(s + i); d[blockIdx.x & 15] = i; }
}
__global__ void ki(const int* __restrict__ s_unused, int* __restrict__ d_unused, int depth) {
  const int* s = (const int*)SRC_ADDR; int* d = (int*)DST_ADDR;
  if (threadIdx.x == 0) { int i = 0; for (int k = 0; k < DEPTH; k++) i = __ldcg(s + i); d[blockIdx.x & 15] = i; }
}
void run(int which, torch::Tensor s, torch::Tensor d, int grid) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (which == 0) k0<<<grid, 128, 0, st>>>(s.data_ptr<int>(), d.data_ptr<int>());
  else if (which == 1) kp<<<grid, 128, 0, st>>>(s.data_ptr<int>(), d.data_ptr<int>(), 0);
  else ki<<<grid, 128, 0, st>>>(s.data_ptr<int>(), d.data_ptr<int>(), 0);
}
"""
cpp_src = "void run(int which, torch::Tensor s, torch::Tensor d, int grid);"
depth = int(os.environ.get("DEPTH", "2"))
mod = load_inline(name=f"pf_{depth}_{sa:x}", cpp_sources=cpp_src, cuda_sources="#include <ATen/cuda/CUDAContext.h>\n" + cuda_src,
                  functions=["run"], extra_cuda_cflags=[f"-DSRC_ADDR={sa}ULL", f"-DDST_ADDR={da}ULL", f"-DDEPTH={depth}",
                  "-gencode=arch=compute_90a,code=sm_90a", "-O3"], verbose=False)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(which, grid):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.run(which, src, dst, grid); mod.run(which, src, dst, grid)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): mod.run(which, src, dst, grid)
    return g
for grid in (1, 132):
    gs = [graph(w, grid) for w in (0, 1, 2)]
    ts = [[] for _ in gs]
    for rep in range(300):
        order = [0, 1, 2] if rep % 2 == 0 else [2, 1, 0]
        for w in order:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[w].replay(); b.record(); torch.cuda.synchronize()
            ts[w].append(a.elapsed_time(b) * 1e3)
    torch.cuda.synchronize()
    print(f"depth {depth} grid {grid}: empty {statistics.median(ts[0]):.3f}  params {statistics.median(ts[1]):.3f}  immediates {statistics.median(ts[2]):.3f} us   dst {dst[0].item()}")
