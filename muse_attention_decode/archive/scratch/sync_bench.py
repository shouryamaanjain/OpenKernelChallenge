# Latency of sync options inside a CUDA graph (L2 flushed before each replay, fixed cost subtracted):
# empty kernel; 2 dependent kernels; 2 kernels with PDL; grid barrier (atomic+spin); cluster barrier.
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void empty_k(int* x) { if (threadIdx.x == 0 && blockIdx.x == 0 && x[0] == 12345) x[1] = 1; }
__global__ void pdl_primary(int* x) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && x[0] == 12345) x[1] = 1;
  asm volatile("griddepcontrol.launch_dependents;");
}
__global__ void pdl_secondary(int* x) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0 && blockIdx.x == 0 && x[0] == 12345) x[1] = 1;
}
__global__ void gridbar_k(unsigned* ctr, int* x) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    unsigned old = atomicAdd(ctr, 1u);
    unsigned target = (old / gridDim.x + 1) * gridDim.x;
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr)); } while ((int)(v - target) < 0);
  }
  __syncthreads();
  if (threadIdx.x == 0 && blockIdx.x == 0 && x[0] == 12345) x[1] = 1;
}
__global__ void clusterbar_k(int* x) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x == 0 && blockIdx.x == 0 && x[0] == 12345) x[1] = 1;
}
// a kernel that loads one DRAM value per CTA (dependent chain of N loads) to calibrate DRAM latency
__global__ void chain_k(const int* idx, int n, int* x) {
  int p = blockIdx.x;
  for (int i = 0; i < n; i++) p = idx[p];
  if (p == -12345) x[1] = p;
}
void run(int which, int blocks, torch::Tensor ctr, torch::Tensor x, torch::Tensor idx, int n) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int* xp = x.data_ptr<int>();
  if (which == 0) empty_k<<<blocks, 128, 0, st>>>(xp);
  else if (which == 1) { empty_k<<<blocks, 128, 0, st>>>(xp); empty_k<<<blocks, 128, 0, st>>>(xp); }
  else if (which == 2) {
    pdl_primary<<<blocks, 128, 0, st>>>(xp);
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = blocks; cfg.blockDim = 128; cfg.stream = st;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, pdl_secondary, xp);
  }
  else if (which == 3) gridbar_k<<<blocks, 128, 0, st>>>((unsigned*)ctr.data_ptr<int>(), xp);
  else if (which == 4) {
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = blocks; cfg.blockDim = 128; cfg.stream = st;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = n; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    if (n > 8) cudaFuncSetAttribute(clusterbar_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, clusterbar_k, xp);
  }
  else if (which == 5) chain_k<<<blocks, 32, 0, st>>>(idx.data_ptr<int>(), n, xp);
}
'''
mod = load_inline("sync_bench", cpp_sources="void run(int which, int blocks, torch::Tensor ctr, torch::Tensor x, torch::Tensor idx, int n);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
ctr = torch.zeros(4, dtype=torch.int32, device="cuda")
x = torch.zeros(4, dtype=torch.int32, device="cuda")
N = 1 << 24
idx = torch.randperm(N, device="cuda").to(torch.int32)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph_time(fn, reps=200):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
base = graph_time(lambda: mod.run(0, 1, ctr, x, idx, 0))
import sys
print(f"empty 1-CTA kernel graph: {base:.2f} us (fixed cost)", flush=True)
for blocks in (16, 132, 264):
    ctr.zero_()
    print(f"blocks {blocks}: empty {graph_time(lambda: mod.run(0, blocks, ctr, x, idx, 0)) - base:.2f}  "
          f"2 kernels {graph_time(lambda: mod.run(1, blocks, ctr, x, idx, 0)) - base:.2f}  "
          f"PDL pair {graph_time(lambda: mod.run(2, blocks, ctr, x, idx, 0)) - base:.2f}  "
          f"grid barrier {graph_time(lambda: mod.run(3, blocks, ctr, x, idx, 0)) - base:.2f}")
for cs in (2, 4, 8, 16):
    print(f"cluster {cs} barrier (128 CTAs): {graph_time(lambda: mod.run(4, 128, ctr, x, idx, cs)) - base:.2f}")
for n in (1, 2, 4, 8):
    print(f"dependent DRAM chain of {n} loads (132 CTAs): {graph_time(lambda: mod.run(5, 132, ctr, x, idx, n)) - base:.2f}")
