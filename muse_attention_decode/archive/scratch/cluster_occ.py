import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void ck(int* x) { if (threadIdx.x == 0 && blockIdx.x == 0 && x[0] == 12345) x[1] = 1; }
__global__ void ckb(int* x) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x == 0 && blockIdx.x == 0 && x[0] == 12345) x[1] = 1; }
std::vector<int64_t> occ(int threads, int smem) {
  std::vector<int64_t> r;
  cudaFuncSetAttribute(ck, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(ck, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  for (int cs : {1, 2, 4, 8, 16}) {
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = cs * 64; cfg.blockDim = threads; cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    int n = 0; cudaError_t e = cudaOccupancyMaxActiveClusters(&n, ck, &cfg);
    r.push_back(e == cudaSuccess ? n : -1);
  }
  return r;
}
void run(int which, int blocks, int cs, torch::Tensor x) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = blocks; cfg.blockDim = 128; cfg.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaFuncSetAttribute(ck, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(ckb, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (which == 0) cudaLaunchKernelEx(&cfg, ck, x.data_ptr<int>()); else cudaLaunchKernelEx(&cfg, ckb, x.data_ptr<int>());
}
'''
mod = load_inline("cluster_occ", cpp_sources="std::vector<int64_t> occ(int threads, int smem); void run(int which, int blocks, int cs, torch::Tensor x);",
                  cuda_sources=src, functions=["occ", "run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
for threads, smem in ((128, 80 * 1024), (128, 100 * 1024), (128, 110 * 1024), (256, 80 * 1024), (128, 150 * 1024)):
    print(f"threads {threads} smem {smem//1024} KB: max active clusters for size 1,2,4,8,16 = {mod.occ(threads, smem)}")
x = torch.zeros(4, dtype=torch.int32, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def gt(fn, reps=200):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize(); return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
base = gt(lambda: mod.run(0, 1, 1, x))
for cs in (1, 2, 4, 8, 16):
    for blocks in (16, 128):
        if blocks < cs: continue
        print(f"cluster {cs} blocks {blocks}: no barrier {gt(lambda: mod.run(0, blocks, cs, x)) - base:.2f}  barrier {gt(lambda: mod.run(1, blocks, cs, x)) - base:.2f}")
