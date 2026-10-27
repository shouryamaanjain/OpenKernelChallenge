# Graph-replay cost of an (almost) empty kernel under different launch configurations, cold L2 before each replay.
import torch, sys
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void k_empty(int* p) { if (p && threadIdx.x == 9999) p[0] = 1; }
__global__ void k_smem(int* p) { extern __shared__ int sm[]; if (threadIdx.x == 9999) { sm[0] = 1; p[0] = sm[1]; } }
__global__ void k_cluster(int* p) {
  extern __shared__ int sm[];
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  if (threadIdx.x == 9999) { sm[0] = 1; p[0] = sm[1]; }
}
__global__ void k_cluster_nobar(int* p) {
  extern __shared__ int sm[];
  if (threadIdx.x == 9999) { sm[0] = 1; p[0] = sm[1]; }
}
void run(torch::Tensor t, int64_t kind, int64_t grid, int64_t block, int64_t smem, int64_t cluster) {
  int* p = t.data_ptr<int>();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3(block, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cluster > 0 ? 1 : 0;
  void* fn = kind == 0 ? (void*)k_empty : kind == 1 ? (void*)k_smem : kind == 2 ? (void*)k_cluster : (void*)k_cluster_nobar;
  if (smem > 48 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (cluster > 8) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (kind == 0) cudaLaunchKernelEx(&cfg, k_empty, p);
  else if (kind == 1) cudaLaunchKernelEx(&cfg, k_smem, p);
  else if (kind == 2) cudaLaunchKernelEx(&cfg, k_cluster, p);
  else cudaLaunchKernelEx(&cfg, k_cluster_nobar, p);
}
"""
cpp = "void run(torch::Tensor t, int64_t kind, int64_t grid, int64_t block, int64_t smem, int64_t cluster);"
mod = load_inline("launch_cost_v1", cpp_sources=cpp, cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
t = torch.zeros(16, dtype=torch.int32, device="cuda")
flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")

def graph_of(calls):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls: mod.run(t, *c)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for c in calls: mod.run(t, *c)
    return g

def time_graph(g, reps=200):
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        flush.add_(1.0)   # cold L2 (and a big kernel just before, like the judge's flush)
        e0.record(); g.replay(); e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    ts.sort()
    return ts[len(ts) // 2]

configs = {
    "empty 1x32": [(0, 1, 32, 0, 0)],
    "empty x2 (two kernels)": [(0, 1, 32, 0, 0), (0, 1, 32, 0, 0)],
    "smem0 16x512": [(1, 16, 512, 0, 0)],
    "smem200K 16x512": [(1, 16, 512, 200 * 1024, 0)],
    "smem200K 264x512": [(1, 264, 512, 200 * 1024, 0)],
    "smem100K 264x512": [(1, 264, 512, 100 * 1024, 0)],
    "cl16 nobar smem200K 16x512": [(3, 16, 512, 200 * 1024, 16)],
    "cl16 bar smem200K 16x512": [(2, 16, 512, 200 * 1024, 16)],
    "cl16 bar smem100K 16x512": [(2, 16, 512, 100 * 1024, 16)],
    "cl16 bar smem20K 16x512": [(2, 16, 512, 20 * 1024, 16)],
    "cl8 bar smem200K 16x512": [(2, 16, 512, 200 * 1024, 8)],
    "cl2 bar smem100K 264x512": [(2, 264, 512, 100 * 1024, 2)],
    "cl16 bar smem100K 224x512": [(2, 224, 512, 100 * 1024, 16)],
    "nocl smem100K 224x512": [(1, 224, 512, 100 * 1024, 0)],
    "cl16 bar smem200K 32x640": [(2, 32, 640, 200 * 1024, 16)],
}
gs = {k: graph_of(v) for k, v in configs.items()}
for rnd in range(2):
    for k, g in gs.items():
        print(f"{k:32s} {time_graph(g):7.2f} us")
    print()
