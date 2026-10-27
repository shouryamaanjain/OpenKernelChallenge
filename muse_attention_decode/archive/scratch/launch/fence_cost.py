# Replay cost of the startup sync idioms (16-CTA clusters, 512 threads, 200 KB smem), cold L2 before each replay.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void k(int* out, int variant) {
  extern __shared__ __align__(16) unsigned long long smb[];
  const unsigned bar = (unsigned)__cvta_generic_to_shared(smb);
  switch (variant) {
  case 0: break;
  case 1:   // init + fence.mbarrier_init + relaxed arrive + wait
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    break;
  case 2:   // init + relaxed arrive + wait (no fence)
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(1) : "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    break;
  case 3:   // relaxed arrive + wait
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    break;
  case 4:   // release arrive + wait
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    break;
  case 5:   // fence.acq_rel.cluster only
    asm volatile("fence.acq_rel.cluster;\n" ::: "memory");
    break;
  case 6:   // fence.mbarrier_init only (one thread inits)
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    break;
  case 7:   // fence.mbarrier_init by thread 0 only, everyone relaxed arrive + wait
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(1) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    break;
  case 8:   // fence.proxy.async + __syncthreads
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    break;
  case 9:   // membar.gl (fence.sc.gpu) by one thread
    if (threadIdx.x == 0) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    __syncthreads();
    break;
  case 10:  // a release arrive with only thread 0's fence first (others relaxed)
    if (threadIdx.x == 0) asm volatile("fence.acq_rel.cluster;\n" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    break;
  }
  if (threadIdx.x == 9999) out[0] = (int)smb[3];
}
void run(torch::Tensor t, int64_t grid, int64_t block, int64_t smem, int64_t cluster, int64_t variant) {
  int* p = t.data_ptr<int>();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3(block, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cluster > 0 ? 1 : 0;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, k, p, (int)variant);
}
"""
cpp = "void run(torch::Tensor t, int64_t grid, int64_t block, int64_t smem, int64_t cluster, int64_t variant);"
mod = load_inline("fence_cost_v1", cpp_sources=cpp, cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
buf = torch.zeros(16, dtype=torch.int32, device="cuda")
def graph_of(c):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): mod.run(buf, *c)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g): mod.run(buf, *c)
    return g
def tg(g, reps=300):
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); ts = []
    for _ in range(reps):
        flush.add_(1.0); e0.record(); g.replay(); e1.record(); e1.synchronize(); ts.append(e0.elapsed_time(e1) * 1000)
    ts.sort(); return ts[len(ts) // 2]
names = ["nothing", "init+fence_mbinit+relaxed arrive+wait", "init+relaxed arrive+wait", "relaxed arrive+wait", "release arrive+wait",
         "fence.acq_rel.cluster", "init+fence_mbinit", "t0 init+fence_mbinit; relaxed arrive+wait", "fence.proxy.async+syncthreads",
         "t0 fence.acq_rel.gpu + syncthreads", "t0 fence.acq_rel.cluster; relaxed arrive+wait"]
for cl, grid in ((16, 16), (16, 32), (2, 264)):
    gs = [graph_of((grid, 512, 200 * 1024 if grid <= 132 else 100 * 1024, cl, v)) for v in range(len(names))]
    for rnd in range(2):
        res = [tg(g) for g in gs]
    print(f"cluster {cl} grid {grid}")
    for n, r in zip(names, res): print(f"  {n:45s} {r:6.2f} us")
