# Cost of prologue instructions in a cold clustered kernel: mbarrier init+fence, cluster arrive
# (release vs relaxed), 10 cp.async issues, and plain code (to see instruction-fetch effects).
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int REL>
__global__ void k(const uint4* src, unsigned long long* out) {
  __shared__ __align__(16) uint4 buf[128 * 10];
  __shared__ uint64_t bar;
  unsigned long long t0 = gt();
  if (threadIdx.x == 0) {
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  unsigned long long t1 = gt();
  if (REL) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  else asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  unsigned long long t2 = gt();
  #pragma unroll
  for (int i = 0; i < 10; i++) {
    uint32_t d = (uint32_t)__cvta_generic_to_shared(&buf[threadIdx.x * 10 + i]);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src + (blockIdx.x * 128 + threadIdx.x) * 10 + i) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  unsigned long long t3 = gt();
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  unsigned long long t4 = gt();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  unsigned long long t5 = gt();
  if (threadIdx.x == 0) {
    unsigned long long* o = out + blockIdx.x * 8;
    o[0] = t1 - t0; o[1] = t2 - t1; o[2] = t3 - t2; o[3] = t4 - t3; o[4] = t5 - t4; o[5] = buf[3].x;
  }
}
void run(int rel, int cs, torch::Tensor src, torch::Tensor out) {
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = 16; cfg.blockDim = 128; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (rel) { cudaFuncSetAttribute(k<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaLaunchKernelEx(&cfg, k<1>, (const uint4*)src.data_ptr(), (unsigned long long*)out.data_ptr<int64_t>()); }
  else { cudaFuncSetAttribute(k<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaLaunchKernelEx(&cfg, k<0>, (const uint4*)src.data_ptr(), (unsigned long long*)out.data_ptr<int64_t>()); }
}
'''
mod = load_inline("prologue_bench", cpp_sources="void run(int rel, int cs, torch::Tensor src, torch::Tensor out);", cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
src_t = torch.zeros(16 * 128 * 10 * 4, dtype=torch.int32, device="cuda")
out = torch.zeros(16 * 8, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for rel in (1, 0):
    for cs in (1, 16):
        res = []
        for _ in range(30):
            flush.sum(); torch.cuda.synchronize(); mod.run(rel, cs, src_t, out); torch.cuda.synchronize()
            res.append(out.view(16, 8)[:, :5].double().median(0).values.cpu())
        r = torch.stack(res).median(0).values
        print(f"{'release' if rel else 'relaxed'} cluster {cs:2d}: mbar init+fence {r[0]:.0f} ns, cluster arrive {r[1]:.0f}, 10 cp.async issue {r[2]:.0f}, cp.async wait {r[3]:.0f}, cluster wait {r[4]:.0f}")
