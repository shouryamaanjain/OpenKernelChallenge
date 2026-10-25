# DSMEM round-trip latency, cluster barrier latency and the effective SM clock inside a short
# graph-replayed kernel (cold L2 before each replay, like the judge).
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned long long ck() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__global__ void k(unsigned long long* out, int iters) {
  __shared__ float buf[1024];
  int rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  int csize; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(csize));
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) buf[i] = rank + i;
  unsigned long long g0 = gt(), c0 = ck();
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  unsigned long long g1 = gt(), c1 = ck();
  // dependent chain of remote loads (pointer chasing through neighbor CTAs)
  uint32_t base = (uint32_t)__cvta_generic_to_shared(buf);
  float acc = 0.f;
  int idx = threadIdx.x;
  for (int it = 0; it < iters; it++) {
    uint32_t ra; int tgt = (rank + 1 + it) % csize;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(base + (idx & 1023) * 4), "r"(tgt));
    float v; asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(ra));
    acc += v; idx = (int)v & 1023;
  }
  unsigned long long g2 = gt(), c2 = ck();
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  unsigned long long g3 = gt(), c3 = ck();
  if (threadIdx.x == 0) {
    unsigned long long* o = out + (blockIdx.x) * 8;
    o[0] = g1 - g0; o[1] = c1 - c0; o[2] = g2 - g1; o[3] = c2 - c1; o[4] = g3 - g2; o[5] = c3 - c2; o[6] = (unsigned long long)acc;
  }
}
void run(int cs, int blocks, int iters, torch::Tensor out) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = blocks; cfg.blockDim = 128; cfg.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, k, (unsigned long long*)out.data_ptr<int64_t>(), iters);
}
'''
mod = load_inline("dsmem_bench", cpp_sources="void run(int cs, int blocks, int iters, torch::Tensor out);", cuda_sources=src,
                  functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
out = torch.zeros(2048 * 8, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for cs in (2, 4, 8, 16):
    blocks = cs
    res = []
    for rep in range(20):
        flush.sum(); torch.cuda.synchronize()
        mod.run(cs, blocks, 64, out); torch.cuda.synchronize()
        o = out.view(-1, 8)[:blocks].cpu().double()
        res.append(o.median(0).values)
    r = torch.stack(res).median(0).values
    print(f"cluster {cs:2d}: barrier {r[0]:.0f} ns ({r[1]:.0f} clk) | 64 dependent DSMEM loads {r[2]:.0f} ns ({r[3]:.0f} clk) = {r[3]/64:.0f} clk/load | 2nd barrier {r[4]:.0f} ns ({r[5]:.0f} clk) | clock {r[3]/r[2]:.2f} GHz")
