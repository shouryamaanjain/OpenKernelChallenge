# DSMEM push latency: after a cluster barrier, CTAs 1..C-1 push to rank 0 (st.async + complete_tx); rank 0 times
# (clock64) from its barrier exit to the rx barrier completing. Variants: bytes per push, pushes per CTA, threads.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__global__ void k(long long* out, int npush, int nthr_push, int mode) {
  extern __shared__ __align__(16) float rx[];
  __shared__ __align__(8) unsigned long long bar;
  unsigned rank, nr;
  asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(rank));
  asm volatile("mov.u32 %0, %cluster_nctarank;" : "=r"(nr));
  const int tid = threadIdx.x;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(&bar)), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (rank == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(&bar)), "r"((nr - 1) * npush * nthr_push * 16) : "memory");
  }
  __syncthreads();
  for (int rep = 0; rep < 2; rep++) {   // rep 0 warms up the barrier path; rep 1 is timed (fresh barrier phase)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
    long long t0 = clock64();
    if (rank != 0 && tid < nthr_push) {
      unsigned dst, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(su(&bar)));
      for (int i = 0; i < npush; i++) {
        const int slot = ((rank - 1) * npush + i) * nthr_push + tid;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(dst) : "r"(su(rx + 4 * slot)));
        if (mode == 0)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %1, %1, %1}, [%2];\n" :: "r"(dst), "f"((float)rep), "r"(rb) : "memory");
      }
    }
    if (rank == 0 && tid == 0) {
      asm volatile("{\n.reg .pred P;\nW: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra W;\n}\n" :: "r"(su(&bar)), "r"(rep) : "memory");
      long long t1 = clock64();
      if (rep == 1) out[blockIdx.x / nr] = t1 - t0;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(&bar)), "r"((nr - 1) * npush * nthr_push * 16) : "memory");
    }
    __syncthreads();
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}
void run(torch::Tensor t, int64_t cluster, int64_t npush, int64_t nthr_push) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cluster, 1, 1); cfg.blockDim = dim3(256, 1, 1); cfg.dynamicSmemBytes = 100 * 1024; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 100 * 1024);
  cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, k, (long long*)t.data_ptr(), (int)npush, (int)nthr_push, 0);
}
"""
cpp = "void run(torch::Tensor t, int64_t cluster, int64_t npush, int64_t nthr_push);"
mod = load_inline("dsmem_lat_v2", cpp_sources=cpp, cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(4, dtype=torch.int64, device="cuda")
for cl in (2, 4, 8, 16):
    for npush, nthr in ((1, 1), (1, 32), (2, 32), (1, 128), (4, 128)):
        if (cl - 1) * npush * nthr * 16 > 96 * 1024: continue
        vals = []
        for _ in range(30):
            mod.run(out, cl, npush, nthr); torch.cuda.synchronize(); vals.append(out[0].item())
        vals.sort()
        print(f"cluster {cl:2d}: {npush} x {nthr:3d} threads x 16 B per CTA ({(cl-1)*npush*nthr*16:6d} B total): {vals[len(vals)//2]:5d} clk  ({vals[len(vals)//2]/1.98:.0f} ns at 1.98 GHz)")
