# DSMEM push cost: cluster of C CTAs, every CTA pushes NR rows of 128 B (+ 8 B) to each other CTA (incl. itself) via
# 16-byte st.async (current scheme) or one bulk copy per destination (cp.async.bulk smem -> DSMEM); clock64 from the
# CTA's push start to its rx barrier completing.
import torch, statistics, sys
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned mapr(unsigned a, int r) { unsigned d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(r)); return d; }
template <int C>
__global__ void __cluster_dims__(C, 1, 1) dsm(long long* out, int NR, int mode) {
  extern __shared__ __align__(128) unsigned char sm[];
  // layout: RX [C src][NR rows][144 B] | STG [C dst][NR][144] | bar
  unsigned char* RX = sm; unsigned char* STG = sm + C * NR * 144;
  __shared__ __align__(8) unsigned long long bar;
  int rank; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
  const int tid = threadIdx.x;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(su(&bar)));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    const unsigned bytes = mode == 0 ? (unsigned)(C * NR * 136) : (unsigned)(C * NR * 144);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(&bar)), "r"(bytes) : "memory");
  }
  for (int i = tid; i < C * NR * 36; i += blockDim.x) reinterpret_cast<float*>(STG)[i] = (float)i;
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  long long t0 = clock64();
  if (mode == 0) {   // 16-byte st.async: thread -> (dst d, row r, 16-byte chunk c of 8) + (m, l) 8 bytes by c == 0
    for (int k = tid; k < C * NR * 8; k += blockDim.x) {
      const int c = k & 7, r = (k >> 3) % NR, d = (k >> 3) / NR;
      const unsigned dst = mapr(su(RX + (rank * NR + r) * 144 + 16 * c), d), b = mapr(su(&bar), d);
      const uint4 v = reinterpret_cast<const uint4*>(STG + (d * NR + r) * 144)[c];
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                   :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(b) : "memory");
      if (c == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                               :: "r"(mapr(su(RX + (rank * NR + r) * 144 + 128), d)), "r"(1u), "r"(2u), "r"(b) : "memory");
    }
  } else {           // one bulk copy per destination: STG[d] (NR x 144 B) -> RX[rank] of CTA d
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid < C) {
      const int d = tid;
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   :: "r"(mapr(su(RX + rank * NR * 144), d)), "r"(su(STG + d * NR * 144)), "r"(NR * 144), "r"(mapr(su(&bar), d)) : "memory");
    }
  }
  long long t1 = clock64();
  unsigned done = 0;
  while (!done) asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], 0;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(done) : "r"(su(&bar)) : "memory");
  long long t2 = clock64();
  if (tid == 0) { out[(blockIdx.x) * 2] = t1 - t0; out[blockIdx.x * 2 + 1] = t2 - t0; }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
void run(torch::Tensor out, int C, int NR, int mode, int nthr) {
  const int smem = C * NR * 144 * 2;
  if (C == 4) { cudaFuncSetAttribute(dsm<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); dsm<4><<<C * 30, nthr, smem, at::cuda::getCurrentCUDAStream()>>>((long long*)out.data_ptr(), NR, mode); }
  else if (C == 2) { cudaFuncSetAttribute(dsm<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); dsm<2><<<C * 60, nthr, smem, at::cuda::getCurrentCUDAStream()>>>((long long*)out.data_ptr(), NR, mode); }
  else { cudaFuncSetAttribute(dsm<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); dsm<16><<<C * 7, nthr, smem, at::cuda::getCurrentCUDAStream()>>>((long long*)out.data_ptr(), NR, mode); }
}
"""
m = load_inline("dsm_t1", cpp_sources="void run(torch::Tensor out, int C, int NR, int mode, int nthr);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(16 * 30 * 2, dtype=torch.int64, device="cuda")
for (C, NR, nthr) in [(4, 16, 128), (2, 64, 128), (16, 2, 64), (16, 1, 64), (4, 8, 128), (2, 32, 128)]:
    for mode in (0, 1):
        res = []
        for r in range(20):
            out.zero_(); m.run(out, C, NR, mode, nthr); torch.cuda.synchronize()
            n = {4: 120, 2: 120, 16: 112}[C]
            o = out[:2 * n].view(n, 2).cpu().double()
            res.append((o[:, 0].median().item(), o[:, 1].median().item(), o[:, 1].max().item()))
        print(f"C={C:2d} rows/dst={NR:3d} ({C * NR * 136} B rx/CTA) {'st.async16' if mode == 0 else 'bulk     '}: issue {statistics.median(x[0] for x in res):6.0f}  rx p50 {statistics.median(x[1] for x in res):6.0f}  max {statistics.median(x[2] for x in res):6.0f} clk")
