# DSMEM exchange cost: cluster of CL CTAs, each holds CL chunks of C bytes (fp32), chunk r belongs to rank r.
# Methods: 0 = one thread issues CL-1 bulk s2s copies (dg), 1 = all threads st.shared::cluster.v4 (push),
# 2 = all threads ld.shared::cluster.v4 (pull, after a cluster barrier). Time from the first cluster barrier
# (everyone ready) to "my chunks summed" (max over CTAs), globaltimer.
import os, sys, torch, statistics
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) { asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory"); }
DEV void bulk_s2s(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory"); }
DEV void cl_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
template <int CL>
__global__ void __launch_bounds__(384, 1) kern(int C, int method, long long* tl, float* out) {
  extern __shared__ __align__(1024) unsigned char smem[];
  float* data = (float*)smem;                       // CL chunks of C bytes
  float* recv = (float*)(smem + CL * C);            // (CL - 1) chunks
  uint64_t* bar = (uint64_t*)(smem + (2 * CL - 1) * C);
  const int tid = threadIdx.x, nt = blockDim.x;
  const uint32_t rank = crank();
  for (int i = tid; i < CL * C / 4; i += nt) data[i] = (float)(i + rank);
  if (tid == 0) { mbar_init(s2u(bar), 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (tid == 0) mbar_expect_tx(s2u(bar), (CL - 1) * C);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  cl_sync();
  long long t0 = gt();
  const int nf = C / 16;     // float4 per chunk
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (method == 0) {
    if (tid == 0)
      for (int q = 1; q < CL; q++) {
        const uint32_t r = (rank + q) % CL, slot = rank < r ? rank : rank - 1;
        bulk_s2s(mapa(s2u(recv) + slot * C, r), s2u(data) + r * C, C, mapa(s2u(bar), r));
      }
    mbar_wait(s2u(bar), 0);
    for (int i = tid; i < nf; i += nt) {
      float4 v = ((float4*)(data + rank * C / 4))[i];
      for (int q = 0; q < CL - 1; q++) { float4 u = ((float4*)(recv + q * C / 4))[i]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      acc.x += v.x;
    }
  } else if (method == 1) {
    for (int q = 1; q < CL; q++) {
      const uint32_t r = (rank + q) % CL, slot = rank < r ? rank : rank - 1;
      const uint32_t dst = mapa(s2u(recv) + slot * C, r);
      for (int i = tid; i < nf; i += nt) {
        float4 v = ((float4*)(data + r * C / 4))[i];
        asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(dst + i * 16), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
    }
    cl_sync();
    for (int i = tid; i < nf; i += nt) {
      float4 v = ((float4*)(data + rank * C / 4))[i];
      for (int q = 0; q < CL - 1; q++) { float4 u = ((float4*)(recv + q * C / 4))[i]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      acc.x += v.x;
    }
  } else if (method == 3) {
    // pull, batched: every thread issues all its remote loads first (up to 8 float4 x (CL-1)), then sums
    constexpr int B = 8;
    for (int i0 = tid; i0 < nf; i0 += nt * B) {
      float4 u[B][CL - 1];
#pragma unroll
      for (int b = 0; b < B; b++) {
        const int i = i0 + b * nt;
        if (i < nf)
#pragma unroll
          for (int q = 1; q < CL; q++) {
            const uint32_t r = (rank + q) % CL;
            const uint32_t a = mapa(s2u(data) + rank * C + i * 16, r);
            asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u[b][q - 1].x), "=f"(u[b][q - 1].y), "=f"(u[b][q - 1].z), "=f"(u[b][q - 1].w) : "r"(a) : "memory");
          }
      }
#pragma unroll
      for (int b = 0; b < B; b++) {
        const int i = i0 + b * nt;
        if (i < nf) {
          float4 v = ((float4*)(data + rank * C / 4))[i];
#pragma unroll
          for (int q = 0; q < CL - 1; q++) { v.x += u[b][q].x; v.y += u[b][q].y; v.z += u[b][q].z; v.w += u[b][q].w; }
          acc.x += v.x;
        }
      }
    }
  } else {
    for (int i = tid; i < nf; i += nt) {
      float4 v = ((float4*)(data + rank * C / 4))[i];
      for (int q = 1; q < CL; q++) {
        const uint32_t r = (rank + q) % CL;
        const uint32_t a = mapa(s2u(data) + rank * C + i * 16, r);
        float4 u; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(a) : "memory");
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      acc.x += v.x;
    }
  }
  __syncthreads();
  long long t1 = gt();
  if (acc.x == 1234.5f) out[0] = acc.x;
  if (tid == 0) { tl[blockIdx.x * 2] = t0; tl[blockIdx.x * 2 + 1] = t1; }
  cl_sync();   // nobody exits while others may still read its smem
}
void run(torch::Tensor tl, torch::Tensor out, int64_t CL, int64_t C, int64_t method, int64_t G) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = (2 * CL - 1) * C + 64;
  cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(G); lc.blockDim = dim3(384); lc.dynamicSmemBytes = smem; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (CL == 2) { cudaFuncSetAttribute(kern<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cudaLaunchKernelEx(&lc, kern<2>, (int)C, (int)method, (long long*)tl.data_ptr(), (float*)out.data_ptr()); }
  if (CL == 4) { cudaFuncSetAttribute(kern<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cudaLaunchKernelEx(&lc, kern<4>, (int)C, (int)method, (long long*)tl.data_ptr(), (float*)out.data_ptr()); }
}
'''
ext = load_inline("dsmemx", cpp_sources="void run(torch::Tensor tl, torch::Tensor out, int64_t CL, int64_t C, int64_t method, int64_t G);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
out = torch.zeros(4, device='cuda')
for CL, G in ((2, 128), (4, 116)):
    for C in (8192, 16384, 32768):
        if (2 * CL - 1) * C > 220000: continue
        res = []
        for method in (0, 1, 2, 3):
            tl = torch.zeros(G * 2, dtype=torch.int64, device='cuda')
            vals = []
            for rep in range(9):
                ext.run(tl, out, CL, C, method, G); torch.cuda.synchronize()
                d = tl.view(G, 2).cpu().double()
                vals.append(float((d[:, 1] - d[:, 0]).max()) / 1e3)
            res.append(statistics.median(vals))
        print(f"CL={CL} chunk={C // 1024}KB (sent per CTA {(CL - 1) * C // 1024} KB): bulk {res[0]:.2f} us | push st.cluster {res[1]:.2f} | pull ld.cluster {res[2]:.2f} | pull batched {res[3]:.2f}", flush=True)
