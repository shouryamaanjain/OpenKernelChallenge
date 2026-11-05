# DSMEM all-to-owner push cost (lean8s merge pattern): cluster of 16 CTAs x 256 threads; every CTA sends NR rows x 9 x 16 B to
# each of the 16 owners (288 messages per owner when NR = 2). Modes: 0 = st.async + mbarrier complete_tx (current kernels),
# 1 = plain st.shared::cluster.v4 + barrier.cluster arrive.release / wait.acquire, 2 = st.async + mbarrier but messages packed
# by thread so each warp sends to one owner. Time = owner-side clock64 from a common cluster barrier to "all data visible".
import os, sys, statistics, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t map_rank(uint32_t a, int r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
__device__ __forceinline__ int cluster_rank() { int r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mbar_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t ph) {
  uint32_t done;
  do { asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(done) : "r"(b), "r"(ph) : "memory"); } while (!done);
}
__device__ __forceinline__ void st_async_v4(uint32_t ra, uint4 v, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(ra), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rb) : "memory");
}
__device__ __forceinline__ void st_cl_v4(uint32_t ra, uint4 v) {
  asm volatile("st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(ra), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
template <int MODE>
__global__ void __cluster_dims__(16, 1, 1) __launch_bounds__(256, 1) kpush(long long* out, int NR, int iters) {
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* rx = sm;                       // [16 src][NR rows][9 x 16 B]
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + 16 * 8 * 144 + 64);
  const int tid = threadIdx.x, rank = cluster_rank();
  const int nmsg = 16 * NR * 9;           // messages this CTA sends (16 owners x NR rows x 9) == messages it receives
  long long acc = 0;
  for (int it = 0; it < iters; it++) {
    if (tid == 0) { mbar_init(smem_u32(bar), 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
    cl_arrive(); cl_wait();               // everyone initialized; common start
    if (tid == 0 && MODE != 1) mbar_expect(smem_u32(bar), (uint32_t)(nmsg * 16));
    long long t0 = clock64();
    const uint4 v = make_uint4(tid, rank, it, 7);
    if (MODE == 3) {   // lean8s: warps (rg, kq), kq < 2; per ab: owner 8 rg + 4 ab + g / 2, row (rank*2 + (g & 1)), chunk t*2 + kq (+ (m, l))
      const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, rg = warp & 1, kq = warp >> 1;
      if (warp < 4) {
        #pragma unroll
        for (int ab = 0; ab < 2; ab++) {
          const int own = 8 * rg + 4 * ab + (g >> 1), lr = g & 1;
          const uint32_t dst = map_rank(smem_u32(rx + (rank * 2 + lr) * 144 + t * 32 + 16 * kq), own);
          st_async_v4(dst, v, map_rank(smem_u32(bar), own));
          if (kq == 0 && t == 0) st_async_v4(map_rank(smem_u32(rx + (rank * 2 + lr) * 144 + 128), own), v, map_rank(smem_u32(bar), own));
        }
      }
    } else
    for (int m = tid; m < nmsg; m += 256) {
      int own, r, k;
      if (MODE == 2) { own = (m / (NR * 9)); r = (m / 9) % NR; k = m % 9; }   // consecutive messages -> one owner
      else { own = m % 16; r = (m / 16) % NR; k = m / (16 * NR); }            // lanes spread over owners
      const uint32_t dst = map_rank(smem_u32(rx + ((rank * NR + r) * 9 + k) * 16), own);
      if (MODE == 1) st_cl_v4(dst, v); else st_async_v4(dst, v, map_rank(smem_u32(bar), own));
    }
    if (MODE == 1) { cl_arrive(); cl_wait(); }
    else { if (tid == 0) mbar_wait(smem_u32(bar), 0); __syncthreads(); }
    long long t1 = clock64();
    if (tid == 0) acc += t1 - t0;
    __syncthreads();
    cl_arrive(); cl_wait();               // nobody re-inits its barrier while others may still push
    if (tid == 0) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(smem_u32(bar)));
  }
  if (tid == 0) out[blockIdx.x] = acc / iters;
}
void run(torch::Tensor out, int64_t mode, int64_t nr, int64_t iters) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = 16 * 8 * 144 + 64 + 64;
  if (mode == 0) { cudaFuncSetAttribute(kpush<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); kpush<0><<<16, 256, smem, st>>>(reinterpret_cast<long long*>(out.data_ptr<int64_t>()), nr, iters); }
  else if (mode == 1) { cudaFuncSetAttribute(kpush<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); kpush<1><<<16, 256, smem, st>>>(reinterpret_cast<long long*>(out.data_ptr<int64_t>()), nr, iters); }
  else if (mode == 3) { cudaFuncSetAttribute(kpush<3>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); kpush<3><<<16, 256, smem, st>>>(reinterpret_cast<long long*>(out.data_ptr<int64_t>()), nr, iters); }
  else { cudaFuncSetAttribute(kpush<2>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); kpush<2><<<16, 256, smem, st>>>(reinterpret_cast<long long*>(out.data_ptr<int64_t>()), nr, iters); }
}
"""
m = load_inline("attn_dsmem_push_v3", cpp_sources="void run(torch::Tensor out, int64_t mode, int64_t nr, int64_t iters);", cuda_sources=CUDA,
                functions=["run"], verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
out = torch.zeros(16, dtype=torch.int64, device="cuda")
GHZ = 1.83
for nr in (2,):
    row = []
    for mode, name in ((0, "spread"), (3, "lean8s map"), (2, "owner-major")):
        v = []
        for rep in range(5):
            m.run(out, mode, nr, 50); torch.cuda.synchronize(); v.append(statistics.median(out.tolist()))
        v.sort()
        row.append(f"{name} {v[2]:6.0f} clk ({v[2] / GHZ / 1000:.3f} us)")
    print(f"NR {nr} ({16 * nr * 9} msgs per CTA): " + " | ".join(row), flush=True)
