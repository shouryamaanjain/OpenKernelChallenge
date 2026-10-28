# DSMEM pair-exchange microbenchmark shaped like the wqy epilogue (agent_m256): 128 CTAs in clusters of 2, 384 threads
# (256 "consumers" hold 64 floats each = 64 KB per CTA to send), ~220 KB dynamic smem, 1 CTA/SM. Each CTA sends its
# 64 KB to the partner's receive area and waits for the partner's 64 KB. Per CTA (thread 0, clock64 / globaltimer):
# send start -> sends issued -> receive complete. Methods:
#   0 st.async from registers (256 threads x 16 x 16 B)            1 STS staging + 1 bulk copy per warpgroup (32 KB)
#   2 STS staging + 1 bulk copy per warp (8 x 8 KB)                3 STS staging + 1 bulk copy of 64 KB (thread 0)
#   4 STS staging + 16 bulk copies of 4 KB (thread 0)              5 st.async from 64 threads (same bytes)
#   6 plain st.shared::cluster.v4 + cluster barrier                 7 STS staging only (no transfer; reference)
# usage: python scratch/agent_m256/dsmx.py
import os, statistics, torch
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
DEV long long ck() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV void st_async4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void bulk_s2s(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void sts4(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
constexpr int RH = 32768;   // per warpgroup
template <int MODE>
__global__ void __launch_bounds__(384, 1) kern(long long* tl, float* out, int smem_bytes) {
  extern __shared__ __align__(1024) unsigned char smem[];
  const uint32_t sb = s2u(smem);
  const uint32_t stg = sb, recv = sb + 2 * RH, barb = sb + 4 * RH;   // staging [0, 64K), receive [64K, 128K)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t c; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barb));
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(barb), "r"(2 * RH) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  float v[64];
#pragma unroll
  for (int i = 0; i < 64; i++) v[i] = (float)(i * 3 + tid + c);
  long long g0 = 0, c0 = 0, c1 = 0;
  if (tid == 0) { g0 = gt(); c0 = ck(); }
  const int t = tid & 127, h = tid >> 7;
  const uint32_t rbar = mapa(barb, c ^ 1u);
  if (tid < 256) {
    if constexpr (MODE == 0) {
      const uint32_t dst = mapa(recv + h * RH + t * 16, c ^ 1u);
#pragma unroll
      for (int k = 0; k < 16; k++) st_async4(dst + k * 2048, v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3], rbar);
    } else if constexpr (MODE == 5) {
      if (tid < 64) {   // 64 threads send everything: 64 KB / 64 = 1 KB each
        const uint32_t dst = mapa(recv + tid * 16, c ^ 1u);
#pragma unroll 4
        for (int k = 0; k < 64; k++) st_async4(dst + k * 1024, v[k & 63], v[(k + 1) & 63], v[(k + 2) & 63], v[(k + 3) & 63], rbar);
      }
    } else if constexpr (MODE == 6) {
      const uint32_t dst = mapa(recv + h * RH + t * 16, c ^ 1u);
#pragma unroll
      for (int k = 0; k < 16; k++)
        asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dst + k * 2048), "f"(v[4 * k]), "f"(v[4 * k + 1]), "f"(v[4 * k + 2]), "f"(v[4 * k + 3]) : "memory");
    } else {
      const uint32_t s = stg + h * RH + t * 16;
#pragma unroll
      for (int k = 0; k < 16; k++) sts4(s + k * 2048, v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if constexpr (MODE == 1) {
        asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
        if (t == 0) bulk_s2s(mapa(recv + h * RH, c ^ 1u), stg + h * RH, RH, rbar);
      } else if constexpr (MODE == 2) {
        __syncwarp();
        // warp w's 8 KB chunk: k-slots of this warp are strided; send the contiguous 8 KB region [w * 8 KB, +8 KB)
        // (needs all warps' stores: use a CTA barrier among the 256 senders)
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (lane == 0) bulk_s2s(mapa(recv + warp * 8192, c ^ 1u), stg + warp * 8192, 8192, rbar);
      } else if constexpr (MODE == 3) {
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (tid == 0) bulk_s2s(mapa(recv, c ^ 1u), stg, 2 * RH, rbar);
      } else if constexpr (MODE == 4) {
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (tid == 0) for (int k = 0; k < 16; k++) bulk_s2s(mapa(recv + k * 4096, c ^ 1u), stg + k * 4096, 4096, rbar);
      }
    }
  }
  if (tid == 0) c1 = ck();
  if constexpr (MODE == 6) {
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else if constexpr (MODE == 7) {
    __syncthreads();
  } else {
    if (tid == 0) {
      // the 64 KB this CTA receives (MODE 5 counts the same 64 KB)
      asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(barb) : "memory");
    }
  }
  if (tid == 0) {
    const long long c2 = ck(), g2 = gt();
    tl[blockIdx.x * 4 + 0] = c1 - c0;   // issue clocks
    tl[blockIdx.x * 4 + 1] = c2 - c0;   // until received
    tl[blockIdx.x * 4 + 2] = g2 - g0;   // ns until received
    out[blockIdx.x] = ((float*)(smem + 2 * RH))[5];
  }
  // keep the CTA (and its smem) alive until the partner has received everything (bulk copies read our staging)
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
void run(torch::Tensor tl, torch::Tensor out, int64_t mode, int64_t smem) {
  void* fs[8] = {(void*)kern<0>, (void*)kern<1>, (void*)kern<2>, (void*)kern<3>, (void*)kern<4>, (void*)kern<5>, (void*)kern<6>, (void*)kern<7>};
  void* f = fs[mode];
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(128); lc.blockDim = dim3(384); lc.dynamicSmemBytes = smem; lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1]; at_[0].id = cudaLaunchAttributeClusterDimension;
  at_[0].val.clusterDim.x = 2; at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1;
  lc.attrs = at_; lc.numAttrs = 1;
  void* args[3]; long long* a0 = (long long*)tl.data_ptr(); float* a1 = (float*)out.data_ptr(); int a2 = (int)smem;
  args[0] = &a0; args[1] = &a1; args[2] = &a2;
  cudaError_t e = cudaLaunchKernelExC(&lc, f, args);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
'''
ext = load_inline("dsmx_m256", cpp_sources="void run(torch::Tensor tl, torch::Tensor out, int64_t mode, int64_t smem);", cuda_sources=src,
                  functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
import fcntl
_lk = open('/work/.gpu.lock', 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)
tl = torch.zeros(128 * 4, dtype=torch.int64, device="cuda")
out = torch.zeros(128, device="cuda")
names = ["st.async regs 256 thr", "bulk 32 KB per WG", "bulk 8 KB per warp", "bulk 64 KB thread 0", "bulk 16 x 4 KB thr 0",
         "st.async 64 threads", "st.shared::cluster", "STS only (ref)"]
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for smem in (140 * 1024, 220 * 1024):
    for mode in range(8):
        iss, rec, ns = [], [], []
        for rep in range(25):
            FL.sum(); torch.cuda.synchronize()
            ext.run(tl, out, mode, smem); torch.cuda.synchronize()
            d = tl.view(128, 4).cpu().double()
            iss.append(float(d[:, 0].median())); rec.append(float(d[:, 1].median())); ns.append(float(d[:, 2].max()))
        print(f"smem {smem // 1024:3d} KB  {names[mode]:22s}: issue {statistics.median(iss):6.0f} clk | received {statistics.median(rec):6.0f} clk (median CTA) | max CTA {statistics.median(ns) / 1e3:5.2f} us", flush=True)
