# Pair-exchange cost model (agent_m256): 128 CTAs in clusters of 2 (256 threads, 220 KB smem, 1 CTA/SM); each CTA
# holds 64 floats per consumer thread (64 KB) and must deliver them to its partner. Questions: is the DSMEM cost an
# aggregate network limit (then fewer simultaneous exchanges are faster) and how fast is the L2 path?
#   mode 0: st.async from registers (DSMEM)
#   mode 1: L2 path: st.global.v4 (16 per thread) -> bar -> thread 0 fence + st.release.gpu flag = epoch; partner polls
#           ld.acquire.gpu, bar, ld.global.v4 x 16 (into registers, summed)
#   mode 2: half DSMEM (st.async, first 8 chunks) + half L2 (last 8 chunks)
# FRAC f: only clusters with cluster_id % f == 0 exchange (others exit at once).
# Per CTA thread-0 clock64 from send start to "received" (median over active CTAs) and max globaltimer span.
import os, statistics, torch, fcntl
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
constexpr int RH = 32768;
template <int MODE>
__global__ void __launch_bounds__(256, 1) kern(long long* tl, float* out, float* stg, int* flags, int epoch, int frac) {
  extern __shared__ __align__(1024) unsigned char smem[];
  const uint32_t sb = s2u(smem);
  const uint32_t recv = sb, barb = sb + 2 * RH;
  const int tid = threadIdx.x;
  uint32_t c; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
  const int pair = blockIdx.x >> 1;
  if (pair % frac != 0) return;   // inactive pair (both CTAs exit)
  const uint32_t dsm_bytes = MODE == 0 ? 2 * RH : (MODE == 2 ? RH : 0);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barb));
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(barb), "r"(dsm_bytes) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  float v[64];
#pragma unroll
  for (int i = 0; i < 64; i++) v[i] = (float)(i * 3 + tid + c);
  long long g0 = 0, c0 = 0;
  if (tid == 0) { g0 = gt(); c0 = ck(); }
  const int t = tid & 127, h = tid >> 7;
  const uint32_t rbar = mapa(barb, c ^ 1u);
  float acc = 0.f;
  // L2 staging: stg[pair][rank][h][16][128 threads][4 floats]
  float* mine = stg + ((size_t)(pair * 2 + c) * 2 + h) * 16 * 512;
  const float* theirs = stg + ((size_t)(pair * 2 + (c ^ 1)) * 2 + h) * 16 * 512;
  constexpr int K0 = MODE == 1 ? 0 : (MODE == 2 ? 8 : 16);   // chunks [0, K0) via DSMEM, [K0, 16) via L2
  if (tid < 256) {
    if constexpr (K0 > 0) {
      const uint32_t dst = mapa(recv + h * RH + t * 16, c ^ 1u);
#pragma unroll
      for (int k = 0; k < K0; k++) st_async4(dst + k * 2048, v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3], rbar);
    }
    if constexpr (K0 < 16) {
#pragma unroll
      for (int k = K0; k < 16; k++)
        asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(mine + k * 512 + t * 4), "f"(v[4 * k]), "f"(v[4 * k + 1]), "f"(v[4 * k + 2]), "f"(v[4 * k + 3]) : "memory");
    }
  }
  if constexpr (K0 < 16) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(flags + pair * 2 + c), "r"(epoch) : "memory");
      int f;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(flags + pair * 2 + (c ^ 1)) : "memory"); } while (f < epoch);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (tid < 256) {
#pragma unroll
      for (int k = K0; k < 16; k++) {
        float4 r;
        asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(theirs + k * 512 + t * 4) : "memory");
        acc += r.x + r.y + r.z + r.w;
      }
    }
  }
  if constexpr (K0 > 0) {
    if (tid < 256) {
      asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(barb) : "memory");
      for (int k = 0; k < K0; k++) acc += ((const float*)(smem + h * RH + k * 2048 + t * 16))[0];
    }
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (tid == 0) {
    const long long c2 = ck(), g2 = gt();
    tl[blockIdx.x * 4 + 1] = c2 - c0;
    tl[blockIdx.x * 4 + 2] = g2 - g0;
  }
  if (tid < 256 && acc == 12345.f) out[blockIdx.x] = acc;
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
void run(torch::Tensor tl, torch::Tensor out, torch::Tensor stg, torch::Tensor flags, int64_t mode, int64_t epoch, int64_t frac) {
  void* fs[3] = {(void*)kern<0>, (void*)kern<1>, (void*)kern<2>};
  void* f = fs[mode];
  const int smem = 220 * 1024;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(128); lc.blockDim = dim3(256); lc.dynamicSmemBytes = smem; lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1]; at_[0].id = cudaLaunchAttributeClusterDimension;
  at_[0].val.clusterDim.x = 2; at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1;
  lc.attrs = at_; lc.numAttrs = 1;
  long long* a0 = (long long*)tl.data_ptr(); float* a1 = (float*)out.data_ptr(); float* a2 = (float*)stg.data_ptr();
  int* a3 = (int*)flags.data_ptr(); int a4 = (int)epoch, a5 = (int)frac;
  void* args[6] = {&a0, &a1, &a2, &a3, &a4, &a5};
  cudaError_t e = cudaLaunchKernelExC(&lc, f, args);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
'''
ext = load_inline("dsmx2_m256", cpp_sources="void run(torch::Tensor tl, torch::Tensor out, torch::Tensor stg, torch::Tensor flags, int64_t mode, int64_t epoch, int64_t frac);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
_lk = open('/work/.gpu.lock', 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)
tl = torch.zeros(128 * 4, dtype=torch.int64, device="cuda")
out = torch.zeros(128, device="cuda")
stg = torch.zeros(128 * 2 * 16 * 512 * 2, dtype=torch.float32, device="cuda")
flags = torch.zeros(256, dtype=torch.int32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
names = ["DSMEM st.async 64 KB", "L2 st/flag/ld 64 KB", "half DSMEM + half L2"]
epoch = 0
for frac in (1, 2, 4, 8):
    for mode in range(3):
        rec, ns = [], []
        for rep in range(25):
            epoch += 1
            tl.zero_(); FL.sum(); torch.cuda.synchronize()
            ext.run(tl, out, stg, flags, mode, epoch, frac); torch.cuda.synchronize()
            d = tl.view(128, 4).cpu().double()
            act = d[:, 1] > 0
            rec.append(float(d[act, 1].median())); ns.append(float(d[act, 2].max()))
        print(f"active 1/{frac} ({128 // frac:3d} CTAs) {names[mode]:22s}: received {statistics.median(rec):6.0f} clk (median CTA) | max CTA {statistics.median(ns) / 1e3:5.2f} us", flush=True)
