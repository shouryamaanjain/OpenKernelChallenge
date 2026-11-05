#define RTS_LIST RTSL(8, 8, 0, 128) RTSL(16, 8, 0, 128) RTSL(32, 8, 0, 128) RTSL(8, 8, 0, 0) RTSL(16, 8, 0, 0) RTSL(32, 8, 0, 0)
// rts (agent_router4): router GEMM for small m (m <= T, T = 16 / 32 tokens; x BF16 [m, 8192], W FP32 [256, 8192] as
// BF16 hi + lo, FP32 out). The small-m router kernels before (rrt / rq zck / rtc2) reduce their K split inside
// 16-CTA clusters (launch / placement ~0.35 us + DSMEM sum ~0.2 us on the H200 at m = 8) or fall back to rtc2.
// rts is rtz's structure without clusters:
//  - 128 work CTAs = 8 m64 W tiles (32 experts, hi / lo rows) x 16 K ranges of 8 k-blocks, plain launch, one CTA per
//    SM (the smem request forces it); W tile (pre-packed like rtz) and x tile (T token rows, rows >= m zero-filled)
//    resident in 128B-swizzled shared memory, all copies issued at t = 0 by the consumer warpgroup (cp.async, lean
//    constant-stride mapping), one mbarrier per k-block;
//  - SS wgmma m64nTk16 (A = W rows, B = x tokens), hi and lo of an expert folded in registers;
//  - fp32 red.global.add.v4 of the CTA's [m][32] partial into the output;
//  - the output zeroing is done by NZ = 4 extra CTAs (blockIdx >= 128, the otherwise idle SMs) that do nothing else:
//    they zero their tiles and publish the call epoch (per-CTA tick counters, rtw's protocol) within ~1 us, while an
//    extra epoch warp in every work CTA polls for it from t = 0, so the red.adds never wait at the end.
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

namespace rts {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B (8 rows of 128 B)
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV void red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// D[64 x T] += A[64 x 16] (smem) * B[16 x T] (smem), both K-major 128B-swizzled
template <int T> DEV void wgmma_ss(float* d, uint64_t a, uint64_t b);
template <> DEV void wgmma_ss<8>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<16>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(a), "l"(b));
}

template <int T, int KBC>
struct Geo {
  static constexpr int NCT = 128, NTH = NCT + 32;   // one consumer warpgroup (+ copy issue) and an epoch warp
  static constexpr int S = 128 / KBC, NW = 8 * S, NZ = 4;   // work CTAs, zeroing CTAs (2 W tiles each)
  static constexpr int XT = T * 128, WT = 64 * 128, STAGE = XT + WT;   // stage: [x T rows][W 64 rows], 128 B rows
  static constexpr int RING = KBC * STAGE;           // everything resident
  static constexpr int PS = 36, PB = T * PS * 4;     // staging [token][32 experts + 4] (aliases the ring)
  static constexpr int OFF_BAR = RING > PB ? RING : PB;
  static constexpr int NEED = 1024 + OFF_BAR + (KBC + 2) * 8 + 16;
  static constexpr int SMEM = NEED > 120 * 1024 ? NEED : 120 * 1024;   // one CTA per SM
  static constexpr int XI = (T * 8 + NCT - 1) / NCT, WI = 512 / NCT;   // chunks per consumer thread and stage
  static_assert(T == 8 || T == 16 || T == 32, "T");
  static_assert(XT % 1024 == 0 && 128 % KBC == 0 && NW + NZ <= 132, "shape");
};

// ABL (timing ablations, inexact): 1 no wgmma, 2 no reds, 4 no W copies, 8 no x copies
// OPT: 128 = W-tile-fastest CTA order (the 8 CTAs sharing an x tile are consecutive), else K range fastest
template <int T, int KBC, int ABL, int OPT>
__global__ void __launch_bounds__(160, 1)
kern(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ tick,
     unsigned* __restrict__ ready, int m, long long* __restrict__ tl) {
  using GG = Geo<T, KBC>;
  constexpr int NCT = GG::NCT, S = GG::S, NW = GG::NW;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  float* P = (float*)smem;
  uint64_t* full = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* rdy = full + KBC;
  unsigned* epsh = (unsigned*)(rdy + 1);
  const int tid = threadIdx.x;
  long long* tlc = tl ? tl + (size_t)blockIdx.x * 16 : nullptr;
  if (tlc && tid == 0) tlc[0] = gtime();
  if ((int)blockIdx.x >= NW) {
    // zeroing CTA z: W tiles 2 z, 2 z + 1 -> output columns [64 z, 64 z + 64) of rows < m; then publish both epochs
    const int z = (int)blockIdx.x - NW;
    if (tid == 0) *epsh = atomicAdd(tick + blockIdx.x, 1u) + 1u;
    for (int q = tid; q < m * 16; q += GG::NTH)
      *(float4*)(out + (size_t)(q >> 4) * 256 + 64 * z + 4 * (q & 15)) = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned ep = *(volatile unsigned*)epsh;
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + 2 * z), "r"(ep) : "memory");
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + 2 * z + 1), "r"(ep) : "memory");
      if (tlc) tlc[6] = gtime();
    }
    return;
  }
  const int ks = (OPT & 128) ? (int)blockIdx.x / 8 : (int)blockIdx.x % S;
  const int rg = (OPT & 128) ? (int)blockIdx.x % 8 : (int)blockIdx.x / S;
  const int kb0 = ks * KBC;
  if (tid == 0) {
    for (int j = 0; j < KBC; j++) mbar_init(s2u(&full[j]), NCT);
    mbar_init(s2u(rdy), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= NCT) {   // epoch warp: poll from t = 0 for the zeroing CTA's epoch of this W tile
    if (tid == NCT) {
      const unsigned ep = atomicAdd(tick + blockIdx.x, 1u) + 1u;
      unsigned v;
      long long spins = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + rg) : "memory");
        if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
      } while ((int)(v - ep) < 0);
      if (tlc) tlc[6] = gtime();
      mbar_arrive(s2u(rdy));
    }
    return;
  }
  // copies: thread li owns chunk column li & 7 and rows (li >> 3) + 16 i of the stage (same swizzle phase for all)
  {
    const int r0 = tid >> 3, c = tid & 7;
    const uint32_t cofs = (uint32_t)((c ^ (r0 & 7)) << 4);
    const __nv_bfloat16* xs[GG::XI];
    uint32_t xz[GG::XI];
#pragma unroll
    for (int i = 0; i < GG::XI; i++) {
      const int tok = r0 + 16 * i;   // T = 8: threads with r0 >= 8 have no x row (skipped below)
      xs[i] = x + (size_t)(tok < m ? tok : 0) * 8192 + (size_t)kb0 * 64 + c * 8;
      xz[i] = tok < m ? 16u : 0u;
    }
    const __nv_bfloat16* ws = wp + ((size_t)rg * 128 + kb0) * 4096 + (size_t)r0 * 64 + c * 8;
#pragma unroll
    for (int j = 0; j < KBC; j++) {
      const uint32_t st = sb + j * GG::STAGE + (uint32_t)r0 * 128 + cofs;
      if (!(ABL & 8)) {
#pragma unroll
        for (int i = 0; i < GG::XI; i++)
          if (T >= 16 || r0 + 16 * i < T) cp16(st + i * 16 * 128, xs[i] + j * 64, xz[i]);
      }
      if (!(ABL & 4)) {
#pragma unroll
        for (int i = 0; i < GG::WI; i++) cp16(st + GG::XT + i * 16 * 128, ws + (size_t)j * 4096 + i * 16 * 64, 16u);
      }
      cp_arrive(s2u(&full[j]));
    }
  }
  if (tlc && tid == 0) tlc[1] = gtime();
  float acc[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int j = 0; j < KBC; j++) {
    mbar_wait(s2u(&full[j]), 0);
    if (tlc && tid == 0) { if (j == 0) tlc[2] = gtime(); if (j < 8) tlc[8 + j] = gtime(); }
    const uint32_t xa = sb + j * GG::STAGE, wa = xa + GG::XT;
    if (!(ABL & 1)) {
#pragma unroll
      for (int i = 0; i < T / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
      wg_fence();
#pragma unroll
      for (int s = 0; s < 4; s++) wgmma_ss<T>(acc, make_desc(wa + s * 32), make_desc(xa + s * 32));
      wg_commit();
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < T / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tlc && tid == 0) tlc[3] = gtime();
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");   // the ring is free (staging aliases it)
  {
    const int w = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3, col = 8 * w + g;
#pragma unroll
    for (int j = 0; j < T / 8; j++) {
      const int tok = 8 * j + 2 * t;
      P[tok * GG::PS + col] = acc[4 * j] + acc[4 * j + 2];
      P[(tok + 1) * GG::PS + col] = acc[4 * j + 1] + acc[4 * j + 3];
    }
  }
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");
  mbar_wait(s2u(rdy), 0);
  if (tlc && tid == 0) tlc[4] = gtime();
  if (!(ABL & 2)) {
#pragma unroll
    for (int idx = tid; idx < T * 8; idx += NCT) {
      const int tok = idx >> 3, q = idx & 7;
      const float4 v = *(const float4*)(P + tok * GG::PS + 4 * q);
      if (tok < m) red4(out + (size_t)tok * 256 + 32 * rg + 4 * q, v);
    }
  }
  if (tlc && tid == 0) { tlc[5] = gtime(); unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); tlc[7] = sm; }
}
}  // namespace rts

// wp: packed BF16 hi / lo [8 m64 tiles][128 k-blocks][64 rows][64 k] (rtz's pack); x: BF16 [m, 8192], m <= T;
// out: FP32 [m, 256]; tick: int32 [>= 132]; ready: int32 [>= 8]; tl: int64 [132 * 16] or empty.
void rts_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t T, int64_t KBC, int64_t ABL, int64_t OPT) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && wp.numel() == (int64_t)256 * 8192 * 2 && m >= 1 && m <= T, "rts: router shape");
  const int G = 8 * (128 / (int)KBC) + 4;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= 8, "rts: tick / ready too small");
  long long* tlp = tl.numel() >= (int64_t)G * 16 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTSL(t, kbc, abl, opt)                                                                                     \
  if (T == t && KBC == kbc && ABL == abl && OPT == opt) {                                                           \
    using GG = rts::Geo<t, kbc>;                                                                                    \
    auto kf = rts::kern<t, kbc, abl, opt>;                                                                          \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, GG::NTH, GG::SMEM, st>>>((const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(),       \
                                     out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rts launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
#ifndef RTS_LIST
#define RTS_LIST RTSL(8, 8, 0, 128) RTSL(16, 8, 0, 128) RTSL(32, 8, 0, 128) RTSL(8, 8, 0, 0) RTSL(16, 8, 0, 0) RTSL(32, 8, 0, 0)
#endif
  RTS_LIST
  TORCH_CHECK(false, "rts: no instantiation T=", T, " KBC=", KBC, " ABL=", ABL, " OPT=", OPT);
}
