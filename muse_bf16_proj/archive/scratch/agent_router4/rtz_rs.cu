// rtz (agent_router4): router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, FP32 out).
// The router kernels before (rtw / rtws / rtc2 / rtx) feed their tiles by TMA, whose per-SM rate is capped at ~50 GB/s
// for L2-resident data (H100 micro-benchmark: 128 KB per SM in 2.8 us vs 1.3 us by cp.async / LDG). rtz moves every
// operand with plain per-thread copies, all issued at t = 0 (nothing is reused, so no ring and no empty barriers):
//  - W hi / lo, pre-packed in prepare() in wgmma A-fragment order (64 rows = 32 experts: rows 16 w + g = hi of expert
//    8 w + g, rows 16 w + 8 + g = its lo), is loaded by LDG.128 straight into registers (RS wgmma: no smem traffic);
//  - x (128 tokens x the CTA's K range) is copied by cp.async 16 B chunks into a resident 128B-swizzled K-major tile
//    (the wgmma B operand, N = 128 tokens), one mbarrier per k-block (cp.async.mbarrier.arrive.noinc).
// CTA = 128 tokens x RW m64 W tiles (RW consumer warpgroups) x KBC k-blocks (KQ > 1: the CTA's k-blocks are split over
// KQ warpgroups per W tile, summed in shared memory). hi and lo of an expert sit in one thread's accumulator (rows
// g and g + 8) and are added before the epilogue, which stages the CTA's fp32 partial [128 tokens][32 RW experts] in
// shared memory and adds it into the output with red.global.add.v4.f32. K range 0 of each output tile zeroes the tile
// at the start and publishes the call epoch (rtw's protocol: tick = per-CTA call counter, ready = per-tile epoch); the
// other CTAs' helper warpgroup waits for it while the consumers compute.
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

namespace rtz {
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
DEV uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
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

#define RTZ_F8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
// D[64 x 128] += A[64 x 16] (registers, m16n8k16 A-fragment layout per warp) * B[16 x 128] (smem descriptor)
DEV void wgmma_rs128(float* d, const uint4& a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
               "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
               "{%64, %65, %66, %67}, %68, 1, 1, 1, 0; }"
               : RTZ_F8(0), RTZ_F8(8), RTZ_F8(16), RTZ_F8(24), RTZ_F8(32), RTZ_F8(40), RTZ_F8(48), RTZ_F8(56)
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(b));
}

template <int RW, int KQ, int KBC>
struct Geo {
  static constexpr int NWG = RW * KQ, NCT = NWG * 128, NTH = NCT + 128;   // consumers + 1 helper warpgroup
  static constexpr int KBW = KBC / KQ;            // k-blocks per consumer warpgroup
  static constexpr int XT = 128 * 128;            // one x k-block: 128 tokens x 64 k bf16 (128B swizzle)
  static constexpr int XS = KBC * XT;
  static constexpr int PS = 32 * RW + 4;          // staging row stride (floats): conflict-free fragment stores
  static constexpr int PB = KQ * 128 * PS * 4;
  static constexpr int OFF_P = XS, OFF_BAR = XS + PB;
  static constexpr int SMEM = 1024 + OFF_BAR + (KBC + 2) * 8 + 16;
  static_assert(KBC % KQ == 0 && 128 % KBC == 0 && (RW == 1 || RW == 2), "shape");
  static_assert(SMEM <= 232448, "shared memory");
};

// ABL (timing ablations, inexact): 1 no wgmma, 2 no reds, 4 no W loads, 8 no x loads
template <int RW, int KQ, int KBC, int D, int ABL>
__global__ void __launch_bounds__((RW * KQ + 1) * 128, 1)
kern(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ tick,
     unsigned* __restrict__ ready, int m, long long* __restrict__ tl) {
  using GG = Geo<RW, KQ, KBC>;
  constexpr int NWG = GG::NWG, NCT = GG::NCT, KBW = GG::KBW, RG = 8 / RW, S = 128 / KBC, Q = 8 * RW;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  float* P = (float*)(smem + GG::OFF_P);
  uint64_t* xbar = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* rdy = xbar + KBC;
  unsigned* epsh = (unsigned*)(rdy + 1);
  const int tid = threadIdx.x;
  const int ks = blockIdx.x % S, tile = blockIdx.x / S;   // tile = tt * RG + rg
  const int rg = tile % RG, tt = tile / RG;
  const int t0 = tt * 128, e0 = rg * 32 * RW, kb0 = ks * KBC;
  long long* tlc = tl ? tl + (size_t)blockIdx.x * 16 : nullptr;
  if (tlc && tid == 0) tlc[0] = gtime();
  if (tid == 0) {
    for (int j = 0; j < KBC; j++) mbar_init(s2u(&xbar[j]), RW * 128);
    mbar_init(s2u(rdy), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= NCT) {
    // helper warpgroup: call epoch; K range 0 zeroes the output tile and publishes the epoch, the others wait for it
    if constexpr (NWG >= 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    const int h = tid - NCT;
    if (h == 0) *epsh = atomicAdd(tick + blockIdx.x, 1u) + 1u;
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const unsigned ep = *(volatile unsigned*)epsh;
    if (ks == 0) {
      const int rows = min(128, m - t0);
      for (int q = h; q < rows * Q; q += 128)
        *(float4*)(out + (size_t)(t0 + q / Q) * 256 + e0 + 4 * (q % Q)) = make_float4(0.f, 0.f, 0.f, 0.f);
      __threadfence();
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (h == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(ep) : "memory");
    } else if (h == 0) {
      unsigned v;
      long long spins = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
        if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
      } while ((int)(v - ep) < 0);
    }
    if (h == 0) {
      if (tlc) tlc[6] = gtime();
      mbar_arrive(s2u(rdy));
    }
    return;
  }
  if constexpr (NWG >= 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int c = tid >> 7, rw = c % RW, kq = c / RW;
  const int w = (tid >> 5) & 3, l = tid & 31;
  const int li = rw * 128 + (tid & 127);   // x loader index among the RW warpgroups of this K phase
  const uint4* wsrc = wp + ((size_t)(rg * RW + rw) * 128 + kb0 + kq * KBW) * 4 * 128 + w * 32 + l;
  uint4 a[KBW][4];
  // k-block j of this warpgroup's K phase: its 4 W fragments (registers) and its share of the x tile (cp.async)
  auto issue = [&](const int j) {
    const int jj = kq * KBW + j;
#pragma unroll
    for (int s = 0; s < 4; s++) a[j][s] = (ABL & 4) ? make_uint4(0u, 0u, 0u, 0u) : ldg16(wsrc + (j * 4 + s) * 128);
    if (!(ABL & 8)) {
#pragma unroll
      for (int i = 0; i < 8 / RW; i++) {
        const int q = li + i * RW * 128, r = q >> 3, cc = q & 7, tok = t0 + r;
        const __nv_bfloat16* src = x + (size_t)(tok < m ? tok : 0) * 8192 + (kb0 + jj) * 64 + cc * 8;
        cp16(sb + jj * GG::XT + r * 128 + ((cc ^ (r & 7)) << 4), src, tok < m ? 16u : 0u);
      }
    }
    cp_arrive(s2u(&xbar[jj]));
  };
  // issue window: D k-blocks in flight; k-block j + D goes out once k-block j's wgmma group is issued (its W
  // registers have landed), so the data arrives in k-block order instead of all at the end
#pragma unroll
  for (int j = 0; j < D && j < KBW; j++) issue(j);
  if (tlc && tid == 0) tlc[1] = gtime();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
#pragma unroll
  for (int j = 0; j < KBW; j++) {
    const int jj = kq * KBW + j;
    mbar_wait(s2u(&xbar[jj]), 0);
    if (tlc && tid == 0 && j == 0) tlc[2] = gtime();
    if (!(ABL & 1)) {
#pragma unroll
      for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
      wg_fence();
#pragma unroll
      for (int s = 0; s < 4; s++) wgmma_rs128(acc, a[j][s], make_desc(sb + jj * GG::XT + s * 32));
      wg_commit();
    } else {
#pragma unroll
      for (int s = 0; s < 4; s++) acc[s] += __uint_as_float(a[j][s].x ^ a[j][s].y ^ a[j][s].z ^ a[j][s].w);
    }
    if (tlc && tid == 0 && j < 8) tlc[8 + j] = gtime();
    if (j + D < KBW) issue(j + D);
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tlc && tid == 0) tlc[3] = gtime();
  {   // fold hi + lo (rows g and g + 8) and stage P[kq][token][expert]
    const int g = l >> 2, t = l & 3, col = 32 * rw + 8 * w + g;
    float* pp = P + (size_t)kq * 128 * GG::PS;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int tok = 8 * j + 2 * t;
      pp[tok * GG::PS + col] = acc[4 * j] + acc[4 * j + 2];
      pp[(tok + 1) * GG::PS + col] = acc[4 * j + 1] + acc[4 * j + 3];
    }
  }
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");
  mbar_wait(s2u(rdy), 0);
  if (tlc && tid == 0) tlc[4] = gtime();
  if (!(ABL & 2)) {
#pragma unroll
    for (int idx = tid; idx < 128 * Q; idx += NCT) {
      const int tok = idx / Q, q = idx % Q;
      float4 v = *(const float4*)(P + tok * GG::PS + 4 * q);
#pragma unroll
      for (int k2 = 1; k2 < KQ; k2++) {
        const float4 u = *(const float4*)(P + (size_t)k2 * 128 * GG::PS + tok * GG::PS + 4 * q);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      if (t0 + tok < m) red4(out + (size_t)(t0 + tok) * 256 + e0 + 4 * q, v);
    }
  }
  if (tlc && tid == 0) { tlc[5] = gtime(); unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); tlc[7] = sm; }
}
}  // namespace rtz

// wp: packed BF16 hi / lo [8 m64 tiles][128 k-blocks][4 k16][4 warps][32 lanes][8] (see pack_rtz in the harness);
// x: BF16 [m, 8192]; out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles]; tl: int64 [grid * 8] or empty.
void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t RW, int64_t KQ, int64_t KBC, int64_t D, int64_t ABL) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && wp.numel() == (int64_t)256 * 8192 * 2 && m >= 1 && m <= 256, "rtz: router shape");
  const int TT = (m + 127) / 128, RG = 8 / (int)RW, S = 128 / (int)KBC, G = TT * RG * S;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= TT * RG, "rtz: tick / ready too small");
  long long* tlp = tl.numel() >= (int64_t)G * 16 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTZL(rw, kq, kbc, d, abl)                                                                                     \
  if (RW == rw && KQ == kq && KBC == kbc && D == d && ABL == abl) {                                                           \
    using GG = rtz::Geo<rw, kq, kbc>;                                                                               \
    auto kf = rtz::kern<rw, kq, kbc, d, abl>;                                                                          \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, GG::NTH, GG::SMEM, st>>>((const __nv_bfloat16*)x.data_ptr(), (const uint4*)wp.data_ptr(), out.data_ptr<float>(), \
                                     (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp);              \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtz launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
#ifndef RTZ_LIST
#define RTZ_LIST RTZL(1, 1, 8, 8, 0) RTZL(2, 1, 8, 8, 0)
#endif
  RTZ_LIST
  TORCH_CHECK(false, "rtz: no instantiation RW=", RW, " KQ=", KQ, " KBC=", KBC, " D=", D, " ABL=", ABL);
}
