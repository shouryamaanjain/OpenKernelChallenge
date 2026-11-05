"""In-kernel W stage loop replica (v29 run_w) with a TMA producer fed from L2, to find where a W stage's time goes
(compute-bound: per-SM cycles carry over from H100 to H200, same GH100 SM).
MODE 0: v29 (full wait, decode+wgmma, per-stage drain, empty arrive)
MODE 1: static data, no barriers, per-stage drain
MODE 2: pipelined release (no per-stage drain; slot s released after stage s+1's first commit group is in flight)
MODE 3: static data, no barriers, no drain (compute upper bound)
MODE 4: like 0, consumers skip the empty arrive (producer does not wait): arrive cost
"""
import os, sys, fcntl, statistics
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef DESCV
#define DESCV 0
#endif
#ifndef PWAIT
#define PWAIT 0
#endif
#ifndef PSLEEP
#define PSLEEP 64
#endif
#ifndef PSUSP
#define PSUSP 1000
#endif
#ifndef NSLOT_
#define NSLOT_ 4
#endif
#ifndef STAGE_
#define STAGE_ (32 * 1152)
#endif
constexpr int NSLOT = NSLOT_, GRAN = 1152, STAGE = STAGE_, WMT = 16, WST = WMT * GRAN;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ bool mbar_try1(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok; }
#ifdef FASTWAIT
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_dbg(uint32_t bar, uint32_t parity) {
#else
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
#endif
  const long long t0 = clock64();
  while (!mbar_try1(bar, parity)) if (clock64() - t0 > 4000000000ll) asm volatile("trap;"); }
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok; }
__device__ __forceinline__ bool mbar_try1s(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity), "r"(PSUSP) : "memory"); return ok; }
// producer-side wait: PWAIT 0 = spin, 1 = nanosleep backoff, 2 = try_wait with a suspend-time hint
__device__ __forceinline__ void mbar_wait_p(uint32_t bar, uint32_t parity) {
#if PWAIT == 0
  mbar_wait(bar, parity);
#elif PWAIT == 1
  while (!mbar_try1(bar, parity)) __nanosleep(PSLEEP);
#else
  while (!mbar_try1s(bar, parity)) {}
#endif
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
template <int N> __device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc); }
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32); }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
__device__ long long g_tr[64 * 8];
template <int NV, int MODE>
__global__ void __launch_bounds__(384, 1) wloop(const uint8_t* src, int units, long long* cyc, float* out) {
  extern __shared__ __align__(1024) unsigned char ring[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t ring_s = smem_u32(ring), bars_s = ring_s + NSLOT * STAGE;
  constexpr int NST = 32;
  constexpr uint32_t BYTES = WST + NV * 256;
  const bool stat = MODE == 1 || MODE == 3 || MODE == 6 || MODE == 8 || MODE == 11 || MODE == 12 || MODE == 20 || MODE == 21 || MODE == 23;
  const bool pload = MODE == 20 || MODE == 22;
  if (threadIdx.x == 0 && MODE >= 40 && MODE <= 44) {
    for (int v = 0; v < 8; v++) { mbar_init(bars_s + v * 8, 1); mbar_init(bars_s + (8 + v) * 8, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  } else if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, MODE == 7 ? 2 : 1); mbar_init(bars_s + (NSLOT + s) * 8, 8);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    mbar_init(bars_s + 3 * NSLOT * 8, 1);
    mbar_init(bars_s + 3 * NSLOT * 8 + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = units * NST;
  if (warp >= 8) {
    if (MODE == 7) {
      if (warp == 8 && lane == 0) {
        for (int n = 0; n < total; n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bars_s + (2 * NSLOT + slot) * 8) : "memory");
          mbar_expect_tx(bars_s + slot * 8, WST);
          tma_load(ring_s + slot * STAGE, src + (size_t)(n % 16) * STAGE, WST, bars_s + slot * 8);
        }
      } else if (warp == 10 && lane == 0) {
        for (int n = 0; n < total; n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);
          mbar_expect_tx(bars_s + slot * 8, NV * 256);
          tma_load(ring_s + slot * STAGE + WST, src + (size_t)(n % 16) * STAGE + WST, NV * 256, bars_s + slot * 8);
        }
      } else if (warp == 9) {
        // reducer-like: waits on a barrier phase that completes only at the end
        mbar_wait(bars_s + 3 * NSLOT * 8, 0);
      } else if (warp == 11) {
        volatile int* flag = reinterpret_cast<volatile int*>(cyc + 132 * 8 + blockIdx.x);  // never set
        while (!__all_sync(0xffffffffu, *flag != 0)) { __nanosleep(200); if (*reinterpret_cast<volatile int*>(ring + NSLOT * STAGE + 3 * NSLOT * 8 + 8)) break; }
      }
      return;
    }
    if (MODE == 8 && warp == 8 && lane == 0) {
      for (int n = 0; n < NSLOT; n++) {  // the static slots, once
        mbar_expect_tx(bars_s + n * 8, BYTES);
        const uint8_t* s0 = src + (size_t)n * STAGE;
        tma_load(ring_s + n * STAGE, s0, WST, bars_s + n * 8);
        tma_load(ring_s + n * STAGE + WST, s0 + WST, NV * 256, bars_s + n * 8);
      }
      const uint32_t dum = ring_s + NSLOT * STAGE + 3 * NSLOT * 8 + 128, dbar = bars_s + 3 * NSLOT * 8 + 8;
      int dph = 0;
      for (int n = 0; n < total; n++) {
        const int slot = n % NSLOT;
        mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
        mbar_expect_tx(dbar, BYTES);
        const uint8_t* s0 = src + (size_t)(n % 16) * STAGE;
        tma_load(dum + (n & 1) * STAGE, s0, WST, dbar);
        tma_load(dum + (n & 1) * STAGE + WST, s0 + WST, NV * 256, dbar);
        mbar_wait(dbar, dph); dph ^= 1;
      }
      return;
    }
    if (MODE >= 40 && MODE <= 44) {
      if (warp == 8 && lane == 0) {
        constexpr int KC = (MODE == 41 || MODE == 43 || MODE == 44) ? 2 : 1;
        constexpr int VS = MODE == 40 ? 18432 : STAGE;
        constexpr int NV_S = MODE == 40 ? 2 * NSLOT : NSLOT;
        const int ntot = units * (2 * NST / KC);
        for (int n = 0; n < ntot; n++) {
          const int slot = n % NV_S, w = n & 1, c0 = ((n % (2 * NST / KC)) >> 1) * KC;
          mbar_wait_p(bars_s + (8 + slot) * 8, ((n / NV_S) & 1) ^ 1);
          if (MODE == 43 && n >= NV_S) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bars_s + slot * 8) : "memory"); continue; }
          mbar_expect_tx(bars_s + slot * 8, KC * (8 * GRAN + NV * 256));
          for (int j = 0; j < KC; j++) {
            const uint8_t* st = src + (size_t)((c0 + j) % 16) * STAGE;
            tma_load(ring_s + slot * VS + j * 8 * GRAN, st + w * 8 * GRAN, 8 * GRAN, bars_s + slot * 8);
            tma_load(ring_s + slot * VS + KC * 8 * GRAN + j * NV * 256, st + WST, NV * 256, bars_s + slot * 8);
          }
        }
      }
      return;
    }
    if (warp == 8 && lane == 0) {
      const int nload = (stat && !pload) ? NSLOT : total;
      for (int n = 0; n < nload; n++) {
        const int slot = n % NSLOT;
        if (MODE != 4) mbar_wait_p(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
        mbar_expect_tx(bars_s + slot * 8, BYTES);
#ifdef TRW
        if (blockIdx.x == 0 && n < 64) g_tr[n * 8 + 0] = clock64();
#endif
        const uint8_t* s = src + (size_t)(n % 16) * STAGE;
        tma_load(ring_s + slot * STAGE, s, WST, bars_s + slot * 8);
        tma_load(ring_s + slot * STAGE + WST, s + WST, NV * 256, bars_s + slot * 8);
      }
    }
    return;
  }
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
  if (stat) {
    for (int s = 0; s < NSLOT; s++) mbar_wait(bars_s + s * 8, 0);
  }
  float tot = 0.f;
  long long twait = 0, tdrain = 0, tarr = 0;
  const long long t0 = clock64();
#ifdef STAGC
  if (MODE >= 40 && wg == 1) { const long long ts = clock64(); while (clock64() - ts < STAGC) {} }
#endif
  bool rdy_carry = false;
  for (int u = 0; u < units; u++) {
    float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
    for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
    if constexpr (MODE >= 5 && MODE <= 8) {
#pragma unroll 1
      for (int st = 0; st < NST; st++) {
        const int n = u * NST + st, slot = n % NSLOT;
        if (MODE == 5) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
        const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
        const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
        const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
        uint4 qa[2], qb[2];
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
          qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
        }
        const uint32_t bb = ring_s + slot * STAGE + WST + (lane >> 3) * 128 + (lane & 7) * 16;
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s4 = 0; s4 < 4; s4++) {
            const int ks = 4 * jj + s4;
            uint32_t b[NV / 4];
#pragma unroll
            for (int h = 0; h < NV / 16; h++) ldsm4(bb + ks * (NV / 8) * 256 + h * 512, b[4 * h], b[4 * h + 1], b[4 * h + 2], b[4 * h + 3]);
            uint32_t a[8];
            dequant(sel4(qa[jj], s4), Sga, Sha, a[0], a[1], a[2], a[3]);
            dequant(sel4(qb[jj], s4), Sgb, Shb, a[4], a[5], a[6], a[7]);
#pragma unroll
            for (int t = 0; t < NV / 8; t++) {
              mma16816(acc0 + 4 * t, a[0], a[1], a[2], a[3], b[2 * t], b[2 * t + 1]);
              mma16816(acc1 + 4 * t, a[4], a[5], a[6], a[7], b[2 * t], b[2 * t + 1]);
            }
          }
        }
        if (MODE == 5) mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      }
    } else if constexpr (MODE == 15) {
#pragma unroll 1
      for (int st = 0; st < NST; st += 2) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int n = u * NST + st + h, slot = n % NSLOT;
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          const uint64_t d0 = bdesc(ring_s + slot * STAGE + WST);
          const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
          const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
          const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
          const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
          uint4 qa[2], qb[2];
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
            qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
          }
          constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
            const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
            for (int s0 = 0; s0 < 4; s0 += GS) {
              uint32_t A[GS][8];
#pragma unroll
              for (int uu = 0; uu < GS; uu++) {
                dequant(sel4(qa[jj], s0 + uu), Sga, Sha, A[uu][0], A[uu][1], A[uu][2], A[uu][3]);
                dequant(sel4(qb[jj], s0 + uu), Sgb, Shb, A[uu][4], A[uu][5], A[uu][6], A[uu][7]);
              }
              wg_fence();
#pragma unroll
              for (int uu = 0; uu < GS; uu++) {
                const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4)));
                wgmma<NV>(acc0, A[uu][0], A[uu][1], A[uu][2], A[uu][3], desc);
                wgmma<NV>(acc1, A[uu][4], A[uu][5], A[uu][6], A[uu][7], desc);
              }
              wg_commit();
              wg_wait<1>();
            }
          }
        }
        wg_wait<0>();
        mbar_arrive_lane0(bars_s + (NSLOT + (u * NST + st) % NSLOT) * 8, lane);
        mbar_arrive_lane0(bars_s + (NSLOT + (u * NST + st + 1) % NSLOT) * 8, lane);
      }
    } else if constexpr (MODE >= 40 && MODE <= 44) {
      // WG-private slots: every ring slot belongs to one warpgroup (its 8 m-tiles x KC chunks + the chunks' token tiles);
      // the two warpgroups wait on / release their own slots, so one's wait / drain / arrive overlaps the other's work
      constexpr int KC = (MODE == 41 || MODE == 43 || MODE == 44) ? 2 : 1;
      constexpr int VS = MODE == 40 ? 18432 : STAGE;          // virtual slot size
      constexpr int NV_S = MODE == 40 ? 2 * NSLOT : NSLOT;     // virtual slots in the ring
      constexpr int GS = NV >= 48 ? 2 : 4;
      const int mloc0 = wi, mloc1 = wi + 4;
#pragma unroll 1
      for (int c = 0; c < NST; c += KC) {
        const int n = u * (2 * NST / KC) + 2 * (c / KC) + wg, slot = n % NV_S;
        mbar_wait(bars_s + slot * 8, (n / NV_S) & 1);
#pragma unroll
        for (int j = 0; j < KC; j++) {
          const unsigned char* base = ring + slot * VS + j * 8 * GRAN;
          const uint64_t d0 = bdesc(ring_s + slot * VS + KC * 8 * GRAN + j * NV * 256);
          const unsigned char* ga = base + mloc0 * GRAN;
          const unsigned char* gb = base + mloc1 * GRAN;
          const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
          const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
          uint4 qa[2], qb[2];
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
            qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
          }
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
            const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
            for (int s0 = 0; s0 < 4; s0 += GS) {
              uint32_t A[GS][8];
#pragma unroll
              for (int uu = 0; uu < GS; uu++) {
                dequant(sel4(qa[jj], s0 + uu), Sga, Sha, A[uu][0], A[uu][1], A[uu][2], A[uu][3]);
                dequant(sel4(qb[jj], s0 + uu), Sgb, Shb, A[uu][4], A[uu][5], A[uu][6], A[uu][7]);
              }
              wg_fence();
#pragma unroll
              for (int uu = 0; uu < GS; uu++) {
                const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4)));
                wgmma<NV>(acc0, A[uu][0], A[uu][1], A[uu][2], A[uu][3], desc);
                wgmma<NV>(acc1, A[uu][4], A[uu][5], A[uu][6], A[uu][7], desc);
              }
              wg_commit();
              wg_wait<1>();
              if (MODE == 44 && j == 0 && jj == 0 && s0 == 0 && c > 0) {  // the previous slot's last group is done
                const int pn = n - 2, ps = pn % NV_S;
                mbar_arrive_lane0(bars_s + (8 + ps) * 8, lane);
              }
            }
          }
        }
        if (MODE != 44) {
          wg_wait<0>();
          mbar_arrive_lane0(bars_s + (8 + slot) * 8, lane);
        }
      }
      if (MODE == 44) {
        wg_wait<0>();
        const int ln = u * (2 * NST / KC) + 2 * ((NST - KC) / KC) + wg;
        mbar_arrive_lane0(bars_s + (8 + ln % NV_S) * 8, lane);
      }
    } else if constexpr (MODE == 30) {
      constexpr int GS = NV >= 48 ? 2 : 4;
      const int n0 = u * NST;
      mbar_wait(bars_s + (n0 % NSLOT) * 8, (n0 / NSLOT) & 1);
      uint32_t sa, sb; uint4 qa[2], qb[2];
      {
        const unsigned char* ga = ring + (n0 % NSLOT) * STAGE + m0 * GRAN;
        const unsigned char* gb = ring + (n0 % NSLOT) * STAGE + m1 * GRAN;
        sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
        sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
          qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
        }
      }
#pragma unroll 1
      for (int st = 0; st < NST; st++) {
        const int n = n0 + st, slot = n % NSLOT;
        const uint64_t d0 = bdesc(ring_s + slot * STAGE + WST);
        uint32_t nsa = 0, nsb = 0; uint4 nqa[2], nqb[2];
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s0 = 0; s0 < 4; s0 += GS) {
            uint32_t A[GS][8];
#pragma unroll
            for (int uu = 0; uu < GS; uu++) {
              dequant(sel4(qa[jj], s0 + uu), Sga, Sha, A[uu][0], A[uu][1], A[uu][2], A[uu][3]);
              dequant(sel4(qb[jj], s0 + uu), Sgb, Shb, A[uu][4], A[uu][5], A[uu][6], A[uu][7]);
            }
            wg_fence();
#pragma unroll
            for (int uu = 0; uu < GS; uu++) {
              const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4)));
              wgmma<NV>(acc0, A[uu][0], A[uu][1], A[uu][2], A[uu][3], desc);
              wgmma<NV>(acc1, A[uu][4], A[uu][5], A[uu][6], A[uu][7], desc);
            }
            wg_commit();
            wg_wait<1>();
            if (jj == 0 && s0 == 0 && st > 0)  // stage n-1's last group is complete: its slot (token tile) is free
              mbar_arrive_lane0(bars_s + (NSLOT + (n - 1) % NSLOT) * 8, lane);
            if (jj == 1 && s0 == 0 && st + 1 < NST) {  // next stage's codes and scales, under this stage's tensor work
              const int nn = n + 1, ns = nn % NSLOT;
              mbar_wait(bars_s + ns * 8, (nn / NSLOT) & 1);
              const unsigned char* ga = ring + ns * STAGE + m0 * GRAN;
              const unsigned char* gb = ring + ns * STAGE + m1 * GRAN;
              nsa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
              nsb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
#pragma unroll
              for (int q = 0; q < 2; q++) {
                nqa[q] = *reinterpret_cast<const uint4*>(ga + q * 512 + lane * 16);
                nqb[q] = *reinterpret_cast<const uint4*>(gb + q * 512 + lane * 16);
              }
            }
          }
        }
        sa = nsa; sb = nsb;
#pragma unroll
        for (int q = 0; q < 2; q++) { qa[q] = nqa[q]; qb[q] = nqb[q]; }
      }
      wg_wait<0>();
      mbar_arrive_lane0(bars_s + (NSLOT + (n0 + NST - 1) % NSLOT) * 8, lane);
    } else
#pragma unroll 1
    for (int st = 0; st < NST; st++) {
      const int n = u * NST + st, slot = n % NSLOT;
      const bool rdy_next = MODE == 31 ? rdy_carry : false;
#ifdef INSTR
      const long long tw0 = clock64();
#endif
      if (MODE == 13) {  // one poller per warpgroup, then a hardware barrier releases its four warps together
        if (wi == 0) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
      } else if (MODE == 14) {  // every warp polls, then the warpgroup re-aligns at a hardware barrier
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
      } else
#ifdef TRW
      if (blockIdx.x == 0 && lane == 0 && n < 64 && (warp == 0 || warp == 7)) g_tr[n * 8 + (warp == 0 ? 1 : 3)] = clock64();
#endif
      if (MODE == 31) { if (!rdy_next) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1); }
      else if (!stat) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#ifdef TRW
      if (blockIdx.x == 0 && lane == 0 && n < 64 && (warp == 0 || warp == 7)) g_tr[n * 8 + (warp == 0 ? 2 : 4)] = clock64();
#endif
      if (MODE == 23) mbar_wait(bars_s + slot * 8, 0);
#ifdef INSTR
      const long long tw1 = clock64();
      twait += tw1 - tw0;
#endif
      const uint64_t d0 = bdesc(ring_s + slot * STAGE + WST);
#if DESCV == 2
      uint64_t dk[8];
#pragma unroll
      for (int k = 0; k < 8; k++) dk[k] = d0 + (uint64_t)(((k * (NV / 8) * 256) >> 4));
#endif
      const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
      const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
      uint4 qa[2], qb[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
        qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      }
      constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
        const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
        for (int s0 = 0; s0 < 4; s0 += GS) {
          uint32_t A[GS][8];
#pragma unroll
          for (int uu = 0; uu < GS; uu++) {
            if (MODE == 12) {
              const uint32_t qx = sel4(qa[jj], s0 + uu), qy = sel4(qb[jj], s0 + uu);
              A[uu][0] = qx; A[uu][1] = qx ^ Sga; A[uu][2] = qx ^ Sha; A[uu][3] = qx + 1;
              A[uu][4] = qy; A[uu][5] = qy ^ Sgb; A[uu][6] = qy ^ Shb; A[uu][7] = qy + 1;
            } else {
              dequant(sel4(qa[jj], s0 + uu), Sga, Sha, A[uu][0], A[uu][1], A[uu][2], A[uu][3]);
              dequant(sel4(qb[jj], s0 + uu), Sgb, Shb, A[uu][4], A[uu][5], A[uu][6], A[uu][7]);
            }
          }
          if (MODE == 11) {
#pragma unroll
            for (int uu = 0; uu < GS; uu++)
              asm volatile("" :: "r"(A[uu][0]), "r"(A[uu][1]), "r"(A[uu][2]), "r"(A[uu][3]), "r"(A[uu][4]), "r"(A[uu][5]), "r"(A[uu][6]), "r"(A[uu][7]));
            continue;
          }
          wg_fence();
#pragma unroll
          for (int uu = 0; uu < GS; uu++) {
#if DESCV == 1
            // 32-bit add on the descriptor's low word (start address field; no carry out of it)
            const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4)));
#elif DESCV == 2
            const uint64_t desc = dk[4 * jj + s0 + uu];
#else
            const uint64_t desc = d0 + (uint64_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4));
#endif
            wgmma<NV>(acc0, A[uu][0], A[uu][1], A[uu][2], A[uu][3], desc);
            wgmma<NV>(acc1, A[uu][4], A[uu][5], A[uu][6], A[uu][7], desc);
          }
          wg_commit();
          wg_wait<1>();
          if (MODE == 31 && jj == 1 && s0 == 0) {   // probe the next stage's barrier without blocking
            const int nn = n + 1;
            rdy_carry = mbar_test(bars_s + (nn % NSLOT) * 8, (nn / NSLOT) & 1);
          }
          if (MODE == 2 && jj == 0 && s0 == 0 && st > 0)  // the previous stage's last group is complete
            mbar_arrive_lane0(bars_s + (NSLOT + (n - 1) % NSLOT) * 8, lane);
        }
      }
#ifdef INSTR
      const long long td0 = clock64();
#endif
      if (MODE != 2 && MODE != 3) wg_wait<0>();
#ifdef INSTR
      const long long td1 = clock64();
      tdrain += td1 - td0;
#endif
      if (MODE == 0 || MODE == 7 || MODE == 8 || MODE == 13 || MODE == 14 || MODE == 20 || MODE == 21 || MODE == 22 || MODE == 31) mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef TRW
      if (blockIdx.x == 0 && lane == 0 && n < 64 && (warp == 0 || warp == 7)) g_tr[n * 8 + (warp == 0 ? 5 : 6)] = clock64();
#endif
#ifdef INSTR
      tarr += clock64() - td1;
#endif
    }
    if (MODE == 2 || MODE == 3) wg_wait<0>();
    if (MODE == 2) mbar_arrive_lane0(bars_s + (NSLOT + (u * NST + NST - 1) % NSLOT) * 8, lane);
#pragma unroll
    for (int i = 0; i < NV / 2; i++) tot += acc0[i] + acc1[i];
  }
  const long long t1 = clock64();
  if (MODE == 7 && warp == 0) {
    if (lane == 0) { *reinterpret_cast<volatile int*>(ring + NSLOT * STAGE + 3 * NSLOT * 8 + 8) = 1; }
    mbar_arrive_lane0(bars_s + 3 * NSLOT * 8, lane);
  }
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
#ifdef INSTR
  if (lane == 0) { cyc[132 * 8 + 0 + blockIdx.x * 0] = 0; }
  if (lane == 0 && blockIdx.x == 0) { cyc[1100 + warp * 3] = twait; cyc[1101 + warp * 3] = tdrain; cyc[1102 + warp * 3] = tarr; }
#endif
  out[blockIdx.x * 256 + threadIdx.x] = tot;
}
template <int NV, int MODE> void L(const uint8_t* s, int units, long long* c, float* o, int grid) {
  const int smem = NSLOT * STAGE + 3 * NSLOT * 8 + 128 + (MODE == 8 ? 2 * STAGE : 16);
  cudaFuncSetAttribute(wloop<NV, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  wloop<NV, MODE><<<grid, 384, smem>>>(s, units, c, o);
}
template <int NV> void LN(int mode, const uint8_t* s, int units, long long* c, float* o, int grid) {
  if (mode == 0) L<NV, 0>(s, units, c, o, grid);
  if (mode == 1) L<NV, 1>(s, units, c, o, grid);
  if (mode == 2) L<NV, 2>(s, units, c, o, grid);
  if (mode == 3) L<NV, 3>(s, units, c, o, grid);
  if (mode == 4) L<NV, 4>(s, units, c, o, grid);
  if (mode == 5) L<NV, 5>(s, units, c, o, grid);
  if (mode == 6) L<NV, 6>(s, units, c, o, grid);
  if (mode == 7) L<NV, 7>(s, units, c, o, grid);
  if (mode == 8) L<NV, 8>(s, units, c, o, grid);
  if (mode == 11) L<NV, 11>(s, units, c, o, grid);
  if (mode == 12) L<NV, 12>(s, units, c, o, grid);
  if (mode == 13) L<NV, 13>(s, units, c, o, grid);
  if (mode == 14) L<NV, 14>(s, units, c, o, grid);
  if (mode == 15) L<NV, 15>(s, units, c, o, grid);
  if (mode == 20) L<NV, 20>(s, units, c, o, grid);
  if (mode == 21) L<NV, 21>(s, units, c, o, grid);
  if (mode == 22) L<NV, 22>(s, units, c, o, grid);
  if (mode == 23) L<NV, 23>(s, units, c, o, grid);
  if (mode == 30) L<NV, 30>(s, units, c, o, grid);
  if (mode == 31) L<NV, 31>(s, units, c, o, grid);
  if (mode == 40) { if constexpr (NV <= 32) L<NV, 40>(s, units, c, o, grid); }
  if (mode == 41) { if constexpr (NV <= 32) L<NV, 41>(s, units, c, o, grid); }
  if (mode == 42) L<NV, 42>(s, units, c, o, grid);
  if (mode == 43) { if constexpr (NV <= 32) L<NV, 43>(s, units, c, o, grid); }
  if (mode == 44) { if constexpr (NV <= 32) L<NV, 44>(s, units, c, o, grid); }
}
void get_tr(torch::Tensor t) { cudaMemcpyFromSymbol(t.data_ptr(), g_tr, sizeof(long long) * 64 * 8, 0, cudaMemcpyDeviceToDevice); }
void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid) {
  const uint8_t* s = src.data_ptr<uint8_t>(); long long* c = (long long*)cyc.data_ptr(); float* o = out.data_ptr<float>();
  if (nv == 16) LN<16>(mode, s, units, c, o, grid);
  if (nv == 32) LN<32>(mode, s, units, c, o, grid);
  if (nv == 48) LN<48>(mode, s, units, c, o, grid);
  if (nv == 64) LN<64>(mode, s, units, c, o, grid);
}
'''

def build(name='wloop_bench', flags=()):
    return load_inline(name, cpp_sources='void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid);\nvoid get_tr(torch::Tensor t);',
                       cuda_sources=CU, functions=['run', 'get_tr'], verbose=False,
                       extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-Xptxas=-v'] + list(flags))


if __name__ == '__main__':
    fl = [f for f in os.environ.get('WFLAGS', '').split(';') if f]
    m = build('wloop_bench_' + str(abs(hash(tuple(fl))) % 100000), fl)
    src = torch.randint(0, 256, (16 * 36864,), dtype=torch.uint8, device='cuda')
    v = src.view(16, 32, 1152)
    v[:, :, 1024:] &= 0x7F   # scale bytes: finite
    v[:, 16:, :] = (torch.randn(16, 16, 1152, device='cuda') * 0.1).to(torch.bfloat16).view(torch.uint8)[:, :, :1152]
    grid = int(os.environ.get("WGRID", "132"))
    cyc = torch.zeros(1200, dtype=torch.int64, device='cuda'); out = torch.zeros(grid * 256, device='cuda')
    units = 8
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    names = ['v29 (wait+drain+arrive)', 'static, drain', 'pipelined release', 'static, no drain', 'no empty arrive', 'mma.sync+ldmatrix', 'mma.sync static', 'kernel-like support warps', 'static + dummy TMA', '', '', 'static decode only', 'static wgmma only', 'one poller + wg bar', 'all poll + wg bar', 'pair stages, one drain', '', '', '', '', 'no data wait, TMA rewrites', 'no data wait, no TMA, arrives', 'wait, TMA rewrites (=0)', 'static, completed waits', '', '', '', '', '', '', 'full software pipeline', 'test_wait prefetch'] + [''] * 8 + ['WG-private 8x18KB KC1', 'WG-private 4x36KB KC2', 'WG-private 4x36KB KC1', 'WG-private KC2 sync only', 'WG-private KC2 no drain']
    for nv in [int(x) for x in os.environ.get("WNV", "16,32").split(",")]:
        for mode in [int(x) for x in os.environ.get("WMODES", "0,7").split(",")]:
            res = []
            for rep in range(3):
                m.run(src, nv, mode, units, cyc, out, grid); torch.cuda.synchronize()
                res.append(cyc[:grid * 8].double().median().item() / (units * 32))
            if '-DINSTR' in fl:
                ins = cyc[1100:1124].view(8, 3).double() / (units * 32)
                print('   per-warp wait/drain/arrive per stage:', ' '.join(f'{a:.0f}/{b:.0f}/{c:.0f}' for a, b, c in ins.tolist()))
            print(f'N{nv:2d} mode {mode} {names[mode]:26s}: {statistics.median(res):7.1f} cycles/stage', flush=True)
            if '-DTRW' in fl:
                t = torch.zeros(64 * 8, dtype=torch.int64, device='cuda'); m.get_tr(t); t = t.view(64, 8).cpu().tolist()
                b = t[8][1]
                for n in range(8, 24):
                    r = t[n]
                    print(f'  stage {n:2d}: TMA issued {r[0]-b:7d} | w0 wait {r[1]-b:7d}..{r[2]-b:7d} ({r[2]-r[1]:5d}) arrive {r[5]-b:7d} | w7 wait {r[3]-b:7d}..{r[4]-b:7d} ({r[4]-r[3]:5d}) arrive {r[6]-b:7d}')
