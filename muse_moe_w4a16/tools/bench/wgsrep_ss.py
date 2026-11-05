"""Replica of the external WGS kernel's consumer stage loop (decode + RS-wgmma, KPERM3 scales, DQ7 decode) on
shared-memory-resident data: cycles per 36 KB stage per CTA, to find why decode and tensor work do not overlap
(H200 in-kernel: N8 1.03, N16 1.12, N32 1.26, N64 1.63 us per stage; DRAM 1.04).
MODE 0 full | 1 decode only (no wgmma) | 2 wgmma only (no decode, constant A) | 3 full, wgmma A from a constant
register set (decode kept, its result unused by the MMA) | 4 decode + mma.sync (B by ldmatrix, NTT n-tiles)
| 5 SS: decode -> stmatrix into a double-buffered shared A tile per load group (4 k16 steps), WG barrier, SS wgmma
(A and B from shared memory, one commit group in flight) | 6 = 5 without the wgmma (decode + stmatrix + barriers)
NWG consumer warpgroups (default 4), NXW extra idle warps (default 2: the producers' sub-partition load).
usage: python bench/wgsrep.py [ntt ...]"""
import os, sys, fcntl, itertools
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef NTT
#define NTT 2
#endif
#ifndef MODE
#define MODE 0
#endif
#ifndef NWG
#define NWG 4
#endif
#ifndef NXW
#define NXW 2
#endif
#ifndef GS
#define GS 2
#endif
#ifndef PIPE
#define PIPE 0  // 1: the kernel's ring protocol (weight + x producer warps, TMA from an L2-resident buffer, full/empty mbarriers)
#endif
#ifndef XNS
#define XNS 3
#endif
#ifndef DRAMW
#define DRAMW 0  // 1: weights streamed from DRAM (per-CTA region of a 2+ GB buffer, L2 evict_first)
#endif
#ifndef MERGEF
#define MERGEF 0  // 1: one full barrier per slot for weights + x (count 2; needs XNS == 3)
#endif
#ifndef NOARR
#define NOARR 0  // 1: no empty-slot arrivals / producer waits (free-running ring; timing only)
#endif
#ifndef XSTATIC
#define XSTATIC 0  // 1: no x stream (x slots static, no x producer / waits / arrivals)
#endif
#ifndef AFN
#define AFN 2  // A-fragment sets (ci % AFN)
#endif
#ifndef WQ
#define WQ 1  // commit groups left in flight by the wait
#endif
constexpr int NCONS = NWG * 128, NTHR = NCONS + NXW * 32;
constexpr int PIECE = 9216, UNIT = 36864, NSLOT = 3, XS = (MODE >= 5 ? NTT : 8) * 4096, XNSLOT = XNS;
constexpr int ASTG = MODE >= 5 ? NWG * 16384 : 0;  // SS: per warpgroup two 8 KB A buffers (4 k16 steps x 64 rows x 16 K bf16)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive1(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}
__device__ __forceinline__ void hconsume(__nv_bfloat162& h1, __nv_bfloat162& h2, const uint32_t (&a)[4]) {
  h1 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&a[0]), *reinterpret_cast<const __nv_bfloat162*>(&a[1]), h1);
  h2 = __hfma2(*reinterpret_cast<const __nv_bfloat162*>(&a[2]), *reinterpret_cast<const __nv_bfloat162*>(&a[3]), h2);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}
// m64nNk16 RS wgmma, N = 8 NTT (accumulators d[NTT][4])
#define ACC1(i) "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
template <int K> struct WM;
template <> struct WM<1> { static __device__ __forceinline__ void mma(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : ACC1(0) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); } };
template <> struct WM<2> { static __device__ __forceinline__ void mma(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : ACC1(0), ACC1(1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); } };
template <> struct WM<4> { static __device__ __forceinline__ void mma(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : ACC1(0), ACC1(1), ACC1(2), ACC1(3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); } };
template <> struct WM<8> { static __device__ __forceinline__ void mma(float (&d)[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : ACC1(0), ACC1(1), ACC1(2), ACC1(3), ACC1(4), ACC1(5), ACC1(6), ACC1(7) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); } };

// m64nNk16 SS wgmma (A and B descriptors)
template <int K> struct WS;
template <> struct WS<1> { static __device__ __forceinline__ void mma(float (&d)[8][4], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n"
               : ACC1(0) : "l"(da), "l"(db)); } };
template <> struct WS<2> { static __device__ __forceinline__ void mma(float (&d)[8][4], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
               : ACC1(0), ACC1(1) : "l"(da), "l"(db)); } };
template <> struct WS<4> { static __device__ __forceinline__ void mma(float (&d)[8][4], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
               : ACC1(0), ACC1(1), ACC1(2), ACC1(3) : "l"(da), "l"(db)); } };
template <> struct WS<8> { static __device__ __forceinline__ void mma(float (&d)[8][4], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : ACC1(0), ACC1(1), ACC1(2), ACC1(3), ACC1(4), ACC1(5), ACC1(6), ACC1(7) : "l"(da), "l"(db)); } };
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__global__ void __launch_bounds__(NTHR, 1) rep(int nst, long long* out, float* sink, const unsigned char* gw, const unsigned char* gx) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x;
  for (int i = tid; i < (NSLOT * UNIT + XNSLOT * XS) / 4; i += NTHR)
    reinterpret_cast<uint32_t*>(sm)[i] = (uint32_t)(i * 2654435761u) & 0x3F3F3F3Fu;  // finite bf16 / sane codes
  // barriers: [0, 3) weights full, [3, 6) weights empty (16 consumer warps), [6, 6 + XNS) x full, then x empty
  __shared__ __align__(8) uint64_t bars[6 + 2 * XNSLOT];
  const uint32_t b0 = smem_u32(bars);
  if (tid == 0) {
    for (int k = 0; k < 3; ++k) { mbar_init(b0 + 8 * k, MERGEF ? 2 : 1); mbar_init(b0 + 8 * (3 + k), NWG * 4); }
    for (int k = 0; k < XNSLOT; ++k) { mbar_init(b0 + 8 * (6 + k), 1); mbar_init(b0 + 8 * (6 + XNSLOT + k), NWG * 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= NCONS) {  // PIPE: warp NCONS/32 streams the weights, the next one the x slices (lane 0 each)
    const int pw = (tid - NCONS) >> 5;
    if (!PIPE || pw > 1 || (tid & 31) != 0 || (XSTATIC && pw == 1)) return;
    uint32_t ph = 0;
    int slot = 0;
    const int ns = pw == 0 ? 3 : XNSLOT;
    const uint32_t full = b0 + 8 * ((pw == 0 || MERGEF) ? 0 : 6), empty = b0 + 8 * (pw == 0 ? 3 : 6 + XNSLOT);
    for (int n = 0; n < nst; ++n) {
      if (!NOARR && n >= ns) mbar_wait(empty + 8 * slot, ph ^ 1);
      if (pw == 0) {
        if (DRAMW) tma_load_ef(smem_u32(sm + slot * UNIT), gw + ((size_t)blockIdx.x * nst + n) * UNIT, UNIT, full + 8 * slot);
        else tma_load(smem_u32(sm + slot * UNIT), gw + (size_t)(n % 8) * UNIT, UNIT, full + 8 * slot);
      }
      else tma_load(smem_u32(sm + 3 * UNIT + slot * XS), gx + (size_t)(n % 8) * XS, NTT * 4096, full + 8 * slot);
      if (++slot == ns) { slot = 0; ph ^= 1; }
    }
    return;
  }
  const int lane = tid & 31, warp = tid >> 5, wg = warp >> 2, wp = warp & 3;
  const uint32_t k16c = 16u + (uint32_t)(nst >> 30);
  const uint32_t xring_s = smem_u32(sm + NSLOT * UNIT);  // XNSLOT x slots of XS bytes
  // SS (MODE 5/6): this warpgroup's two A buffers; per k16 step a 2 KB tile [8-row group rg][k-group kg][8 rows][16 B]
  // (K-major, no swizzle: LBO 128 = next k-group, SBO 256 = next 8-row group); this warp's rows are groups 2 wp, 2 wp + 1.
  // stmatrix x4: lane i addresses row i % 8 of matrix i / 8 = (rg 2 wp + (i / 8 & 1), kg i / 16) = registers a0..a3
  const uint32_t abase = smem_u32(sm + NSLOT * UNIT + XNSLOT * XS) + (uint32_t)(wg * 16384);
  const uint32_t aoff = (uint32_t)((2 * wp + ((lane >> 3) & 1)) * 256 + (lane >> 4) * 128 + (lane & 7) * 16);
  int agrp = 0;  // SS: load groups issued (buffer agrp & 1)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = sm + wg * PIECE;
  float d[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++) { d[i][0] = 0.f; d[i][1] = 0.f; d[i][2] = 0.f; d[i][3] = 0.f; }
  uint32_t af[AFN][GS][4];
  uint32_t xsum = 0;
  __nv_bfloat162 hacc = __float2bfloat162_rn(0.f), hacc2 = hacc;
  const uint32_t ms1_off = (uint32_t)((((tid & 31) >> 3) & 1) * 128 + (tid & 7) * 16);
  __syncwarp();
  asm volatile("bar.sync 1, %0;" ::"n"(NCONS));
  long long t0 = clock64();
#pragma unroll 1
  for (int seq = 0; seq < nst; ++seq) {
    const int ws = seq % NSLOT, xs = seq % XNSLOT;
    if (PIPE) {
      mbar_wait(b0 + 8 * ws, (uint32_t)(seq / NSLOT) & 1u);
      if (!MERGEF && !XSTATIC) mbar_wait(b0 + 8 * (6 + xs), (uint32_t)(seq / XNSLOT) & 1u);
    }
    const unsigned char* pc = pc0 + ws * UNIT;
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      else if (PIPE && !NOARR && lane == 0) mbar_arrive1(b0 + 8 * (3 + ws));  // codes in registers: weight slot free
      if (MODE >= 5) {
        // decode the group's 4 words straight into the shared A tile of buffer agrp & 1 (the group two back retired:
        // wait_group 1 after every commit)
        const uint32_t ab = abase + (uint32_t)((agrp & 1) * 8192);
        const uint2 scg = scs;
#pragma unroll
        for (int js = 0; js < 4; ++js) {
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          stsm_x4(ab + (uint32_t)(js * 2048) + aoff, bmul2l(r0, sgp), bmul2h(r1, sgp), bmul2l(r2, sgp), bmul2h(r3, sgp));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic-proxy stores -> wgmma's async reads
        asm volatile("bar.sync %0, 128;\n" ::"r"(2 + wg) : "memory");  // the warpgroup's four warps stored their rows
        if (MODE == 5) {
          wg_fence();
#pragma unroll
          for (int js = 0; js < 4; ++js) {
            const uint64_t da = wg_desc(ab + (uint32_t)(js * 2048), 128, 256);
            const uint64_t dd = xd + (uint64_t)((lg * 4 + js) * 16);
            WS<NTT>::mma(d, da, dd);
          }
          wg_commit();
          wg_wait<1>();
          if (PIPE && !NOARR && !XSTATIC && lg == 0 && seq > 0 && lane == 0) mbar_arrive1(b0 + 8 * (6 + XNSLOT + (seq - 1) % XNSLOT));
        } else {
          asm volatile("bar.sync %0, 128;\n" ::"r"(2 + wg) : "memory");  // (MODE 6: the buffer is reused at once)
        }
        ++agrp;
        continue;
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          if (MODE == 2) {
            af[ci % AFN][jj][0] = 0x3F803F80u + (uint32_t)js; af[ci % AFN][jj][1] = 0x3F803F80u;
            af[ci % AFN][jj][2] = 0x3F803F80u; af[ci % AFN][jj][3] = 0x3F803F80u + (uint32_t)lg;
          } else {
            const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
            uint32_t r0, r1, r2, r3;
            dq4(q, r0, r1, r2, r3);
            const uint32_t sw = js < 2 ? scs.x : scs.y, sb = (uint32_t)(js & 1) * 2u;
            const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
            af[ci % AFN][jj][0] = bmul2l(r0, sgp); af[ci % AFN][jj][1] = bmul2h(r1, sgp);
            af[ci % AFN][jj][2] = bmul2l(r2, sgp); af[ci % AFN][jj][3] = bmul2h(r3, sgp);
          }
        }
        if (MODE == 1) {  // keep the decode alive: 2 bf16 HFMA2 per word (FMA pipe, not the decode's ALU pipe)
#pragma unroll
          for (int jj = 0; jj < GS; ++jj)
            hconsume(hacc, hacc2, af[ci % AFN][jj]);
        } else if (MODE == 4) {
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
#pragma unroll
            for (int nt = 0; nt < NTT; ++nt) {
              uint32_t b0, b1;
              ldsm_x2(xring_s + (uint32_t)(xs * XS) + (uint32_t)(nt * 4096) + (uint32_t)((lg * 4 + h * GS + jj) * 256) + ms1_off, b0, b1);
              mma_bf16(d[nt], af[ci % AFN][jj][0], af[ci % AFN][jj][1], af[ci % AFN][jj][2], af[ci % AFN][jj][3], b0, b1);
            }
          }
        } else {
          if (MODE == 3) {
#pragma unroll
            for (int jj = 0; jj < GS; ++jj)
              hconsume(hacc, hacc2, af[ci % AFN][jj]);
          }
          wg_fence();
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            const uint64_t dd = xd + (uint64_t)((lg * 4 + h * GS + jj) * 16);
            if (MODE == 3)
              WM<NTT>::mma(d, 0x3F803F80u, 0x3F803F80u + (uint32_t)jj, 0x3F803F80u, 0x3F803F80u + (uint32_t)lg, dd);
            else
              WM<NTT>::mma(d, af[ci % AFN][jj][0], af[ci % AFN][jj][1], af[ci % AFN][jj][2], af[ci % AFN][jj][3], dd);
          }
          wg_commit();
          wg_wait<WQ>();
          if (PIPE && !NOARR && !XSTATIC && ci == WQ - 1 && seq > 0 && lane == 0) mbar_arrive1(b0 + 8 * (6 + XNSLOT + (seq - 1) % XNSLOT));  // previous x slot (its last group retired)
        }
      }
    }
  }
  if (MODE != 1 && MODE != 4 && MODE != 6) wg_wait<0>();
  asm volatile("bar.sync 1, %0;" ::"n"(NCONS));
  long long t1 = clock64();
  float s = (float)xsum + __low2float(hacc) + __high2float(hacc2);
#pragma unroll
  for (int i = 0; i < 8; i++) s += d[i][0] + d[i][1] + d[i][2] + d[i][3];
  if (s == 1234.5f) sink[tid] = s;
  if (tid == 0) out[blockIdx.x] = t1 - t0;
}
void run(int nst, torch::Tensor out, torch::Tensor sink, int grid, torch::Tensor gw, torch::Tensor gx) {
  const int smem = NSLOT * UNIT + XNSLOT * XS + ASTG;
  cudaFuncSetAttribute(rep, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  rep<<<grid, NTHR, smem>>>(nst, reinterpret_cast<long long*>(out.data_ptr<int64_t>()), sink.data_ptr<float>(),
                            (const unsigned char*)gw.data_ptr(), (const unsigned char*)gx.data_ptr());
}
'''
CPP = "void run(int nst, torch::Tensor out, torch::Tensor sink, int grid, torch::Tensor gw, torch::Tensor gx);"
_mods = {}
_GBIG = None


def mod(**kw):
    key = tuple(sorted(kw.items()))
    if key not in _mods:
        flags = [f"-D{k}={v}" for k, v in kw.items()]
        name = "wgsrep_" + "_".join(f"{k.lower()}{v}" for k, v in kw.items())
        _mods[key] = load_inline(name=name, cpp_sources=CPP, cuda_sources=CU, functions=["run"],
                                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags, verbose=False)
    return _mods[key]


def measure(m, nst=400, grid=132, reps=5):
    out = torch.zeros(grid, dtype=torch.int64, device="cuda")
    sink = torch.zeros(1024, device="cuda")
    global _GBIG
    if _GBIG is None:
        _GBIG = torch.randint(0, 0x3F, (132 * 420 * 36864 + 8 * 32768,), dtype=torch.uint8, device="cuda")
    gx = _GBIG[132 * 420 * 36864:]
    gw = _GBIG
    best = None
    for _ in range(reps):
        m.run(nst, out, sink, grid, gw, gx)
        torch.cuda.synchronize()
        v = out.float().median().item() / nst
        best = v if best is None else min(best, v)
    return best


if __name__ == "__main__":
    ntts = [int(a) for a in sys.argv[1:]] or [1, 2, 4, 8]
    with open("/work/.gpu.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for ntt in ntts:
            row = []
            for mode, nwg in [(0, 4), (1, 4), (5, 4), (6, 4)]:
                try:
                    c = measure(mod(NTT=ntt, MODE=mode, NWG=nwg))
                    row.append(f"m{mode}/wg{nwg} {c:7.0f}")
                except Exception as e:
                    row.append(f"m{mode}/wg{nwg} ERR {str(e)[:60]}")
            print(f"N{8 * ntt:3d}: " + " | ".join(row), flush=True)
