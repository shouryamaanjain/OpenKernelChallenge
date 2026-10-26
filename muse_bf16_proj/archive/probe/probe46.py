# okc: problem=muse_bf16_proj
"""probe46: rd small-m kernels with ablations on the judge GPU (kernel_fn: plain torch matmuls)."""
import collections
import os
import statistics
import time
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]

class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


RD_CUDA = r"""#define RD_XLIST RDX(1, 1, 16, 1, 8, 101) RDX(1, 1, 16, 1, 8, 16777317) RDX(1, 1, 16, 1, 8, 50331749) RDX(1, 1, 16, 1, 8, 67108965) RDX(1, 1, 16, 1, 8, 134217829) RDX(1, 1, 16, 1, 8, 251658341) RDX(1, 2, 16, 1, 8, 1127) RDX(1, 2, 16, 1, 8, 251659367) RDX(2, 1, 4, 4, 8, 50275) RDX(2, 1, 4, 4, 8, 16827491) RDX(2, 1, 4, 4, 8, 67159139) RDX(2, 1, 4, 4, 8, 251708515) RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 1, 2, 251660389) RDX(2, 1, 4, 1, 4, 1123) RDX(2, 1, 4, 1, 4, 16778339) RDX(2, 1, 4, 1, 4, 67109987) RDX(2, 1, 4, 1, 4, 251659363) RDX(2, 2, 8, 1, 16, 49) RDX(2, 2, 8, 1, 16, 251658289) RDX(2, 2, 4, 1, 16, 49) RDX(2, 2, 4, 1, 16, 251658289)
// Register-direct GEMV / skinny GEMM for m <= 32 on 12-bit compressed weights (perm units in stream order, rd_stream).
// CTA = WK warps on one 16-row strip; warp w streams units [w KU, (w + 1) KU) of the strip's K range straight into
// registers (LDG, ST units in flight, no shared memory) and loads the matching x fragments with L1-cached loads, so
// the warps and CTAs of an SM share x through L1. mma.sync m16n8k16: A = decoded weights, B = x (MT n8 token tiles).
// Escapes: the true bf16 replaces the decoded value in the A registers (per-warp records, as sk15). The WK partial
// sums are added through shared memory at the end. S > 1: a cluster of S CTAs splits K (rank r: units [r KB / S, ..))
// and ranks > 0 push their partials into rank 0's receive buffer (st.async on its mbarrier).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


#ifndef RD_ESR
#define RD_ESR 32       // escape-record slots per warp in the RD_ER4 plans (rd::kern)
#endif
// Hooks for embedding a kernel in a layer (programmatic dependent launch): LAYER_WAIT() runs after the weight
// prologue is issued and before the first x load, LAYER_TRIGGER() right after it. Empty here.
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
#endif
namespace rd {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
#ifdef RD_EVICT_FIRST
  // streamed weights: evict-first in L2, so they do not push x, the escape records or the code out of L2
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 lde(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
// never taken; ends the basic block so the loads above issue where written (ptxas cannot prove it)
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}

// Options beyond the original template (all default off; the host maps rd_run code bits 6+ onto them, see rd_run):
//   OPT & 1  no order points: ptxas schedules the prologue / in-loop loads freely
//   OPT & 2  escape-record load issued after the prologue weight / x loads (default: before them)
//   OPT & 4  owner-distributed cluster sum (S > 1): rank r owns CTA outputs [r OWN, (r + 1) OWN) (OWN = NI / S); every
//            rank pushes the other ranks' parts (st.async) and adds the S - 1 partials it receives for its own part,
//            instead of rank 0 receiving and storing everything
//   OPT & 8  next-early (ST == 1, CP == 0): copy the current unit, issue the next unit's loads, then decode the copy
//            (two units in flight around the decode at ST = 1 register cost + 12)
//   OPT & 16 an order point after the decode as well (with NE / XJ 3: the public o m=16 kernel's step order)
//   OPT & 32 no order point after the escape-record load (the other order points stay)
//   XJ == 2  x fragments loaded just in time at the start of a step (before the decode; XJ == 1: after it)
//   XJ == 3  with next-early: x loaded right after the next unit's weight loads, before the decode (without NE: XJ 2)
//   WR > 1   WR strips per CTA on separate warps (CTA = WR x WK warps, warp = wk WR + wr): the WR warps of one k-range
//            share its x fragments through L1, and big CTAs (e.g. 1024 threads) keep many warps per SM at few CTAs
// dynamic shared memory: reduction buffer (+ cluster receive buffer), then the CP > 0 weight rings
__host__ __device__ constexpr int red_bytes(int MT, int WK, int S, int RT, int WR, int OPT) {
  return ((OPT & 4) && S > 1) ? (WK * WR * RT * MT * 32 + (S - 1) * (WR * RT * MT * 32 / S)) * 16
                              : (WK + S - 1) * WR * RT * MT * 32 * 16;
}
__host__ __device__ constexpr int smem_bytes(int MT, int WK, int S, int RT, int CP, int WR, int OPT) {
  return red_bytes(MT, WK, S, RT, WR, OPT) + WK * WR * CP * RT * 1536;
}
// rd_run code (its D9 argument) -> template parameters. Bits 0-5 as before (1 d9 decode, 2 XJ, 4 occupancy mode,
// 8 / 16 CP ring depth, 32 compile-time unit count); 64 no order points (OPT 1); 128 late escape load (OPT 2);
// 256 owner-distributed cluster sum (OPT 4); 512 next-early (OPT 8); 1024 (with 2): x before the decode (XJ 2);
// 2048 / 4096: WR = 1 << ((code >> 11) & 3); bits 13-16: explicit launch-bounds min blocks (0: occupancy rule);
// 131072 (with 2): x after the next-early weight loads (XJ 3); 262144: order point after the decode (OPT 16);
// 524288: no order point after the escape-record load (OPT 32)
__host__ __device__ constexpr int code_xj(int c) {
  return ((c >> 1) & 1) ? (((c >> 17) & 1) ? 3 : ((c >> 10) & 1) ? 2 : 1) : 0;
}
__host__ __device__ constexpr int code_wr(int c) { return 1 << ((c >> 11) & 3); }
__host__ __device__ constexpr int code_cp(int c) { return (c >> 3) & 3; }
// code bits 24-27 (probes only): ablations OPT 128 no mma (A and x consumed by xor into the accumulators), 256 no decode
// (raw words as A), 512 no x loads (constant B), 1024 no escape patching
__host__ __device__ constexpr int code_opt(int c) { return ((c >> 6) & 15) | (((c >> 18) & 3) << 4) | (((c >> 20) & 1) << 6) | (((c >> 24) & 15) << 7); }
__host__ __device__ constexpr int code_ob(int c, int wk) {
  return ((c >> 13) & 15) ? ((c >> 13) & 15) : ((c >> 2) & 1) ? (32 / (wk * code_wr(c)) > 1 ? 32 / (wk * code_wr(c)) : 1) : 1;
}
#ifdef RD_TL
// per-CTA timeline (globaltimer, ns): 0 start, 1 first ST group done, 2 loop end, 3 CTA partials in shared memory,
// 4 end; 5 = SM id
__device__ long long rd_tl[16384 * 8];
#define RDT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); rd_tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define RDT(k)
#endif
template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                int m, int N, int K, int KB, uint32_t base4) {
  extern __shared__ __align__(16) float red[];       // [WK][WR RT MT][32 lanes] float4 (+ S > 1: receive buffer)
  __shared__ __align__(8) uint64_t rbar;
  constexpr bool NOOP = OPT & 1, LATE_ESC = OPT & 2, OWNER = (OPT & 4) && S > 1, NE = (OPT & 8) && ST == 1 && CP == 0;
  constexpr bool OPD = OPT & 16;                     // order point after the decode
  constexpr bool NOEOP = OPT & 32;                   // no order point after the escape-record load
  constexpr bool XPF = OPT & 64;                     // code bit 20: each CTA bulk-prefetches its share of x into L2 first
  constexpr bool AB_NOMMA = OPT & 128, AB_NODEC = OPT & 256, AB_NOX = OPT & 512, AB_NOESC = OPT & 1024;   // probe ablations
  constexpr int NW = WK * WR;                        // warps per CTA
  constexpr int NI = WR * RT * MT * 32;              // float4 slots of one CTA's partial sums
  constexpr int OWN = NI / S;                        // OWNER: slots owned by each rank
  static_assert(!OWNER || NI % S == 0, "owner split");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int wk = WR > 1 ? warp / WR : warp;          // k-range of this warp (WR > 1: warp = wk WR + wr)
  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA's WR RT strips
  const int kb0 = (rank * KB) / S, KBc = ((rank + 1) * KB) / S - kb0;
  // KUC > 0: every warp has KUC units (host-checked), a compile-time trip count without per-slot exits
  const int u0 = (wk * KBc) / WK, nu = KUC ? KUC : ((wk + 1) * KBc) / WK - u0;   // this warp's units: k-blocks kb0 + u0 ..
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  RDT(0)
#ifdef RD_TL
  if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); rd_tl[blockIdx.x * 8 + 5] = sm_; }
#endif
  // x is a first-touch DRAM miss that every CTA of a K range wants at the same time; with x loaded just in time
  // (XJ) each unit would wait a DRAM round trip for it. One bulk prefetch per CTA puts all of x in L2 at t = 0.
  if constexpr (XPF) {
    if (threadIdx.x == 0) {
      const size_t xbytes = (size_t)m * K * 2;
      const size_t chunk = ((xbytes + gridDim.x - 1) / gridDim.x + 15) & ~(size_t)15;
      const size_t beg = (size_t)blockIdx.x * chunk;
      if (beg < xbytes)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)x + beg), "r"((uint32_t)(chunk < xbytes - beg ? chunk : xbytes - beg)) : "memory");
    }
  }
  if (S > 1) {
    if ((OWNER || rank == 0) && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      // leader: every other rank pushes its CTA sum (NI float4); owners: every other rank pushes OWN float4
      mbar_expect_tx(rbar_s, (S - 1) * (OWNER ? OWN : NI) * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  // escape records of this warp: lane i holds record i (word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte)
  const uint32_t* escw = esc + ((size_t)blockIdx.x * NW + warp) * RD_ESR + (lane < RD_ESR ? lane : 0);
#ifdef RD_ER4
  // compact: one word per record (128 B per warp, not 512): the unit already holds the true low byte of an escape
  uint32_t er_ = 0xFFFFFFFFu;
  if constexpr (!LATE_ESC) { if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
#else
  uint4 er4_ = make_uint4(0xFFFFFFFFu, 0u, 0u, 0u);
  if constexpr (!LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
#endif
  if constexpr (KUC > 0 && !NOOP && !LATE_ESC && !NOEOP) order_point(m);   // else ptxas issues it after the W / x burst and unit 0 waits behind it
  // units in stream order [KU][G][RT][1536] (G = gridDim.x * NW warps): at step n the grid reads one contiguous span;
  // a warp's RT units of a step (its strips, one k-block) share one x fragment
  const size_t sstride = (size_t)gridDim.x * NW * RT * 1536;
  const uint8_t* wl = w + ((size_t)blockIdx.x * NW + warp) * RT * 1536 + lane * 16;
  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  // XJ: only the weights are prefetched ST deep; the x fragments of a unit are loaded just before its mma (mostly L1
  // hits: the other warps / CTAs of the SM read the same k-blocks), so ST is not limited by MT x 8 registers per slot
  uint4 wv[ST][RT][3];
  uint4 xv[XJ ? 1 : ST][MT][2];
  auto loadx = [&](int slot, int n) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if constexpr (AB_NOX) {
        xv[slot][i][0] = xv[slot][i][1] = make_uint4(0x3f803f80u + n, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
      } else {
        const __nv_bfloat16* q = xl + trow[i] + n * 64;
        xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
      }
    }
  };
  // CP > 0: the weights go through a per-warp cp.async ring of CP units in shared memory (behind the reduction
  // buffer) instead of straight into registers; x keeps its ST-deep register prefetch
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + warp * CP * RT * 1536;
  auto issue_w = [&](int n) {
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint8_t* p = wl + (size_t)n * sstride + r * 1536;
      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * 1536 + lane * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
    }
  };
  auto load = [&](int slot, int n) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint8_t* p = wl + (size_t)n * sstride + r * 1536;
        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512); wv[slot][r][2] = ldw(p + 1024);
      }
    }
    if (!XJ) loadx(slot, n);
  };
  if constexpr (CP > 0) {
#pragma unroll
    for (int c = 0; c < CP; c++) {
      if (c < nu) issue_w(c);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
  // x is the only input a previous kernel writes (CP == 0 without XJ: the prologue loads W and x together, so the
  // hooks go before it; XJ: x is loaded inside the steps)
  if constexpr (CP > 0 || !XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < nu) load(s, s);
  if constexpr (CP == 0 && XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
  if constexpr (!NOOP) order_point(m);
#ifdef RD_ER4
  if constexpr (LATE_ESC) { if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
  const uint2 er = make_uint2(er_, 0u);
#else
  if constexpr (LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
  const uint4 er = er4_;
#endif
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
  auto step = [&](const int s, const int n) {
    uint32_t b[MT][8];
    auto take_x = [&]() {
      constexpr int XS_ = XJ ? 0 : 1;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int xs_ = XS_ * s;
        b[i][0] = xv[xs_][i][0].x; b[i][1] = xv[xs_][i][0].y; b[i][2] = xv[xs_][i][0].z; b[i][3] = xv[xs_][i][0].w;
        b[i][4] = xv[xs_][i][1].x; b[i][5] = xv[xs_][i][1].y; b[i][6] = xv[xs_][i][1].z; b[i][7] = xv[xs_][i][1].w;
      }
    };
    if constexpr (XJ == 2 || (XJ == 3 && !NE)) loadx(0, n);
    // next-early: the next unit's loads go out before this unit's decode (XJ == 0: its x is taken first, load()
    // refills xv[s]; XJ == 3: its x is loaded right after the next unit's weights)
    uint4 cur[NE ? RT : 1][3];
    if constexpr (NE) {
      if constexpr (!XJ) take_x();
#pragma unroll
      for (int r = 0; r < RT; r++) { cur[r][0] = wv[s][r][0]; cur[r][1] = wv[s][r][1]; cur[r][2] = wv[s][r][2]; }
      if (n + ST < nu) load(s, n + ST);
      if constexpr (XJ == 3) loadx(0, n);
      if constexpr (!NOOP) order_point(m);
    }
    if constexpr (CP > 0) {
      asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint32_t sb = ring + ((n % CP) * RT + r) * 1536 + lane * 16;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][0].x), "=r"(wv[s][r][0].y), "=r"(wv[s][r][0].z), "=r"(wv[s][r][0].w) : "r"(sb) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][1].x), "=r"(wv[s][r][1].y), "=r"(wv[s][r][1].z), "=r"(wv[s][r][1].w) : "r"(sb + 512) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][2].x), "=r"(wv[s][r][2].y), "=r"(wv[s][r][2].z), "=r"(wv[s][r][2].w) : "r"(sb + 1024) : "memory");
      }
    }
    uint32_t a[RT][16];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];
      const uint32_t lg[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
      const uint32_t lg8[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
      const uint32_t cw[4] = {u_[2].x, u_[2].y, u_[2].z, u_[2].w};
#pragma unroll
      for (int st = 0; st < 4; st++) {
        // D9 code bytes: bits 0-2 offset (row g), bit 7 its sign; bits 4-6 offset (row g + 8), its sign in bit 3 of the
        // next byte (cyclic), so a 4-bit rotate lines both sign sets up at bit 7: 9 ALU ops per 8 weights instead of 14
        uint32_t hg, hg8;
        if constexpr (AB_NODEC) {
          a[r][4 * st + 0] = lg[st]; a[r][4 * st + 1] = lg8[st]; a[r][4 * st + 2] = cw[st]; a[r][4 * st + 3] = lg[st] + cw[st];   // + (not ^): no plane cancels in the no-mma xor
          continue;
        }
        if (D9) {
          hg = (cw[st] & 0x87878787u) + base4;
          hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        } else {
          HG2(cw[st], base4, hs_, hs8_)
          hg = hs_; hg8 = hs8_;
        }
        a[r][4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[r][4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[r][4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[r][4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
    }
    if constexpr (OPD) order_point(m);
    if (XJ == 1) loadx(0, n);
    if constexpr (!NE || XJ) take_x();
    if constexpr (CP > 0) {
      if (n + CP < nu) issue_w(n + CP);      // the slot was read into registers above
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if constexpr (!NE) {
      if (n + ST < nu) load(s, n + ST);
      if constexpr (!NOOP) order_point(m);
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
      if constexpr (AB_NOESC) break;
      while ((rnext & 0xFFu) == (uint32_t)(n * RT + r)) {    // escape records: unit seq = step x RT + strip
        const uint32_t r0 = rnext;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
#ifdef RD_ER4
        const uint32_t hbv = (r0 >> 18) & 0xFFu;   // replace the high byte only
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[r][q2] & 0xFFFF00FFu) | (hbv << 8));
        }
#else
        const uint32_t lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;
        const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[r][q2] & 0xFFFF0000u) | wvv);
        }
#endif
        eidx++;
        rnext = eidx < RD_ESR ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
      }
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int r = 0; r < RT; r++)
#pragma unroll
        for (int i = 0; i < MT; i++) {
          if constexpr (AB_NOMMA) {   // keep the decode and x alive without the tensor core
            const uint32_t h = a[r][4 * st] ^ a[r][4 * st + 1] ^ a[r][4 * st + 2] ^ a[r][4 * st + 3] ^ b[i][2 * st] ^ b[i][2 * st + 1];
            acc[r][i][0] = __int_as_float(__float_as_int(acc[r][i][0]) ^ (int)(h & 0x0F0F0F0Fu));
          } else {
            mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
          }
        }
  };
  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");
#pragma unroll 1
    for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) step(s, n0 + s);
      if (n0 == 0) { RDT(1) }
    }
  } else {
    for (int n0 = 0; n0 < nu; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) {
        if (n0 + s >= nu) break;
        step(s, n0 + s);
      }
      if (n0 == 0) { RDT(1) }
    }
  }
  RDT(2)
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  // reduce the WK warps (and, S > 1, the S ranks): red[warp][j][lane] float4 per n-tile j (warp = wk WR + wr, so
  // slot [wk][wr RT MT + j][lane]: the WK partials of CTA output slot idx sit NI apart)
  float4* r4 = (float4*)red;
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) r4[warp * (RT * MT * 32) + (r * MT + i) * 32 + lane] = make_float4(acc[r][i][0], acc[r][i][1], acc[r][i][2], acc[r][i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  RDT(3)
  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if constexpr (OWNER) {
      // slot idx belongs to rank o: push it there (sender slot rank < o ? rank : rank - 1) or collect the S - 1 others
      const int o = idx / OWN;
      if (rank != o) {
        uint32_t dst, bar;
        const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + (rank < o ? rank : rank - 1) * OWN + idx % OWN);
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
        continue;
      }
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    } else {
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * NI + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    }
    // idx = (strip-in-CTA r, n-tile i, lane): r = wr RT + j
    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
  RDT(4)
}

// rr: the FP32 router as BF16 hi + lo (12-bit units, hi and lo of one k-block adjacent: unit 2 kb = hi, 2 kb + 1 = lo).
// One shot: every warp loads all its NU units (and their x fragments, once per k-block pair) up front, then computes;
// the latency is paid once. Grid = 16 strips x S cluster ranks (K split); rank 0 adds the other ranks' CTA sums
// (st.async into its receive buffer) and stores FP32.
template <int MT, int S, int WK>
__global__ void __launch_bounds__(WK * 32) rr(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                              float* __restrict__ out, const uint32_t* __restrict__ esc,
                                              int m, int N, int K, int KB, uint32_t base4, uint32_t base4b) {
  constexpr int KU = 128 / S / WK;                 // k-blocks per warp (K = 8192)
  constexpr int NU = 2 * KU;                       // units per warp (hi, lo)
  extern __shared__ __align__(16) float red[];
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;         // this warp's first k-block
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint4 er = lde(esc + (((size_t)blockIdx.x * WK + warp) * 32 + lane) * 4);
  // stream order [NU][G][1536]: unit n of global warp gw at (n G + gw) 1536
  const size_t sstride = (size_t)gridDim.x * WK * 1536;
  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 1536 + lane * 16;
  uint4 wv[NU][3];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + (size_t)n * sstride;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  order_point(m);
  if (S > 1) {
    if (rank == 0 && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t b4 = (n & 1) ? base4b : base4;
    uint32_t a[16];
    const uint32_t lg[4] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w};
    const uint32_t lg8[4] = {wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w};
    const uint32_t cw[4] = {wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w};
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[q2] & 0xFFFF0000u) | wvv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}

// rrb: rr on uncompressed BF16 hi / lo units (64 B per lane per unit: the lane's 16 A-fragment registers in order, see
// bf16_units): no decode and no escapes on the critical path after the one-shot loads.
template <int MT, int S, int WK>
__global__ void __launch_bounds__(WK * 32) rrb(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K) {
  constexpr int KU = 128 / S / WK;
  constexpr int NU = 2 * KU;
  extern __shared__ __align__(16) float red[];
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const size_t sstride = (size_t)gridDim.x * WK * 2048;
  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 2048 + lane * 64;
  uint4 wv[NU][4];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + (size_t)n * sstride;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 16); wv[n][2] = ldw(p + 32); wv[n][3] = ldw(p + 48);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  order_point(m);
  if (S > 1) {
    if (rank == 0 && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,
                            wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}

// rrt: the router at m <= 16 as rrb, plus: a warp's hi and lo units sit in one contiguous block (w = [CTA][warp][NU]
// [2048]), hi and lo run as two independent MMA chains, and the cluster sum is split over P owner ranks (rank o owns
// outputs [o OWN, (o + 1) OWN)), so no single CTA receives and adds all S - 1 partials.
// rrt options (template OPT; rrt_run takes them in bits 8+ of its P argument; all default off):
//   1  no order point after the loads
//   2  hi / lo MMAs interleaved per k16 step (the two independent accumulator chains issued alternately)
//   4  rank-major unit order: CTA (strip, rank) reads unit block (rank * strips + strip) WK + warp, the public
//      routertail's order (host: rrt units permuted rank-major, see scratch/smallm_cmp/rrt_units)
//   8  public-style epilogue: partials stored, CTA barrier, cluster wait, then every rank (owners too, into their own
//      shared memory) pushes its part to the owner with st.async; owners wait for all S parts and add them
template <int MT, int S, int WK, int P, int OPT = 0>
__global__ void __launch_bounds__(WK * 32) rrt(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K) {
  constexpr int KU = 128 / S / WK;
  constexpr int NU = 2 * KU;
  constexpr int NI = MT * 32;          // float4 outputs of a strip
  constexpr int OWN = NI / P;          // float4 outputs per owner rank
  static_assert(NI % P == 0 && P <= S, "owners");
  constexpr bool RNOOP = OPT & 1, RIL = OPT & 2, RRM = OPT & 4, REPI = (OPT & 8) && S > 1;
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1 (REPI: S)][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  // plane-major units (rrt_planes): register quad j of every lane is one contiguous 512 B plane, so each load
  // instruction of the warp reads 512 contiguous bytes (lane-contiguous 64 B made every sector come from L2 twice)
  const uint8_t* wl = RRM ? w + ((((size_t)rank * (gridDim.x / S) + strip) * WK + warp) * NU) * 2048 + lane * 16
                          : w + ((size_t)(blockIdx.x * WK + warp) * NU) * 2048 + lane * 16;
  uint4 wv[NU][4];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + n * 2048;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024); wv[n][3] = ldw(p + 1536);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  if constexpr (!RNOOP) order_point(m);
  if (S > 1) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
  if constexpr (RIL) {
#pragma unroll
    for (int j = 0; j < KU; j++) {
      const uint32_t ah[16] = {wv[2 * j][0].x, wv[2 * j][0].y, wv[2 * j][0].z, wv[2 * j][0].w, wv[2 * j][1].x, wv[2 * j][1].y,
                               wv[2 * j][1].z, wv[2 * j][1].w, wv[2 * j][2].x, wv[2 * j][2].y, wv[2 * j][2].z, wv[2 * j][2].w,
                               wv[2 * j][3].x, wv[2 * j][3].y, wv[2 * j][3].z, wv[2 * j][3].w};
      const uint32_t al[16] = {wv[2 * j + 1][0].x, wv[2 * j + 1][0].y, wv[2 * j + 1][0].z, wv[2 * j + 1][0].w,
                               wv[2 * j + 1][1].x, wv[2 * j + 1][1].y, wv[2 * j + 1][1].z, wv[2 * j + 1][1].w,
                               wv[2 * j + 1][2].x, wv[2 * j + 1][2].y, wv[2 * j + 1][2].z, wv[2 * j + 1][2].w,
                               wv[2 * j + 1][3].x, wv[2 * j + 1][3].y, wv[2 * j + 1][3].z, wv[2 * j + 1][3].w};
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[j][i][0], x1 = xv[j][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int st = 0; st < 4; st++) {
          mma16816(acc[0][i], ah + 4 * st, xb[2 * st], xb[2 * st + 1]);
          mma16816(acc[1][i], al + 4 * st, xb[2 * st], xb[2 * st + 1]);
        }
      }
    }
  } else {
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,
                            wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[n & 1][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++)
    r4[(warp * MT + i) * 32 + lane] = make_float4(acc[0][i][0] + acc[1][i][0], acc[0][i][1] + acc[1][i][1],
                                                  acc[0][i][2] + acc[1][i][2], acc[0][i][3] + acc[1][i][3]);
  if constexpr (REPI) {
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    float4* recv = r4 + WK * NI;     // [S][OWN]: slot = sender rank
    if (threadIdx.x < NI) {
      const int idx = threadIdx.x;
      float4 v = r4[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int o = idx / OWN;
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
    }
    if (rank < P && threadIdx.x < OWN) {
      mbar_wait_cl(rbar_s, 0);
      float4 v = recv[threadIdx.x];
#pragma unroll
      for (int q = 1; q < S; q++) { const float4 u = recv[q * OWN + threadIdx.x]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int idx = rank * OWN + threadIdx.x;
      const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
      if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
      if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
    }
    return;
  }
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const int o = idx / OWN;
    if (S > 1 && rank != o) {
      const int sidx = rank < o ? rank : rank - 1;   // sender slot on the owner: 0 .. S - 2
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}
}  // namespace rd

// w: stream-ordered units [KU][S * CS * WK][1536] (rd_stream); esc: plan_rd records [S * CS][WK][32][4]; N = out.size(1)
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int strips = N / 16;
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
// D9 bit 5: compile-time unit count KB / (CS WK) (every warp the same; escape records issued first)
// (codes with bits >= 6 set only match the RDX list below)
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)                                                               \
  if ((D9 >> 6) == 0 && MT == mt && ST == stg && WK == wk && CS == cs && RT == rt && (D9 & 1) == d9 && ((D9 >> 1) & 1) == xj && \
      (((D9 >> 2) & 1) ? 32 / wk : 1) == ob && ((D9 >> 3) & 3) == cp &&                                               \
      (((D9 >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                               \
    auto kf = rd::kern<mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc>;                                                    \
    const int smem = (wk + cs - 1) * rt * mt * 32 * 16 + wk * cp * rt * 1536;                                       \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { kf<<<strips / rt, wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4); return; }           \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4);                                               \
    return;                                                                                                          \
  }
#define RDL6(mt, stg, wk, cs, rt, d9, xj, ob, cp) RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, 0)
#define RDL5(mt, stg, wk, cs, rt, d9, xj, ob) RDL6(mt, stg, wk, cs, rt, d9, xj, ob, 0)
#define RDL4(mt, stg, wk, cs, rt, d9, xj) RDL5(mt, stg, wk, cs, rt, d9, xj, 1)
#define RDLC(mt, stg, wk, cs, cp) RDL6(mt, stg, wk, cs, 1, 1, 0, 1, cp)
// D9 bit 2: occupancy mode, 32 warps per SM (launch bounds min blocks 32 / WK, so at most 64 registers per thread)
#define RDLO(mt, stg, wk, cs) RDL5(mt, stg, wk, cs, 1, 1, 0, 32 / wk)
#ifndef RD_NO_LEGACY   // configurations of earlier submissions (no candidate uses them since v50)
  RDLO(1, 1, 16, 1) RDLO(1, 1, 8, 1) RDLO(1, 2, 16, 1) RDLO(1, 2, 8, 1) RDLO(2, 1, 16, 1) RDLO(2, 1, 8, 1)
  RDLO(1, 1, 4, 4) RDLO(1, 1, 8, 2) RDLO(1, 1, 4, 2) RDLO(4, 1, 8, 1) RDLO(4, 1, 16, 1) RDLO(2, 1, 4, 2) RDLO(1, 1, 4, 1)
  RDLO(2, 1, 4, 1) RDLO(4, 1, 4, 1) RDLO(4, 1, 4, 2) RDLO(1, 2, 4, 1) RDLO(2, 2, 4, 1)
  RDLC(2, 2, 8, 1, 2) RDLC(2, 1, 8, 1, 2) RDLC(2, 2, 8, 1, 3) RDLC(2, 2, 4, 1, 2) RDLC(4, 1, 8, 1, 2) RDLC(4, 2, 8, 1, 2) RDLC(2, 2, 4, 2, 2)
  RDLC(1, 2, 8, 1, 2) RDLC(1, 2, 16, 1, 2) RDLC(2, 2, 16, 1, 2) RDLC(4, 1, 4, 1, 2)
#define RDL3(mt, stg, wk, cs, rt, d9) RDL4(mt, stg, wk, cs, rt, d9, 0)
#define RDL2(mt, stg, wk, cs, rt) RDL3(mt, stg, wk, cs, rt, 0)
#define RDL(mt, stg, wk, cs) RDL3(mt, stg, wk, cs, 1, 0) RDL3(mt, stg, wk, cs, 1, 1)
#define RDLX(mt, stg, wk, cs) RDL4(mt, stg, wk, cs, 1, 1, 1)
  RDLX(4, 2, 8, 1) RDLX(4, 3, 8, 1) RDLX(4, 4, 8, 1) RDLX(4, 2, 4, 1) RDLX(4, 3, 4, 1) RDLX(4, 4, 4, 1) RDLX(4, 2, 4, 2)
  RDLX(4, 3, 4, 2) RDLX(2, 3, 8, 1) RDLX(2, 4, 8, 1) RDLX(2, 3, 4, 1) RDLX(2, 4, 4, 1) RDLX(2, 3, 4, 2) RDLX(1, 3, 8, 1)
  RDLX(1, 4, 8, 1) RDLX(1, 4, 4, 4) RDLX(4, 3, 2, 4) RDLX(4, 4, 4, 2) RDLX(2, 4, 4, 2) RDLX(1, 4, 4, 2)
  RDL2(2, 1, 8, 1, 2) RDL2(2, 2, 8, 1, 2) RDL2(4, 1, 8, 1, 2) RDL2(2, 1, 4, 2, 2) RDL2(4, 1, 4, 2, 2) RDL2(2, 1, 4, 1, 2)
  RDL2(4, 1, 4, 1, 2) RDL2(1, 2, 8, 1, 2) RDL2(2, 2, 4, 2, 2) RDL2(4, 1, 8, 2, 2) RDL2(2, 1, 8, 2, 2)
  RDL(1, 2, 8, 1) RDL(1, 3, 8, 1) RDL(1, 2, 4, 1) RDL(1, 2, 4, 4) RDL(1, 2, 4, 2) RDL(1, 3, 4, 4)
  RDL(2, 2, 8, 1) RDL(2, 3, 8, 1) RDL(2, 2, 4, 1) RDL(2, 2, 4, 4) RDL(2, 2, 4, 2)
  RDL(4, 1, 8, 1) RDL(4, 2, 8, 1) RDL(4, 2, 4, 1) RDL(4, 2, 4, 4) RDL(4, 2, 4, 2) RDL(4, 1, 4, 4) RDL(4, 1, 4, 1) RDL(4, 1, 4, 2)
#endif
// fixed unit count: RDK (d9, 1 block/SM bound) / RDKO (occupancy mode) / RDKC (cp.async W ring)
#define RDK(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, 0, kuc)
#define RDKO(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 32 / wk, 0, kuc)
#define RDKC(mt, stg, wk, cs, cp, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, cp, kuc)
#ifdef RD_KUC
  RDKC(2, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 16) RDKC(1, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 4) RDKO(1, 1, 16, 1, 8)
  RDKO(1, 1, 4, 1, 4) RDKO(1, 1, 4, 4, 8) RDK(2, 2, 4, 4, 8) RDK(1, 2, 8, 1, 2) RDK(1, 1, 16, 1, 1) RDKC(2, 2, 8, 1, 2, 2)
  RDK(2, 2, 8, 1, 2) RDK(4, 2, 8, 1, 2)
#endif
#ifdef RD_KUC_MORE
  RDKC(2, 2, 16, 1, 2, 8) RDKC(2, 2, 8, 1, 2, 8) RDKC(4, 1, 8, 1, 2, 16)
  RDKC(4, 2, 8, 1, 2, 16) RDKC(4, 1, 4, 1, 2, 16) RDKC(4, 2, 4, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 4) RDKC(4, 1, 4, 1, 2, 4)
  RDKC(1, 2, 16, 1, 2, 8) RDKC(2, 2, 4, 2, 2, 8)
  RDKO(1, 2, 16, 1, 8) RDKO(1, 1, 8, 1, 16) RDKO(1, 2, 8, 1, 16) RDKO(2, 1, 16, 1, 8)
  RDKO(2, 1, 8, 1, 16) RDKO(1, 2, 4, 1, 4) RDKO(2, 2, 4, 1, 4) RDKO(2, 1, 4, 1, 4) RDKO(1, 1, 4, 1, 16) RDKO(1, 2, 4, 1, 16)
  RDK(2, 2, 4, 1, 4) RDK(4, 1, 4, 1, 4) RDK(2, 2, 8, 1, 16) RDK(2, 2, 4, 1, 16) RDK(4, 1, 8, 1, 16) RDK(4, 2, 4, 1, 4)
  RDK(1, 2, 8, 1, 2) RDKO(1, 2, 8, 1, 2) RDK(2, 2, 8, 1, 2) RDKO(2, 2, 8, 1, 2) RDK(4, 2, 8, 1, 2) RDKC(2, 2, 8, 1, 2, 2)
  RDK(1, 1, 16, 1, 1) RDK(2, 1, 16, 1, 1) RDK(4, 1, 16, 1, 1) RDK(1, 4, 4, 1, 4) RDK(2, 4, 4, 1, 4) RDKO(1, 4, 4, 1, 4)
  RDK(1, 2, 4, 4, 8) RDKO(1, 2, 4, 4, 8) RDKO(1, 1, 4, 4, 8) RDK(2, 2, 4, 4, 8) RDKC(2, 2, 4, 4, 2, 8) RDK(2, 1, 4, 4, 8)
  RDKC(1, 2, 4, 4, 2, 8) RDK(2, 2, 8, 2, 8) RDKC(2, 2, 8, 2, 2, 8) RDK(1, 2, 8, 2, 8)
#endif
#ifdef RD_MORE
  RDL(1, 2, 4, 8) RDL(1, 2, 2, 8) RDL(2, 2, 4, 8) RDL(2, 2, 2, 8) RDL(4, 1, 4, 8) RDL(4, 1, 2, 8) RDL(2, 1, 4, 8)
  RDL(1, 4, 8, 1) RDL(1, 2, 16, 1) RDL(1, 3, 4, 2) RDL(1, 2, 8, 2) RDL(1, 4, 4, 4) RDL(1, 2, 2, 4) RDL(1, 3, 4, 1)
  RDL(2, 3, 4, 1) RDL(2, 2, 16, 1) RDL(2, 3, 4, 2) RDL(2, 3, 4, 4) RDL(2, 2, 8, 2) RDL(2, 1, 8, 1) RDL(2, 2, 2, 4)
  RDL(4, 1, 16, 1) RDL(4, 1, 8, 2) RDL(4, 1, 2, 4) RDL(4, 2, 2, 4)
  RDL(1, 2, 8, 4) RDLO(1, 2, 8, 4)
#endif
// full-code instantiations (any code bits, RT = 1): template parameters derived from the code (rd::code_*)
#define RDX(mt, stg, wk, cs, kuc, code)                                                                              \
  if (MT == mt && ST == stg && WK == wk && CS == cs && RT == 1 && D9 == (code) &&                                    \
      ((((code) >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                           \
    constexpr int wr_ = rd::code_wr(code), cp_ = rd::code_cp(code), opt_ = rd::code_opt(code);                       \
    auto kf = rd::kern<mt, stg, wk, cs, 1, (code) & 1, rd::code_xj(code), rd::code_ob(code, wk), cp_, kuc, opt_, wr_>; \
    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_);                                                  \
    TORCH_CHECK(strips % wr_ == 0, "rd: strips % WR");                                                               \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4); return; }    \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim = dim3(wk * wr_ * 32); lc.dynamicSmemBytes = smem; \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4);                                               \
    return;                                                                                                          \
  }
#ifdef RD_SMALLM   // submission candidates (scratch/smallm_cmp): codes with the smallm options, see rd::code_*
  RDX(1, 1, 4, 4, 8, 549) RDX(1, 1, 16, 1, 8, 101) RDX(1, 2, 4, 4, 8, 49185) RDX(1, 2, 8, 1, 2, 101)
  RDX(1, 2, 8, 1, 2, 229) RDX(1, 2, 8, 1, 2, 4197) RDX(1, 2, 8, 1, 2, 5351) RDX(1, 2, 16, 2, 2, 97)
  RDX(1, 2, 16, 2, 2, 289) RDX(1, 2, 16, 2, 2, 353) RDX(2, 1, 4, 1, 4, 1059) RDX(2, 1, 4, 1, 4, 1123)
  RDX(2, 1, 4, 1, 4, 1571) RDX(2, 1, 4, 4, 8, 49187) RDX(2, 1, 4, 4, 8, 50211) RDX(2, 1, 4, 4, 8, 50275)
  RDX(2, 1, 8, 2, 8, 25635) RDX(4, 1, 4, 1, 4, 1059) RDX(4, 1, 4, 1, 4, 32803) RDX(4, 1, 4, 1, 4, 33827)
  RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 4, 2, 101) RDX(1, 1, 16, 1, 8, 229) RDX(2, 2, 8, 1, 16, 113) RDX(2, 2, 4, 1, 16, 113)
  RDX(2, 2, 4, 1, 16, 2097)
  RDX(2, 1, 4, 1, 4, 131683) RDX(2, 1, 4, 1, 4, 133731) RDX(2, 1, 4, 1, 4, 918051) RDX(2, 1, 4, 1, 4, 920099)
  RDX(1, 2, 16, 1, 8, 1127) RDX(1, 2, 16, 1, 8, 103) RDX(2, 2, 4, 4, 8, 50275) RDX(2, 2, 4, 4, 8, 1123)
  RDX(2, 2, 8, 1, 16, 121) RDX(2, 2, 4, 1, 16, 121)
  RDX(1, 2, 16, 1, 8, 1049703) RDX(2, 1, 4, 4, 8, 1098851) RDX(2, 2, 4, 4, 8, 1098851)
  RDX(1, 4, 8, 1, 16, 1059) RDX(2, 4, 4, 1, 4, 33)
#endif
#ifdef RD_KUC_MORE   // every other configuration tested by scratch/smallm_cmp/cmp.py and probe40
  RDX(1, 1, 4, 1, 4, 37) RDX(1, 1, 4, 4, 4, 37) RDX(1, 1, 4, 4, 8, 37) RDX(1, 1, 4, 4, 8, 101)
  RDX(1, 1, 4, 4, 8, 293) RDX(1, 1, 16, 1, 1, 101) RDX(1, 1, 16, 1, 8, 37) RDX(1, 2, 4, 4, 4, 101)
  RDX(1, 2, 4, 4, 8, 49249) RDX(1, 2, 4, 4, 8, 49441) RDX(1, 2, 4, 4, 8, 50211) RDX(1, 2, 8, 1, 2, 37)
  RDX(1, 2, 8, 1, 2, 1127) RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 1, 2, 4133) RDX(1, 2, 8, 1, 2, 41057)
  RDX(1, 2, 8, 4, 2, 33) RDX(1, 2, 8, 4, 2, 37) RDX(1, 2, 8, 4, 2, 101) RDX(1, 2, 8, 4, 2, 357)
  RDX(1, 2, 16, 1, 4, 97) RDX(1, 2, 16, 2, 2, 33) RDX(2, 1, 4, 1, 4, 545) RDX(2, 1, 4, 1, 4, 547)
  RDX(2, 1, 4, 1, 4, 1635) RDX(2, 1, 4, 1, 4, 2595) RDX(2, 1, 4, 1, 4, 3619) RDX(2, 1, 4, 4, 8, 42531)
  RDX(2, 1, 4, 4, 8, 49185) RDX(2, 1, 4, 4, 8, 50467) RDX(2, 1, 4, 4, 8, 50531) RDX(2, 1, 4, 4, 8, 50723)
  RDX(2, 1, 8, 1, 2, 1571) RDX(2, 2, 4, 1, 4, 49) RDX(2, 2, 4, 1, 4, 1059) RDX(2, 2, 4, 1, 4, 3107)
  RDX(2, 2, 4, 1, 4, 33827) RDX(2, 2, 4, 4, 8, 33) RDX(2, 2, 4, 4, 8, 33827) RDX(2, 2, 4, 4, 8, 42019)
  RDX(2, 2, 4, 4, 8, 50227) RDX(2, 2, 8, 1, 2, 49) RDX(2, 2, 8, 1, 2, 1123) RDX(2, 2, 8, 1, 2, 32865)
  RDX(4, 1, 4, 1, 4, 1123) RDX(4, 1, 4, 1, 4, 1571) RDX(4, 1, 8, 1, 2, 1059) RDX(4, 2, 8, 1, 2, 33)
  RDX(4, 2, 8, 1, 2, 1123)
#endif
#ifdef RD_XLIST   // ad-hoc lists: -DRD_XLIST="RDX(...) RDX(...)"
  RD_XLIST
#endif
  TORCH_CHECK(false, "rd: no instantiation MT=", MT, " ST=", ST, " WK=", WK, " CS=", CS, " RT=", RT, " D9=", D9);
}

// router: w = stream-ordered hi/lo units [2 KU][16 S WK][1536] (rr_stream); out fp32 [m][256]
void rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t baseb,
            int64_t MT, int64_t CS, int64_t WK) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define RRL(mt, cs, wk)                                                                                              \
  if (MT == mt && CS == cs && WK == wk) {                                                                            \
    auto kf = rd::rr<mt, cs, wk>;                                                                                    \
    const int smem = (wk + cs - 1) * mt * 32 * 16;                                                                   \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, K, 128, b4, b4b);                             \
    TORCH_CHECK(e == cudaSuccess, "rr launch: ", cudaGetErrorString(e));                                             \
    return;                                                                                                          \
  }
#ifndef RD_NO_LEGACY
  RRL(1, 8, 8) RRL(1, 16, 8) RRL(1, 16, 4) RRL(1, 8, 4)
  RRL(2, 8, 8) RRL(2, 16, 8) RRL(2, 16, 4) RRL(2, 8, 4)
  RRL(4, 8, 8) RRL(4, 16, 8) RRL(4, 16, 4) RRL(4, 8, 4)
#endif
  TORCH_CHECK(false, "rr: no instantiation MT=", MT, " CS=", CS, " WK=", WK);
}

// router on uncompressed hi/lo units: w = stream-ordered [2 KU][16 S WK][2048]
void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
#define RRBL(mt, cs, wk)                                                                                             \
  if (MT == mt && CS == cs && WK == wk) {                                                                            \
    auto kf = rd::rrb<mt, cs, wk>;                                                                                   \
    const int smem = (wk + cs - 1) * mt * 32 * 16;                                                                   \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K);                                                                            \
    TORCH_CHECK(e == cudaSuccess, "rrb launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
#ifndef RD_NO_LEGACY
  RRBL(1, 8, 8) RRBL(1, 16, 8) RRBL(1, 16, 4) RRBL(1, 8, 4)
  RRBL(2, 8, 8) RRBL(2, 16, 8) RRBL(2, 16, 4) RRBL(2, 8, 4)
  RRBL(4, 8, 8) RRBL(4, 16, 8) RRBL(4, 16, 4) RRBL(4, 8, 4)
#endif
  TORCH_CHECK(false, "rrb: no instantiation MT=", MT, " CS=", CS, " WK=", WK);
}

// router at m <= 16 (rrt): w = [16 S WK][2 KU][2048] (hi, lo of each k-block adjacent, per warp contiguous)
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
#define RRTL(mt, cs, wk, pp)                                                                                         \
  if (MT == mt && CS == cs && WK == wk && P == pp) {                                                                 \
    auto kf = rd::rrt<mt, cs, wk, pp>;                                                                               \
    const int smem = (wk * mt * 32 + (cs - 1) * (mt * 32 / pp)) * 16;                                                \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K);                                                                            \
    TORCH_CHECK(e == cudaSuccess, "rrt launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  RRTL(1, 16, 8, 4) RRTL(2, 16, 8, 4) RRTL(1, 16, 8, 1) RRTL(2, 16, 8, 1) RRTL(1, 8, 8, 4) RRTL(2, 8, 8, 4)
  RRTL(1, 16, 4, 4) RRTL(2, 16, 4, 4) RRTL(4, 16, 8, 4) RRTL(1, 16, 8, 8) RRTL(2, 16, 8, 8)
  RRTL(4, 16, 8, 1) RRTL(4, 16, 4, 4) RRTL(4, 16, 8, 8) RRTL(4, 8, 8, 4) RRTL(2, 16, 4, 1) RRTL(1, 16, 4, 1)
// options (rd::rrt OPT) in bits 8+ of P: P = owners | OPT << 8 (OPT 4 needs the rank-major unit order)
#define RRTX(mt, cs, wk, pp, opt)                                                                                    \
  if (MT == mt && CS == cs && WK == wk && P == ((pp) | ((opt) << 8))) {                                              \
    auto kf = rd::rrt<mt, cs, wk, pp, opt>;                                                                          \
    const int smem = (wk * mt * 32 + (cs - (((opt) & 8) ? 0 : 1)) * (mt * 32 / pp)) * 16;                           \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K);                                                                            \
    TORCH_CHECK(e == cudaSuccess, "rrt launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
#ifdef RD_SMALLM   // OPT 9 = no order point + public-style owner epilogue (scratch/smallm_cmp/cmp_router.py)
  RRTX(1, 16, 8, 4, 9) RRTX(2, 16, 8, 4, 9) RRTX(1, 16, 8, 4, 11) RRTX(2, 16, 8, 4, 11) RRTX(4, 16, 4, 4, 9)
#endif
#ifdef RD_KUC_MORE
  RRTX(1, 16, 8, 4, 1) RRTX(1, 16, 8, 4, 2) RRTX(1, 16, 8, 4, 3) RRTX(1, 16, 8, 4, 4) RRTX(1, 16, 8, 4, 8) RRTX(1, 16, 8, 4, 15)
  RRTX(2, 16, 8, 4, 1) RRTX(2, 16, 8, 4, 2) RRTX(2, 16, 8, 4, 3) RRTX(2, 16, 8, 4, 4) RRTX(2, 16, 8, 4, 8) RRTX(2, 16, 8, 4, 15)
  RRTX(1, 16, 8, 8, 1) RRTX(1, 16, 8, 8, 9) RRTX(1, 16, 8, 1, 1) RRTX(2, 16, 8, 1, 1) RRTX(4, 16, 4, 4, 1) RRTX(4, 16, 4, 4, 3)
#endif
#ifdef RRT_XLIST
  RRT_XLIST
#endif
  TORCH_CHECK(false, "rrt: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P);
}

#ifdef RD_TL
torch::Tensor rd_tl_get(int64_t n) {
  auto t = torch::empty({n * 8}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), rd::rd_tl, n * 8 * sizeof(long long));
  return t;
}
#endif
"""
CONFIGS = [('qkv_gate', 1, (1, 1, 16, 1, 101)), ('qkv_gate', 1, (1, 1, 16, 1, 16777317)), ('qkv_gate', 1, (1, 1, 16, 1, 50331749)), ('qkv_gate', 1, (1, 1, 16, 1, 67108965)), ('qkv_gate', 1, (1, 1, 16, 1, 134217829)), ('qkv_gate', 1, (1, 1, 16, 1, 251658341)), ('qkv_gate', 1, (1, 2, 16, 1, 1127)), ('qkv_gate', 1, (1, 2, 16, 1, 251659367)), ('qkv_gate', 16, (2, 1, 4, 4, 50275)), ('qkv_gate', 16, (2, 1, 4, 4, 16827491)), ('qkv_gate', 16, (2, 1, 4, 4, 67159139)), ('qkv_gate', 16, (2, 1, 4, 4, 251708515)), ('o', 1, (1, 2, 8, 1, 2149)), ('o', 1, (1, 2, 8, 1, 251660389)), ('o', 16, (2, 1, 4, 1, 1123)), ('o', 16, (2, 1, 4, 1, 16778339)), ('o', 16, (2, 1, 4, 1, 67109987)), ('o', 16, (2, 1, 4, 1, 251659363)), ('pooler', 16, (2, 2, 8, 1, 49)), ('pooler', 16, (2, 2, 8, 1, 251658289)), ('unpooler', 16, (2, 2, 4, 1, 49)), ('unpooler', 16, (2, 2, 4, 1, 251658289))]

def _d9(units):
    """d9 code layout (all kernels build with -DD9_LAYOUT): in code byte j of a 32-bit word, offset(row g) bits 0-2,
    sign(row g + 8 of byte j - 1) bit 3, offset(row g + 8) bits 4-6, sign(row g) bit 7 (see HG2 in the kernels)."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)

def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S, KB, 1536] (perm layout), base, escapes (rows, cols, high byte, low byte)."""
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    lb5 = lb.view(S, 16, KB, 4, 16)
    c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    elb = lb[rows, cols].long()
    dec = decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)

def decode_units(units, base, N, K):
    S, KB = N // 16, K // 64
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    lbg, lbg8, cw = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    cg, cg8 = cw & 15, cw >> 4

    def hb(code):
        return ((code >> 3) << 7) | ((code & 7) + base)

    vg = (hb(cg) << 8) | lbg
    vg8 = (hb(cg8) << 8) | lbg8
    v = torch.stack([vg, vg8], dim=2)
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(N, K)
    return v.to(torch.int16).view(torch.bfloat16)

def perm_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's 16 decoded registers) for the perm layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e

def _records(cta, w, n, rows, cols, hb, lb, G, NW=16, lane_elem=None):
    """Pack escape records per (CTA, warp) sorted by unit sequence n: [G * NW, 32, 4] int32 (word0, word1, 0, 0)."""
    lane, elem = (lane_elem or perm_lane_elem)(rows, cols)
    assert (n.numel() == 0) or int(n.max()) < 255
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    gid = cta * NW + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid, lbs = rec[order], gid[order], lb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert counts.numel() == G * NW and int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * NW, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()

def plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):
    """rd: CTA (strip // WR) * CS + rank (rank: k-blocks [rank KB // CS, ..)); warp wk WR + strip % WR: units
    [wk KBc // WK, ..) of that range."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    return _records((strip // WR) * CS + rank, w * WR + strip % WR, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)


def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _probe(dev, weights):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("rd_probe46", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);\ntorch::Tensor rd_tl_get(int64_t n);",
                      cuda_sources=RD_CUDA, functions=["rd_run", "rd_tl_get"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_ER4", "-DD9_LAYOUT", "-DRD_TL"])
    print("AB GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t0:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def tg(gs, reps=31):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    cache, keep = {}, []
    lines = []
    for layer, m, (MT, ST, WK, CS, D9) in CONFIGS:
        w = weights[layer]
        if layer == "unpooler" and m <= 8:
            w = w[:1024]
        n, k = w.shape
        if (layer, n) not in cache:
            cache[(layer, n)] = compress_bf16(w.contiguous())
        comp = cache[(layer, n)]
        S, KB = n // 16, comp["KB"]
        rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        WR = 1 << ((D9 >> 11) & 3)
        KU = KB // CS // WK
        esc = plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0].contiguous().to(dev)
        ust = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
        x = torch.randn((m, k), device=dev).to(torch.bfloat16)
        o = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        keep += [esc, ust, x, o]
        f = (lambda ust=ust, x=x, o=o, esc=esc, KB=KB, comp=comp, MT=MT, ST=ST, WK=WK, CS=CS, D9=D9:
             ext.rd_run(ust, x, o, esc, KB, comp["base"], MT, ST, WK, CS, 1, D9))
        f(); torch.cuda.synchronize()
        err = float((o.double() - x.double() @ w.double().t()).norm() / (x.double() @ w.double().t()).norm())
        G = (S // WR) * CS
        runs = []
        for rep in range(9):
            FL.sum(); torch.cuda.synchronize()
            f(); torch.cuda.synchronize()
            t = ext.rd_tl_get(G).view(G, 8).double()
            sm = t[:, 5].long()
            d = (t[:, :5] - t[:, 0].min()) / 1e3
            runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        cnt = collections.Counter(sm.tolist())
        per = torch.tensor([cnt[int(s)] for s in sm])
        ts = tg([_graph(f), gfix])
        lines.append(f"AB {layer} m={m} rd{(MT, ST, WK, CS, D9)} G={G} t={ts[0] - ts[1]:.2f} err={err:.1e} SMs={len(cnt)} hist={dict(collections.Counter(cnt.values()))}")
        for c in sorted(set(per.tolist())):
            sel = per == c
            def q(kk):
                v = d[sel, kk]
                return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
            lines.append(f"AB   {c}/SM n={int(sel.sum())} start {q(0)} first {q(1)} loop {q(2)} red {q(3)} end {q(4)}")
        print(lines[-1], flush=True)
    for ln in lines:
        print(ln, flush=True)
    print(f"AB done {time.time() - t0:.0f}s", flush=True)


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(dev, weights)
    except Exception as e:
        print("AB failed", str(e)[:300], flush=True)
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
