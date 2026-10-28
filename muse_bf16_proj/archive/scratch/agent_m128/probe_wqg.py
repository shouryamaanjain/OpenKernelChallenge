# okc: problem=muse_bf16_proj
"""probe_wqg (agent_m128): m=128 qkv_gate / pooler / unpooler with wqg (src/wqg_body.cu: 128-row CTAs, 4 consumer
warpgroups, register-decoded 12-bit weights as the wgmma A operand, cluster-pair DSMEM + FP32 staging K-split) vs the
current picks (dg / pinned cuBLASLt / wq) and torch.mm, timed on the judge GPU. kernel_fn is plain torch; everything
else happens in prepare()."""
import os
import statistics
import time
import atexit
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


PRE = r"""#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
"""
CUDA_WQG = PRE + r"""#define WQG_LIST(X) X(2, 3, 6, 2, 2, 47328) X(2, 3, 6, 2, 4, 47328) X(2, 3, 6, 2, 7, 47584) X(2, 4, 5, 2, 2, 47328) X(2, 4, 5, 2, 4, 47328) X(2, 4, 5, 2, 7, 47584) X(2, 7, 6, 2, 2, 39136) X(2, 7, 6, 2, 2, 39141) X(2, 7, 6, 2, 2, 39143) X(2, 7, 6, 2, 2, 39146) X(2, 7, 6, 2, 2, 39149) X(2, 8, 5, 2, 4, 39136) X(2, 8, 5, 2, 4, 39141) X(2, 8, 5, 2, 4, 39143) X(2, 8, 5, 2, 4, 39146) X(2, 8, 5, 2, 4, 39149) X(2, 8, 5, 2, 4, 39392) X(2, 8, 5, 2, 7, 39136) X(2, 8, 5, 2, 7, 39392) X(2, 8, 5, 2, 7, 39397) X(2, 8, 5, 2, 7, 39399) X(2, 8, 5, 2, 7, 39402) X(2, 8, 5, 2, 7, 39405) X(2, 8, 6, 2, 2, 35040) X(2, 8, 6, 2, 4, 35040) X(2, 8, 6, 2, 7, 35296)
// wqg (agent_m128, Oct 28): m <= 128 GEMM on the 12-bit compressed BF16 weights (natural-k units: compress_nat +
// wg_units(units, 2), stream order per K rank: scratch/agent_m128/wqg_host.py), wgmma m64n128k16 with A = decoded
// weights in registers, B = x tile (TMA, 128B swizzle, all 128 tokens; rows past m are stale and only feed tokens >= m,
// which are never stored).
// CTA = 128 weight rows (2 row warpgroups, 64 rows each) x all 128 tokens over one of S K ranges, KQ = 2 K phases
// (phase q takes the range's k-blocks j = q, q + 2, ...): 4 consumer warpgroups (setmaxnreg 112) + 1 producer
// warpgroup (24 registers: W bulk copies, x TMA, call epoch). A single-buffered (DP = 1): k-block j + 2's unit is
// read from shared memory while the wgmma group of j runs, decoded once the group retired.
// K split, no cluster larger than 2: ranks (0, 1), (2, 3), .. form cluster pairs; for odd S rank S - 1 is a "single"
// (clustered with the single of the next row tile only for placement). The 128 x 128 FP32 tile = 8 pieces (row half
// h, token quarter u: 64 rows x 32 tokens = 8 KB); a pair's warpgroup (c, q, h) ends owning piece (h, 2c + q), a
// single's warpgroup (q, h) pieces (h, q), (h, q + 2). S > 2: the units (pairs, single) combine through an FP32
// staging buffer: non-owner units store their piece sums and bump a per-piece counter (release); the owner waits for
// count >= epoch * NWR (acquire; epoch = per-CTA call counter taken at kernel start), pulls the staged sums with bulk
// copies, adds them in FP32 and converts once to BF16. No partial is ever summed in BF16; the staging buffer needs no
// zeroing (overwritten every call, counters monotonic).
// Template ABL = diagnostics (inexact, timing only): 1 no wgmma, 2 no x data, 4 no W decode dependency, 8 no W data,
// 16 no K-split reduction; plus exact options: 32 DS (BF16 straight to global), 64 XE (x wait of k-block j + 2 in
// the shadow of group j), 128 SC (two commit groups per k-block, half the next decode overlaps), 256 DO (piece owner
// unit (u + h) % NU instead of pair 0), 512 / 1024 EXB / EXC (older exchange variants), 2048 EXD (2-step exchange:
// phase sums in smem, then one 8 KB piece per warpgroup to the partner), 4096 EXE (EXD's remote piece into a
// dedicated buffer: no cluster barrier), 8192 x log2(GW) chunked W (one bulk copy per GW k-blocks), 32768 RB (EXD's
// remote piece by one bulk DSMEM copy). Host-side skew (wqg_starts) moves k-blocks from writer to owner ranks.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif

namespace wqg {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {   // acquire at cluster scope (data pushed by the partner CTA)
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV float4 lds128f(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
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
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void st_async4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void stg4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEV float4 ldg4cg(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

constexpr int NT = 128, NWG = 2, NCW = 8, WB = NCW * 1536, XT = NT * 128, PIECE = 8192;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wq_stream(wg_units(units, 2), KB, S))
  const uint32_t* esc;           // plan_wq(S_, KB, 2, S, .., KQ): [RT * S][KQ * 8][40]
  float* stg;                    // [RT][NWR][8 pieces][4 chunks][128 threads][4] FP32 piece sums of the writer ranks
  unsigned* cnt;                 // [RT * 8][32] per-piece arrival counters (one per 128 B line), monotonic
  unsigned* tick;                // [G] per-CTA call counters (epoch)
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1]) (uneven splits allowed)
  __nv_bfloat16* out;            // [m, N] (DS: direct stores)
};

template <int KQ, int WS, int XS, int DED = 0, int GW = 1>   // DED: dedicated receive buffer bytes (EXE); GW: k-blocks per W slot
struct Geo {
  static constexpr int NCT = NCW * KQ;                 // consumer warps
  static constexpr int XR = XS * XT, WR = WS * WB * GW;
  static constexpr int RECS = KQ * NCW * 160;          // per consumer warp: 32 linked records + 8 first-index words
  static constexpr int OFF_W = XR, OFF_REC = XR + WR, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 4 + 1;   // x full/empty, W full/empty, records, receive x4, epoch
  static constexpr int OFF_EPW = OFF_BAR + NBAR * 8;
  static constexpr int OFF_DED = (OFF_EPW + 16 + 127) / 128 * 128;
  static constexpr int SMEM = 1024 + OFF_DED + DED;
  static constexpr int RECV = 4 * 3 * PIECE;           // receive area (aliases the rings once every loop is over)
  static_assert(KQ == 2, "wqg: KQ = 2 (4 consumer warpgroups)");
  static_assert(RECV + 4 * 2 * PIECE <= XR + WR, "receive area + EXC staging");
  static_assert(SMEM <= 232448, "shared memory");
};

// register split: launch L = 96 (640 threads), producer warpgroup 24, consumers 112
template <int NCT> struct RA {
  static constexpr int THREADS = NCT * 32 + 128;
  static constexpr int L = (65536 / THREADS) / 8 * 8;
  static constexpr int cons0 = L + ((L - 24) * 128 / (NCT * 32)) / 8 * 8;
  static constexpr int cons = cons0 > 256 ? 256 : cons0;
};

template <int KQ, int WS, int XS, int CL, int S, int ABL>
DEV void epi_impl(float (&acc)[64], const int b, const int tid, const Params& p, const CUtensorMap& omap, unsigned char* smem);

// ABL (diagnostics; inexact except 0): 1 no wgmma, 2 no x data, 8 no W data, 4 fake decode (no LDS dependency),
// 16 skip the K-split reduction (each CTA stores its own partial: wrong values, timing of the loop + store only)
template <int KQ, int WS, int XS, int CL, int S, int ABL>
__global__ void __launch_bounds__(RA<NCW * KQ>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<KQ, WS, XS, (ABL & 4096) ? 4 * PIECE : 0, 1 << ((ABL >> 13) & 3)>;
  constexpr int NCT = GG::NCT;
  constexpr bool ODD = (S & 1) && CL == 2;
  constexpr int NP = S / 2;                                   // cluster pairs per row tile (CL == 2)
  constexpr int NWR = CL == 2 ? NP - 1 + (S & 1) : S - 1;     // writer units per piece
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [4] one per consumer warpgroup (its receive slots)
  uint64_t* epbar = rbar + 4;
  uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // work item: row tile rt, K rank ks (recomputed after the main loop from an opaque %ctaid read, so none of the
  // epilogue's values stay live through the loop: the consumers have 112 registers, 92 of them acc + A + unit)
  auto item = [&](const int bb, int& rt_, int& ks_) {
    if constexpr (ODD) {
      if (bb < p.RT * (S - 1)) { rt_ = bb / (S - 1); ks_ = bb % (S - 1); }
      else { rt_ = bb - p.RT * (S - 1); ks_ = S - 1; }
    } else {
      rt_ = bb / S; ks_ = bb % S;
    }
  };
  const int b = blockIdx.x;
  int rt, ks;
  item(b, rt, ks);
  const bool owner = CL == 2 ? (ks < 2) : (ks == 0);
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQG_TS(k) if (p.dbg && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * 16 + (k)] = t_; }
  WQG_TS(0)
  if (p.dbg && tid == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * 16 + 5] = sm_; }
  const bool wprod = warp == NCT && lane == 0, xprod = warp == NCT + 1 && lane == 0, helper = warp == NCT + 2 && lane == 0;
  // option 8192 x log2(GW) (chunked W): one bulk copy / ring slot holds GW consecutive k-blocks of this CTA (stream
  // layout [KBm / GW][G][GW][WB]); big copies stream better on the H200 (coordinator probe47: 24-48 KB chunks)
  constexpr int GW = 1 << ((ABL >> 13) & 3);
  const int NCH = (KBc + GW - 1) / GW;   // W chunks of this CTA (a partial last chunk carries zero padding)
  const size_t wstride = (size_t)p.RT * S * WB * GW;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * GW;
  uint64_t pol = 0;
  auto wload = [&](const int jc) {   // chunk jc (k-blocks GW jc ..)
    const int slot = jc % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB * GW);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB * GW, wsrc + (size_t)jc * wstride, WB * GW, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int j) {
    const int slot = j % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, p.xtb);
    tma_2d(xring + slot * XT, &xmap, (kb0 + j) * 64, 0, bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW * GW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCT * 40), GG::RECS, s2u(recbar));
    for (int j = 0; j < WS && j < NCH; j++) wload(j);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int j = 0; j < XS && j < KBc; j++) xload(j);
  }
  if (tid == 0) {
    // receive barriers: one per consumer warpgroup, expecting its incoming partial bytes (3 pieces in a pair, 2 single)
    for (int i = 0; i < 4; i++) {
      // EXB / EXC (512 / 1024): the local piece(s) arrive by plain shared stores + one arrive per sender thread
      const bool sgl = CL == 1 || (ODD && ks == S - 1);
      mbar_init(s2u(&rbar[i]), (ABL & (512 | 1024)) && !(ABL & 2048) ? 1 + 128 : 1);
      mbar_expect_tx(s2u(&rbar[i]), (ABL & 2048) ? (sgl ? 0 : PIECE)
                                    : (ABL & (512 | 1024)) ? (sgl ? 0 : 2 * PIECE) : (sgl ? 2 : 3) * PIECE);
    }
    mbar_init(s2u(epbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCT) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (wprod) {
      for (int j = WS; j < NCH; j++) {
        mbar_wait(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
        wload(j);
      }
    } else if (xprod) {
      for (int j = XS; j < KBc; j++) {
        mbar_wait(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
        xload(j);
      }
    } else if (helper) {
      if ((owner || (ABL & 256)) && NWR > 0 && !(ABL & 16)) {
        const unsigned ep = atomicAdd(p.tick + b, 1u) + 1u;
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(s2u(epw)), "r"(ep) : "memory");
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epbar)) : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RA<NCT>::cons) : "memory");
  const int q = warp / NCW, sw = warp % NCW, h = sw >> 2, w4 = sw & 3, wg = warp >> 2, t = tid & 127;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 160;
  uint32_t myrec = 0xFFFFFFFFu;
  uint32_t A[16];
  uint4 wr[3];
  auto ldw = [&](const int j) {   // wait for k-block j's weights and load this warp's unit
    const int slot = (j / GW) % WS;
    mbar_wait(s2u(&wfull[slot]), ((j / GW) / WS) & 1);
    const uint32_t ua = wring + (slot * GW + j % GW) * WB + sw * 1536 + lane * 16;
    if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  auto dec = [&](const int s0 = 0, const int s1 = 4) {   // decode slices [s0, s1) (16 k each) of the unit in wr into A
    const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w};
    const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int s = s0; s < s1; s++) {
      HG2(cw[s], b4, hg, hg8)
      A[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      A[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      A[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      A[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
  };
  // k-block j's unit is decoded: release the W slot, patch this lane's escapes of k-block j (exact high bytes)
  auto fin = [&](const int j) {
    __syncwarp();
    if (lane == 0) mbar_arrive(s2u(&wempty[(j / GW) % WS]));
    while ((myrec & 0xFFu) == (uint32_t)j) {
      const int e = (myrec >> 13) & 31;
      const uint32_t hb = (myrec >> 18) & 0xFFu;
      const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
      const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
      for (int r = 0; r < 16; r++)
        if ((e >> 1) == r) A[r] = (A[r] & msk) | val;
      const uint32_t nx = myrec >> 26;
      myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
    }
  };
  // options (exact): 64 (XE) wait for k-block j + 2's x tile next to its W wait, in the shadow of group j (not at the
  // issue of j + 2; needs XS >= 4); 128 (SC) two commit groups per k-block (slices 0-1, 2-3): slices 0-1 of the next
  // unit are decoded once the first half retired, while the second half still runs
  constexpr bool XE = ABL & 64, SC = ABL & 128;
  static_assert(!XE || XS >= 4, "XE needs XS >= 4");
  if (q < KBc) {
    ldw(q);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    dec();
    fin(q);
    if constexpr (XE) mbar_wait(s2u(&xfull[q % XS]), (q / XS) & 1);
  }
  if (warp == 0) WQG_TS(1)
#pragma unroll 1
  for (int j = q; j < KBc; j += KQ) {
    const int xs = j % XS;
    if constexpr (!XE) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
    const uint64_t d0 = make_desc(xring + xs * XT);
    wg_fence();
    if constexpr (!(ABL & 1)) {
      wgmma128(acc, A + 0, d0 + 0);
      wgmma128(acc, A + 4, d0 + 2);
      if constexpr (SC) wg_commit();
      wgmma128(acc, A + 8, d0 + 4);
      wgmma128(acc, A + 12, d0 + 6);
    } else {
      asm volatile("" :: "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(A[4]), "r"(A[5]), "r"(A[6]), "r"(A[7]));
      asm volatile("" :: "r"(A[8]), "r"(A[9]), "r"(A[10]), "r"(A[11]), "r"(A[12]), "r"(A[13]), "r"(A[14]), "r"(A[15]));
      if constexpr (SC) wg_commit();
    }
    wg_commit();
    const bool nx = j + KQ < KBc;
    if (nx) {
      ldw(j + KQ);
      if constexpr (XE) mbar_wait(s2u(&xfull[(j + KQ) % XS]), ((j + KQ) / XS) & 1);
    }
    if constexpr (SC) {
      wg_wait<1>();
      if (nx) dec(0, 2);
    }
    wg_wait<0>();
    if (t == 0) mbar_arrive(s2u(&xempty[xs]));   // this warpgroup's group of k-block j retired
    if (nx) {
      if constexpr (SC) dec(2, 4); else dec();
      fin(j + KQ);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  WQG_TS(2)
  if (p.dbg && tid == 3 * 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 16 + 10] = t_; }   // last warpgroup's loop end
  // ---------------- K-split reduction ----------------
  {
    uint32_t b2, tid2;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b2));
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid2));
    epi_impl<KQ, WS, XS, CL, S, ABL>(acc, (int)b2, (int)tid2, p, omap, smem);
  }
}

template <int KQ, int WS, int XS, int CL, int S, int ABL>
DEV void epi_impl(float (&acc)[64], const int b, const int tid, const Params& p, const CUtensorMap& omap, unsigned char* smem) {
  using GG = Geo<KQ, WS, XS, (ABL & 4096) ? 4 * PIECE : 0, 1 << ((ABL >> 13) & 3)>;
  constexpr int NCT = GG::NCT;
  constexpr bool ODD = (S & 1) && CL == 2;
  constexpr int NP = S / 2;
  constexpr int NWR = CL == 2 ? NP - 1 + (S & 1) : S - 1;
  const uint32_t sb = s2u(smem);
  uint64_t* rbar = (uint64_t*)(smem + GG::OFF_BAR) + 2 * XS + 2 * WS + 1;
  uint64_t* epbar = rbar + 4;
  uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
  int rt, ks;
  if constexpr (ODD) {
    if (b < p.RT * (S - 1)) { rt = b / (S - 1); ks = b % (S - 1); }
    else { rt = b - p.RT * (S - 1); ks = S - 1; }
  } else {
    rt = b / S; ks = b % S;
  }
  const bool single = CL == 1 || (ODD && ks == S - 1);
  const bool owner = CL == 2 ? (ks < 2) : (ks == 0);
  const int c = single ? 0 : (ks & 1);                                // rank in the pair
  const int warp = tid >> 5, lane = tid & 31;
  const int q = warp / NCW, sw = warp % NCW, h = sw >> 2, w4 = sw & 3, wg = warp >> 2, t = tid & 127;
  if constexpr (ABL & 16) {   // diagnostic: no reduction, every CTA stores its own partial of piece (h, 2c + q)
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
  } else if constexpr (CL == 2 && (ABL & 4096)) {
    // EXE: the partner pushes into a dedicated buffer, so only this CTA's loops must be over (local step aliases the rings)
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");                 // (start) partner barriers initialized
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
  } else if constexpr (CL == 2) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");                 // (start) partner barriers initialized
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");       // my rings are free (every loop done)
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else {
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");               // every warpgroup's loop is done
  }
  WQG_TS(7)
  uint32_t myrank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(myrank));
  const uint32_t recv = sb;   // [4 warpgroups][3 slots][4 chunks][128 threads][16 B]
  // this thread's sums of its owned pieces, compacted into acc[0..15] (pair: u = 2c + q; single: u = q) and
  // acc[16..31] (single: u = q + 2), with compile-time indices only (runtime indexing would put acc in local memory)
  const int u0 = single ? q : 2 * c + q;
  float* const v0 = acc;
  float* const v1 = acc + 16;
  if constexpr (!(ABL & 16) && (ABL & 2048)) {
    // EXD (2048): two steps. (1) local: warpgroup (q, h) hands its pieces u with (u & 1) == 1 - q to warpgroup (1 - q, h)
    // (slot 0: own token half u >> 1 == c, slot 1: the partner's half), named barrier per row half; (2) the phase sum of
    // the partner's piece 2 (1 - c) + q goes to partner warpgroup (q, h) (slot 2, 8 KB): 32 KB of DSMEM per CTA.
    // Singles (no partner) stop after step (1): pieces q and q + 2.
#pragma unroll
    for (int u = 0; u < 4; u++) {
      if ((u & 1) == q) continue;
      const int sl = (u >> 1) == c ? 0 : 1;
      const uint32_t dl = recv + (uint32_t)(((((1 - q) * NWG + h) * 3 + sl) * 4) * 2048 + t * 16);
#pragma unroll
      for (int k = 0; k < 4; k++)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dl + k * 2048), "f"(acc[16 * u + 4 * k]), "f"(acc[16 * u + 4 * k + 1]), "f"(acc[16 * u + 4 * k + 2]), "f"(acc[16 * u + 4 * k + 3]) : "memory");
    }
    asm volatile("bar.sync %0, 256;" :: "r"(6 + h) : "memory");
    // acc[0..15] = own-half piece 2c + q (phase sum), acc[16..31] = partner-half piece 2 (1 - c) + q (phase sum)
#pragma unroll
    for (int u = 0; u < 4; u++) {
      if ((u & 1) != q) continue;
      const int sl = (u >> 1) == c ? 0 : 1;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 r = lds128f(recv + (uint32_t)(((wg * 3 + sl) * 4 + k) * 2048 + t * 16));
        const float a0 = acc[16 * u + 4 * k] + r.x, a1 = acc[16 * u + 4 * k + 1] + r.y, a2 = acc[16 * u + 4 * k + 2] + r.z, a3 = acc[16 * u + 4 * k + 3] + r.w;
        if (sl == 0) { acc[4 * k] = a0; acc[4 * k + 1] = a1; acc[4 * k + 2] = a2; acc[4 * k + 3] = a3; }
        else { acc[16 + 4 * k] = a0; acc[16 + 4 * k + 1] = a1; acc[16 + 4 * k + 2] = a2; acc[16 + 4 * k + 3] = a3; }
      }
    }
    WQG_TS(8)
    if (!single) {
      // remote slot: EXE a dedicated buffer [4 warpgroups][PIECE], else slot 2 of the (aliased) receive area
      const uint32_t rslot = (ABL & 4096) ? sb + GG::OFF_DED + (uint32_t)(wg * PIECE) : recv + (uint32_t)((wg * 3 + 2) * PIECE);
      if constexpr (ABL & 32768) {
        // RB: stage the piece in this warpgroup's slot 1 (its local-step data is consumed), one 8 KB bulk DSMEM copy
        // (bulk copies moved ~2.7x more bytes per us than element-wise st.async in the H100 timelines)
        const uint32_t stg1 = recv + (uint32_t)((wg * 3 + 1) * PIECE);
        asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");   // every thread read slot 1
#pragma unroll
        for (int k = 0; k < 4; k++)
          asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(stg1 + (uint32_t)(k * 2048 + t * 16)), "f"(acc[16 + 4 * k]), "f"(acc[16 + 4 * k + 1]), "f"(acc[16 + 4 * k + 2]), "f"(acc[16 + 4 * k + 3]) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
        if (t == 0) {
          asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(mapa(rslot, myrank ^ 1u)), "r"(stg1), "r"(PIECE), "r"(mapa(s2u(&rbar[wg]), myrank ^ 1u)) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      } else {
        const uint32_t dst = mapa(rslot + (uint32_t)(t * 16), myrank ^ 1u), bar = mapa(s2u(&rbar[wg]), myrank ^ 1u);
#pragma unroll
        for (int k = 0; k < 4; k++) st_async4(dst + k * 2048, acc[16 + 4 * k], acc[16 + 4 * k + 1], acc[16 + 4 * k + 2], acc[16 + 4 * k + 3], bar);
      }
      mbar_wait_cl(s2u(&rbar[wg]), 0);
      WQG_TS(9)
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 r = lds128f(rslot + (uint32_t)(k * 2048 + t * 16));
        acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
      }
    }
  } else if constexpr (!(ABL & 16)) {
    if (!single) {
      constexpr bool LOC = ABL & (512 | 1024), BLK = ABL & 1024;
      // EXC: the two remote pieces are staged in this CTA's smem past the receive area, then one bulk DSMEM copy each
      const uint32_t stage = sb + GG::RECV + (uint32_t)(wg * 2 * PIECE);
#pragma unroll
      for (int u = 0; u < 4; u++) {
        if (u == u0) continue;
        const int co = u >> 1, qo = u & 1;
        const int s = (c != co ? 2 : 0) + (q != qo ? 1 : 0) - 1;
        const uint32_t dl = recv + (uint32_t)((((qo * NWG + h) * 3 + s) * 4) * 2048 + t * 16);
        if (LOC && c == co) {   // local owner (other phase, same row half): plain stores + one arrive
#pragma unroll
          for (int k = 0; k < 4; k++)
            asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dl + k * 2048), "f"(acc[16 * u + 4 * k]), "f"(acc[16 * u + 4 * k + 1]), "f"(acc[16 * u + 4 * k + 2]), "f"(acc[16 * u + 4 * k + 3]) : "memory");
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(&rbar[qo * NWG + h])) : "memory");
          continue;
        }
        if (BLK) {   // stage piece (slot (u & 1) of this warpgroup's staging) for the bulk copy below
#pragma unroll
          for (int k = 0; k < 4; k++)
            asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(stage + (uint32_t)((u & 1) * PIECE + k * 2048 + t * 16)), "f"(acc[16 * u + 4 * k]), "f"(acc[16 * u + 4 * k + 1]), "f"(acc[16 * u + 4 * k + 2]), "f"(acc[16 * u + 4 * k + 3]) : "memory");
          continue;
        }
        const uint32_t trank = myrank ^ (uint32_t)(c != co ? 1 : 0);
        const uint32_t dst = mapa(dl, trank), bar = mapa(s2u(&rbar[qo * NWG + h]), trank);
#pragma unroll
        for (int k = 0; k < 4; k++) st_async4(dst + k * 2048, acc[16 * u + 4 * k], acc[16 * u + 4 * k + 1], acc[16 * u + 4 * k + 2], acc[16 * u + 4 * k + 3], bar);
      }
      if constexpr (BLK) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
        if (t == 0) {
#pragma unroll
          for (int qo = 0; qo < 2; qo++) {   // remote owners (1 - c, qo, h): pieces u = 2 (1 - c) + qo
            const int s = 2 + (q != qo ? 1 : 0) - 1;
            const uint32_t dl = recv + (uint32_t)(((qo * NWG + h) * 3 + s) * PIECE);
            const uint32_t trank = myrank ^ 1u;
            asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(mapa(dl, trank)), "r"(stage + (uint32_t)(qo * PIECE)), "r"(PIECE), "r"(mapa(s2u(&rbar[qo * NWG + h]), trank)) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      }
      WQG_TS(8)
#pragma unroll
      for (int u = 1; u < 4; u++)
        if (u == u0) {
#pragma unroll
          for (int i = 0; i < 16; i++) acc[i] = acc[16 * u + i];
        }
      mbar_wait_cl(s2u(&rbar[wg]), 0);
      WQG_TS(9)
#pragma unroll
      for (int s = 0; s < 3; s++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const float4 r = lds128f(recv + (uint32_t)(((wg * 3 + s) * 4 + k) * 2048 + t * 16));
          acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
        }
    } else {
      // single: pieces u = 1 - q, 3 - q go to warpgroup (1 - q, h) of this CTA (its slots (u >> 1))
#pragma unroll
      for (int uu = 0; uu < 2; uu++) {
#pragma unroll
        for (int qq = 0; qq < 2; qq++) {
          if (qq != q) continue;
          const int u = (1 - qq) + 2 * uu;
          const uint32_t dl = recv + (uint32_t)(((((1 - qq) * NWG + h) * 3 + uu) * 4) * 2048 + t * 16);
          if constexpr (ABL & (512 | 1024)) {
#pragma unroll
            for (int k = 0; k < 4; k++)
              asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dl + k * 2048), "f"(acc[16 * u + 4 * k]), "f"(acc[16 * u + 4 * k + 1]), "f"(acc[16 * u + 4 * k + 2]), "f"(acc[16 * u + 4 * k + 3]) : "memory");
          } else {
            const uint32_t dst = mapa(dl, myrank), bar = mapa(s2u(&rbar[(1 - qq) * NWG + h]), myrank);
#pragma unroll
            for (int k = 0; k < 4; k++) st_async4(dst + k * 2048, acc[16 * u + 4 * k], acc[16 * u + 4 * k + 1], acc[16 * u + 4 * k + 2], acc[16 * u + 4 * k + 3], bar);
          }
        }
      }
      if constexpr (ABL & (512 | 1024)) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(&rbar[(1 - q) * NWG + h])) : "memory");
      if (q) {
#pragma unroll
        for (int i = 0; i < 16; i++) { acc[i] = acc[16 + i]; acc[16 + i] = acc[48 + i]; }
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) acc[16 + i] = acc[32 + i];
      }
      mbar_wait_cl(s2u(&rbar[wg]), 0);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 r0 = lds128f(recv + (uint32_t)(((wg * 3 + 0) * 4 + k) * 2048 + t * 16));
        const float4 r1 = lds128f(recv + (uint32_t)(((wg * 3 + 1) * 4 + k) * 2048 + t * 16));
        acc[4 * k] += r0.x; acc[4 * k + 1] += r0.y; acc[4 * k + 2] += r0.z; acc[4 * k + 3] += r0.w;
        acc[16 + 4 * k] += r1.x; acc[16 + 4 * k + 1] += r1.y; acc[16 + 4 * k + 2] += r1.z; acc[16 + 4 * k + 3] += r1.w;
      }
    }
  } else {
#pragma unroll
    for (int u = 1; u < 4; u++)
      if (u == u0) {
#pragma unroll
        for (int i = 0; i < 16; i++) acc[i] = acc[16 * u + i];
      }
  }
  WQG_TS(3)
  // global step (S > 2). Units: cluster pairs 0 .. NP - 1, then the single (odd S); every unit holds all 8 piece sums.
  // Piece (h, u) is owned by unit 0 (default) or, with option 256 (DO), by unit (u + h) % NU, so the staging reads /
  // writes spread over every CTA of the row tile. Non-owner units store their FP32 piece sum into staging slot
  // (unit - owner + NU) % NU - 1 and bump the piece counter (release); the owner waits for count >= epoch * NWR (acquire),
  // adds the NWR staged sums (FP32) and converts once to BF16.
  constexpr int NWR_ = NWR;
  constexpr int NU = CL == 2 ? NP + (S & 1) : S;
  const int unit = CL == 2 ? (single ? NP : ks / 2) : ks;
  const int npc = (single && !(ABL & 16)) ? 2 : 1;
  bool ownp[2], anyw = false, anyo = false;
  int slot[2];
#pragma unroll
  for (int pi = 0; pi < 2; pi++) {
    const int u = single ? q + 2 * pi : u0;
    const int ow = (ABL & 256) ? (u + h) % NU : 0;
    ownp[pi] = (ABL & 16) || NWR_ == 0 || unit == ow;
    slot[pi] = (unit - ow + NU) % NU - 1;
    if (pi < npc) { anyw |= !ownp[pi]; anyo |= ownp[pi]; }
  }
  if (anyw) {
#pragma unroll
    for (int pi = 0; pi < 2; pi++) {
      if (pi < npc && !ownp[pi]) {
        const int u = single ? q + 2 * pi : u0, pc = h * 4 + u;
        const float* v = pi ? v1 : v0;
        float* dst = p.stg + ((size_t)(rt * NWR + slot[pi]) * 8 + pc) * 2048 + t * 4;
#pragma unroll
        for (int k = 0; k < 4; k++) stg4(dst + k * 512, v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
      }
    }
    __threadfence();
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    if (t == 0) {
#pragma unroll
      for (int pi = 0; pi < 2; pi++)
        if (pi < npc && !ownp[pi]) {
          const int u = single ? q + 2 * pi : u0;
          asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p.cnt + (size_t)(rt * 8 + h * 4 + u) * 32) : "memory");
        }
    }
  }
  if (!anyo) {
    if ((ABL & 1024) && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    WQG_TS(4)
    return;
  }
  if (NWR_ > 0 && !(ABL & 16)) {
    // owner: thread 0 waits for the piece counters, then pulls the NWR staged sums of each owned piece with bulk copies
    // into this warpgroup's (consumed) receive slots (no registers held while they fly); everyone adds them from smem
    static_assert(NWR <= 3, "wqg: at most 3 staged sums per owned piece");
    if (t == 0) {
      mbar_wait(s2u(epbar), 0);
      const unsigned target = lds32(s2u(epw)) * (unsigned)NWR;
      int nb = 0;
#pragma unroll 1
      for (int pi = 0; pi < npc; pi++) {
        if (!ownp[pi]) continue;
        const int u = single ? q + 2 * pi : u0;
        const unsigned* cp = p.cnt + (size_t)(rt * 8 + h * 4 + u) * 32;
        // poll in inline asm (a C++ loop with __trap() made ptxas serialize the main loop's wgmma, C7512);
        // trap after ~2^26 polls so a broken protocol fails loudly instead of hanging
        asm volatile("{ .reg .u32 v, n; .reg .pred P, Q; mov.u32 n, 0;\n"
                     "W_%=: ld.acquire.gpu.global.u32 v, [%0]; sub.s32 v, v, %1; setp.ge.s32 P, v, 0; @P bra D_%=;\n"
                     "add.u32 n, n, 1; setp.gt.u32 Q, n, 67108864; @Q trap; bra W_%=;\n"
                     "D_%=: }" :: "l"(cp), "r"(target) : "memory");
        nb += NWR;
      }
      asm volatile("fence.proxy.async.global;" ::: "memory");   // acquired generic-proxy data, read by the async proxy
      mbar_expect_tx(s2u(&rbar[wg]), (uint32_t)nb * PIECE);
      int sl = 0;
#pragma unroll 1
      for (int pi = 0; pi < npc; pi++) {
        if (!ownp[pi]) continue;
        const int pc = h * 4 + (single ? q + 2 * pi : u0);
        for (int w2 = 0; w2 < NWR; w2++, sl++)
          bulk_g2s(recv + (uint32_t)((wg * 3 + sl) * PIECE), p.stg + ((size_t)(rt * NWR + w2) * 8 + pc) * 2048, PIECE, s2u(&rbar[wg]));
      }
    }
    mbar_wait(s2u(&rbar[wg]), 1);
    int sl = 0;
#pragma unroll
    for (int pi = 0; pi < 2; pi++) {
      if (pi < npc && ownp[pi]) {
        float* v = pi ? v1 : v0;
#pragma unroll
        for (int w2 = 0; w2 < NWR; w2++, sl++)
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const float4 r = lds128f(recv + (uint32_t)(((wg * 3 + sl) * 4 + k) * 2048 + t * 16));
            v[4 * k] += r.x; v[4 * k + 1] += r.y; v[4 * k + 2] += r.z; v[4 * k + 3] += r.w;
          }
      }
    }
  }
  WQG_TS(4)
  // BF16 conversion (once, from the FP32 sum) into a [32 tokens][64 rows] tile in this warpgroup's receive slot
  // (consumed), then one TMA store per piece (tokens >= m clipped by the tensor map)
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  const int g = lane >> 2, cc = lane & 3;
  const bool odd = g & 1;
#pragma unroll
  for (int pi = 0; pi < 2; pi++) {
    if (pi < npc && ownp[pi]) {
      const int u = single ? q + 2 * pi : u0;
      const float* v = pi ? v1 : v0;
      uint32_t* tile = (uint32_t*)(smem + (wg * 3 + pi) * PIECE);
      const int rp = 8 * w4 + (g >> 1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
        const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[4 * i] : v[4 * i + 1], 4);
        const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[4 * i + 2] : v[4 * i + 3], 4);
        const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[4 * i + 1]) : __floats2bfloat162_rn(v[4 * i], x0);
        const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[4 * i + 3]) : __floats2bfloat162_rn(v[4 * i + 2], x2);
        if constexpr (ABL & 32) {   // DS: straight to global (rows 2 rp, 2 rp + 1 / + 8 of token 32 u + tk)
          const int tok = 32 * u + tk;
          if (tok < p.m) {
            uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
            o[0] = *(const uint32_t*)&lo;
            o[4] = *(const uint32_t*)&hi;
          }
        } else {
          tile[tk * 32 + rp] = *(const uint32_t*)&lo;
          tile[tk * 32 + rp + 4] = *(const uint32_t*)&hi;
        }
      }
      if constexpr (ABL & 32) continue;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(32 * u), "r"(s2u(tile)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores (and EXC copies) read out
  WQG_TS(6)
}
}  // namespace wqg

#ifndef WQG_LIST   // (KQ, WS, XS, CL, S, ABL)
#define WQG_LIST(X) X(2, 8, 6, 2, 2, 0) X(2, 8, 6, 2, 4, 0) X(2, 8, 6, 2, 7, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wq_stream(wg_units(units, 2), KB, S) uint8; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wq(.., 2, S, .., 2)
// stg: fp32 >= RT * NWR * 8 * 2048; sync: int32 >= G + RT * 8 * 32 (zeroed once; tick | counters)
void wqg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor stg, torch::Tensor sync,
             int64_t KB, int64_t base, int64_t KQ, int64_t WS, int64_t XS, int64_t CL, int64_t S, torch::Tensor dbg, int64_t abl,
             torch::Tensor kbs) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqg: m <= 128");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqg: shape");
  const int RT = N / 128;
  const int G = RT * (int)S;
  TORCH_CHECK(CL == 1 || CL == 2, "wqg: CL");
  TORCH_CHECK(CL == 1 || (S % 2 == 0) || (RT % 2 == 0), "wqg: odd S needs an even row-tile count");
  const int NWR = CL == 2 ? (int)(S / 2 - 1 + (S & 1)) : (int)(S - 1);
  TORCH_CHECK(stg.numel() >= (int64_t)RT * NWR * 8 * 2048, "wqg: staging buffer");
  TORCH_CHECK(sync.numel() >= (int64_t)G + (int64_t)RT * 8 * 32, "wqg: sync buffer");
  wqg::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.stg = (float*)stg.data_ptr();
  p.tick = (unsigned*)sync.data_ptr();
  p.cnt = (unsigned*)sync.data_ptr() + G;
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.out = (__nv_bfloat16*)out.data_ptr();
  TORCH_CHECK(S >= 1 && S <= 15, "wqg: S <= 15");
  // K rank boundaries: kbs (cpu int64, S + 1 entries) for an uneven split, else (r KB) / S
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqg: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqg: kbs must span [0, KB]");
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 2, "wqg: each rank needs >= 2 k-blocks");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 128 ? ((m + 7) & ~7) : 128;   // x rows per tile: ceil8(m) (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqg_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqg: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 32};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqg_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqg: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQGL(kq, ws, xs, cl, s, ab)                                                                                  \
  if (KQ == kq && WS == ws && XS == xs && CL == cl && S == s && abl == ab) {                                        \
    using GG = wqg::Geo<kq, ws, xs, ((ab) & 4096) ? 4 * wqg::PIECE : 0, 1 << (((ab) >> 13) & 3)>;                    \
    auto kf = wqg::kern<kq, ws, xs, cl, s, ab>;                                                                       \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqg::RA<kq * 8>::THREADS); cfg.dynamicSmemBytes = GG::SMEM;          \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl;                                      \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = cl > 1 ? 1 : 0;                                                                    \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wqg launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQG_LIST(WQGL)
  TORCH_CHECK(false, "wqg: no instantiation KQ=", KQ, " WS=", WS, " XS=", XS, " CL=", CL, " S=", S, " abl=", abl);
}
"""
CUDA_BASE = PRE + r"""#define WQ_LIST(X) X(128, 1, 1, 12, 8, 1, 4) X(128, 1, 2, 12, 8, 1, 4) X(128, 1, 3, 8, 8, 1, 4)

// wq: GEMM on 12-bit compressed BF16 weights (natural-k units, compress_nat + wg_units), wgmma with A = the decoded
// weights in registers (warp w of a warpgroup = rows 16 w .. 16 w + 15 of its m64 A operand) and B = the x tile in
// shared memory (TMA 2D, NT tokens x 64 k, 128B swizzle; tokens >= m zero-filled).
// CTA = NWG consumer warpgroups (64 weight rows each) + 1 producer warp; work item = (row group rg of 64 NWG rows,
// token tile t0, K rank kp of a CL-CTA cluster; rank kp takes k-blocks [kp KB / CL, (kp + 1) KB / CL)).
// Two independent rings so the weight stream can run far ahead of x: W (WS slots of one k-block = NWG * 4 units,
// one bulk copy each, released per warp as soon as the warp's unit is in registers) and x (XS slots, released per
// warpgroup when the wgmma that read it retired). Producer lane 0 feeds W, lane 1 feeds x.
// Escapes are exact: the true high byte replaces the decoded one in the A registers (per-warp records, seq = local kb).
// Epilogue: warp block b (16 rows x NT tokens) is owned by rank b % CL; non-owners push their fp32 partial
// (st.async, fragment order) into the owner's receive buffer; owners add, convert to bf16 into a [NT][16] tile and
// TMA-store it (tokens >= m clipped by the tensor map). CL == 1: every warp stores its own block.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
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

#ifndef WQ_IL
#define WQ_IL 0
#endif
// Hooks for embedding the kernel in a layer (programmatic dependent launch): the x producer runs LAYER_WAIT() before
// its first x load (x is the only input a previous kernel writes) and LAYER_TRIGGER() right after. Empty here.
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
#endif
#ifndef WQ_EARLY
#define WQ_EARLY 1
#endif
namespace wq {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
#ifdef WQ_RELAXED
// relaxed: a consumer's slot release needs no release fence (the slot's LDS results are already consumed, its wgmma
// reads already retired by wgmma.wait_group); the default .release makes the arrive wait for the warp's in-flight wgmma
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
#else
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
#endif
#ifndef WQ_PSLEEP
#define WQ_PSLEEP 0
#endif
// producer polls: back off between failed try_waits so a waiting producer does not compete with the consumers
DEV void mbar_wait_p(uint32_t bar, uint32_t phase) {
  if constexpr (WQ_PSLEEP == 0) {
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
  } else {
    uint32_t ok;
    for (;;) {
      asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
      if (ok) break;
      __nanosleep(WQ_PSLEEP);
    }
  }
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_2d_pf(const CUtensorMap* map, int c0, int c1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)map), "r"(c0), "r"(c1) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// x tile into the same offset of every CTA in ctamask (each CTA's own barrier at that offset gets the bytes)
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t ctamask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(ctamask) : "memory");
}
// arrive on the barrier at the same offset in cluster CTA `rank` (relaxed: the slot's reads have already completed)
DEV void mbar_arrive_cl(uint32_t bar, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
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

// generated by src/gen_wgrs.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A from registers, B from a smem descriptor
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);
template <> DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<24>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<192>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<256>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}


struct Params {
  const uint8_t* w;              // [RG][KB][NWG * 4][1536] (wg_units)
  const uint32_t* esc;           // [RG * CL][NWG * 4][32] word0 records (seq = local k-block), sentinel 0xFFFFFFFF
  long long* dbg;
  int m, N, KB, ngrp;
  uint32_t base4;
  int so;                        // 1: W in stream order [k-block step][row group * CL + rank] (one contiguous span per step)
  int xpf;                       // 1: the x producer prefetches all of this CTA's x tiles into L2 at the start
  int ri;                        // 1 (with so): each CTA's escape records sit right after its k-block-0 tile in the W
                                 // stream (step 0 = [G][WB + RECS], then [KB - 1][G][WB]): fetched next to that tile
                                 // instead of from a separate array that DRAM serves late (the stream's row hits first)
  uint32_t xtb;                  // bytes of one x tile: min(NT, ceil8(m)) rows x 128 (a box past m takes TMA's slow
                                 // out-of-bounds fill; rows >= m of a slot stay stale and only feed unstored outputs)
  __nv_bfloat16* out;            // [m, N] (the piecewise cluster epilogue stores directly)
};

template <int NT, int NWG, int CL, int WS, int XS, int KQ = 1, int WC = 0, int AL = 0, int GW = 1>
struct Geo {
  static constexpr int NCW = NWG * 4;
  static constexpr int XT = NT * 128;                   // x slot: NT tokens x 64 k bf16
  static constexpr int WB = NCW * 1536;                 // W slot: the row group's units of one k-block
  static constexpr int XR = XS * XT, WR = WS * WB * (WC ? KQ : 1) * GW;   // WC: every consumer warp owns WS unit slots; GW: k-blocks per W slot
  static constexpr int RECS = KQ * NCW * 40 * 4;          // per consumer warp: 32 linked records + 32 per-lane first indices
  static constexpr int WPART = 32 * (NT / 2) * 4;       // one warp block's fp32 partial (fragment order)
  static constexpr int NOWN = (NCW + CL - 1) / CL;      // warp blocks a rank owns at most (block b -> rank b % CL)
  // PW (more cluster ranks than warp blocks): ownership by 512 B pieces (one float4 per lane: a warp block's 8-token
  // column j4), piece p = sw NT / 8 + j4 owned by rank p % CL, so every rank receives and the busiest one less
  static constexpr bool PW = CL > NCW;
  static constexpr int NPT = NCW * (NT / 8), NOWNP = (NPT + CL - 1) / CL;
  static constexpr int RECVB = CL > 1 ? (PW ? (CL - 1) * NOWNP * 512 : (CL - 1) * NOWN * WPART) : 0;
  // AL: the receive buffer lives in the x ring past the K-phase hand-over area (used only once every wgmma retired)
  static constexpr int KQEND = NCW * NT * 32 + (KQ - 1) * NCW * 32 * (NT / 2) * 4;
  static constexpr int OFF_W = XR, OFF_REC = XR + WR;
  static constexpr int OFF_RECV = AL ? (KQEND + 15) / 16 * 16 : OFF_REC + RECS;
  static constexpr int OFF_BAR = OFF_REC + RECS + (AL ? 0 : RECVB);
  static_assert(!AL || (CL > 1 && OFF_RECV + RECVB <= XR), "aliased receive buffer must fit in the x ring");
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * XS + 2 * WS + 2) * 8 + 16;
  static_assert(NT % 8 == 0 && NT <= 256, "NT");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(NT * 32 <= (CL > 1 ? WPART : XT * XS / NCW), "bf16 staging tile");
  // K phases 1 .. KQ - 1 hand their partials to phase 0 through the x ring (past phase 0's bf16 staging tiles)
  static_assert(KQ == 1 || NCW * NT * 32 + (KQ - 1) * NCW * 32 * (NT / 2) * 4 <= XT * XS, "K phases");
};

// Register split (setmaxnreg) for wide tiles (NT >= 192) or 4 consumer warpgroups of NT >= 96: the producers form a
// full warpgroup that drops to 24 registers so the consumers can hold NT / 2 accumulators plus the A buffers without
// ptxas spilling or serializing the wgmma (C7512).
// setmaxnreg moves registers within the CTA's launch allocation (L per thread, the most the launch bounds allow):
// the consumers may only grow by what the producer warpgroup frees, or setmaxnreg.inc would wait forever.
template <int NT, int NCT, int NB = 0> struct RAc {
  static constexpr bool on = NT >= 192 || (NCT >= 16 && NT >= 96);
  static constexpr int prod = (on || NB) ? 128 : 64;   // NB: + 2 signaler warps (W, x)
  static constexpr int L = (65536 / (NCT * 32 + prod)) / 8 * 8;
  static constexpr int cons0 = L + ((L - 24) * 128 / (NCT * 32)) / 8 * 8;
  static constexpr int cons = cons0 > 256 ? 256 : cons0;
  static_assert(!on || (cons * NCT * 32 + 24 * 128 <= L * (NCT * 32 + 128)), "register split exceeds the launch allocation");
};
// DPX = DP + 10 (UB - 1): UB k-blocks per wgmma group (UB = 2: 8 wgmma per commit, so one warpgroup's per-group
// chain of barrier waits, loads and decode hides under the other's longer group; needs KBc % (UB KQ) == 0)
template <int NT, int NWG, int CL, int WS, int XS, int ABL = 0, int DPX = 2, int KQ = 1>
__global__ void __launch_bounds__(KQ * NWG * 128 + RAc<NT, KQ * NWG * 4, (DPX / 640) % 2>::prod, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p,
                                                          const __grid_constant__ CUtensorMap omap) {
  // DPX = DP + 10 (UB - 1) + 20 WC; WC: each consumer warp streams its own units through a cp.async ring of WS slots
  // (no W producer, no W mbarriers: a warp-local cp.async.wait_group replaces them)
  // DPX >= 40: x multicast (MC = 2): a cluster of 2 CTAs on adjacent row groups (same token tile, whole K) shares
  // every x tile; CTA r issues the tiles of k-blocks j with j % 2 == r into both CTAs' rings
  // DPX >= 80: the cluster receive buffer aliases the x ring (AL), freeing smem for deeper rings
  // DPX >= 160: ping-pong (PP): the two warpgroups of a K phase take turns issuing their wgmma groups (named barriers),
  // so one decodes its next k-block while the tensor pipe runs the other's group (in lockstep both decode at once and
  // the pipe idles for the whole decode chain)
  // DPX >= 320: look-ahead (LA): k-block j + 2's W wait and unit loads are issued right after k-block j + 1's decode,
  // a whole iteration before that unit is decoded (its LDS latency and the W barrier leave the per-k-block chain)
  // DPX >= 640: named-barrier signaling (NB): two signaler warps wait on the TMA full barriers and release the consumers
  // through hardware named barriers (one per ring slot), so no consumer polls an mbarrier in shared memory (under the
  // wgmma operand traffic a shared-memory poll takes 100-300 clk on the per-k-block chain)
  constexpr int NB = (DPX / 640) % 2;
  constexpr int LA = (DPX / 320) % 2, PP = (DPX / 160) % 2, AL = (DPX / 80) % 2, MC = (DPX / 40) % 2 + 1, DPX0 = DPX % 40;
  constexpr int DP = DPX0 % 10, UB = (DPX0 / 10) % 2 + 1, WC = DPX0 / 20;
  // DPX >= 1280: chunked W (WG): one bulk copy and one ring slot hold GW = 2 ^ ((DPX / 1280) % 4) consecutive k-blocks
  // of the CTA (24 KB at GW = 4, NWG = 1): many small 6 KB TMA copies stream measurably slower on the H200 (probe43b)
  constexpr int GW = 1 << ((DPX / 1280) % 4);
  static_assert(GW == 1 || (WC == 0 && !LA && !NB && !(ABL & 32768)), "chunked W: TMA ring, plain waits");
  static_assert(MC == 1 || (CL == 1 && XS % MC == 0 && UB == 1 && DP != 3), "multicast: CL 1, XS % MC == 0, plain loop");
  static_assert(!PP || (NWG == 2 && UB == 1 && DP != 3 && MC == 1 && !(ABL & 64)), "ping-pong: 2 warpgroups per phase, plain loop");
  static_assert(!LA || (UB == 1 && DP != 3 && WC == 0 && WS >= 3), "look-ahead: plain loop, TMA W ring of >= 3 slots");
  static_assert(!NB || (UB == 1 && DP != 3 && WC == 0 && MC == 1 && !PP && !(ABL & (64 | 16 | 32)) && XS + WS <= 14), "named-barrier signaling: plain loop, <= 14 slots");
  constexpr int XB = 2, WBI = 2 + XS;   // NB: named barrier ids of the x / W ring slots
  using GG = Geo<NT, NWG, CL, WS, XS, KQ, WC, AL, GW>;
  constexpr int NCW = GG::NCW;          // warps per K phase (one 16-row strip each)
  constexpr int NCT = NCW * KQ;         // consumer warps: KQ phases take the CTA's k-blocks round robin
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
  float* recvb = (float*)(smem + GG::OFF_RECV);
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* rbar = wempty + WS;
  uint64_t* recbar = rbar + 1;          // the escape records (their own barrier: every K phase waits for them)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int abl = ABL;
  const int c = blockIdx.x, kp = c % CL, rg = (c / CL) % p.ngrp, t0 = (c / CL / p.ngrp) * NT;
  const int mr = c % MC;   // multicast cluster rank (CL == 1)
  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
#define WQ_TS(k) if (p.dbg && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + (k)] = t_; }
  WQ_TS(0)
  if (p.dbg && tid == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[blockIdx.x * 8 + 5] = sm_; }   // (timelines: SM id)
  const bool wprod = warp == NCT && lane == 0 && !(abl & 16), xprod = warp == NCT + 1 && lane == 0 && !(abl & 32);
  const size_t wstride = p.so ? (size_t)p.ngrp * CL * GG::WB * GW : (size_t)GG::WB * GW;   // per W chunk (GW k-blocks)
  const uint8_t* wsrc = p.so ? p.w + (size_t)(rg * CL + kp) * GG::WB * GW : p.w + ((size_t)rg * p.KB + kb0) * GG::WB;
  uint64_t pol = 0;
  // Each producer initializes its own ring's barriers and issues its first full ring of loads before the CTA-wide
  // sync, so DRAM latency overlaps the rest of the setup (a serial init of every barrier by one thread first, then the
  // first loads, cost ~0.3-0.5 us of startup; a per-thread parallel init with many fences was ~1 us worse).
  const size_t ri_g = (size_t)p.ngrp * CL, ri_c = (size_t)(rg * CL + kp);   // RI: W stream CTAs, this CTA's column
  auto wload = [&](const int j) {
    const int slot = j % WS;   // j: W chunk (GW k-blocks)
    mbar_expect_tx(s2u(&wfull[slot]), (abl & 8) ? 0 : GG::WB * GW);
    const uint8_t* src = !p.ri ? wsrc + (size_t)j * wstride
                       : j == 0 ? p.w + ri_c * (GG::WB + GG::RECS)
                                : p.w + ri_g * (GG::WB + GG::RECS) + ((size_t)(j - 1) * ri_g + ri_c) * GG::WB;
    if (!(abl & 8)) bulk_g2s_ef(wring + slot * GG::WB * GW, src, GG::WB * GW, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int j) {
    const int slot = j % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (abl & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, p.xtb);
    tma_2d(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, bar);
  };
  constexpr int WE = WQ_EARLY ? WS : 0, XE = (WQ_EARLY && MC == 1) ? XS : 0;   // loads issued before the sync
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW * GW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if (p.ri && !WC && WE > 0 && KBc > 0) wload(0);   // RI: tile 0, then its records from the next bytes
    if (!(abl & 16384)) {   // ablation 16384 (probe): no escape records at all (no bulk copy, no wait)
      mbar_expect_tx(s2u(recbar), GG::RECS);
      bulk_g2s(recs, p.ri ? p.w + ri_c * (GG::WB + GG::RECS) + GG::WB : (const uint8_t*)(p.esc + (size_t)(rg * CL + kp) * NCT * 40),
               GG::RECS, s2u(recbar));
    }
    if (!WC) for (int j = (p.ri && WE > 0) ? 1 : 0; j < WE && j < KBc / GW; j++) wload(j);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), NWG * MC); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    LAYER_WAIT();
    LAYER_TRIGGER();
    for (int j = 0; j < XE && j < KBc; j++) xload(j);
    // x tiles are first-touch DRAM misses that every CTA of this K range requests in lockstep: with XS tiles in
    // flight the x ring would advance one DRAM round trip per XS k-blocks, so request the rest into L2 right away,
    // split over the row groups that share this K range (each tile requested once: whole-range prefetches by every
    // CTA flood the memory system with duplicates)
    if (p.xpf && MC == 1)
      for (int j = rg; j < KBc; j += p.ngrp)   // tile j by row group j % ngrp
        if (j >= XE) tma_2d_pf(&xmap, (kb0 + j) * 64, t0);
  }
  if (tid == 0 && CL > 1) {
    mbar_init(s2u(rbar), 1);
    if constexpr (GG::PW) mbar_expect_tx(s2u(rbar), (CL - 1) * (kp < GG::NPT ? (GG::NPT - 1 - kp) / CL + 1 : 0) * 512);
    else mbar_expect_tx(s2u(rbar), (CL - 1) * ((NCW - kp + CL - 1) / CL) * GG::WPART);   // pushes into my blocks
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1 || MC > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCT) {
    if constexpr (RAc<NT, NCT, NB>::on) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if constexpr (NB) {   // signalers: mirror the TMA full barriers onto the slots' named barriers
      constexpr int CNT = NCW * 32 + 32;
      if (warp == NCT + 2 || warp == NCT + 3) {
        const bool isw = warp == NCT + 2;
        const int S = isw ? WS : XS, id0 = isw ? WBI : XB;
        uint64_t* fb = isw ? wfull : xfull;
        for (int j = 0; j < KBc; j++) {
          mbar_wait(s2u(&fb[j % S]), (j / S) & 1);
          asm volatile("bar.arrive %0, %1;" :: "r"(id0 + j % S), "n"(CNT) : "memory");
        }
        return;
      }
    }
    if (wprod && !WC) {
      for (int j = WE; j < KBc / GW; j++) {
        if (j >= WS) mbar_wait_p(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
        wload(j);
      }
    } else if (MC > 1 && warp == NCT + 1) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's x barriers are initialized
      if (xprod) {
        // arm the first phase of every slot here; later phases are armed by this CTA's consumers when they free a slot
        for (int j = 0; j < XS && j < KBc; j++) mbar_expect_tx(s2u(&xfull[j]), p.xtb);
        for (int j = mr; j < KBc; j += MC) {
          const int slot = j % XS;
          if (j >= XS) mbar_wait(s2u(&xempty[slot]), ((j / XS) - 1) & 1);   // both CTAs freed the slot
          tma_2d_mc(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, s2u(&xfull[slot]), (uint16_t)((1u << MC) - 1));
        }
      }
    } else if (xprod) {
      for (int j = XE; j < KBc; j++) {
        if (j >= XS) mbar_wait_p(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
        xload(j);
      }
    }
    return;
  }
  if constexpr (RAc<NT, NCT, NB>::on) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RAc<NT, NCT, NB>::cons) : "memory");
  const int q = warp / NCW, sw = warp % NCW;   // K phase, strip
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
  // escapes: per warp 32 records (n | lane << 8 | elem << 13 | hb << 18 | next << 26: index of the same lane's next record,
  // 63 = none) and a byte table of each lane's first record. A lane patches only its own entries: a rare one-lane branch
  // with one shared load per escape, no warp-wide loop or shuffle in front of the warpgroup-collective wgmma.
  const uint32_t wrecs = recs + warp * 40 * 4;   // consumer warp = q * NCW + strip
  uint32_t myrec = 0xFFFFFFFFu;
  uint32_t A[DP][16];        // DP wgmma groups in flight: their A registers stay untouched until retired
  uint4 wr[3];
  // keeps the compiler from moving accumulator reads above a wgmma wait (ptxas would serialize every wgmma)
  auto fence_acc = [&]() {
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  };
  // WC: this warp's ring (warp = q * NCW + sw) and the global address of its unit of k-block j (lane's 16 B per plane)
  const uint32_t wcring = wring + (uint32_t)warp * WS * 1536 + lane * 16;
  const uint8_t* wcsrc = wsrc + sw * 1536 + lane * 16;
  auto wcp = [&](const int j, const int slot) {   // issue k-block j's unit into ring slot `slot` (one commit group)
    if (j < KBc && !(abl & 8)) {   // ablation 8: no W data (the ring keeps stale bytes)
      const uint8_t* g = wcsrc + (size_t)j * wstride;
      const uint32_t d = wcring + slot * 1536;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(g) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(g + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(g + 1024) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr (WC) {
    if (q < KBc)
#pragma unroll 1
      for (int i = 0; i < WS; i++) wcp(q + KQ * i, i);
  }
#ifdef WQ_CLK
  // diagnostic: per-stage clock sums of this warp's main loop (CTA 0 writes them to dbg[32000 + 16 warp + stage])
  long long ck[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  long long tprev = clock64();
#define CK(k) { const long long t_ = clock64(); ck[k] += t_ - tprev; tprev = t_; }
#else
#define CK(k)
#endif
  auto ldw = [&](const int j) {   // waits for k-block j's weights and loads this warp's unit
    if constexpr (WC) {
      asm volatile("cp.async.wait_group %0;" :: "n"(WS - 1) : "memory");   // this lane's 48 B of the unit landed
      const uint32_t ua = wcring + (((j - q) / KQ) % WS) * 1536;
      wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024);
      return;
    }
    const int slot = (j / GW) % WS;
    if constexpr (NB) asm volatile("bar.sync %0, %1;" :: "r"(WBI + slot), "n"(NCW * 32 + 32) : "memory");
    else if (!(abl & (16 | 4096)) && !((abl & 32768) && (j & 1))) mbar_wait(s2u(&wfull[slot]), ((j / GW) / WS) & 1);
    const uint32_t ua = wring + (slot * GW + j % GW) * GG::WB + sw * 1536 + lane * 16;
    if constexpr (abl & 128) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  // decode slices 2 h, 2 h + 1 (k 32 h .. 32 h + 31) of the unit in wr into Ab
  auto dec = [&](uint32_t (&Ab)[16], const int h) {
    const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w};
    const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int s = 2 * h; s < 2 * h + 2; s++) {
      if (abl & 4) {
        Ab[4 * s] = lg[s] ^ 0x00400040u; Ab[4 * s + 1] = lg8[s] ^ 0x00400040u; Ab[4 * s + 2] = cw[s] ^ 0x00400040u; Ab[4 * s + 3] = lg[s] ^ cw[s];
      } else {
        HG2(cw[s], b4, hg, hg8)
        Ab[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        Ab[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        Ab[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        Ab[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
    }
  };
  // k-block j's unit is decoded: release the W slot, patch this lane's escapes of k-block j
  auto fin = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (WC) {   // the unit is decoded (its LDS results consumed): refill the slot with unit + WS
      const int i = (j - q) / KQ;
      wcp(j + KQ * WS, i % WS);
    } else {
    __syncwarp();
    if (lane == 0 && !(abl & 16)) mbar_arrive(s2u(&wempty[(j / GW) % WS]));   // this warp's unit is in registers: the slot may refill
    }
    if (!(abl & 256)) {
      while ((myrec & 0xFFu) == (uint32_t)j) {
        const int e = (myrec >> 13) & 31;
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
        for (int q = 0; q < 16; q++)
          if ((e >> 1) == q) Ab[q] = (Ab[q] & msk) | val;
        const uint32_t nx = myrec >> 26;
        myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      }
    }
  };
  auto prep = [&](const int j, uint32_t (&Ab)[16]) {
#ifdef WQ_CLK
    { const long long t_ = clock64(); ck[4] += t_ - tprev; tprev = t_; }
    dec(Ab, 0);
    asm volatile("" :: "r"(Ab[0]), "r"(Ab[1]), "r"(Ab[2]), "r"(Ab[3]), "r"(Ab[4]), "r"(Ab[5]), "r"(Ab[6]), "r"(Ab[7]));
    { const long long t_ = clock64(); ck[8] += t_ - tprev; tprev = t_; }
    dec(Ab, 1);
    asm volatile("" :: "r"(Ab[8]), "r"(Ab[9]), "r"(Ab[10]), "r"(Ab[11]), "r"(Ab[12]), "r"(Ab[13]), "r"(Ab[14]), "r"(Ab[15]));
    { const long long t_ = clock64(); ck[9] += t_ - tprev; tprev = t_; }
    fin(j, Ab);
#else
    dec(Ab, 0); dec(Ab, 1); fin(j, Ab);
#endif
  };
  // k-block jr's x slot is free in this CTA (one thread per warpgroup). MC: the slot's next tile comes from CTA
  // slot % MC: re-arm the local barrier for it (first warpgroup of the phase), then release the slot at the issuer.
  auto xrel = [&](const int jr) {
    const int s = jr % XS;
    if constexpr (MC == 1) {
      mbar_arrive(s2u(&xempty[s]));
    } else {
      if (jr + XS >= KBc) return;   // no later tile uses this slot
      if ((warp % NCW) < 4) mbar_expect_tx(s2u(&xfull[s]), p.xtb);
      if (s % MC == mr) mbar_arrive(s2u(&xempty[s]));
      else mbar_arrive_cl(s2u(&xempty[s]), (uint32_t)(s % MC));
    }
  };
  auto mma = [&](const int j, uint32_t (&Ab)[16]) {
    const int xs = j % XS;
    CK(5)
    if constexpr (NB) asm volatile("bar.sync %0, %1;" :: "r"(XB + xs), "n"(NCW * 32 + 32) : "memory");
    else if (!(abl & (32 | 8192)) && !((abl & 32768) && (j & 1))) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
    CK(0)
    const uint64_t d0 = make_desc(xring + xs * GG::XT);
    if constexpr ((abl & 64) && NWG > 1) asm volatile("bar.sync 2, %0;" :: "n"(NCW * 32) : "memory");   // warpgroups in lockstep
    if constexpr (PP) {   // my turn: warpgroup 0 after warpgroup 1's previous group, warpgroup 1 after warpgroup 0's group
      if (sw < 4) { if (j > q) asm volatile("bar.sync %0, 256;" :: "r"(3 + 2 * q) : "memory"); }
      else asm volatile("bar.sync %0, 256;" :: "r"(4 + 2 * q) : "memory");
    }
    wg_fence();
    if (!(abl & 1)) {
#pragma unroll
      for (int s = 0; s < 4; s++) wgmma_rs<NT>(acc, Ab + 4 * s, d0 + 2 * s, 1);
    } else {
      asm volatile("" :: "r"(Ab[0]), "r"(Ab[5]), "r"(Ab[10]), "r"(Ab[15]));
    }
    wg_commit();
    CK(1)
#ifdef WQ_CLK
#endif
    if constexpr (abl & (512 | 1024 | 2048)) {   // interference probes: extra smem loads / ALU ops / mbarrier polls per k-block
      uint32_t dz = (uint32_t)j;
      if constexpr (abl & 512) {
#pragma unroll
        for (int e = 0; e < 16; e++) dz ^= lds32(wring + ((lane * 4 + e * 128) & 4095));
      }
      if constexpr (abl & 1024) {
#pragma unroll
        for (int e = 0; e < 32; e++) asm volatile("add.u32 %0, %0, %1;" : "+r"(dz) : "r"(e + lane));
      }
      if constexpr (abl & 2048) {
#pragma unroll
        for (int e = 0; e < 8; e++) mbar_wait(s2u(recbar), 0);
      }
      asm volatile("" :: "r"(dz));
    }
    if constexpr (PP) {   // hand the turn over (warpgroup 1 skips its last: warpgroup 0 issues no group after it)
      if (sw < 4) asm volatile("bar.arrive %0, 256;" :: "r"(4 + 2 * q) : "memory");
      else if (j + KQ < KBc) asm volatile("bar.arrive %0, 256;" :: "r"(3 + 2 * q) : "memory");
    }
    wg_wait<DP - 1>();
    CK(2)
    if (j >= (DP - 1) * KQ && (tid & 127) == 0 && !(abl & 32)) xrel(j - (DP - 1) * KQ);   // that k-block retired
  };
  // software pipeline: this phase's next k-block is loaded, decoded and patched while the wgmma group of the current runs
  if (q < KBc) {
    ldw(q);
    WQ_TS(1)
    if (!(abl & (16 | 16384))) {   // the records come with the W producer (ablation 16: no producer, no escapes)
      mbar_wait(s2u(recbar), 0);
      const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
      myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    }
    prep(q, A[0]);
    if constexpr (LA) { if (q + KQ < KBc) ldw(q + KQ); }
  }
  if constexpr (UB > 1) {
    // group g of this phase: k-blocks q + KQ (UB g + v), v < UB; the host guarantees KBc % (UB KQ) == 0
    uint32_t B[DP][UB][16];
#pragma unroll
    for (int v = 0; v < UB; v++) B[0][v][0] = 0;
    if (q < KBc) {
#pragma unroll
      for (int v = 1; v < UB; v++) { ldw(q + KQ * v); prep(q + KQ * v, B[0][v]); }
#pragma unroll
      for (int i = 0; i < 16; i++) B[0][0][i] = A[0][i];   // k-block q was decoded by the common prologue
    }
    const int NG = KBc > q ? (KBc - q) / (UB * KQ) : 0;
#pragma unroll 1
    for (int g0 = 0; g0 < NG; g0 += DP) {
#pragma unroll
      for (int u = 0; u < DP; u++) {
        const int g = g0 + u;
        if (g < NG) {
          const int jb = q + KQ * UB * g;
#pragma unroll
          for (int v = 0; v < UB; v++)
            if (!(abl & 32)) mbar_wait(s2u(&xfull[(jb + KQ * v) % XS]), ((jb + KQ * v) / XS) & 1);
          wg_fence();
#pragma unroll
          for (int v = 0; v < UB; v++) {
            const uint64_t d0 = make_desc(xring + ((jb + KQ * v) % XS) * GG::XT);
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) wgmma_rs<NT>(acc, B[u][v] + 4 * s4, d0 + 2 * s4, 1);
          }
          wg_commit();
          wg_wait<DP - 1>();
          if (g >= DP - 1 && (tid & 127) == 0 && !(abl & 32)) {
            const int jr = q + KQ * UB * (g - (DP - 1));
#pragma unroll
            for (int v = 0; v < UB; v++) mbar_arrive(s2u(&xempty[(jr + KQ * v) % XS]));   // group g - DP + 1 retired
          }
          if (g + 1 < NG) {
#pragma unroll
            for (int v = 0; v < UB; v++) { ldw(jb + KQ * UB + KQ * v); prep(jb + KQ * UB + KQ * v, B[(u + 1) % DP][v]); }
          }
        }
      }
    }
  } else if constexpr (DP == 3) {
    // wgmma issue blocks the warp until the tensor pipe takes the instruction, so the next k-block's work (decode,
    // W slot release, escapes, the following unit's loads) goes between the 4 wgmma of this k-block. Three A buffers:
    // the one being read, the one being decoded, and the one of the group that may still be in flight.
    if (q + KQ < KBc) ldw(q + KQ);
#pragma unroll 1
    for (int j0 = q; j0 < KBc; j0 += 3 * KQ) {
#pragma unroll
      for (int u = 0; u < 3; u++) {
        const int j = j0 + u * KQ;
        if (j < KBc) {
          const int xs = j % XS;
          if (!(abl & 32)) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
          const uint64_t d0 = make_desc(xring + xs * GG::XT);
          const bool nx = j + KQ < KBc;
          uint32_t (&An)[16] = A[(u + 1) % 3];
          wg_fence();
#if WQ_IL == 0
          // straight-line decode between the wgmma (branches there make ptxas serialize the group)
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          if (nx) dec(An, 0);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          if (nx) dec(An, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) fin(j + KQ, An);
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#elif WQ_IL == 1
          // decode unconditionally (a duplicate decode of stale data past the end is harmless)
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          dec(An, 0);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          dec(An, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) fin(j + KQ, An);
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#else
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) { dec(An, 0); dec(An, 1); fin(j + KQ, An); }
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#endif
          wg_wait<1>();
          if (j >= KQ && (tid & 127) == 0 && !(abl & 32)) mbar_arrive(s2u(&xempty[(j - KQ) % XS]));   // group j - KQ retired
        }
      }
    }
  } else {
#pragma unroll 1
  for (int j0 = q; j0 < KBc; j0 += DP * KQ) {
#pragma unroll
    for (int u = 0; u < DP; u++) {
      const int j = j0 + u * KQ;
      if (j < KBc) {
        mma(j, A[u]);
        if constexpr (LA) {
          if (j + KQ < KBc) { prep(j + KQ, A[(u + 1) % DP]); CK(4) if (j + 2 * KQ < KBc) ldw(j + 2 * KQ); CK(3) }
        } else {
          if (j + KQ < KBc) { ldw(j + KQ); CK(3) prep(j + KQ, A[(u + 1) % DP]); CK(4) }
        }
      }
    }
  }
  }
#ifdef WQ_CLK
  if (blockIdx.x == 0 && lane == 0 && p.dbg)
    for (int k = 0; k < 12; k++) p.dbg[32000 + warp * 16 + k] = ck[k];
#endif
  wg_wait<0>();
  if constexpr (WC) asm volatile("cp.async.wait_group 0;" ::: "memory");
  fence_acc();
  const int g = lane >> 2, cc = lane & 3;
  const int row0 = rg * NWG * 64 + sw * 16;
  if constexpr (KQ > 1) {
    // phases 1 .. KQ - 1 hand their partials to phase 0 through shared memory (fragment order, past the bf16 staging tiles)
    float* pr = (float*)(smem + NCW * NT * 32) + sw * (32 * (NT / 2));
    constexpr int PS = NCW * 32 * (NT / 2);    // floats per phase
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");    // every wgmma retired: the x ring is free
    if (q > 0) {
#pragma unroll
      for (int i = 0; i < NT / 2; i++) pr[(q - 1) * PS + i * 32 + lane] = acc[i];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
    if (q > 0) return;
#pragma unroll
    for (int qq = 0; qq < KQ - 1; qq++)
#pragma unroll
      for (int i = 0; i < NT / 2; i++) acc[i] += pr[qq * PS + i * 32 + lane];
  }
  // acc[4 i + h]: row g + 8 (h >> 1) of the warp block, token 8 i + 2 cc + (h & 1). The bf16 tile is [NT][16] (TMA
  // store box {16, NT}); lanes g and g ^ 1 swap one value so each writes a row pair of one token as a 32-bit word
  // (scalar 16-bit shared stores of the accumulators make ptxas serialize every wgmma of the main loop).
  auto store_tile = [&](uint32_t* tile) {
    const bool odd = g & 1;
    const int r2 = g >> 1;
#pragma unroll
    for (int i = 0; i < NT / 8; i++) {
      const int t = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i] : acc[4 * i + 1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i + 2] : acc[4 * i + 3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, acc[4 * i + 1]) : __floats2bfloat162_rn(acc[4 * i], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, acc[4 * i + 3]) : __floats2bfloat162_rn(acc[4 * i + 2], x2);
      tile[t * 8 + r2] = *(const uint32_t*)&lo;
      tile[t * 8 + 4 + r2] = *(const uint32_t*)&hi;
    }
  };
  if constexpr (CL == 1) {
    if constexpr (KQ == 1) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");   // every wgmma retired: the x ring is free
    uint32_t* tile = (uint32_t*)smem + sw * (NT * 8);
    store_tile(tile);
    WQ_TS(2)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(row0), "r"(t0), "r"(s2u(tile)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    WQ_TS(4)
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");      // every rank's receive barrier is set up
    if constexpr (AL) {   // the receive buffers alias the x rings: push only once every rank's loop is over
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    }
    WQ_TS(2)
    if constexpr (GG::PW) {
      // push every piece this rank does not own, then add the pieces it owns and store them (bf16, straight to global)
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++) {
        const int pc = sw * (NT / 8) + j4, o = pc % CL;
        if (o != kp) {
          const int sidx = (kp - o - 1 + CL) % CL;
          uint32_t dst, bar;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                       : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWNP + pc / CL) * 512 + lane * 16)), "r"(o));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(o));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]), "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
        }
      }
      bool waited = false;
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++) {
        const int pc = sw * (NT / 8) + j4;
        if (pc % CL == kp) {
          if (!waited) { mbar_wait(s2u(rbar), 0); waited = true; }
          float v0 = acc[4 * j4], v1 = acc[4 * j4 + 1], v2 = acc[4 * j4 + 2], v3 = acc[4 * j4 + 3];
#pragma unroll
          for (int qq = 0; qq < CL - 1; qq++) {
            const float4 u = *(const float4*)(recvb + ((qq * GG::NOWNP + pc / CL) * 512 + lane * 16) / 4);
            v0 += u.x; v1 += u.y; v2 += u.z; v3 += u.w;
          }
          // (row g / g + 8 of the warp block, tokens 8 j4 + 2 cc, + 1)
          const int t = t0 + 8 * j4 + 2 * cc, rr = row0 + g;
          if (t < p.m) { p.out[(size_t)t * p.N + rr] = __float2bfloat16_rn(v0); p.out[(size_t)t * p.N + rr + 8] = __float2bfloat16_rn(v2); }
          if (t + 1 < p.m) { p.out[(size_t)(t + 1) * p.N + rr] = __float2bfloat16_rn(v1); p.out[(size_t)(t + 1) * p.N + rr + 8] = __float2bfloat16_rn(v3); }
        }
      }
      WQ_TS(4)
      return;
    }
    const int owner = sw % CL, own = sw / CL;
    if (owner != kp) {
      const int sidx = (kp - owner - 1 + CL) % CL;                    // sender slot on the owner: 0 .. CL - 2
      uint32_t dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                   : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWN + own) * GG::WPART)), "r"(owner));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(owner));
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst + (uint32_t)((j4 * 32 + lane) * 16)), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]),
                        "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
      WQ_TS(3)
    } else {
      mbar_wait(s2u(rbar), 0);
      WQ_TS(3)
#pragma unroll
      for (int qq = 0; qq < CL - 1; qq++) {
        const float4* rp = (const float4*)(recvb + (qq * GG::NOWN + own) * (GG::WPART / 4));
#pragma unroll
        for (int j4 = 0; j4 < NT / 8; j4++) {
          const float4 u = rp[j4 * 32 + lane];
          acc[4 * j4] += u.x; acc[4 * j4 + 1] += u.y; acc[4 * j4 + 2] += u.z; acc[4 * j4 + 3] += u.w;
        }
      }
      __syncwarp();
      uint32_t* tile = (uint32_t*)(recvb + own * (GG::WPART / 4));   // sender slot 0 of my block, consumed
      store_tile(tile);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(row0), "r"(t0), "r"(s2u(tile)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
      WQ_TS(4)
    }
  }
}
}  // namespace wq

#ifndef WQ_LIST
#define WQ_LIST(X) \
  X(32, 1, 2, 16, 8, 1, 4) X(32, 1, 1, 16, 8, 1, 4) X(32, 1, 3, 20, 8, 1, 4) X(32, 1, 11, 2, 3, 2, 1) X(32, 1, 11, 2, 4, 2, 1) X(32, 1, 6, 2, 4, 2, 1) \
  X(16, 1, 11, 2, 4, 2, 1) X(16, 1, 6, 2, 4, 2, 1) X(16, 1, 3, 2, 4, 2, 1) X(32, 1, 2, 2, 4, 2, 1) X(16, 1, 2, 2, 4, 2, 1) \
  X(32, 1, 2, 4, 4, 2, 1) X(32, 1, 3, 2, 4, 2, 1) X(32, 1, 3, 4, 4, 2, 1) X(16, 1, 2, 4, 4, 2, 1) X(16, 1, 3, 4, 4, 2, 1)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wq_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp) {
  const int64_t abl = abl_dp & 0xFFFF, KQ = (abl_dp >> 20) & 15 ? (abl_dp >> 20) & 15 : 1;
  const int64_t DP = ((abl_dp >> 16) & 15 ? (abl_dp >> 16) & 15 : 2) + 20 * ((abl_dp >> 25) & 1) + 40 * ((abl_dp >> 26) & 1) + 80 * ((abl_dp >> 27) & 1) + 160 * ((abl_dp >> 29) & 1) + 320 * ((abl_dp >> 30) & 1) + 640 * ((abl_dp >> 31) & 1);   // DPX (+20 WC, +40 MC, +80 AL, +160 PP, +320 LA, +640 NB)
  const int64_t GS = (abl_dp >> 33) & 3;   // chunked W: 2^GS k-blocks per bulk copy / ring slot (DPX + 1280 GS)
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int64_t DPg = DP + 1280 * GS;
  wq::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB;
  p.ngrp = N / (64 * (int)NWG);
  p.base4 = (uint32_t)base * 0x01010101u;
  p.so = (int)((abl_dp >> 24) & 1);
  p.xpf = (int)((abl_dp >> 28) & 1);
  p.ri = (int)((abl_dp >> 32) & 1);
  TORCH_CHECK(!p.ri || p.so, "wq: inline records (RI) need the stream order (SO)");
  TORCH_CHECK(!GS || !p.ri, "wq: chunked W does not support inline records (RI)");
  for (int r = 0; GS && r < CL; r++) TORCH_CHECK((((r + 1) * KB) / CL - (r * KB) / CL) % (1 << GS) == 0, "wq: KBc % GW != 0");
  p.out = (__nv_bfloat16*)out.data_ptr();
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < (int)NT ? ((m + 7) & ~7) : (int)NT;   // x rows per tile (box): ceil8(m) when m < NT
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wq: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    // token rows of a store: ceil8(m) when m < NT (TMA clipping a box past m takes a slow path, like the x loads)
    cuuint32_t box[2] = {16, (cuuint32_t)(m < (int)NT ? ((m + 7) & ~7) : (int)NT)};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wq_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wq: out tensor map failed ", (int)r);
  }
  if ((DP % 20) >= 10) {
    const int ub = (int)((DP % 20) / 10) + 1;
    for (int r = 0; r < CL; r++) TORCH_CHECK((((r + 1) * KB) / CL - (r * KB) / CL) % (ub * KQ) == 0, "wq: KBc % (UB KQ) != 0");
  }
  const int TT = (m + (int)NT - 1) / (int)NT;
  const int G = p.ngrp * (int)CL * TT;
  auto st = at::cuda::getCurrentCUDAStream();
#define WQLA(nt, nwg, cl, ws, xs, ab, dp, kq)                                                                       \
  if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && abl == ab && DPg == dp && KQ == kq) {             \
    using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, (dp / 80) % 2, 1 << ((dp / 1280) % 4)>;               \
    auto kf = wq::kern<nt, nwg, cl, ws, xs, ab, dp, kq>;                                                              \
    static bool init = false;                                                                                         \
    if (!init) {                                                                                                      \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                \
      if (cl * ((dp / 40) % 2 + 1) > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
      init = true;                                                                                                    \
    }                                                                                                                 \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4, (dp / 640) % 2>::prod); cfg.dynamicSmemBytes = GG::SMEM; cfg.stream = st;     \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl * ((dp / 40) % 2 + 1);         \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = cl * ((dp / 40) % 2 + 1) > 1 ? 1 : 0;                                        \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wq launch failed: ", cudaGetErrorString(e));                                       \
    return;                                                                                                           \
  }
#define WQL(nt, nwg, cl, ws, xs, dp, kq) WQLA(nt, nwg, cl, ws, xs, 0, dp, kq)
  WQ_LIST(WQL)
#ifdef WQ_ABL
#ifdef WQ_ABL_LIST
  WQ_ABL_LIST(WQLA)
#else
  WQLA(128, 2, 2, 9, 5, 1, 2, 1) WQLA(128, 2, 2, 9, 5, 2, 2, 1) WQLA(128, 2, 2, 9, 5, 4, 2, 1) WQLA(128, 2, 2, 9, 5, 8, 2, 1)
  WQLA(128, 2, 2, 9, 5, 3, 2, 1) WQLA(128, 2, 2, 9, 5, 10, 2, 1) WQLA(128, 2, 2, 9, 5, 15, 2, 1) WQLA(128, 2, 2, 9, 5, 5, 2, 1)
  WQLA(128, 2, 2, 9, 5, 14, 2, 1) WQLA(128, 1, 1, 16, 6, 14, 2, 1) WQLA(128, 1, 1, 16, 6, 10, 2, 1) WQLA(128, 1, 1, 16, 6, 0, 2, 1)
  WQLA(128, 2, 2, 9, 5, 54, 2, 1) WQLA(128, 2, 2, 9, 5, 22, 2, 1) WQLA(128, 2, 2, 9, 5, 46, 2, 1) WQLA(128, 2, 2, 9, 5, 48, 2, 1)
  WQLA(128, 2, 2, 9, 5, 54, 4, 1) WQLA(128, 2, 2, 9, 5, 10, 4, 1) WQLA(128, 2, 2, 9, 5, 182, 2, 1) WQLA(128, 2, 2, 9, 5, 310, 2, 1)
  WQLA(128, 2, 2, 9, 5, 438, 2, 1) WQLA(128, 2, 1, 8, 6, 438, 2, 1)
  WQLA(32, 1, 2, 16, 8, 256, 2, 1) WQLA(32, 1, 2, 16, 8, 10, 2, 1) WQLA(32, 1, 2, 16, 8, 5, 2, 1)
  WQLA(32, 1, 2, 16, 8, 256, 2, 2) WQLA(32, 1, 2, 16, 8, 10, 2, 2) WQLA(32, 1, 2, 16, 8, 5, 2, 2)
  WQLA(128, 2, 2, 9, 5, 5, 2, 1) WQLA(128, 2, 2, 9, 5, 256, 2, 1) WQLA(128, 2, 2, 9, 5, 266, 2, 1)
  WQLA(128, 2, 1, 8, 6, 256, 2, 1) WQLA(32, 1, 2, 16, 8, 256, 2, 1) WQLA(32, 1, 1, 16, 8, 256, 2, 1)
#endif
#endif
  TORCH_CHECK(false, "wq: no instantiation NT=", NT, " NWG=", NWG, " CL=", CL, " WS=", WS, " XS=", XS);
}

// how many clusters of this configuration can be resident at once (0 = config not instantiated)
int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS) {
  const int64_t DP = 2, KQ = 1;
#define WQM(nt, nwg, cl, ws, xs, dp, kq)                                                                            \
  if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && dp == 2 && kq == 1) {                            \
    using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, (dp / 80) % 2, 1 << ((dp / 1280) % 4)>;               \
    auto kf = wq::kern<nt, nwg, cl, ws, xs, 0, dp, kq>;                                                               \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                  \
    if (cl > 1) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                          \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(cl * 64); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4, (dp / 640) % 2>::prod); cfg.dynamicSmemBytes = GG::SMEM;               \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1;          \
    at[0].val.clusterDim.z = 1;                                                                                       \
    cfg.attrs = at; cfg.numAttrs = 1;                                                                                 \
    int n = 0;                                                                                                        \
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)kf, &cfg);                                              \
    return e == cudaSuccess ? n : -(int)e;                                                                            \
  }
  WQ_LIST(WQM)
  return 0;
}

// Dense GEMM for 65 <= m <= 256 (x BF16 [m, K], W BF16 [N, K], out BF16 [m, N]) on wgmma, with K split across a
// thread block cluster. CTA tile: MT tokens x NC weight rows x one K range of KS k-blocks; the CL CTAs of a
// cluster take the CL K ranges of the same NC rows and add their partials through distributed shared memory
// (each CTA sums and writes MT / CL of the tokens). Large tiles + the cluster K split read x and W from L2 far
// fewer times than cuBLAS's 64x64 full-K tiles at these shapes (L2 -> SM traffic is what bounds them).
// Warpgroup 0 = producer (one thread issues the TMA loads of each stage: x tile MT x 64 k and W tile NC x 64 k, both
// 128B swizzled); warpgroups 1 .. MT/64 = consumers, each 64 tokens: 4 x wgmma.m64nNCk16 per stage (A = x, B = W,
// both K-major in shared memory).
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace dg {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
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
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV float4 ld_dsmem4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}

// generated by src/gen_wgss.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A and B from smem descriptors
template <int N> DEV void wgmma_ss(float* d, uint64_t da, uint64_t db, int acc);
template <> DEV void wgmma_ss<16>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<48>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<72>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<80>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<112>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %58, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<136>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %70, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<144>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<152>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %78, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<160>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %82, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<176>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %90, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}


template <int MT, int NC, int CL, int STG, bool PUSH = false>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile: MT tokens x 64 k (bf16), 128B swizzle; multiple of 1024
  static constexpr int WT = NC * 128;          // W tile: NC rows x 64 k; multiple of 1024 (NC % 8 == 0)
  static constexpr int STAGE = XT + WT;
  static constexpr int RING = STG * STAGE;
  static constexpr int TPR = MT / CL;          // tokens each cluster rank sums and writes
  static constexpr int CHUNK = TPR * NC * 4;   // one rank's slice of a partial, in fragment order
  static constexpr int RECV = (CL - 1) * CHUNK;   // slices received from the other ranks
  // after the main loop the ring holds the staging slices [0, CL * CHUNK) and the receive buffer after them
  // push: the slices land in a receive buffer of their own after the ring (no aliasing, so no barrier before sending)
  static constexpr int BODY = PUSH ? RING + RECV : (RING > (2 * CL - 1) * CHUNK ? RING : (2 * CL - 1) * CHUNK);
  static constexpr int RECV0 = PUSH ? RING : CL * CHUNK;
  static constexpr int SMEM = 1024 + BODY + (2 * STG + 1) * 8 + 64;
};

DEV void bulk_s2s(uint32_t dst_cluster, uint32_t src, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src), "r"(bytes), "r"(bar_cluster) : "memory");
}

template <int MT, int NC, int CL, int STG, bool PUSH = false>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, __nv_bfloat16* __restrict__ out,
     int m, int N, int KS, long long* dbg, int ntiles, int pk) {
#define DG_TS(k) if (dbg && threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); dbg[blockIdx.x * 8 + (k)] = t_; }
#define DG_CK(k) if (dbg && threadIdx.x == 128) { dbg[2048 + blockIdx.x * 8 + (k)] = clock64(); }
  DG_TS(0)
  constexpr int NCW = MT / 64, NTH = (NCW + 1) * 128;
  using GG = Geo<MT, NC, CL, STG, PUSH>;
  constexpr int TPR = GG::TPR, NCH = NC / 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  uint64_t* rbar = empty + STG;
  const int tid = threadIdx.x, wgi = tid >> 7;
  const int rank = blockIdx.x % CL, tile = (blockIdx.x / CL) % ntiles, t0 = (blockIdx.x / CL / ntiles) * MT;   // token tile offset
  const int kb0 = rank * KS, n0 = tile * NC;
  // thread 0 (the producer) sets up the barriers and issues the first stages straight away; everyone else syncs after
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]);
    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(sb + slot * GG::STAGE, &xmap, (kb0 + s) * 64, t0, bar);
    if (pk) tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, 0, (tile * (KS * CL) + kb0 + s) * NC, bar);   // packed: contiguous
    else tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, (kb0 + s) * 64, n0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
    mbar_init(s2u(rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KS; s++) issue(s);
    if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);   // the slices of the other ranks land here
  }
  __syncthreads();
  // push: announce the receive barrier now (relaxed); senders wait on this phase just before pushing
  if (PUSH && CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[NC / 2];
#pragma unroll
  for (int i = 0; i < NC / 2; i++) acc[i] = 0.f;
  if (wgi == 0) {
    if (tid == 0) {
      for (int s = STG; s < KS; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }
    }
  } else {
    const int cw = wgi - 1;
    for (int s = 0; s < KS; s++) {
      const int slot = s % STG;
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      if (s == 0) { DG_TS(1) }
      const uint32_t xa = sb + slot * GG::STAGE + cw * 64 * 128;
      const uint32_t wa = sb + slot * GG::STAGE + GG::XT;
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);
      wg_commit();
      wg_wait<1>();
      if (s > 0 && (tid & 127) == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));
    }
    wg_wait<0>();
    DG_TS(2)
  }
  // K-range partials. Rank r owns tokens [r TPR, (r + 1) TPR). A consumer warp holds 16 tokens (one owner): the owner's
  // warps keep their accumulators; every other warp writes its fragments, in their register order ([j][lane][4]), to a
  // staging slice for the owner, and one bulk copy per owner moves each slice into that owner's receive buffer. The
  // owner's warp with the same position reads exactly its own fragment positions back: no layout change anywhere.
  constexpr int FR = NCH * 32 * 16;                       // bytes of one warp's fragments
  const int w = (tid & 127) >> 5, l = tid & 31, cw = wgi - 1;
  const int tw = cw * 64 + w * 16;                        // first token of this consumer warp
  const int own = tw / TPR, wo = (tw - own * TPR) / 16;   // owner rank, warp index inside the owner's tokens
  if (PUSH && CL > 1) {
    // each non-owner warp pushes its fragments from registers into the owner's receive slot (st.async completing on
    // the owner's mbarrier) as soon as its own wgmma retired; owners wait for (CL - 1) slices, add and store
    if (wgi > 0) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive barrier is set up
      if (own != rank) {
        const int slot = rank < own ? rank : rank - 1;
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sb + GG::RECV0 + (uint32_t)(slot * GG::CHUNK + wo * FR + l * 16)), "r"(own));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(own));
#pragma unroll
        for (int j = 0; j < NCH; j++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(bar) : "memory");
      } else {
        mbar_wait(s2u(rbar), 0);
#pragma unroll
        for (int q = 0; q < CL - 1; q++) {
          const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
          for (int j = 0; j < NCH; j++) {
            float4 v;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
            acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
          }
        }
      }
    }
  }
  if (!PUSH && CL > 1) {
    if (wgi > 0) named_sync(1, NCW * 128);                // every consumer is done with the ring (staging aliases it)
    if (wgi > 0 && own != rank) {
      const uint32_t st = sb + (uint32_t)((own * (TPR / 16) + wo) * FR + l * 16);
#pragma unroll
      for (int j = 0; j < NCH; j++)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(st + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]),
                     "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    DG_TS(3)
    // every rank is past its main loop (its ring may now receive) and has its receive barrier set up. Relaxed arrive:
    // the ring's last reads (wgmma) are retired and the slices travel by bulk copy with complete_tx on the receiver's
    // mbarrier, so no memory fence is needed (a release here costs a GPU-scope MEMBAR under full memory load)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (tid == 0) {
#pragma unroll
      for (int q = 1; q < CL; q++) {
        const int r = (rank + q) % CL;
        const int slot = rank < r ? rank : rank - 1;          // slot of sender `rank` at owner r
        bulk_s2s(mapa(sb + GG::RECV0 + slot * GG::CHUNK, r), sb + r * GG::CHUNK, GG::CHUNK, mapa(s2u(rbar), r));
      }
    }
    if (wgi > 0 && own == rank) {
      mbar_wait(s2u(rbar), 0);
#pragma unroll
      for (int q = 0; q < CL - 1; q++) {
        const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
        for (int j = 0; j < NCH; j++) {
          float4 v;
          asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
          acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
        }
      }
    }
    DG_TS(5)
    // once every rank has its slices, every copy out of this CTA is done: arrive now, wait before exiting
    if (wgi == 0 || own != rank) mbar_wait(s2u(rbar), 0);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if (wgi > 0 && own == rank) {
    // d[4j + {0,1,2,3}] = (token tw + l/4 (+8), row 8 j + 2 (l%4) (+1)) -> bf16 pairs
    const int t = t0 + tw + (l >> 2);
#pragma unroll
    for (int j = 0; j < NCH; j++) {
      const int n = n0 + 8 * j + 2 * (l & 3);
      if (n < N) {
        __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]), h1 = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
        if (t < m) *(__nv_bfloat162*)(out + (size_t)t * N + n) = h0;
        if (t + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t + 8) * N + n) = h1;
      }
    }
  }
  DG_TS(6)
  if (!PUSH && CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  DG_TS(4)
  DG_CK(7)
}
}  // namespace dg

static PFN_cuTensorMapEncodeTiled_v12000 dg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap dg_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = dg_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg) {
  long long* dbgp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  // w: BF16 [N, K], or packed [ceil(N / NC)][K / 64][NC][64] as [rows, 64] (each stage's W tile one contiguous block)
  const int m = x.size(0), K = x.size(1), N = out.size(1), pk = w.size(1) == 64 && K != 64 ? 1 : 0;
  TORCH_CHECK(K % (64 * CL) == 0, "dg: K must split into CL ranges of whole k-blocks");   // STG >= 100: push epilogue
  const int KS = K / 64 / (int)CL, ntiles = (N + (int)NC - 1) / (int)NC, ttiles = (m + (int)MT - 1) / (int)MT;
  CUtensorMap xmap = dg_map(x.data_ptr(), m, K, (int)MT);
  CUtensorMap wmap = pk ? dg_map(w.data_ptr(), (int)w.size(0), 64, (int)NC) : dg_map(w.data_ptr(), N, K, (int)NC);
  auto st = at::cuda::getCurrentCUDAStream();
#define DGL(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, stg)
#define DGP(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 100))
#define DGX(mt, nc, cl, stg, push, code)                                                                            \
  if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \
    using GG = dg::Geo<mt, nc, cl, stg, push>;                                                                      \
    auto kf = dg::kern<mt, nc, cl, stg, push>;                                                                      \
    static bool init = false;                                                                                       \
    if (!init) {                                                                                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                              \
      if (cl > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                       \
      init = true;                                                                                                  \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)(ttiles * ntiles * cl)); lc.blockDim = dim3((mt / 64 + 1) * 128); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, (__nv_bfloat16*)out.data_ptr(), m, N, KS, dbgp, ntiles, pk);              \
    TORCH_CHECK(e == cudaSuccess, "dg launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  DGP(128, 80, 4, 7)
  TORCH_CHECK(false, "dg: no instantiation for MT=", MT, " NC=", NC, " CL=", CL, " STG=", STG);
}

// cuBLASLt with explicitly configured algorithms: out[m, n] = x[m, k] @ W^T, BF16 in, FP32 accumulate, BF16 out.
// Four operand layouts (the weights can be repacked in prepare()):
//   0: column-major, A = W as stored [n, k] with op T, B = x^T          (cuBLAS's own choice)
//   1: column-major, A = W^T packed [k, n] (op N),      B = x^T
//   2: row-major,    A = x [m, k],        B = W as stored [n, k] with op T
//   3: row-major,    A = x [m, k],        B = W^T packed [k, n]
// A config is the 9 cublasLtMatmulAlgoConfigAttributes (algo id, tile, split-K, reduction, swizzle, custom option,
// stages, inner shape, cluster shape). lts_enum lists the configs cublasLtMatmulAlgoCheck accepts for a shape (all
// algorithm ids x tiles x stages, algo ids with many tiles also x cluster shapes); lts_expand adds split-K / swizzle /
// custom-option / cluster variants of given configs; lts_run runs one config.
#include <cublasLt.h>
#include <map>
#include <set>
#include <tuple>
#include <vector>
#include <array>

namespace lts {
static cublasLtHandle_t handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
  return h;
}
struct Desc {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
};
// descriptors are cached per (m, n, k, layout): creation stays out of the timed calls
static Desc& desc(int m, int n, int k, int layout) {
  static std::map<std::tuple<int, int, int, int>, Desc> cache;
  auto key = std::make_tuple(m, n, k, layout);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  Desc d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const bool row = layout >= 2, packed = layout & 1;
  cublasOperation_t ta, tb;
  if (!row) {
    ta = packed ? CUBLAS_OP_N : CUBLAS_OP_T; tb = CUBLAS_OP_N;
    if (packed) cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, n, k, n);   // W^T [k][n] = col-major n x k, ld n
    else cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, k);          // W [n][k] = col-major k x n, ld k
    cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&d.d, CUDA_R_16BF, n, m, n);
  } else {
    ta = CUBLAS_OP_N; tb = packed ? CUBLAS_OP_N : CUBLAS_OP_T;
    cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, m, k, k);
    if (packed) cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, n, n);
    else cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, n, k, k);
    cublasLtMatrixLayoutCreate(&d.d, CUDA_R_16BF, m, n, n);
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    for (auto l : {d.a, d.b, d.d}) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
  }
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cache[key] = d;
  return cache[key];
}
using Cfg = std::array<int64_t, 9>;
static bool set_attr(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {
  if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
static Cfg get_cfg(const cublasLtMatmulAlgo_t& a) {
  Cfg c{};
  for (int i = 0; i < 9; i++) {
    size_t w = 0;
    if (i >= 7) { uint16_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); c[i] = v; }
    else { uint32_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); c[i] = v; }
  }
  return c;
}
static std::vector<uint32_t> caps(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> v(bytes / 4);
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, v.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS) return {0};
  return v;
}
static uint32_t cap1(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  uint32_t v = 0; size_t w = 0; cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &w); return v;
}
static bool make_algo(const Cfg& c, cublasLtMatmulAlgo_t& a) {
  if (cublasLtMatmulAlgoInit(handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)c[0], &a) != CUBLAS_STATUS_SUCCESS) return false;
  for (int i = 1; i < 9; i++) if (!set_attr(a, i, c[i]) && c[i] != 0) return false;
  return true;
}
// FP32 accumulation only, no TF32, split-K only with an FP32 (compute type) reduction; returns workspace or -1
static int64_t check(Desc& d, const cublasLtMatmulAlgo_t& a, int64_t wsmax) {
  const Cfg c = get_cfg(a);
  if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  uint64_t flags = 0; size_t w = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags), &w) != CUBLAS_STATUS_SUCCESS) return -1;
  if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) return -1;
  if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return -1;
  cublasLtMatmulHeuristicResult_t r{};
  if (cublasLtMatmulAlgoCheck(handle(), d.op, d.a, d.b, d.d, d.d, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
  if (r.state != CUBLAS_STATUS_SUCCESS || (int64_t)r.workspaceSize > wsmax) return -1;
  return (int64_t)r.workspaceSize;
}
static torch::Tensor pack(const std::vector<Cfg>& cs, const std::vector<int64_t>& wss) {
  auto t = torch::zeros({(int64_t)cs.size(), 10}, torch::kInt64);
  for (size_t i = 0; i < cs.size(); i++) { for (int j = 0; j < 9; j++) t[i][j] = cs[i][j]; t[i][9] = wss[i]; }
  return t;
}
}  // namespace lts

// all accepted configs: heuristics + every algo id x tile x stages (+ cluster shapes when the algo has many tiles)
torch::Tensor lts_enum(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t clusters) {
  auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout);
  std::set<lts::Cfg> seen;
  std::vector<lts::Cfg> out; std::vector<int64_t> wss;
  auto add = [&](const cublasLtMatmulAlgo_t& a) {
    const lts::Cfg c = lts::get_cfg(a);
    if (seen.count(c)) return;
    seen.insert(c);
    const int64_t ws = lts::check(d, a, wsmax);
    if (ws >= 0) { out.push_back(c); wss.push_back(ws); }
  };
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t wsb = (uint64_t)wsmax;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
  cublasLtMatmulHeuristicResult_t res[128]; int got = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lts::handle(), d.op, d.a, d.b, d.d, d.d, pref, 128, res, &got) == CUBLAS_STATUS_SUCCESS)
    for (int i = 0; i < got; i++) if (res[i].state == CUBLAS_STATUS_SUCCESS) add(res[i].algo);
  cublasLtMatmulPreferenceDestroy(pref);
  int ids[256]; int nid = 0;
  cublasLtMatmulAlgoGetIds(lts::handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 256, ids, &nid);
  for (int i = 0; i < nid; i++) {
    cublasLtMatmulAlgo_t a{};
    if (cublasLtMatmulAlgoInit(lts::handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
    const auto tiles = lts::caps(a, CUBLASLT_ALGO_CAP_TILE_IDS), stages = lts::caps(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
    for (auto t : tiles) for (auto s : stages) {
      auto b = a;
      if (!lts::set_attr(b, 1, t) || !lts::set_attr(b, 6, s)) continue;
      add(b);
      if (clusters && tiles.size() > 100)
        for (int cl : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) { auto c = b; if (lts::set_attr(c, 8, cl)) add(c); }
    }
  }
  return lts::pack(out, wss);
}

// variants of the given configs: split-K (FP32 reduction), swizzle, custom option, cluster shape
torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs) {
  auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout);
  std::set<lts::Cfg> seen;
  std::vector<lts::Cfg> out; std::vector<int64_t> wss;
  auto add = [&](const cublasLtMatmulAlgo_t& a) {
    const lts::Cfg c = lts::get_cfg(a);
    if (seen.count(c)) return;
    seen.insert(c);
    const int64_t ws = lts::check(d, a, wsmax);
    if (ws >= 0) { out.push_back(c); wss.push_back(ws); }
  };
  auto cc = cfgs.cpu();
  for (int64_t r = 0; r < cc.size(0); r++) {
    lts::Cfg c; for (int j = 0; j < 9; j++) c[j] = cc[r][j].item<int64_t>();
    cublasLtMatmulAlgo_t a{};
    if (!lts::make_algo(c, a)) continue;
    add(a);
    if (lts::cap1(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) && (lts::cap1(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))
      for (int sk : {2, 3, 4, 6, 8}) { auto b = a; if (lts::set_attr(b, 2, sk) && lts::set_attr(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b); }
    const int nsw = (int)lts::cap1(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT), ncu = (int)lts::cap1(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
    for (int sw = 0; sw <= nsw; sw++) for (int cu = 0; cu <= ncu && cu < 16; cu++)
      for (int cl : {-1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
        auto b = a;
        if (!lts::set_attr(b, 4, sw) || !lts::set_attr(b, 5, cu)) continue;
        if (cl >= 0 && !lts::set_attr(b, 8, cl)) continue;
        add(b);
      }
  }
  return lts::pack(out, wss);
}

// w: [n, k] for layouts 0 / 2, [k, n] for layouts 1 / 3; returns the cublasStatus
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout) {
  const int m = x.size(0), k = x.size(1), n = out.size(1);
  auto& d = lts::desc(m, n, k, (int)layout);
  // algo objects are cached per config row (the 9 values) so the call costs no AlgoInit
  static std::map<lts::Cfg, cublasLtMatmulAlgo_t> algos;
  lts::Cfg c; auto cc = cfg.data_ptr<int64_t>();
  for (int j = 0; j < 9; j++) c[j] = cc[j];
  auto it = algos.find(c);
  if (it == algos.end()) {
    cublasLtMatmulAlgo_t a{};
    if (!lts::make_algo(c, a)) return -1;
    it = algos.emplace(c, a).first;
  }
  const float alpha = 1.f, beta = 0.f;
  const bool row = layout >= 2;
  const void* A = row ? x.data_ptr() : w.data_ptr();
  const void* B = row ? w.data_ptr() : x.data_ptr();
  return (int64_t)cublasLtMatmul(lts::handle(), d.op, &alpha, A, d.a, B, d.b, &beta, out.data_ptr(), d.d, out.data_ptr(), d.d,
                                 &it->second, ws.data_ptr(), (size_t)cc[9], at::cuda::getCurrentCUDAStream());
}

int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }
"""
CPP_WQG = r"""void wqg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor stg, torch::Tensor sync, int64_t KB, int64_t base, int64_t KQ, int64_t WS, int64_t XS, int64_t CL, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);
"""
CPP_BASE = r"""void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
"""
CANDS = {'qkv_gate': [('wqg', (8, 5, 2, 7, 39392, 0)), ('wqg', (8, 5, 2, 7, 39136, 2)), ('wqg', (4, 5, 2, 7, 47584, 0)), ('wqg', (3, 6, 2, 7, 47584, 0)), ('wqg', (8, 6, 2, 7, 35296, 0)), ('wqg', (8, 5, 2, 7, 39402, 0)), ('wqg', (8, 5, 2, 7, 39397, 0)), ('wqg', (8, 5, 2, 7, 39399, 0)), ('wqg', (8, 5, 2, 7, 39405, 0)), ('dg', (128, 80, 4, 107)), ('wq', (128, 1, 3, 8, 8, 1, 4)), ('mm', ())], 'pooler': [('wqg', (8, 5, 2, 4, 39136, 3)), ('wqg', (4, 5, 2, 4, 47328, 2)), ('wqg', (8, 5, 2, 4, 39392, 0)), ('wqg', (3, 6, 2, 4, 47328, 2)), ('wqg', (8, 6, 2, 4, 35040, 3)), ('wqg', (8, 5, 2, 4, 39146, 3)), ('wqg', (8, 5, 2, 4, 39141, 3)), ('wqg', (8, 5, 2, 4, 39143, 3)), ('wqg', (8, 5, 2, 4, 39149, 3)), ('lt', (3, (66, 15, 1, 0, 0, 5, 35, 0, 5))), ('wq', (128, 1, 2, 12, 8, 1, 4)), ('mm', ())], 'unpooler': [('wqg', (7, 6, 2, 2, 39136, 0)), ('wqg', (3, 6, 2, 2, 47328, 0)), ('wqg', (4, 5, 2, 2, 47328, 0)), ('wqg', (8, 6, 2, 2, 35040, 0)), ('wqg', (7, 6, 2, 2, 39146, 0)), ('wqg', (7, 6, 2, 2, 39141, 0)), ('wqg', (7, 6, 2, 2, 39143, 0)), ('wqg', (7, 6, 2, 2, 39149, 0)), ('lt', (3, (66, 18, 1, 0, 0, 4, 35, 0, 5))), ('wq', (128, 1, 1, 12, 8, 1, 4)), ('mm', ())]}
TLC = {'qkv_gate': [(8, 5, 2, 7, 39392, 0)], 'pooler': [(8, 5, 2, 4, 39136, 3)], 'unpooler': [(7, 6, 2, 2, 39136, 0)]}
NEAR_M = [100]

_OUT = []
atexit.register(lambda: print("\n".join(["[WG-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


_KNAT = None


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


# host side of src/r8.cu: 8-row-strip units (two k-blocks per unit) and per-warp escape records


def _knat(dev):
    """k (0..63) held by lane column c, byte b of a unit in the natural layout: 16(b>>2) + 2c + (b&1) + 8((b>>1)&1)."""
    c = torch.arange(4).view(4, 1)
    b = torch.arange(16).view(1, 16)
    return (16 * (b >> 2) + 2 * c + (b & 1) + 8 * ((b >> 1) & 1)).to(dev)


def compress_nat(w: torch.Tensor):
    """w [N, K] bf16 -> natural-layout units uint8 [S, KB, 1536], base, escapes (rows, cols, high byte)."""
    N, K = w.shape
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
    kn = _knat(w.device)
    lbk = lb.view(S, 16, KB, 64)[:, :, :, kn]          # [S, 16, KB, 4, 16]
    ck = code.view(S, 16, KB, 64)[:, :, :, kn]
    p0 = lbk[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lbk[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (ck[:, 0:8] | (ck[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    # verify: decode (natural) + patch == input
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    def hbf(cd):
        return ((cd >> 3) << 7) | ((cd & 7) + base)
    vg = (hbf(t[:, :, 2] & 15) << 8) | t[:, :, 0]
    vg8 = (hbf(t[:, :, 2] >> 4) << 8) | t[:, :, 1]
    v = torch.stack([vg, vg8], dim=2)                   # [S, KB, 2, 8, 4, 16]
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(S, 16, KB, 4, 16)
    dec = torch.empty((S, 16, KB, 64), dtype=torch.int32, device=w.device)
    dec[:, :, :, kn] = v
    dec = dec.view(N, K)
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "natural compression is not lossless"
    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)


def nat_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's decoded registers) in the natural layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    lane = g * 4 + c
    e = s * 8 + (p + 2 * hi8) * 2 + h
    return lane, e


def wg_units(units, NWG):
    """[S, KB, 1536] -> [S / (4 NWG), KB, 4 NWG, 1536] (a warpgroup's strips interleaved per k-block)."""
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()


def wq_stream(un, KB, CL):
    """wg_units [RG, KB, 4 NWG, 1536] -> stream order [KBmax, RG * CL, 4 NWG * 1536]: step j holds k-block
    kb0(rank) + j of every (row group, K rank), so the whole grid reads one contiguous span per step."""
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.reshape(RG, KB, WB)
    KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
    st_ = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
        st_[:kb1 - kb0, kp::CL] = u3[:, kb0:kb1].permute(1, 0, 2)
    return st_.contiguous()


def plan_wq(S, KB, NWG, CL, rows, cols, hb, KQ=1):
    """Escape records for wq: [RG * CL * 4 NWG warps, 40] int32. Words 0..31: the warp's records sorted by local k-block,
    n | lane << 8 | elem << 13 | hb << 18 | next << 26 (next = index of the same lane's next record, 63 = none);
    words 32..39: byte table, lane l's first record index (255 = none)."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    NCW = 4 * NWG
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    starts = torch.tensor([(k * KB) // CL for k in range(CL + 1)], dtype=torch.int64)
    ks = torch.searchsorted(starts, kb, right=True) - 1
    n = kb - starts[ks]
    lane, elem = nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S // NCW) * CL * KQ
    gid = ((rg * CL + ks) * KQ + n % KQ) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wq: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = nxt_sorted
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    out = torch.cat([tab, fw], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()


def wqg_starts(KB, S, CL=2, skew=0):
    """K rank boundaries [S + 1]: equal split, then `skew` k-blocks moved (one at a time, round robin) from the writer
    ranks to the owner ranks (ranks 0, 1 for cluster pairs, rank 0 for CL = 1), so writers finish their loops early."""
    cnt = [((r + 1) * KB) // S - (r * KB) // S for r in range(S)]
    owners = [0, 1] if CL == 2 else [0]
    writers = [r for r in range(S) if r not in owners]
    for i in range(skew * len(owners) if writers else 0):
        o = owners[i % len(owners)]
        w = max(writers, key=lambda r: (cnt[r], -r))
        if cnt[w] <= 2:
            break
        cnt[o] += 1
        cnt[w] -= 1
    st = [0]
    for c in cnt:
        st.append(st[-1] + c)
    assert st[-1] == KB
    return st


def wqg_stream(un, starts, GW=1):
    """wg_units [RG, KB, 8, 1536] -> stream order [KBmax, RG * S, 8 * 1536]: step j holds k-block starts[ks] + j of every
    (row tile, K rank), so the whole grid reads one contiguous span per step. GW > 1 (chunked W): [KBmax / GW][RG * S]
    [GW][WB], a CTA's GW consecutive k-blocks contiguous (one bulk copy); KBmax is padded to a multiple of GW (zeros)."""
    RG, KB = un.shape[0], un.shape[1]
    S = len(starts) - 1
    WB = un.shape[2] * un.shape[3]
    u3 = un.reshape(RG, KB, WB)
    KBm = max(starts[r + 1] - starts[r] for r in range(S))
    KBm = (KBm + GW - 1) // GW * GW
    st_ = torch.zeros((KBm, RG * S, WB), dtype=un.dtype, device=un.device)
    for kp in range(S):
        kb0, kb1 = starts[kp], starts[kp + 1]
        st_[:kb1 - kb0, kp::S] = u3[:, kb0:kb1].permute(1, 0, 2)
    if GW > 1:
        st_ = st_.view(KBm // GW, GW, RG * S, WB).permute(0, 2, 1, 3)
    return st_.contiguous()


def _nat_lane_elem(rows, cols):
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    return g * 4 + c, s * 8 + (p + 2 * hi8) * 2 + h


def plan_wqg(S_strips, KB, starts, rows, cols, hb, KQ=2, NWG=2):
    """Linked escape records [RG * S * KQ * 8 warps, 40] int32 for wqg (plan_wq with explicit K-rank boundaries):
    words 0..31 the warp's records sorted by local k-block n (n | lane << 8 | elem << 13 | hb << 18 | next << 26,
    next = index of the same lane's next record, 63 = none), words 32..39 each lane's first record index (255 = none).
    The warp of a record is (phase n % KQ) * 8 + strip within the row tile."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    S = len(starts) - 1
    NCW = 4 * NWG
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    st = torch.tensor(starts, dtype=torch.int64)
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    lane, elem = _nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S * KQ
    gid = ((rg * S + ks) * KQ + n % KQ) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wqg: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 255
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = nxt_sorted
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    out = torch.cat([tab, fw], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()


def nwr(S, CL=2):
    """writer units per piece (pairs 1.., plus the single for odd S; CL = 1: ranks 1..)"""
    return (S // 2 - 1 + (S & 1)) if CL == 2 else S - 1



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


def _inputs(m, layer, seed, outliers, dev, K):
    """reference.generate_input's distribution (normal / 1% channels x30, ~1/8 one-hot power-of-two probe rows)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, K), generator=g, device=dev)
    if outliers:
        idx = torch.randperm(K, generator=g, device=dev)[: max(1, K // 100)]
        x[:, idx] *= 30
    pr = torch.rand((m,), generator=g, device=dev) < 0.125
    if m >= 8:
        pr[torch.randint(m, (1,), generator=g, device=dev)] = True
    cols = torch.randint(K, (m,), generator=g, device=dev)
    sg = torch.randint(2, (m,), generator=g, device=dev) * 2 - 1
    pw = torch.randint(3, 8, (m,), generator=g, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (sg * 2.0 ** pw).float()[:, None])
    return torch.where(pr[:, None], spike, x).to(torch.bfloat16)


def _probe_x(w, m):
    """one-hot rows at the columns of the smallest |w| (where the 12-bit escapes live) and random columns."""
    K = w.shape[1]
    cols = (torch.argsort(w.float().abs().flatten())[:4 * m] % K).tolist()
    g = torch.Generator(device=w.device).manual_seed(7)
    x = torch.zeros((m, K), device=w.device)
    for i in range(m):
        c = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device=w.device))
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)


def _check(fn, w, m, dev):
    """bitwise probe rows (escape columns) + judge rule (rel L2 <= 1e-2, rows <= 5e-2 with the 0.1 floor, probe rows
    <= 1e-3), normal and outlier inputs, each replayed 3x (staging buffer / counters reused across calls)."""
    xp = _probe_x(w, m)
    rp = (xp.double() @ w.double().t()).to(torch.bfloat16).double()
    out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=dev)
    for _ in range(3):
        out.fill_(float("nan")); fn(xp, out); torch.cuda.synchronize()
        d = float((out.double() - rp).abs().nan_to_num(1e30).max())
        if d != 0.0:
            return False, f"probe rows not exact (max |diff| {d:.2e})"
    worst = 0.0
    for sd, outl in ((11, False), (13, True)):
        x = _inputs(m, None, sd, outl, dev, w.shape[1])
        ref = x.double() @ w.double().t()
        for _ in range(3):
            out.fill_(float("nan")); fn(x, out); torch.cuda.synchronize()
            o = out.double()
            if not bool(torch.isfinite(o).all()):
                return False, "NaN/Inf"
            err = float((o - ref).norm() / ref.norm())
            rows = (o - ref).norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
            pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
            pe = float(((o[pr] - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1)).max()) if len(pr) else 0.0
            worst = max(worst, err)
            if not (err <= 1e-2 and float(rows.max()) <= 5e-2 and pe <= 1e-3):
                return False, f"err {err:.2e} row {float(rows.max()):.2e} probe {pe:.2e}"
    return True, f"exact probes, relL2 {worst:.2e}"


def _probe(weights, t_start):
    dev = weights["qkv_gate"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("wqg_probe_v1", cpp_sources=CPP_WQG, cuda_sources=CUDA_WQG, functions=["wqg_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                      extra_ldflags=["-lcuda"], verbose=False)
    t1 = time.time()
    bx = load_inline("wqg_probe_base_v1", cpp_sources=CPP_BASE, cuda_sources=CUDA_BASE, functions=["wq_run", "dg_run", "lts_run"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                     extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[WG] {torch.cuda.get_device_name(dev)} compiled wqg {t1 - t0:.0f}s base {time.time() - t1:.0f}s")
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record()
                ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

    z = torch.zeros(1, device=dev)
    gfix = _graph(lambda: z.add_(1))
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    RR, RN = (1, 3) if os.environ.get("PROBE_FAST") else (7, 41)
    keep = []
    for layer in ("qkv_gate", "pooler", "unpooler"):
        if time.time() - t_start > 230:
            _p(f"[WG] {layer} skipped (time)")
            continue
        w = weights[layer].contiguous()
        n, K = w.shape
        cn = compress_nat(w)
        KB, RT = cn["KB"], n // 128
        cache = {}

        def wqg_runner(c, dbg=None):
            WS, XS, CL, S, ABL, SK = c
            starts = wqg_starts(KB, S, CL, SK)
            GW = 1 << ((ABL >> 13) & 3)
            key = ("wqg", tuple(starts), GW)
            if key not in cache:
                if "wg2" not in cache:
                    cache["wg2"] = wg_units(cn["units"], 2)
                cache[key] = (wqg_stream(cache["wg2"], starts, GW), plan_wqg(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"]).to(dev),
                              torch.tensor(starts, dtype=torch.int64))
            ust, esc, kbs = cache[key]
            stg = torch.empty(max(1, RT * nwr(S, CL) * 8 * 2048), dtype=torch.float32, device=dev)
            sync = torch.zeros(RT * S + RT * 8 * 32, dtype=torch.int32, device=dev)
            keep.extend([stg, sync])
            d = nodbg if dbg is None else dbg
            return lambda x, out: ext.wqg_run(ust, x, out, esc, stg, sync, KB, cn["base"], 2, WS, XS, CL, S, d, ABL, kbs)

        def runner(kind, c):
            if kind == "wqg":
                return wqg_runner(c)
            if kind == "mm":
                return lambda x, out: torch.mm(x, w.t(), out=out)
            if kind == "dg":
                return lambda x, out: bx.dg_run(w, x, out, c[0], c[1], c[2], c[3], nodbg)
            if kind == "lt":
                if "wt" not in cache:
                    cache["wt"] = w.t().contiguous()
                wl = cache["wt"] if c[0] & 1 else w
                cfg = torch.tensor(list(c[1]) + [32 << 20], dtype=torch.int64)
                return lambda x, out: bx.lts_run(x, wl, out, cfg, lt_ws, c[0])
            if kind == "wq":
                NT, NWG, CL, WS, XS, DP, KQ = c
                key = ("wq", NWG, CL, KQ)
                if key not in cache:
                    un = wg_units(cn["units"], NWG)
                    cache[key] = (wq_stream(un, KB, CL), plan_wq(cn["S"], KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], KQ).to(dev))
                ust, esc = cache[key]
                ad = ((DP % 20) << 16) | (KQ << 20) | (1 << 24)
                return lambda x, out: bx.wq_run(ust, x, out, esc, KB, cn["base"], NT, NWG, CL, WS, XS, nodbg, ad)
            raise ValueError(kind)

        named = []
        for kind, c in CANDS[layer]:
            nm = f"{kind}{c}"
            try:
                fn = runner(kind, c)
                abl = kind == "wqg" and (c[4] & 31) != 0
                if kind == "wqg" and not abl:
                    ok, msg = _check(fn, w, 128, dev)
                else:
                    x = _inputs(128, None, 3, False, dev, K)
                    out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
                    fn(x, out); torch.cuda.synchronize()
                    if abl:
                        ok, msg = True, "ablation"
                    else:
                        ref = x.double() @ w.double().t()
                        e = float((out.double() - ref).norm() / ref.norm())
                        ok, msg = e < 1e-2, f"relL2 {e:.1e}"
            except Exception as ex:
                ok, msg = False, str(ex)[:150]
            if not ok:
                _p(f"[WG] {layer} {nm} FAIL {msg}")
                continue
            x = _inputs(128, None, 3, False, dev, K)
            out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            named.append((nm + (" ABL" if (kind == "wqg" and (c[4] & 31)) else ""), msg, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, msg, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm, msg))
        _p(f"[WG] == {layer} m=128 (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} reps [min..max])")
        for t, a, b, nm, msg in sorted(rows):
            _p(f"[WG] {layer} {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg if not nm.endswith('ABL') else ''}")
        del named, gs
        # timelines (globaltimer per CTA; us from the first CTA start): min/median/max over CTAs, median of 9 replays
        for c in TLC[layer]:
            try:
                S = c[3]
                G = RT * S
                dbg = torch.zeros(G * 16, dtype=torch.int64, device=dev)
                f = wqg_runner(c, dbg)
                x = _inputs(128, None, 3, False, dev, K)
                out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
                g = _graph(lambda: f(x, out))
                vals = []
                for _ in range(9):
                    dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                    a_ = dbg.view(G, 16).double()
                    t0_ = a_[:, 0].min()
                    vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
                v = torch.stack(vals).nanmedian(dim=0).values
                sms = len(set(int(s_) for s_ in dbg.view(G, 16)[:, 5].tolist()))
                names = {1: "first", 2: "loop", 10: "wg3", 7: "clbar", 8: "sent", 9: "recvd", 3: "xchg", 4: "glob", 6: "end"}

                def st3(k):
                    col = v[:, k]
                    col = col[~torch.isnan(col)]
                    return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
                _p(f"[WG] TL {layer} wqg{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 2, 10, 7, 8, 9, 3, 4, 6)))
                del g
            except Exception as ex:
                _p(f"[WG] TL {layer} wqg{c} failed: {str(ex)[:120]}")
        # off-bucket m
        for m in NEAR_M:
            if time.time() - t_start > 250:
                break
            best = [nm for t, a, b, nm, msg in sorted(rows) if nm.startswith("wqg") and not nm.endswith("ABL")][:1]
            nn = []
            for kind, c in CANDS[layer]:
                if kind != "wqg" or (c[4] & 31) != 0:
                    continue
                fn = wqg_runner(c)
                try:
                    ok, msg = _check(fn, w, m, dev)
                except Exception as ex:
                    ok, msg = False, str(ex)[:100]
                if not ok:
                    _p(f"[WG] near {layer} m={m} wqg{c} FAIL {msg}")
                if ok and f"wqg{c}" in best:
                    x = _inputs(m, None, 3, False, dev, K)
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                    keep.extend([x, out])
                    nn.append((f"wqg{c}", _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
            x = _inputs(m, None, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            nn.append(("mm", _graph(lambda x=x, out=out: torch.mm(x, w.t(), out=out))))
            gs = [g for _, g in nn] + [gfix]
            tg(gs, 5)
            res = [tg(gs, RN) for _ in range(3)]
            _p(f"[WG] near {layer} m={m} (all exact wqg configs pass unless listed): " +
               " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(nn)))
            del nn, gs
    _p(f"[WG] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["choice"] = "probe_wqg: plain torch kernel_fn"
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[WG] probe failed: {str(e)[:300]}")
    torch.cuda.synchronize()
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
