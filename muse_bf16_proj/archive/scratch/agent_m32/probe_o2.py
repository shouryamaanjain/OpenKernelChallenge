# okc: problem=muse_bf16_proj
"""probe_o2 (agent_m32): o m=128 with wqx (128-row x K/2 cluster pairs, compressed) vs og / lt (src/m32_body.cu: big TMA chunks, x resident or
staged with W, VE escape corrections off the tail, distributed epilogue) vs the v98 kernels (wq, ol) on the judge GPU.
kernel_fn is plain torch; everything else happens in prepare()."""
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
CUDA_SRC = PRE + r"""#define WQX_LIST(X) X(3, 3, 2, 134610944) X(4, 2, 2, 134610944) X(4, 3, 2, 393216) X(4, 3, 2, 134610944) X(4, 3, 2, 134610960) X(4, 3, 2, 142999552) X(6, 7, 2, 131072) X(8, 6, 2, 131072)
// wqx (agent_m128b, Oct 28): m <= 128 GEMM on the 12-bit compressed BF16 weights (natural-k units: compress_nat +
// wg_units(units, 2), stream order per K rank: scratch/agent_m128/wqg_host.py wqg_stream), wgmma m64n128k16 with
// A = decoded weights in registers, B = x tile (TMA, 128B swizzle, all 128 tokens; rows past m are stale and only
// feed tokens >= m, which are never stored).
// CTA = 128 weight rows x all 128 tokens over one of S K ranges (S = 1, or S = 2 on a cluster pair). 2 consumer
// warpgroups (64 rows each, every k-block of the range: no K-phase sum) at 240 registers + 1 producer warpgroup (24).
// Per consumer warpgroup: two A buffers; while group j runs on A[j & 1], k-block j + 1 (raw unit already in
// registers) is decoded into A[(j + 1) & 1] BETWEEN the 4 wgmma issues of group j (the issue of wgmma i + 1 blocks
// until wgmma i starts, so the decode rides in that shadow), then k-block j + 2's raw unit is loaded (LDS).
// S = 2 epilogue: CTA c (cluster rank) owns tokens 64c .. 64c + 63; every consumer thread sends the 32 accumulators of
// the other token half to the same thread of the partner (st.async into a dedicated 32 KB receive buffer, mbarrier
// complete_tx), adds the partner's 32 FP32 values to its own, converts once to BF16 and the warpgroup TMA-stores its
// 64 rows x 64 tokens. No partial is ever summed in BF16.
// Loop (per consumer warpgroup, DP = 2): issue group j on A[j & 1], then wait<1> (group j - 1 retired), decode k-block
// j + 1 (raw unit loaded one k-block earlier) into A[(j + 1) & 1], patch its escapes, release its W slot and load k-block
// j + 2's raw unit. The x / W "full" barriers of k-blocks j + 1 / j + 2 are probed with a non-blocking test_wait right
// after the fence of group j (their smem round trip overlaps the wgmma issue); only a failed probe waits later.
// ABL (diagnostics, inexact unless only exact options are set): 1 no wgmma, 2 no x data, 4 fake decode input (no LDS),
// 8 no W data, 16 no K-split reduction (own half stored), 32 NOWAIT (no consumer barrier waits / arrives, producers
// load nothing), 64 no decode ALU (A = raw words), 256 no escape patch; exact options: 2048 no early test_wait probes,
// 4096 UB = 2 (two k-blocks per wgmma group: 8 wgmma per commit; needs an even k-block count per K rank),
// 8192 IL (decode of the next group interleaved between the wgmma issues), 65536 DS (direct BF16 stores),
// 131072 ST (stmatrix tile in an old W slot, S = 2), 262144 CH = 2 (2 k-blocks per ring slot), 524288 JT (escape
// patch by jump table). Diagnostics: 1048576 WATCH (W / x chunk arrival stamps, dbg rows of 160),
// exact options 2097152 EV (escape test by mask shift + warp vote), 4194304 EQ (2-deep record queue), 8388608 STAG
// (staggered W start), 16384 no full-barrier waits /
// probes in the loop (empty arrives kept), 32768 (with NOWAIT) early probes issued but ignored.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>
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

namespace wqx {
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
DEV uint32_t mbar_test(uint32_t bar, uint32_t phase) {   // non-blocking probe: 1 if the phase with this parity completed
  uint32_t r;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r;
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
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

constexpr int NCW = 8, WB = NCW * 1536, XT = 128 * 128, HALF = 16384;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqg_stream(wg_units(units, 2), starts))
  const uint32_t* esc;           // plan_wqx: [RT * S * 8][44]
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
  __nv_bfloat16* out;            // [m, N] (DS: direct stores)
  int nsub;                      // XM: 32-token x sub-boxes per tile (ceil(m / 32))
};

template <int WS, int XS, int CH = 1, bool NORECV = false>
struct Geo {   // CH = k-blocks per ring slot (x and W); NORECV: no receive buffer (no-reduction diagnostic with ST)
  static constexpr int XR = XS * XT * CH, WR = WS * WB * CH;
  static constexpr int RECS = NCW * 176;   // per consumer warp: 32 linked records, 8 first-index words, 2 mask words, 2 pad
  static constexpr int RECV = NORECV ? 0 : 2 * HALF;           // [2 warpgroups][8 chunks][128 threads][16 B]; also the store tiles
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 16;         // x full/empty, W full/empty, records, receive [2][8]
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 384, RCONS = 240;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap,
     const __grid_constant__ CUtensorMap xmap2) {
  // CH (ABL 262144): 2 consecutive k-blocks per x / W ring slot (one barrier wait / probe / arrive per 2 k-blocks, 24 KB
  // W bulk copies; W stream order wqg_stream(.., GW = 2)); WS / XS then count 2-k-block slots
  constexpr int CH = (ABL & 262144) ? 2 : 1;
  constexpr bool NORECV = (ABL & 16) && (ABL & 131072);
  using GG = Geo<WS, XS, CH, NORECV>;
  // WATCH (ABL 1048576, diagnostic): two idle producer-warpgroup threads stamp the arrival (globaltimer) of every W / x
  // chunk into dbg[b][16 + c] / dbg[b][80 + c] (dbg rows of 160 words; the host allocates them)
  constexpr bool WATCH = ABL & 1048576;
  constexpr bool STAG = ABL & 8388608;   // exact option: staggered W start (chunk 0 first, rest of the ring after it lands)
  // PR (ABL 1073741824, with ST): pipelined receive: one barrier per 2 KB part of the partner's data; each part is added,
  // and every 2 parts converted + stmatrix'ed, as soon as they land (overlaps the DSMEM transfer)
  constexpr bool PR = (ABL & 1073741824) && (ABL & 131072);
  constexpr int DBGW = WATCH ? 160 : 16;
  static_assert(S == 1 || S == 2, "wqx: S = 1 or 2");
  constexpr bool NOW = ABL & 32;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recv = sb + GG::OFF_RECV, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [2][8]: per consumer warpgroup (the partner's half of its tile); PR: per 2 KB part
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQX_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
  if (tid == 0) {
    WQX_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
  }
  // XM (ABL 536870912): every x tile is loaded as 32-token sub-boxes (xmap2) issued by 3 producer warps (9, 10, 11) on
  // one barrier (a single issuing thread caps a shared small L2 footprint at ~7 TB/s on H100)
  constexpr bool XM = ABL & 536870912;
  static_assert(!(XM && WATCH), "XM uses the watcher warps");
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const int xi = warp - (NCW + 1);   // XM issuer index (0..2) for warps 9..11
  const int NCH = KBc / CH;                       // ring slots (chunks) of this CTA
  const size_t wstride = (size_t)p.RT * S * WB * CH;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * CH;
  uint64_t pol = 0;
  auto wload = [&](const int c) {   // chunk c = k-blocks c CH .. c CH + CH - 1
    const int slot = c % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB * CH);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB * CH, wsrc + (size_t)c * wstride, WB * CH, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int c) {
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    if constexpr (XM) {
      mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
      for (int sb = 0; sb < 4 * CH; sb++)
        if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
      return;
    }
    mbar_expect_tx(bar, p.xtb * CH);
#pragma unroll
    for (int u = 0; u < CH; u++) tma_2d(xring + (slot * CH + u) * XT, &xmap, (kb0 + c * CH + u) * 64, 0, bar);
  };
  auto xload_part = [&](const int c, const int who) {   // XM steady state: issuer who's share of chunk c
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (who == 0) mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
    for (int sb = who; sb < 4 * CH; sb += 3)
      if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 44), GG::RECS, s2u(recbar));
    if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < NCH; c++) wload(c);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (XM) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap2) : "memory");
    if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);
  }
  if (tid == 0) {
    // receive barriers: the partner's 16 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      if constexpr (PR) {
        for (int k = 0; k < 8; k++) {
          mbar_init(s2u(&rbar[8 * i + k]), 1);
          mbar_expect_tx(s2u(&rbar[8 * i + k]), (S == 2 && !(ABL & 16)) ? HALF / 8 : 0);
        }
      } else {
        mbar_init(s2u(&rbar[8 * i]), 1);
        mbar_expect_tx(s2u(&rbar[8 * i]), (S == 2 && !(ABL & 16)) ? HALF : 0);
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (!NOW) {
      if (wprod) {
        if constexpr (STAG) {   // the rest of the initial W ring only after chunk 0 landed (first chunks arrive sooner)
          mbar_wait(s2u(&wfull[0]), 0);
          for (int c = 1; c < WS && c < NCH; c++) wload(c);
        }
        for (int c = WS; c < NCH; c++) {
          mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
          wload(c);
        }
      } else if (XM && lane == 0 && xi >= 0 && xi < 3 && !(ABL & 2)) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload_part(c, xi);
        }
      } else if (xprod) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload(c);
        }
      } else if (WATCH && p.dbg && lane == 0 && (warp == NCW + 2 || warp == NCW + 3)) {
        const bool wx = warp == NCW + 2;   // warp 10: W chunks, warp 11: x chunks
        for (int c = 0; c < NCH && c < 64; c++) {
          const int n_ = wx ? WS : XS;
          mbar_wait(s2u(wx ? &wfull[c % n_] : &xfull[c % n_]), (uint32_t)((c / n_) & 1));
          long long t_;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
          p.dbg[b * DBGW + (wx ? 16 : 80) + c] = t_;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  // Ring state is kept incrementally (slot, phase per CH-k-block chunk) instead of j % XS arithmetic on the chain.
  static_assert(!(ABL & (4096 | 8192)), "UB = 2 / IL were dropped (both slower on H100 / H200)");
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 176;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;   // em: warp-uniform mask of local k-blocks with escapes
  uint32_t nxrec = 0xFFFFFFFFu;                        // EQ: the lane's record after myrec (loaded one event ahead)
  uint32_t A0[16], A1[16];
  uint4 wr[3];
  // LF (ABL 134217728): raw units double-buffered (wq2[k-block parity]), the LDS of k-block j + 2 issued right after the
  // fence of step j (wgmma.fence waits for in-flight register loads: an LDS at the end of a step stalls the next fence)
  constexpr bool LF = ABL & 134217728;
  // RQ (ABL 268435456): the lane's next escape records in registers q0..q3 (no LDS at an escape event; refill only for
  // lanes with more than 4 records)
  constexpr bool RQ = ABL & 268435456;
  uint4 wq2[LF ? 2 : 1][3];
  uint32_t q0 = 0xFFFFFFFFu, q1 = 0xFFFFFFFFu, q2 = 0xFFFFFFFFu, q3 = 0xFFFFFFFFu;
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_unit = [&](const uint32_t slot, const int sub, const int j) {   // k-block j = sub-th of the chunk in slot
    if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int sub, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  // decode the raw unit w (default: wr) into Ab (4 slices of 16 k)
  auto decw = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) {
      const uint32_t lg = s_ == 0 ? w[0].x : s_ == 1 ? w[0].y : s_ == 2 ? w[0].z : w[0].w;
      const uint32_t lg8 = s_ == 0 ? w[1].x : s_ == 1 ? w[1].y : s_ == 2 ? w[1].z : w[1].w;
      const uint32_t cw = s_ == 0 ? w[2].x : s_ == 1 ? w[2].y : s_ == 2 ? w[2].z : w[2].w;
      if constexpr (ABL & 64) {
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 0]) : "r"(lg));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 1]) : "r"(lg8));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 2]) : "r"(cw));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 3]) : "r"(lg ^ cw));
      } else {
        HG2(cw, b4, hg, hg8)
        Ab[4 * s_ + 0] = prmt(lg, hg, 0x5140);
        Ab[4 * s_ + 1] = prmt(lg8, hg8, 0x5140);
        Ab[4 * s_ + 2] = prmt(lg, hg, 0x7362);
        Ab[4 * s_ + 3] = prmt(lg8, hg8, 0x7362);
      }
    }
  };
  auto dec = [&](uint32_t (&Ab)[16]) { decw(Ab, wr); };
  // patch this lane's escapes of k-block j into Ab. Records (scratch/agent_m128b/wqx_host.py plan_wqx):
  // n | same << 8 | elem << 13 | hb << 18 | next << 26 (same = the lane's next record has the same n: only then is the
  // next record's LDS waited on here)
  // EV (ABL 2097152): the warp-uniform mask is consumed by a per-k-block shift and a warp vote (uniform branch: no
  // convergence barrier on the common path); the per-lane record test only runs inside
  constexpr bool EV = ABL & 2097152;
  constexpr bool EQ = ABL & 4194304;   // EQ: 2-deep per-lane record queue (no LDS stall per escape event)
  // EC (ABL 33554432): converged patch: a warp-vote-driven uniform loop in which every lane runs the predicated select
  // (no divergent branch / reconvergence per escape event)
  constexpr bool EC = ABL & 33554432;
  auto patch = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (RQ && !(ABL & 256)) {
      const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
      if ((em & 1u) && (q0 & 0xFFu) == (uint32_t)j) {
        uint32_t more;
        do {
          const int e = (q0 >> 13) & 31;
          const uint32_t hb = (q0 >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int r = 0; r < 16; r++)
            if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          more = (q0 >> 8) & 1u;
          q0 = q1; q1 = q2; q2 = q3;
          const uint32_t nx = q2 >> 26;   // refill: the record after the new q2 (lanes with > 4 records only)
          q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
      return;
    }
    if constexpr (EC && !(ABL & 256)) {
      if (!__any_sync(0xffffffffu, (myrec & 0xFFu) == (uint32_t)j)) return;
      bool hit = (myrec & 0xFFu) == (uint32_t)j;
      while (true) {
        const uint32_t e = (myrec >> 13) & 31u;
        const uint32_t sel = hit ? (e >> 1) : 99u;          // 99: no register selected
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1u) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1u) ? (hb << 24) : (hb << 8);
        // predicated lop3 per register (inline asm: no runtime-indexed access for NVVM to turn into local memory)
#define WQX_PU(r) asm("{ .reg .pred q; setp.eq.u32 q, %1, " #r "; @q lop3.b32 %0, %0, %2, %3, 0xEA; }" : "+r"(Ab[r]) : "r"(sel), "r"(msk), "r"(val));
        WQX_PU(0) WQX_PU(1) WQX_PU(2) WQX_PU(3) WQX_PU(4) WQX_PU(5) WQX_PU(6) WQX_PU(7)
        WQX_PU(8) WQX_PU(9) WQX_PU(10) WQX_PU(11) WQX_PU(12) WQX_PU(13) WQX_PU(14) WQX_PU(15)
#undef WQX_PU
        const bool more = hit && ((myrec >> 8) & 1u);
        if (hit) {
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        }
        if (!__any_sync(0xffffffffu, more)) break;
        hit = more;
      }
      return;
    }
    if constexpr (!(ABL & 256)) {
      bool hit;
      if constexpr (EV) {
        hit = __any_sync(0xffffffffu, em0 & 1u);
        em0 = (em0 >> 1) | (em1 << 31); em1 >>= 1;
        if (!hit) return;
        hit = (myrec & 0xFFu) == (uint32_t)j;
      } else {
        const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
        hit = (em & 1u) && (myrec & 0xFFu) == (uint32_t)j;
      }
      if (hit) {
        uint32_t more;
        do {
          const int e = (myrec >> 13) & 31;
          const uint32_t hb = (myrec >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
          if constexpr (ABL & 524288) {   // JT: brx.idx jump table on the register index (one LOP3 per case)
            const uint32_t ri = (uint32_t)(e >> 1);
            asm volatile("{\n"
                "T%=: .branchtargets L0%=, L1%=, L2%=, L3%=, L4%=, L5%=, L6%=, L7%=, L8%=, L9%=, L10%=, L11%=, L12%=, L13%=, L14%=, L15%=;\n"
                "brx.idx %16, T%=;\n"
                "L0%=: lop3.b32 %0, %0, %17, %18, 0xEA; bra.uni E%=;\n"
                "L1%=: lop3.b32 %1, %1, %17, %18, 0xEA; bra.uni E%=;\n"
                "L2%=: lop3.b32 %2, %2, %17, %18, 0xEA; bra.uni E%=;\n"
                "L3%=: lop3.b32 %3, %3, %17, %18, 0xEA; bra.uni E%=;\n"
                "L4%=: lop3.b32 %4, %4, %17, %18, 0xEA; bra.uni E%=;\n"
                "L5%=: lop3.b32 %5, %5, %17, %18, 0xEA; bra.uni E%=;\n"
                "L6%=: lop3.b32 %6, %6, %17, %18, 0xEA; bra.uni E%=;\n"
                "L7%=: lop3.b32 %7, %7, %17, %18, 0xEA; bra.uni E%=;\n"
                "L8%=: lop3.b32 %8, %8, %17, %18, 0xEA; bra.uni E%=;\n"
                "L9%=: lop3.b32 %9, %9, %17, %18, 0xEA; bra.uni E%=;\n"
                "L10%=: lop3.b32 %10, %10, %17, %18, 0xEA; bra.uni E%=;\n"
                "L11%=: lop3.b32 %11, %11, %17, %18, 0xEA; bra.uni E%=;\n"
                "L12%=: lop3.b32 %12, %12, %17, %18, 0xEA; bra.uni E%=;\n"
                "L13%=: lop3.b32 %13, %13, %17, %18, 0xEA; bra.uni E%=;\n"
                "L14%=: lop3.b32 %14, %14, %17, %18, 0xEA; bra.uni E%=;\n"
                "L15%=: lop3.b32 %15, %15, %17, %18, 0xEA;\n"
                "E%=:\n}\n"
                : "+r"(Ab[0]), "+r"(Ab[1]), "+r"(Ab[2]), "+r"(Ab[3]), "+r"(Ab[4]), "+r"(Ab[5]), "+r"(Ab[6]), "+r"(Ab[7]),
                  "+r"(Ab[8]), "+r"(Ab[9]), "+r"(Ab[10]), "+r"(Ab[11]), "+r"(Ab[12]), "+r"(Ab[13]), "+r"(Ab[14]), "+r"(Ab[15])
                : "r"(ri), "r"(msk), "r"(val));
          } else {
#pragma unroll
            for (int r = 0; r < 16; r++)
              if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          }
          more = (myrec >> 8) & 1u;
          if constexpr (EQ) {
            // 2-deep queue: nxrec was loaded at the previous event (available); the load issued here is consumed only at
            // the lane's next event (no stall on the LDS here, unless two escapes share this k-block: "more")
            myrec = nxrec;
            const uint32_t nx = myrec >> 26;
            nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          } else {
            const uint32_t nx = myrec >> 26;
            myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          }
        } while (more);
      }
    }
  };
  constexpr bool NF = ABL & 16384;                            // diagnostic: no full waits / probes (arrives kept)
  constexpr bool EP = (!(ABL & 2048) && !NOW && !NF) || ((ABL & 32768) && NOW);
  Ring xc = {0, 0};          // x chunk of the current k-block
  Ring xr = {0, 0};          // next x chunk to release
  Ring wrl = {0, 0};         // next W chunk to release
  Ring wl = {0, 0};          // W chunk of the next k-block to load (LDS)
  uint32_t xok = 0, wok = 0; // early probes: x of the next chunk, W of the chunk loaded at the end of this step
  // one k-block j (sub-index par = j % CH of its chunk, a literal at both call sites): group j on Ac, then decode k-block
  // j + 1 (raw unit in wr) into An, patch it, release its W chunk if complete, load k-block j + 2's raw unit
  auto step = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc;
        adv(x, XS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[wl.s]), wl.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {                                                 // k-block j - 1 closed its x chunk
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    dec(An);
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {                                                        // k-block j + 1 closed its W chunk
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
      if (j + 2 < KBc) {
        if (cfirst && !NOW && !NF && !(EP && wok)) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
        lds_unit(wl.s, par, j + 2);
        if (clast) adv(wl, WS);
      }
    }
  };
  // LF step: k-block j (sp = j & 1, a literal at both call sites)
  // late (literal): the W full wait for k-block j + 2 sits after the commit (used for the two peeled first steps, so the
  // first group only needs W chunk 0); otherwise before the fence (no branch between the commit and the LDS: ptxas then
  // hoists the LDS in between the wgmma issues)
  auto stepLF = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par, const int sp, const bool late) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    const uint32_t wok_now = wok;   // probe result for the chunk of k-block j + 2 (taken at the previous cfirst step)
    if (!late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc, w = wl;
        adv(x, XS); adv(w, WS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[w.s]), w.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    // raw unit of k-block j + 2, right after the issue (ptxas sinks wgmma.fence to the first wgmma, so an LDS placed
    // between them is waited on; here it has the whole decode / patch / barrier window to land before the next fence).
    // Its W full wait sits here too (not before the fence: the first group must not wait for chunk 1). Unconditional
    // LDS: past the last k-block it re-reads a valid slot (unused).
    if (late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[sp], wl.s, par, j + 2);
    if (clast) adv(wl, WS);
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    decw(An, wq2[1 - sp]);                                                 // k-block j + 1 (loaded at step j - 1)
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
    }
  };
  if (LF && KBc > 0) {
    // LF prologue: k-block 0 decoded into A0 (raw via wq2[0]), k-block 1's raw unit in wq2[1]
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[0], wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    if constexpr (RQ) {
      q0 = myrec;
      uint32_t nx = q0 >> 26; q1 = (q0 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      nx = q1 >> 26; q2 = (q1 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      nx = q2 >> 26; q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
    }
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; q0 = q1 = q2 = q3 = 0xFFFFFFFFu; em0 = 0; em1 = 0; }
    decw(A0, wq2[0]);
    patch(0, A0);
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_into(wq2[1], wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  } else if (KBc > 0) {
    // prologue: k-block 0 decoded into A0, k-block 1's raw unit loaded
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_unit(wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    if constexpr (EQ) { const uint32_t nx = myrec >> 26; nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu; }
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; nxrec = 0xFFFFFFFFu; em0 = 0; em1 = 0; }   // diagnostic: records ignored
    dec(A0);
    patch(0, A0);   // (EV: consumes mask bit 0; patch(j) is then called for j = 1, 2, .. in order)
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_unit(wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  }
  if (tid == 0) WQX_TS(1)
  long long lc0 = 0;   // loop cycles of thread 0 (dbg[b][15] in TL mode): precise per-CTA loop length
  if (tid == 0 && p.dbg) asm volatile("mov.u64 %0, %%clock64;" : "=l"(lc0) :: "memory");
  // two k-blocks per iteration, unconditionally (KBc even, checked on the host): a conditional second step made NVVM
  // carry the accumulators across the back-edge as integer registers, which ptxas answers by serializing every wgmma
  if constexpr (LF) {
    stepLF(0, A0, A1, 0, 0, true);
    stepLF(1, A1, A0, 1 % CH, 1, true);
  }
#pragma unroll 1
  for (int j0 = LF ? 2 : 0; j0 < KBc; j0 += 2) {
    if constexpr (LF) {
      stepLF(j0, A0, A1, 0, 0, false);
      stepLF(j0 + 1, A1, A0, 1 % CH, 1, false);
    } else {
      step(j0, A0, A1, 0);
      step(j0 + 1, A1, A0, 1 % CH);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQX_TS(2)
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 15] = c_ - lc0; }
  if (tid == 128) WQX_TS(7)
  // ---------------- epilogue ----------------
#ifdef WQX_ECLK
  // epilogue stage clocks of thread 0 (dbg[8..14] as cycle deltas): 8 cluster wait, 9 sends, 10 receive wait, 11 adds,
  // 12 bar + BF16 tile, 13 TMA store issue + read wait, 14 total
  long long ec0, ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ec0) :: "memory");
  ecl = ec0;
#define ECK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK(k)
#endif
  const uint32_t myrecv = recv + (uint32_t)(h * HALF);
  // DS (ABL 65536): BF16 row pairs straight from registers to global (no tile, no barrier, no TMA read wait)
  constexpr bool DS = ABL & 65536;
  // ST (ABL 131072): stmatrix.x4.trans writes the BF16 tile (4 instructions per thread) into the W slot of k-block
  // KBc - WS + h (its last use is long consumed: wait for its empty phase), so the receive slots need no barrier
  constexpr bool STM = ABL & 131072;
  constexpr bool DSW = STM && (ABL & 16777216);   // ST tile + per-warp 16 B global stores instead of the TMA store
  static_assert(!STM || WS >= 2, "ST needs 2 W slots");
  auto stm_tile = [&]() -> uint32_t {
    // W chunk whose (long consumed) slot holds this warpgroup's tile: CH = 1 one 12 KB slot per warpgroup, CH = 2 one
    // 24 KB slot for both (8 KB each)
    const int jt = NCH - WS + (CH == 1 ? h : 0);
    const uint32_t tslot = (uint32_t)(jt % WS);
    if (!NOW) mbar_wait(s2u(&wempty[tslot]), (uint32_t)((jt / WS) & 1));
    return wring + tslot * WB * CH + (CH == 1 ? 0u : (uint32_t)(h * 8192));
  };
  auto stm_pair = [&](const float* v, const uint32_t tile, const int k) {   // n8 blocks 2k, 2k + 1 of the owned half
    const int q = lane >> 3, r_ = lane & 7;
    const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
    // lane l addresses stored row r_ (token 8 (2k + (q >> 1)) + r_) of matrix q (rows 16 w4 + 8 (q & 1) ..)
    const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
    const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
                    "r"(*(const uint32_t*)&m3) : "memory");
  };
  auto stm_finish = [&](const int hf, const uint32_t tile) {
    if constexpr (DSW) {
      // each warp reads back its own two 16 B chunks (rows 16 w4 .. 16 w4 + 15) of every token row and stores them with
      // 16 B global stores (a warp instruction covers 16 tokens x 32 contiguous bytes): no CTA barrier, no TMA wait
      __syncwarp();
      ECK(12)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int tok = 16 * i + (lane >> 1), chunk = 2 * w4 + (lane & 1);
        const uint4 v = lds128(tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)));
        const int gt = 64 * hf + tok;
        if (gt < p.m) {
          uint4* o = (uint4*)(p.out + (size_t)gt * p.N + rt * 128 + 64 * h + chunk * 8);
          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    } else {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECK(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  };
  auto store_stm = [&](const int hf) {
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 4; k++) stm_pair(acc + 32 * hf + 8 * k, tile, k);
    stm_finish(hf, tile);
  };
  auto store_half = [&](const int hf, const uint32_t tile) {
    // BF16 (one rounding of the FP32 sum). Lanes g, g ^ 1 swap one value so that each holds a row pair (2 rp, 2 rp + 1)
    // of one token: tile mode writes a [64 tokens][64 rows] 128B-swizzled tile + one TMA store, DS mode 4-byte stores
    const int g = lane >> 2, cc = lane & 3;
    const bool odd = g & 1;
    const int rp = 8 * w4 + (g >> 1);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float* v = acc + 32 * hf + 4 * i;
      const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
      if constexpr (DS) {
        const int tok = 64 * hf + tk;
        if (tok < p.m) {
          uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
        }
      } else {
        const uint32_t row = tile + (uint32_t)(tk * 128);
        const uint32_t a0 = row + (uint32_t)((((rp >> 2) ^ (tk & 7)) << 4) + ((rp & 3) << 2));
        const uint32_t a1 = row + (uint32_t)(((((rp + 4) >> 2) ^ (tk & 7)) << 4) + (((rp + 4) & 3) << 2));
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a0), "r"(*(const uint32_t*)&lo) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1), "r"(*(const uint32_t*)&hi) : "memory");
      }
    }
    if constexpr (!DS) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECK(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    } else {
      ECK(12)
    }
  };
  // PR receive: parts k = 0..7 (n8 block k of the owned half) are added as they land; blocks 2m, 2m + 1 are converted
  // and stmatrix'ed right after part 2m + 1 (HF: the owned half, a compile-time constant in both branches)
  auto recv_pipe = [&](auto hfc) {
    constexpr int HF = decltype(hfc)::value;
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 8; k++) {
      mbar_wait_cl(s2u(&rbar[8 * h + k]), 0);
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      acc[32 * HF + 4 * k] += r.x; acc[32 * HF + 4 * k + 1] += r.y; acc[32 * HF + 4 * k + 2] += r.z; acc[32 * HF + 4 * k + 3] += r.w;
      if (k & 1) stm_pair(acc + 32 * HF + 8 * (k >> 1), tile, k >> 1);
    }
    ECK(11)
    stm_finish(HF, tile);
  };
  if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
      ECK(8)
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[8 * h]), c ^ 1u);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[32 + 4 * k], acc[33 + 4 * k], acc[34 + 4 * k], acc[35 + 4 * k], PR ? bar + 8 * k : bar);
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], PR ? bar + 8 * k : bar);
      }
      ECK(9)
      if (tid == 0) WQX_TS(3)
      if constexpr (PR) {
        if (c == 0) recv_pipe(std::integral_constant<int, 0>{}); else recv_pipe(std::integral_constant<int, 1>{});
        goto epi_done;
      }
      mbar_wait_cl(s2u(&rbar[8 * h]), 0);
      ECK(10)
      if (tid == 0) WQX_TS(4)
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[32 + 4 * k] += r.x; acc[33 + 4 * k] += r.y; acc[34 + 4 * k] += r.z; acc[35 + 4 * k] += r.w;
        }
      }
      ECK(11)
      if constexpr (!DS && !STM) asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread read its slots
    }
    if constexpr (STM) { if (c == 0) store_stm(0); else store_stm(1); }
    else { if (c == 0) store_half(0, myrecv); else store_half(1, myrecv); }
  epi_done:;
  } else {
    store_half(0, myrecv);
    store_half(1, myrecv + 8192);
  }
  if (!DS && !DSW && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
  ECK(13)
#ifdef WQX_ECLK
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 14] = c_ - ec0; }
#endif
  if (tid == 0) WQX_TS(6)
}
}  // namespace wqx

#ifndef WQX_LIST   // (WS, XS, S, ABL)
#define WQX_LIST(X) X(7, 6, 2, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqx_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqg_stream(wg_units(units, 2), starts) uint8; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wqg(.., KQ = 1)
void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqx: m <= 128");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqx: shape");
  const int RT = N / 128;
  const int G = RT * (int)S;
  wqx::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.out = (__nv_bfloat16*)out.data_ptr();
  TORCH_CHECK(S == 1 || S == 2, "wqx: S = 1 or 2");
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqx: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqx: kbs must span [0, KB]");
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 4 && (p.kb[r + 1] - p.kb[r]) % 2 == 0,
                                          "wqx: each rank needs an even k-block count >= 4");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap, xmap2;
  p.nsub = (m + 31) / 32;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, 32};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&xmap2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: x sub-box tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 128 ? ((m + 7) & ~7) : 128;   // x rows per tile: ceil8(m) (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 64};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQXL(ws, xs, s, ab)                                                                                            \
  if (WS == ws && XS == xs && S == s && abl == ab) {                                                                  \
    using GG = wqx::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072)>;                                                           \
    auto kf = wqx::kern<ws, xs, s, ab>;                                                                               \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqx::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = s;                                       \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap, xmap2);                                               \
    TORCH_CHECK(e == cudaSuccess, "wqx launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQX_LIST(WQXL)
  TORCH_CHECK(false, "wqx: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}

#define OGP_LIST OGPL(128, 1, 1, 8, 1, 0, 1, 1)
// ogp (agent_m32, Oct 29): a copy of src/og.cu (agent_o's swap-AB SS-wgmma o GEMM) with the launch mode as a runtime
// switch. og always passes a cluster-dimension attribute, even at CL = 1; agent_router4 measured (H100, mb8.py) that
// such launches ingest data shared by many CTAs ~2x slower than plain launches (CTA placement), and every og CTA reads
// all of x (256 KB at m = 128). ogp_run(..., LA): LA = 0 plain launch when CL == 1, 1 = with the attribute (as og).
// Namespace / symbols renamed (og -> ogp) so both can live in one extension.
// og (from scratch/agent_o, Oct 27): swap-AB SS-wgmma GEMM for the o projection: CTA = 64 weight rows x NT tokens over
// the whole K (no split-K), producer warp + STG-stage ring (W tile + x tile, 128B swizzle; WP=1: W pre-swizzled k-block
// tiles from prepare(), one 8 KB bulk copy per stage), bf16 epilogue via stmatrix.trans + TMA store. Needs m <= NT.
#ifndef OGP_LIST
#define OGP_LIST OGPL(128, 1, 1, 8, 1, 0, 1, 1) OGPL(128, 1, 1, 8, 0, 0, 1, 1) OGPL(128, 1, 1, 9, 1, 0, 1, 1) OGPL(256, 1, 1, 5, 1, 0, 1, 1)
#endif
// og: swap-AB SS-wgmma GEMM for the o projection (N = 8192, K = 1024): out[m, N] = x W^T, BF16 in, FP32 accumulate.
// CTA = MW x 64 weight rows (wgmma A, M = 64) x NT tokens (wgmma B) over the whole K: no split-K, no cross-CTA reduction.
// Consumer warpgroups = MW row blocks x NWG token blocks (TN = NT / NWG tokens each) x KQ k-phases (phase q takes
// k-blocks s = q mod KQ; phases 1.. add their partials into phase 0 through shared memory at the end). One producer
// warp issues a ring of STG stages (W tile + x tile, 128B swizzle; STG == KB issues everything at t = 0). W through a
// 2D tensor map (WP = 0) or prepacked per CTA in k-block order, pre-swizzled, one 8 KB bulk copy per stage (WP = 1).
// x box = ceil8(m) rows when m < NT (no TMA zero-fill path). Epilogue: stmatrix.trans into a bf16 tile [NT][64] (128B
// swizzle), one TMA store per row block (rows >= m clipped). Scalar bf16 epilogue stores made ptxas serialize the ring
// loop's wgmma (C7514): keep the epilogue in packed bf16x2 / stmatrix form. CL = 2 multicasts x halves across a CTA
// pair (exact, but slower on H100); MW = 2 (128-row CTAs) also slower. Tested configs: MW = CL = 1.
// abl (compile-time ablations): 1 all CTAs load CTA 0's W (L2-hot), 2 no wgmma, 4 no store, 8 no epilogue,
// 32 wait for store completion, 64 shuffle epilogue instead of stmatrix. Timeline stamps with -DOG_TL.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace ogp {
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
DEV void tma_2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"((uint64_t)src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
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
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DEV void mbar_arrive_remote(uint32_t bar, uint32_t rank) {
  uint32_t rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
}
DEV uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifdef OG_TL
#define TLON 1
#else
#define TLON 0
#endif
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// generated by gen_wg.py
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
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(acc));
}


template <int NT, int NWG, int KQ, int STG, int KB, int MW = 1>
struct Geo {
  static constexpr int TN = NT / NWG;                 // tokens per consumer warpgroup
  static constexpr int NCW = MW * NWG * KQ;           // consumer warpgroups
  static constexpr int THREADS = NCW * 128 + 32;      // + one producer warp
  static constexpr int WT = MW * 64 * 128;            // W tile: MW x 64 rows x 64 k
  static constexpr int XT = NT * 128;                 // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int OUT = MW * NT * 128;           // bf16 output tiles [MW][NT][64], 128B swizzle
  static constexpr int RED = (KQ - 1) * MW * NT * 64 * 4;  // fp32 partials of phases 1 .. KQ-1 (aliases the ring)
  static constexpr int A0 = RING > RED ? RING : RED;
  static constexpr bool SEP = 1024 + A0 + OUT + 2 * STG * 8 + 64 <= 232448;   // output tile after the ring
  static constexpr int OUT0 = SEP ? A0 : RED;         // else it aliases the ring after the partials
  static constexpr int BODY = SEP ? A0 + OUT : (RING > RED + OUT ? RING : RED + OUT);
  static constexpr int SMEM = 1024 + BODY + 2 * STG * 8 + 64;
  static_assert(TN % 16 == 0 && TN <= 256 && NT <= 256, "NT");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG <= KB && KB % KQ == 0, "STG");
};

template <int NT, int NWG, int KQ, int STG, int KB, int WP, int abl, int MW, int CL>
__global__ void __launch_bounds__(Geo<NT, NWG, KQ, STG, KB, MW>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
     const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes) {
  using GG = Geo<NT, NWG, KQ, STG, KB, MW>;
  constexpr int TN = GG::TN;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, r0 = cta * 64 * MW, lc = (abl & 1) ? 0 : cta, lr0 = lc * 64 * MW, ty = blockIdx.y, t0 = ty * NT;
  constexpr int PW = GG::NCW * 4;
  long long t_start = 0;
  if (TLON && dbg && tid == 0) t_start = gtime();
  if (warp == PW && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (!WP) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int s = 0; s < STG; s++) { mbar_init(s2u(&full[s]), 1); if (STG < KB) mbar_init(s2u(&empty[s]), MW * NWG * CL); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    // the first STG stages need no empty wait: issue them before the CTA barrier (with CL > 1 only the own W
    // tiles: the x halves are multicast into the partner, whose barriers must be initialised first)
    for (int s = 0; s < STG; s++) {
      const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE;
      mbar_expect_tx(bar, GG::WT + xbytes);
      if (WP) {
#pragma unroll
        for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
      } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
      if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
    }
  }
  if (CL > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp == PW && lane == 0) {
      const uint32_t rk = cta_rank();
      for (int s = 0; s < STG; s++) {
        const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE + GG::WT + rk * (xbytes / CL);
        tma_2d_mc(dst, &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
      }
    }
  } else {
    __syncthreads();
  }
  if (warp == PW) {
    if (STG < KB && lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int s = STG; s < KB; s++) {
        const int slot = s % STG;
        mbar_wait(s2u(&empty[slot]), ((s / STG) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
        mbar_expect_tx(bar, GG::WT + xbytes);
        if (WP) {
#pragma unroll
          for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
        } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
        if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
        else {
          const uint32_t rk = cta_rank();
          tma_2d_mc(dst + GG::WT + rk * (xbytes / CL), &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
        }
      }
    }
    return;
  }
  const int wg = warp >> 2, kq = wg / (NWG * MW), tq = (wg % (NWG * MW)) / MW, mw = wg % MW, ltid = tid & 127;
  float acc[TN / 2];
#pragma unroll
  for (int i = 0; i < TN / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int it = 0; it < KB / KQ; it++) {
    const int s = it * KQ + kq;
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    if (TLON && dbg && ltid == 0 && wg < 3) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 2 + wg * 16 + s % 16] = gtime();
    const uint32_t wa = sb + slot * GG::STAGE + mw * 8192, xa = sb + slot * GG::STAGE + GG::WT + tq * TN * 128;
    wg_fence();
    if (!(abl & 2)) {
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma_ss<TN>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), 1);
    }
    wg_commit();
    if (STG < KB) {
      wg_wait<1>();
      if (it > 0 && ltid == 0 && s - KQ < KB - STG) {
        const uint32_t eb = s2u(&empty[(s - KQ) % STG]);
        if (CL == 1) mbar_arrive(eb);
        else {
#pragma unroll
          for (int r = 0; r < CL; r++) mbar_arrive_remote(eb, r);
        }
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (TLON && dbg && ltid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 50 + wg] = gtime();
  if (KQ > 1) {
    named_sync(1, GG::NCW * 128);           // every warpgroup is done reading the ring
    float* red = (float*)smem;
    if (kq > 0) {
      float* p = red + ((size_t)(((kq - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
      for (int i = 0; i < TN / 2; i++) p[i * 128] = acc[i];
    }
    named_sync(1, GG::NCW * 128);
    if (kq > 0) return;
#pragma unroll
    for (int q = 1; q < KQ; q++) {
      const float* p = red + ((size_t)(((q - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
      for (int i = 0; i < TN / 2; i++) acc[i] += p[i * 128];
    }
  } else if (!GG::SEP) {
    named_sync(1, GG::NCW * 128);           // the output tile aliases the ring
  }
  // acc[4 j + c]: W row 16 w + l / 4 + 8 (c >> 1) of the tile, token tq TN + 8 j + 2 (l % 4) + (c & 1). Lanes l and l ^ 4
  // hold adjacent rows: swap one value so each lane packs two adjacent rows of one token into a bf16x2 store (scalar
  // bf16 stores of the accumulators make ptxas serialize the main loop's wgmma). Tile [NT][64], 128B swizzle.
  if (abl & 8) return;
  unsigned char* ot = smem + GG::OUT0 + mw * NT * 128;
  const int w4 = warp & 3, g = lane >> 2, odd = g & 1;
  if (abl & 64) {
#pragma unroll
  for (int j = 0; j < TN / 8; j++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float a0 = acc[4 * j + 2 * h], a1 = acc[4 * j + 2 * h + 1];      // row r, tokens t, t + 1
      const float rcv = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
      const float lo = odd ? rcv : a0, hi = odd ? a1 : rcv;                 // rows (r & ~1, r | 1)
      const int t = tq * TN + 8 * j + 2 * (lane & 3) + odd, r = 16 * w4 + (g & ~1) + 8 * h;
      uint32_t pk;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(hi), "f"(lo));
      *(uint32_t*)(ot + t * 128 + ((((r >> 3) ^ (t & 7)) << 4) | ((r & 7) << 1))) = pk;
    }
  }
  } else {
    // stmatrix .trans: matrices (rows 0-7 | 8-15 of the warp's 16 W rows) x (token blocks j, j + 1); lane l gives the
    // address of stored row (token) l & 7 of matrix l >> 3: 8 W rows = one 16 B chunk of the swizzled tile row
    const int mi = lane >> 3, rh = mi & 1, tb = mi >> 1, i8 = lane & 7;
#pragma unroll
    for (int j = 0; j < TN / 8; j += 2) {
      uint32_t p0, p1, p2, p3;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j + 0]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
      const int t = tq * TN + 8 * (j + tb) + i8;
      const uint32_t addr = s2u(ot) + t * 128 + (((2 * w4 + rh) ^ (t & 7)) << 4);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_sync(2, MW * NWG * 128);
  if (TLON && dbg && tid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 60] = gtime();
  if (tid == 0 && !(abl & 4)) {
#pragma unroll
    for (int q = 0; q < MW; q++)
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(r0 + 64 * q), "r"(t0), "r"(sb + GG::OUT0 + q * NT * 128) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    if (abl & 32) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    else asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (TLON && dbg) { dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64] = t_start; dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 1] = gtime(); }
  }
}
}  // namespace ogp

static PFN_cuTensorMapEncodeTiled_v12000 ogp_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap ogp_map(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool swz) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = ogp_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// w: BF16 [N, K] row-major (WP = 0) or packed [N / 64][KB][64 x 64 swizzled] (WP = 1); x: BF16 [m, K]; out: BF16 [m, N]
// m <= NT (one token tile); dbg: int64 [N / 64, 64] timestamps or an empty tensor
void ogp_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP,
            torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL, int64_t LA) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % (64 * MW) == 0 && K % 64 == 0 && (m <= NT || (MW > 1 && m % NT == 0)), "og: shape");
  // x box: ceil8(m) rows when m < NT (rows past the box stay stale and only feed output rows the store clips;
  // a box reaching past m makes TMA zero-fill, a slow path)
  const int xrows = m >= NT ? (int)NT : ((m + 7) / 8) * 8;
  TORCH_CHECK(CL == 1 || xrows == NT, "og: CL > 1 needs m == NT");
  CUtensorMap xmap = ogp_map(x.data_ptr(), m, K, 64, xrows / (int)CL, true);
  CUtensorMap wmap = WP ? xmap : ogp_map(w.data_ptr(), N, K, 64, 64 * (int)MW, true);
  CUtensorMap omap = ogp_map(out.data_ptr(), m, N, 64, (int)NT, true);
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define OGPL(nt, nwg, kq, stg, wp, ab, mw, cl)                                                                                  \
  if (NT == nt && NWG == nwg && KQ == kq && STG == stg && WP == wp && abl == ab && MW == mw && CL == cl && K == 1024) {                                  \
    using GG = ogp::Geo<nt, nwg, kq, stg, 16, mw>;                                                                       \
    auto kf = ogp::kern<nt, nwg, kq, stg, 16, wp, ab, mw, cl>;                                                                   \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    cudaLaunchConfig_t lc{};                                                                                        \
    lc.gridDim = dim3(N / (64 * mw), (m + nt - 1) / nt); lc.blockDim = dim3(GG::THREADS); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = (cl > 1 || LA) ? 1 : 0;                                                            \
    cudaLaunchKernelEx(&lc, kf, xmap, wmap, omap, (const __nv_bfloat16*)w.data_ptr(), dp, xrows * 128);             \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "og launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  OGP_LIST
  TORCH_CHECK(false, "ogp: no instantiation NT=", NT, " NWG=", NWG, " KQ=", KQ, " STG=", STG, " WP=", WP);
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
CPP_SRC = r"""void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);
void ogp_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL, int64_t LA);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
"""
SHAPES = [('o', 128, [('lt', (1, (66, 18, 1, 0, 0, 4, 35, 0, 2))), ('ogp', (128, 1, 1, 8, 1, 1)), ('ogp', (128, 1, 1, 8, 1, 0)), ('wqx', (4, 3, 2, 134610944)), ('wqx', (3, 3, 2, 134610944)), ('wqx', (4, 2, 2, 134610944)), ('wqx', (4, 3, 2, 142999552)), ('wqx', (4, 3, 2, 393216)), ('wqx', (8, 6, 2, 131072)), ('wqx', (6, 7, 2, 131072)), ('wqx', (4, 3, 2, 134610960))])]
TLC = []

_OUT = []
atexit.register(lambda: print("\n".join(["[M32-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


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


def wg_units(units, NWG):
    """[S, KB, 1536] -> [S / (4 NWG), KB, 4 NWG, 1536] (a warpgroup's strips interleaved per k-block)."""
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()


def pack_w_og(w):
    """og (WP=1): [N, K] bf16 -> [N / 64][K / 64][64 rows][64 k] k-block tiles in the 128B-swizzle layout (16 B chunk c of
    row r stored at chunk c ^ (r % 8)), one 8 KB bulk copy per stage. A lossless permutation of the weights."""
    N, K = w.shape
    KB = K // 64
    t = w.contiguous().view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()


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


def plan_wqx(S_strips, KB, starts, rows, cols, hb, NCW=8, UB=1):
    """Linked escape records [RG * S * NCW warps, 40] int32 for wqx (one warp = one 16-row strip over all k-blocks of its
    K rank). Words 0..31: the warp's records sorted by local k-block n:
      n | same << 8 | elem << 13 | hb << 18 | next << 26
    (same = the lane's next record is in the same group of UB k-blocks (n // UB equal); next = index of the lane's next
    record, 63 = none); words 32..39:
    each lane's first record index (byte table, 255 = none); words 40..41: 64-bit mask of local k-blocks with any
    escape in this warp (warp-uniform test in the kernel); words 42..43 padding (176 B per warp)."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    S = len(starts) - 1
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    st = torch.tensor(starts, dtype=torch.int64)
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    lane, elem = _nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S
    gid = (rg * S + ks) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wqx: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 64, "wqx: local k-block index must be < 64 (escape mask)"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    same_l = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same_l, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    samek_sorted = torch.zeros_like(pos)
    samek_sorted[:-1] = (same_l & (n[o2][1:] // UB == n[o2][:-1] // UB)).long()
    nxt = torch.full_like(pos, 63)
    samek = torch.zeros_like(pos)
    nxt[o2] = nxt_sorted
    samek[o2] = samek_sorted
    rec = n | (samek << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    km = torch.zeros(G * NCW, dtype=torch.int64)
    for g_, n_ in zip(gid.tolist(), n.tolist()):
        km[g_] |= (1 << n_)
    lo = km & 0xFFFFFFFF
    hi = (km >> 32) & 0xFFFFFFFF
    out = torch.cat([tab, fw, lo[:, None], hi[:, None], torch.zeros((G * NCW, 2), dtype=torch.int64)], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()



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


def _inputs(m, seed, outliers, dev, K):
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
    <= 1e-3), normal and outlier inputs, each replayed 3x."""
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
        x = _inputs(m, sd, outl, dev, w.shape[1])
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
    return True, f"exact, relL2 {worst:.2e}"


def _probe(weights, t_start):
    dev = weights["pooler"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("m32_probe_o2", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["wqx_run", "ogp_run", "lts_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                      extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[M32] {torch.cuda.get_device_name(dev)} compiled {time.time() - t0:.0f}s")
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
    RR, RN = (1, 3) if os.environ.get("PROBE_FAST") else (7, 41)
    cache = {}

    lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)

    def runner(layer, kind, c):
        w = weights[layer].contiguous()
        if kind == "ogp":
            NT, NWG, KQ, STG, WP, LA = c
            if WP and ("pk", layer) not in cache:
                cache[("pk", layer)] = pack_w_og(w)
            wsrc = cache[("pk", layer)] if WP else w
            return lambda x, out: ext.ogp_run(wsrc, x, out, NT, NWG, KQ, STG, WP, nodbg, 0, 1, 1, LA)
        if kind == "wqx":
            WS, XS, S, ABL = c
            if ("cn", layer) not in cache:
                cache[("cn", layer)] = compress_nat(w)
            cn = cache[("cn", layer)]
            KB = cn["KB"]
            GW = 2 if ABL & 262144 else 1
            starts = wqg_starts(KB, S, 2, 0)
            key = ("wqx", layer, tuple(starts), GW)
            if key not in cache:
                if ("wg2", layer) not in cache:
                    cache[("wg2", layer)] = wg_units(cn["units"], 2)
                cache[key] = (wqg_stream(cache[("wg2", layer)], starts, GW),
                              plan_wqx(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"]).to(dev),
                              torch.tensor(starts, dtype=torch.int64))
            ust, esc, kbs = cache[key]
            return lambda x, out: ext.wqx_run(ust, x, out, esc, KB, cn["base"], WS, XS, S, nodbg, ABL, kbs)
        if kind == "lt":
            if ("wt", layer) not in cache:
                cache[("wt", layer)] = w.t().contiguous()
            wl = cache[("wt", layer)] if c[0] & 1 else w
            cfg = torch.tensor(list(c[1]) + [32 << 20], dtype=torch.int64)
            return lambda x, out: ext.lts_run(x, wl, out, cfg, lt_ws, c[0])
        raise ValueError(kind)

    for layer, m, cands in SHAPES:
        if time.time() - t_start > 230:
            _p(f"[M32] time budget: skipping {layer} m={m}")
            continue
        w = weights[layer].contiguous()
        n, K = w.shape
        named, keep = [], []
        for kind, c in cands:
            nm = f"{kind}{c}"
            try:
                fn = runner(layer, kind, c)
                if kind == "wqx" and c[3] & 16:   # diagnostic (no K-split reduction): timed only
                    x = _inputs(m, 3, False, dev, K)
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                    fn(x, out); torch.cuda.synchronize()
                    ok, msg = True, "DIAG"
                else:
                    ok, msg = _check(fn, w, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:150]
            if not ok:
                _p(f"[M32] {layer} m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            named.append((nm, msg, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        if not named:
            continue
        gs = [g for _, _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, msg, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm, msg))
        _p(f"[M32] == {layer} m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} x {RN} [min..max])")
        for t, a, b, nm, msg in sorted(rows):
            _p(f"[M32] {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg}")
        del named, gs
    # timelines: stamps 1 first W chunk, 2 loop end (warp 0), 10 loop end (last warp), 3 after VE, 4 after the K-phase
    # hand-over, 6 cluster exchange, 9 helper staging done, 7 end
    for layer, m, c in TLC:
        if time.time() - t_start > 260:
            break
        try:
            w = weights[layer]
            n, K = w.shape
            G = (n // (64 * c[1])) * c[2]
            dbg = torch.zeros(G * 16, dtype=torch.int64, device=dev)
            f, _ = xq_runner(layer, c, dbg)
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            g = _graph(lambda: f(x, out))
            vals = []
            for _ in range(9):
                dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                a_ = dbg.view(G, 16).double()
                t0_ = a_[:, 0].min()
                vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
            v = torch.stack(vals).nanmedian(dim=0).values
            sms = len(set(int(s_) for s_ in dbg.view(G, 16)[:, 5].tolist()))
            names = {1: "first", 2: "loop", 10: "lastw", 3: "ve", 4: "kq", 6: "xchg", 9: "stg", 7: "end"}

            def st3(k):
                col = v[:, k]
                col = col[~torch.isnan(col)]
                return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
            _p(f"[M32] TL {layer} m={m} xq{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 2, 10, 3, 4, 6, 9, 7)))
            del g
        except Exception as ex:
            _p(f"[M32] TL {layer} xq{c} failed: {str(ex)[:120]}")
    _p(f"[M32] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[M32] probe failed: {str(e)[:300]}")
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
