# okc: problem=muse_bf16_proj
"""probe_m128b (agent_m128b): unpooler m=128 with wqx (src/wqx_body.cu: 128-row CTAs, 2 consumer warpgroups x 64 rows,
register-decoded 12-bit weights as the wgmma A operand, double-buffered A, K split over cluster pairs with a token-half
st.async exchange) vs the pinned cuBLASLt config and torch.mm, timed on the judge GPU. kernel_fn is plain torch;
everything else happens in prepare()."""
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
CUDA_WQX = PRE + r"""#define WQX_LIST(X) X(6, 7, 2, 0) X(7, 6, 2, 0) X(7, 6, 2, 5) X(7, 6, 2, 7) X(7, 6, 2, 10) X(7, 6, 2, 13) X(7, 6, 2, 16) X(7, 6, 2, 4096) X(8, 6, 2, 0) X(9, 5, 2, 0)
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
// 8192 IL (decode of the next group interleaved between the wgmma issues). Diagnostics: 16384 no full-barrier waits /
// probes in the loop (empty arrives kept), 32768 (with NOWAIT) early probes issued but ignored.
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
  const uint32_t* esc;           // plan_wqg(.., KQ = 1): [RT * S * 8][40]
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
};

template <int WS, int XS>
struct Geo {
  static constexpr int XR = XS * XT, WR = WS * WB;
  static constexpr int RECS = NCW * 160;                       // per consumer warp: 32 linked records + 8 first-index words
  static constexpr int RECV = 2 * HALF;                        // [2 warpgroups][8 chunks][128 threads][16 B]; also the store tiles
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 2;          // x full/empty, W full/empty, records, receive x2
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 384, RCONS = 240;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<WS, XS>;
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
  uint64_t* rbar = recbar + 1;    // [2] one per consumer warpgroup (the partner's half of its tile)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQX_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * 16 + (k)] = t_; }
  if (tid == 0) {
    WQX_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * 16 + 5] = sm_; }
  }
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const size_t wstride = (size_t)p.RT * S * WB;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB;
  uint64_t pol = 0;
  auto wload = [&](const int j) {
    const int slot = j % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB, wsrc + (size_t)j * wstride, WB, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int j) {
    const int slot = j % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, p.xtb);
    tma_2d(xring + slot * XT, &xmap, (kb0 + j) * 64, 0, bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 40), GG::RECS, s2u(recbar));
    if (!NOW) for (int j = 0; j < WS && j < KBc; j++) wload(j);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (!NOW) for (int j = 0; j < XS && j < KBc; j++) xload(j);
  }
  if (tid == 0) {
    // receive barriers: the partner's 16 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      mbar_init(s2u(&rbar[i]), 1);
      mbar_expect_tx(s2u(&rbar[i]), (S == 2 && !(ABL & 16)) ? HALF : 0);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (!NOW) {
      if (wprod) {
        for (int j = WS; j < KBc; j++) {
          mbar_wait(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
          wload(j);
        }
      } else if (xprod) {
        for (int j = XS; j < KBc; j++) {
          mbar_wait(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
          xload(j);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  // UB k-blocks per wgmma group (ABL 4096: UB = 2; KBc must then be even). Ring state is kept incrementally (slot,
  // phase) instead of j % XS arithmetic on the chain.
  constexpr int UB = (ABL & 4096) ? 2 : 1;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 160;
  uint32_t myrec = 0xFFFFFFFFu;
  uint32_t A0[UB][16], A1[UB][16];
  uint4 wr[UB][3];
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_unit = [&](uint4 (&w)[3], const uint32_t slot, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + slot * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  // decode slice s_ (16 k) of the raw unit w into Ab[4 s_ .. 4 s_ + 3]
  auto dsl = [&](uint32_t (&Ab)[16], const uint4 (&w)[3], const int s_) {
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
  };
  auto dec = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) dsl(Ab, w, s_);
  };
  auto apply = [&](uint32_t (&Ab)[16], const uint32_t rec) {   // one escape: exact high byte into its A element
    const int e = (rec >> 13) & 31;
    const uint32_t hb = (rec >> 18) & 0xFFu;
    const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
    const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
    for (int r = 0; r < 16; r++)
      if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
  };
  // patch this lane's escapes of the group starting at local k-block j0 into Ab[0 .. UB). Records
  // (scratch/agent_m128b/wqx_host.py plan_wqx(UB)): n | same << 8 | elem << 13 | hb << 18 | next << 26, same = the
  // lane's next record is in the same group; only then is the next record's LDS waited on here.
  auto patch = [&](const int j0, uint32_t (&Ab)[UB][16]) {
    if constexpr (!(ABL & 256)) {
      if ((myrec & 0xFFu) - (uint32_t)j0 < (uint32_t)UB) {
        uint32_t more;
        do {
          if constexpr (UB == 2) { if (myrec & 1u) apply(Ab[1], myrec); else apply(Ab[0], myrec); }
          else apply(Ab[0], myrec);
          more = (myrec >> 8) & 1u;
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
    }
  };
  constexpr bool NF = ABL & 16384;                            // diagnostic: no full waits / probes (arrives kept)
  constexpr bool EP = (!(ABL & 2048) && !NOW && !NF) || ((ABL & 32768) && NOW);
  Ring xc = {0, 0};          // x slot / phase of the current group's first k-block
  Ring xr = {0, 0};          // next x slot to release
  Ring wrl = {0, 0};         // next W slot to release
  Ring wl = {0, 0};          // next W slot to load (LDS)
  uint32_t xok = 0, wok = 0; // early probes: x of the next group, W of the group after
  // IL (ABL 8192): wait_group 0 right after the group's first wgmma (group j0 - UB retires before that wgmma can start
  // anyway), then decode the next group's slices between the remaining wgmma issues (a warp blocks on each issue until
  // its previous wgmma starts: the decode rides in that shadow)
  constexpr bool IL = ABL & 8192;
  auto issue_group = [&](uint32_t (&Ac)[UB][16], uint32_t (&An)[UB][16]) {
    Ring x = xc;
#pragma unroll
    for (int u = 0; u < UB; u++) {
      const uint64_t d0 = make_desc(xring + x.s * XT);
#pragma unroll
      for (int s_ = 0; s_ < 4; s_++) {
        if constexpr (!(ABL & 1)) wgmma128(acc, Ac[u] + 4 * s_, d0 + 2 * s_);
        else asm volatile("" :: "r"(Ac[u][4 * s_]), "r"(Ac[u][4 * s_ + 1]), "r"(Ac[u][4 * s_ + 2]), "r"(Ac[u][4 * s_ + 3]));
        if constexpr (IL) {
          if (u == 0 && s_ == 0) wg_wait<0>();
          dsl(An[u], wr[u], s_);
        }
      }
      adv(x, XS);
    }
  };
  // one group (k-blocks j0 .. j0 + UB - 1) on Ac; then decode the next group (raw units in wr) into An, patch it,
  // release its W slots and load the raw units of the group after
  auto step = [&](const int j0, uint32_t (&Ac)[UB][16], uint32_t (&An)[UB][16]) {
    if (!NOW && !NF && !xok) {
      Ring x = xc;
#pragma unroll
      for (int u = 0; u < UB; u++) { mbar_wait(s2u(&xfull[x.s]), x.ph); adv(x, XS); }
    }
    wg_fence();
    if constexpr (EP) {
      Ring x = xc;
#pragma unroll
      for (int u = 0; u < UB; u++) adv(x, XS);
      Ring w = wl;
      uint32_t a = 1, c = 1;
#pragma unroll
      for (int u = 0; u < UB; u++) {
        a &= mbar_test(s2u(&xfull[x.s]), x.ph); adv(x, XS);
        c &= mbar_test(s2u(&wfull[w.s]), w.ph); adv(w, WS);
      }
      xok = a; wok = c;
      if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
    }
    issue_group(Ac, An);
    wg_commit();
    if constexpr (!IL) wg_wait<1>();                                       // group j0 - UB retired (An free)
#pragma unroll
    for (int u = 0; u < UB; u++) adv(xc, XS);
    if (j0 > 0) {
#pragma unroll
      for (int u = 0; u < UB; u++) {
        if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
        adv(xr, XS);
      }
    }
    if constexpr (!IL) {
#pragma unroll
      for (int u = 0; u < UB; u++) dec(An[u], wr[u]);
    }
    if (j0 + UB < KBc) {
      patch(j0 + UB, An);
      if constexpr (!NOW) __syncwarp();
#pragma unroll
      for (int u = 0; u < UB; u++) {
        if (!NOW && lane == 0) mbar_arrive(s2u(&wempty[wrl.s]));
        adv(wrl, WS);
      }
      if (j0 + 2 * UB < KBc) {
        if (!NOW && !NF && !(EP && wok)) {
          Ring w = wl;
#pragma unroll
          for (int u = 0; u < UB; u++) { mbar_wait(s2u(&wfull[w.s]), w.ph); adv(w, WS); }
        }
#pragma unroll
        for (int u = 0; u < UB; u++) { lds_unit(wr[u], wl.s, j0 + 2 * UB + u); adv(wl, WS); }
      }
    }
  };
  if (KBc > 0) {
    // prologue: group 0 decoded into A0, group 1's raw units loaded
#pragma unroll
    for (int u = 0; u < UB; u++) {
      if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_unit(wr[u], wl.s, u);
      adv(wl, WS);
    }
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
#pragma unroll
    for (int u = 0; u < UB; u++) dec(A0[u], wr[u]);
    patch(0, A0);
    if constexpr (!NOW) __syncwarp();
#pragma unroll
    for (int u = 0; u < UB; u++) {
      if (!NOW && lane == 0) mbar_arrive(s2u(&wempty[wrl.s]));
      adv(wrl, WS);
    }
    if (UB < KBc) {
#pragma unroll
      for (int u = 0; u < UB; u++) {
        if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
        lds_unit(wr[u], wl.s, UB + u);
        adv(wl, WS);
      }
    }
  }
  if (tid == 0) WQX_TS(1)
  // two groups per iteration, unconditionally (KBc % (2 UB) == 0, checked on the host): a conditional second step made
  // NVVM carry the accumulators across the back-edge as integer registers (mov.b32 %f, %r after the fence), which
  // ptxas answers by serializing every wgmma (C7514)
#pragma unroll 1
  for (int j0 = 0; j0 < KBc; j0 += 2 * UB) {
    step(j0, A0, A1);
    step(j0 + UB, A1, A0);
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQX_TS(2)
  if (tid == 128) WQX_TS(7)
  // ---------------- epilogue ----------------
  const uint32_t myrecv = recv + (uint32_t)(h * HALF);
  auto store_half = [&](const int hf, const uint32_t tile) {
    // BF16 (one rounding of the FP32 sum) into a [64 tokens][64 rows] 128B-swizzled tile, then one TMA store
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
      const uint32_t row = tile + (uint32_t)(tk * 128);
      const uint32_t a0 = row + (uint32_t)((((rp >> 2) ^ (tk & 7)) << 4) + ((rp & 3) << 2));
      const uint32_t a1 = row + (uint32_t)(((((rp + 4) >> 2) ^ (tk & 7)) << 4) + (((rp + 4) & 3) << 2));
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(a0), "r"(*(const uint32_t*)&lo) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1), "r"(*(const uint32_t*)&hi) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    if (t == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  };
  if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[h]), c ^ 1u);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[32 + 4 * k], acc[33 + 4 * k], acc[34 + 4 * k], acc[35 + 4 * k], bar);
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], bar);
      }
      if (tid == 0) WQX_TS(3)
      mbar_wait_cl(s2u(&rbar[h]), 0);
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
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread of the warpgroup read its slots
    }
    if (c == 0) store_half(0, myrecv); else store_half(1, myrecv);
  } else {
    store_half(0, myrecv);
    store_half(1, myrecv + 8192);
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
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
  TORCH_CHECK(S == 1 || S == 2, "wqx: S = 1 or 2");
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqx: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqx: kbs must span [0, KB]");
  const int UBh = (abl & 4096) ? 2 : 1;
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 2 * UBh && (p.kb[r + 1] - p.kb[r]) % (2 * UBh) == 0,
                                          "wqx: each rank needs a multiple of 2 UB k-blocks");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap;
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
    using GG = wqx::Geo<ws, xs>;                                                                                      \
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
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wqx launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQX_LIST(WQXL)
  TORCH_CHECK(false, "wqx: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}
"""
CUDA_LTS = PRE + r"""// cuBLASLt with explicitly configured algorithms: out[m, n] = x[m, k] @ W^T, BF16 in, FP32 accumulate, BF16 out.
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
CPP_WQX = r"""void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);
"""
CPP_LTS = r"""int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
"""
CANDS = [('wqx', (7, 6, 2, 0)), ('wqx', (7, 6, 2, 4096)), ('wqx', (9, 5, 2, 0)), ('wqx', (6, 7, 2, 0)), ('wqx', (8, 6, 2, 0)), ('wqx', (7, 6, 2, 10)), ('wqx', (7, 6, 2, 5)), ('wqx', (7, 6, 2, 16)), ('wqx', (7, 6, 2, 7)), ('wqx', (7, 6, 2, 13)), ('lt', (3, (66, 18, 1, 0, 0, 4, 35, 0, 5))), ('mm', ())]
DIAG = 49535
TLC = [(7, 6, 2, 0), (7, 6, 2, 10), (9, 5, 2, 0)]
NEAR_M = [100]

_OUT = []
atexit.register(lambda: print("\n".join(["[MB-END]"] + _OUT), flush=True))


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


def wg_units(units, NWG):
    """[S, KB, 1536] -> [S / (4 NWG), KB, 4 NWG, 1536] (a warpgroup's strips interleaved per k-block)."""
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()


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
    each lane's first record index (byte table, 255 = none)."""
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
    assert gid.numel() == 0 or int(n.max()) < 255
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
    out = torch.cat([tab, fw], dim=1)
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
    return True, f"exact probes, relL2 {worst:.2e}"


def _probe(weights, t_start):
    dev = weights["unpooler"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("wqx_probe_m128b_v1", cpp_sources=CPP_WQX, cuda_sources=CUDA_WQX, functions=["wqx_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                      extra_ldflags=["-lcuda"], verbose=False)
    t1 = time.time()
    bx = load_inline("wqx_probe_lts_v1", cpp_sources=CPP_LTS, cuda_sources=CUDA_LTS, functions=["lts_run"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                     extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[MB] {torch.cuda.get_device_name(dev)} compiled wqx {t1 - t0:.0f}s lts {time.time() - t1:.0f}s")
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
    layer = "unpooler"
    w = weights[layer].contiguous()
    n, K = w.shape
    cn = compress_nat(w)
    KB = cn["KB"]
    cache = {}

    def wqx_runner(c, dbg=None):
        WS, XS, S, ABL = c
        UB = 2 if ABL & 4096 else 1
        starts = wqg_starts(KB, S, 2, 0)
        key = ("wqx", tuple(starts), UB)
        if key not in cache:
            if "wg2" not in cache:
                cache["wg2"] = wg_units(cn["units"], 2)
            cache[key] = (wqg_stream(cache["wg2"], starts, 1), plan_wqx(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"], UB=UB).to(dev),
                          torch.tensor(starts, dtype=torch.int64))
        ust, esc, kbs = cache[key]
        d = nodbg if dbg is None else dbg
        return lambda x, out: ext.wqx_run(ust, x, out, esc, KB, cn["base"], WS, XS, S, d, ABL, kbs)

    def runner(kind, c):
        if kind == "wqx":
            return wqx_runner(c)
        if kind == "mm":
            return lambda x, out: torch.mm(x, w.t(), out=out)
        if kind == "lt":
            if "wt" not in cache:
                cache["wt"] = w.t().contiguous()
            wl = cache["wt"] if c[0] & 1 else w
            cfg = torch.tensor(list(c[1]) + [32 << 20], dtype=torch.int64)
            return lambda x, out: bx.lts_run(x, wl, out, cfg, lt_ws, c[0])
        raise ValueError(kind)

    named = []
    for kind, c in CANDS:
        diag = kind == "wqx" and (c[3] & DIAG) != 0
        nm = f"{kind}{c}" + (" DIAG" if diag else "")
        try:
            fn = runner(kind, c)
            if kind == "wqx" and not diag:
                ok, msg = _check(fn, w, 128, dev)
            else:
                x = _inputs(128, 3, False, dev, K)
                out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
                fn(x, out); torch.cuda.synchronize()
                if diag:
                    ok, msg = True, ""
                else:
                    ref = x.double() @ w.double().t()
                    e = float((out.double() - ref).norm() / ref.norm())
                    ok, msg = e < 1e-2, f"relL2 {e:.1e}"
        except Exception as ex:
            ok, msg = False, str(ex)[:150]
        if not ok:
            _p(f"[MB] {layer} {nm} FAIL {msg}")
            continue
        x = _inputs(128, 3, False, dev, K)
        out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
        keep.extend([x, out])
        named.append((nm, msg, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
    gs = [g for _, _, g in named] + [gfix]
    tg(gs, 5)
    res = [tg(gs, RN) for _ in range(RR)]
    tf = statistics.median(r[-1] for r in res)
    rows = []
    for i, (nm, msg, _) in enumerate(named):
        v = [r[i] - r[-1] for r in res]
        rows.append((statistics.median(v), min(v), max(v), nm, msg))
    _p(f"[MB] == {layer} m=128 (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} reps [min..max])")
    for t, a, b, nm, msg in sorted(rows):
        _p(f"[MB] {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg}")
    del named, gs
    # timelines (globaltimer per CTA; us from the first CTA start): min/median/max over CTAs, median of 9 replays
    for c in TLC:
        try:
            G = (n // 128) * c[2]
            dbg = torch.zeros(G * 16, dtype=torch.int64, device=dev)
            f = wqx_runner(c, dbg)
            x = _inputs(128, 3, False, dev, K)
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
            names = {1: "first", 2: "loop", 7: "wg1", 3: "sent", 4: "recvd", 6: "end"}

            def st3(k):
                col = v[:, k]
                col = col[~torch.isnan(col)]
                return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
            _p(f"[MB] TL wqx{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 2, 7, 3, 4, 6)))
            del g
        except Exception as ex:
            _p(f"[MB] TL wqx{c} failed: {str(ex)[:120]}")
    # off-bucket m (wqx handles m <= 128: tokens past m are clipped by the TMA store)
    for m in NEAR_M:
        if time.time() - t_start > 260:
            break
        nn = []
        for kind, c in CANDS:
            if kind != "wqx" or (c[3] & DIAG) != 0:
                continue
            fn = wqx_runner(c)
            try:
                ok, msg = _check(fn, w, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:100]
            if not ok:
                _p(f"[MB] near m={m} wqx{c} FAIL {msg}")
            elif c == (7, 6, 2, 0):
                x = _inputs(m, 3, False, dev, K)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                keep.extend([x, out])
                nn.append((f"wqx{c}", _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        x = _inputs(m, 3, False, dev, K)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        keep.extend([x, out])
        nn.append(("mm", _graph(lambda x=x, out=out: torch.mm(x, w.t(), out=out))))
        gs = [g for _, g in nn] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(3)]
        _p(f"[MB] near {layer} m={m} (all exact wqx configs pass unless listed): " +
           " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(nn)))
        del nn, gs
    _p(f"[MB] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["choice"] = "probe_m128b: plain torch kernel_fn"
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[MB] probe failed: {str(e)[:300]}")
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
