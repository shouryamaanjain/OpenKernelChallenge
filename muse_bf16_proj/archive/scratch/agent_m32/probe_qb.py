# okc: problem=muse_bf16_proj
"""probe_qb (agent_m32): qkv m = 1 / 8 / 16 with qb3 (src/m32qb3.cu: 132 CTAs, CTA c = main strip c + 1/11 of one of the
12 extra strips, streamed by a helper warp and published early as tagged FP32 LL words; one combiner CTA per extra strip
sums the pieces) vs the v102 rd picks (144 CTAs: 12 SMs run two), timed on the judge GPU. kernel_fn is plain torch;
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
CUDA_SRC = PRE + r"""#define QB3_LIST(X) X(1, 2, 1, 8, 24) X(1, 2, 1, 8, 25) X(1, 2, 1, 8, 56) X(1, 2, 1, 8, 57) X(1, 2, 2, 8, 24) X(1, 2, 2, 8, 56) X(2, 2, 1, 8, 24) X(2, 2, 1, 8, 25) X(2, 2, 2, 8, 56)
// qb3 (agent_m32, Oct 29): qkv small-m GEMV / skinny GEMM (m <= 16) on rd's 12-bit perm units (compress_bf16, d9 code
// layout), balanced over exactly G CTAs (132 on the H200 / H100 SXM). The qkv matrix has NS = 144 16-row strips: CTA c
// computes main strip c over all KB k-blocks, plus piece p = c % P of extra strip e = G + c / P (P = G / (NS - G) = 11
// pieces of k-blocks [p KB / P, (p + 1) KB / P)). The 144-CTA rd layout puts two CTAs on 12 SMs (they end ~0.6-0.9 us
// late on the H200); here every SM gets the same work (KB + KB / P units).
// v3 (from v2 = src/m32qb.cu, after H100 timelines: mid-stream round trips cost ~3 us, so every dependent step before
// the publish / combine showed up at the end):
// - 16 main warps stream through per-warp cp.async rings (CP = 2 or 3 units in flight, fully unrolled over the NU = KU + 1
//   units: every ring slot / x slot index static); warp w < np first computes one extra unit (k-block kp0 + w of strip
//   e), deposits the RAW partial (no escape correction: no record / x round trip before the publish) and arrives on xbar.
// - helper warp 16: at t = 0 bulk-copies the CTA's main-strip records into shared memory (read by the main warps after
//   their loop: no record load on any main warp's scoreboard); sums the np raw partials and publishes them as 8-byte LL
//   words (FP32 value, tag 1). In the combiner CTA of strip e (piece P - 1) it polls the other P - 1 pieces by bulk
//   copies, sums them, resets their tags (0 = consumed, for the next call), then applies ALL escape corrections of strip
//   e by the VE mma with C = the combined raw sum (its records and x values were loaded while the pieces were awaited):
//   the same arithmetic as rd's VE (the correction lands on the accumulator that holds v x), so probe rows stay exact.
// - main-strip escapes: VE after the loop (as rd).
// FP32 everywhere until the final bf16 store; no BF16 partial sums.
#include <cuda_bf16.h>
#include <stdint.h>

namespace qb3 {
#define DEV __device__ __forceinline__
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
// never taken; ends the basic block so the loads above issue where written (as rd)
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}
// (w, -v) as bf16x2 for an escape with true high byte hb and low byte lb (v = its offset-0 decode: sign | base, lb)
DEV uint32_t ve_pair(uint32_t hb, uint32_t lb, uint32_t b7v) {
  const uint32_t w_ = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
  return w_ | (nv << 16);
}

constexpr int NW = 16;                               // main warps
// dynamic shared memory: red [NW][MT][32] f4 | xp [NW][MT][32] f4 | xt [MT][32] f4 | recs [NW][16] u32 | rings
// [NW][CP][1536] | cpart [NB][P][MT][32][4] u64 (NB = 2 with option 8) | 5 mbarriers + progress word (64 B) | option 16:
// the helper's extra units [16][1536] and their x fragments [16][MT][32 lanes][32 B]
__host__ __device__ constexpr int smem_bytes(int MT, int CP, int P, int ABL) {
  return (2 * NW * MT + MT) * 32 * 16 + NW * 16 * 4 + NW * CP * 1536 + ((ABL & 8) ? 2 : 1) * P * MT * 32 * 4 * 8 + 64 +
         ((ABL & 16) ? 16 * (1536 + MT * 1024) + 128 : 0);
}
DEV bool mbar_test(uint32_t bar, uint32_t phase) {
  uint32_t r;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r != 0;
}

// ABL bits: diagnostics (inexact) 1 no extra publish / combine (pieces computed and folded into the main sums), 2 no
// extra units (main only); options (exact) 4 XF: the prologue's x fragments are loaded before the W cp.async burst (else
// they queue behind it and unit 0 / the publish wait ~3 us), 8 staggered polling: two piece buffers, a second round
// issued ~0.75 us after the first instead of a full round trip later, 16 HX: the helper warp streams the CTA's np extra
// units itself (all issued at t = 0 into its own shared-memory slots, x zero-filled past m), so the 16 main warps run
// exactly KU balanced units each (rd's loop) instead of 12 warps with KU + 1 and 4 with KU (32 RG, with 16: their W
// straight into registers, two units in flight, as rd's m = 8 pick, instead of the cp.async ring). With HX each producer also
// corrects its own piece's escapes before publishing (records inline in its step-0 slot 15, x from the fragments it
// staged; VE mma with C = the raw piece sum), so the combiner reads no records / x and applies no corrections
template <int MT, int CP, int XS, int KU, int ABL>
__global__ void __launch_bounds__((NW + 1) * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
     const uint32_t* __restrict__ esc, const uint32_t* __restrict__ escx, unsigned long long* __restrict__ ll,
     long long* __restrict__ dbg, int m, int N, int K, int KB, uint32_t base4, int P, int pu) {
  constexpr int NU = KU + 1;                         // units per warp: the extra slot + KU main units
  static_assert(CP >= 2 && CP <= 4 && XS >= 1 && XS <= 3, "CP 2..4, XS 1..3");
  extern __shared__ __align__(16) float4 sm4[];
  float4* red = sm4;
  float4* xp = red + NW * MT * 32;
  float4* xt = xp + NW * MT * 32;
  uint32_t* recs = (uint32_t*)(xt + MT * 32);
  const uint32_t ring0 = s2u(recs + NW * 16);
  unsigned long long* cpart = (unsigned long long*)((char*)(recs + NW * 16) + NW * CP * 1536);
  constexpr int NB = (ABL & 8) ? 2 : 1;              // piece buffers
  const uint32_t bars0 = s2u(cpart) + NB * P * MT * 32 * 4 * 8;
  const uint32_t xbar = bars0, cbar = bars0 + 8, cbar_cp = bars0 + 16, rbar = bars0 + 24, cbar_cp2 = bars0 + 32;
  const uint32_t prog = bars0 + 40;                  // main warp 0's last finished unit (combiner: when to start polling)
  const int c = blockIdx.x, G = gridDim.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int e = G + c / P, p = c % P;
  const int kp0 = (p * KB) / P, np = (ABL & 2) ? 0 : ((p + 1) * KB) / P - kp0;
  const bool comb = !(ABL & 3) && p == P - 1;
  const uint32_t b7v = base4 & 0x7Fu;
  // HX: the helper's extra units and their x fragments (3 cp.async groups), issued before the CTA's first barrier so they
  // enter the memory queues ahead of the main warps' bursts (the publish and the combine depend on them)
  const uint32_t hr = bars0 + 64, hxs = hr + 16 * 1536, hrec = hxs + 16 * MT * 1024;
  if constexpr ((ABL & 16) && !(ABL & 2)) {
    if (warp == NW) {
      const uint8_t* wsrc = w + (size_t)c * NW * 1536 + lane * 16;
#pragma unroll
      for (int grp = 0; grp < 3; grp++) {
        for (int u = 6 * grp; u < 6 * grp + 6 && u < np; u++) {
          const uint32_t d = hr + u * 1536 + lane * 16;
          const uint8_t* q = wsrc + (size_t)u * 1536;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(q) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(q + 512) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(q + 1024) : "memory");
#pragma unroll
          for (int i = 0; i < MT; i++) {
            const int t = 8 * i + g;
            const __nv_bfloat16* xq = x + (size_t)min(t, m - 1) * K + (size_t)(kp0 + u) * 64 + cc * 16;
            const uint32_t dx = hxs + ((u * MT + i) * 32 + lane) * 32, sz = t < m ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dx), "l"(xq), "r"(sz) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dx + 16), "l"(xq + 8), "r"(sz) : "memory");
          }
        }
        // the piece's escape records (32 words) ride in slot 15 of this CTA's step-0 area: same DRAM rows as the units
        if (grp == 0 && lane < 8) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(hrec + lane * 16), "l"(wsrc - lane * 16 + 15 * 1536 + lane * 16) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    }
  }
  if (threadIdx.x == 0) {
    mbar_init(xbar, np > 0 ? np : 1);
    mbar_init(cbar, 1);
    mbar_init(cbar_cp, 1);
    mbar_init(rbar, 1);
    mbar_init(cbar_cp2, 1);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(prog), "r"(-1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (dbg) { dbg[c * 16 + 0] = gtime(); uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); dbg[c * 16 + 5] = sm_; }
  }
  __syncthreads();
  if (warp == NW) {
    // ---------------------------------------------------------------- helper warp
    if (lane == 0) {   // the main warps' VE records (read after their loops): one 1 KB bulk copy, own mbarrier
      mbar_expect_tx(rbar, NW * 16 * 4);
      bulk_g2s(s2u(recs), esc + (size_t)c * NW * 16, NW * 16 * 4, rbar);
    }
    if ((ABL & 2) || ((ABL & 1) && !(ABL & 16))) return;
    // combiner: strip e's escape records (lane j: record j; word 0 row | k << 4, word 1 hb | lb << 8), issued now
    uint32_t rw0[2] = {0xFFFFFFFFu, 0xFFFFFFFFu}, rw1[2] = {0u, 0u};   // bank b: records 32 b + lane (at most 64)
    if (comb && !(ABL & 16)) {
#pragma unroll
      for (int bk = 0; bk < 2; bk++) {
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(rw0[bk]) : "l"(escx + (size_t)(e - G) * 128 + 32 * bk + lane));
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(rw1[bk]) : "l"(escx + (size_t)(e - G) * 128 + 64 + 32 * bk + lane));
      }
    }
    float s[MT][4];
    if constexpr (ABL & 16) {
      // HX: this CTA's np extra units (k-blocks kp0 .. of strip e, stream step 0 at [c][u]) and their x fragments, all
      // issued now in 3 cp.async groups (each lane copies exactly what it reads back: no warp sync); x rows past m are
      // zero-filled (no duplicate-address copies); two accumulator sets break the mma dependency chain
      // (the copies were issued before the CTA's first barrier, ahead of the main warps' bursts)
      float s1[MT][4];
#pragma unroll
      for (int i = 0; i < MT; i++) { s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f; s1[i][0] = s1[i][1] = s1[i][2] = s1[i][3] = 0.f; }
      auto hunit = [&](int u, float (&a_)[MT][4]) {
        const uint32_t sa = hr + u * 1536 + lane * 16;
        uint4 u0, u1, u2;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u0.x), "=r"(u0.y), "=r"(u0.z), "=r"(u0.w) : "r"(sa) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u1.x), "=r"(u1.y), "=r"(u1.z), "=r"(u1.w) : "r"(sa + 512) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u2.x), "=r"(u2.y), "=r"(u2.z), "=r"(u2.w) : "r"(sa + 1024) : "memory");
        uint32_t a[16];
        const uint32_t lg[4] = {u0.x, u0.y, u0.z, u0.w}, lg8[4] = {u1.x, u1.y, u1.z, u1.w}, cw[4] = {u2.x, u2.y, u2.z, u2.w};
#pragma unroll
        for (int st = 0; st < 4; st++) {
          const uint32_t hg = (cw[st] & 0x87878787u) + base4;
          const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
          a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
          a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
          a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
          a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
        }
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint32_t sx = hxs + ((u * MT + i) * 32 + lane) * 32;
          uint4 q0, q1;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(sx) : "memory");
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(sx + 16) : "memory");
          mma16816(a_[i], a + 0, q0.x, q0.y);
          mma16816(a_[i], a + 4, q0.z, q0.w);
          mma16816(a_[i], a + 8, q1.x, q1.y);
          mma16816(a_[i], a + 12, q1.z, q1.w);
        }
      };
#pragma unroll
      for (int grp = 0; grp < 3; grp++) {
        if (grp == 0) asm volatile("cp.async.wait_group 2;" ::: "memory");
        else if (grp == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        for (int u = 6 * grp; u < 6 * grp + 6 && u < np; u += 2) {
          hunit(u, s);
          if (u + 1 < 6 * grp + 6 && u + 1 < np) hunit(u + 1, s1);
        }
      }
#pragma unroll
      for (int i = 0; i < MT; i++) { s[i][0] += s1[i][0]; s[i][1] += s1[i][1]; s[i][2] += s1[i][2]; s[i][3] += s1[i][3]; }
      // this piece's escape corrections (VE mma, C = the raw piece sum): records in lanes 0 .. ne - 1 (at most 32), k
      // within the piece; x[t][k] from the staged fragment of unit k / 64 (lane g 4 + (k % 64) / 16, element k % 16)
      {
        uint32_t vr;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(vr) : "r"(hrec + lane * 4) : "memory");
        const int ne = __popc(__ballot_sync(0xffffffffu, vr != 0xFFFFFFFFu));
        for (int j0 = 0; j0 < ne; j0 += 8) {
          const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
          const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
          const uint32_t pa = ve_pair((ra >> 14) & 0xFFu, (ra >> 22) & 0xFFu, b7v), pb = ve_pair((rb >> 14) & 0xFFu, (rb >> 22) & 0xFFu, b7v);
          uint32_t A[4];
          A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
          A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
          A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
          A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
          const uint32_t ka = (ra >> 4) & 1023u, kb_ = (rb >> 4) & 1023u;
#pragma unroll
          for (int i = 0; i < MT; i++) {
            unsigned short xa = 0, xb = 0;
            if (va) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xa) : "r"(hxs + (((ka >> 6) * MT + i) * 32 + g * 4 + ((ka >> 4) & 3u)) * 32 + (ka & 15u) * 2) : "memory");
            if (vb) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(hxs + (((kb_ >> 6) * MT + i) * 32 + g * 4 + ((kb_ >> 4) & 3u)) * 32 + (kb_ & 15u) * 2) : "memory");
            mma16816(s[i], A, (uint32_t)xa | ((uint32_t)xa << 16), (uint32_t)xb | ((uint32_t)xb << 16));
          }
        }
      }
      if constexpr (ABL & 1) {   // diagnostic: computed, not published (kept live through shared memory)
#pragma unroll
        for (int i = 0; i < MT; i++) xt[i * 32 + lane] = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
        return;
      }
    } else {
      mbar_wait(xbar, 0);
#pragma unroll
      for (int i = 0; i < MT; i++) {
        s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
        for (int q = 0; q < np; q++) { const float4 u = xp[(q * MT + i) * 32 + lane]; s[i][0] += u.x; s[i][1] += u.y; s[i][2] += u.z; s[i][3] += u.w; }
      }
    }
    if (dbg && lane == 0) dbg[c * 16 + 4] = gtime();
    if (!comb) {
      unsigned long long* d0 = ll + ((size_t)((e - G) * P + p) * MT * 32) * 4;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        unsigned long long* d = d0 + (i * 32 + lane) * 4;
        const unsigned long long w0 = (1ull << 32) | __float_as_uint(s[i][0]), w1 = (1ull << 32) | __float_as_uint(s[i][1]);
        const unsigned long long w2 = (1ull << 32) | __float_as_uint(s[i][2]), w3 = (1ull << 32) | __float_as_uint(s[i][3]);
        asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(d), "l"(w0), "l"(w1) : "memory");
        asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(d + 2), "l"(w2), "l"(w3) : "memory");
      }
      if (dbg && lane == 0) dbg[c * 16 + 6] = gtime();
      return;
    }
    // combiner: the other P - 1 pieces by bulk copies (all in flight); check the tags in shared memory; re-copy only the
    // pieces not yet published
    const unsigned long long* base_ll = ll + ((size_t)((e - G) * P) * MT * 32) * 4;
    constexpr int PB = MT * 32 * 4 * 8;              // bytes per piece
    const uint32_t all = (1u << (P - 1)) - 1u;       // pieces 0 .. P - 2 (this CTA is piece P - 1)
    uint32_t need = all;
    auto issue_round = [&](int b, uint32_t pcs) {    // bulk copies of pieces pcs into buffer b (all in flight)
      if (lane == 0) {
        const uint32_t bar = b ? cbar_cp2 : cbar_cp;
        mbar_expect_tx(bar, (uint32_t)(__popc(pcs) * PB));
        for (int q = 0; q < P - 1; q++)
          if (pcs & (1u << q)) bulk_g2s(s2u(cpart + ((size_t)b * P + q) * MT * 128), base_ll + (size_t)q * MT * 128, PB, bar);
      }
    };
    auto tags_ok = [&](int b, int q) {               // warp-uniform: every word of piece q in buffer b carries tag 1
      bool ok = true;
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) ok = ok && ((cpart[(((size_t)b * P + q) * MT + i) * 128 + lane * 4 + k] >> 32) == 1ull);
      return !__any_sync(0xffffffffu, !ok);
    };
    // the x values of strip e's escape corrections (the records arrived long ago; consumed after the combine)
    int neb[2] = {0, 0};                             // HX: the pieces arrive corrected (no records here)
    uint32_t xpv[2][4][MT];                          // bank, group j0 = 8 G4: x[t][k(j0 + cc)] | x[t][k(j0 + cc + 4)] << 16
#pragma unroll
    for (int bk = 0; bk < 2; bk++) {
      if constexpr (!(ABL & 16)) neb[bk] = __popc(__ballot_sync(0xffffffffu, rw0[bk] != 0xFFFFFFFFu));
#pragma unroll
      for (int G4 = 0; G4 < 4; G4++) {
        const int j0 = 8 * G4;
        const uint32_t ra = __shfl_sync(0xffffffffu, rw0[bk], (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, rw0[bk], (j0 + cc + 4) & 31);
        const bool va = j0 + cc < neb[bk], vb = j0 + cc + 4 < neb[bk];
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const int t = 8 * i + g;
          unsigned short xa = 0, xb = 0;
          if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(x + (size_t)t * K + ((ra >> 4) & 8191u)));
          if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(x + (size_t)t * K + ((rb >> 4) & 8191u)));
          xpv[bk][G4][i] = (uint32_t)xa | ((uint32_t)xb << 16);
        }
      }
    }
    if (dbg && lane == 0) dbg[c * 16 + 8] = gtime();
    // first round once main warp 0 has finished unit pu (pieces published by then, its round trip done before the
    // loop ends: adapts to the GPU's speed); pu <= 0: right away
    if (pu > 0) {
      for (int it = 0; it < (1 << 22); it++) {
        int pr;
        asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(pr) : "r"(prog) : "memory");
        if (__shfl_sync(0xffffffffu, pr, 0) >= pu) break;
        __nanosleep(100);
      }
    }
    issue_round(0, need);
    if (dbg && lane == 0) dbg[c * 16 + 9] = gtime();
    long long tl = clock64();
    uint32_t accb = 0;                               // bit q: piece q was accepted from buffer 1 (else 0)
    int spins = 0, rounds = 1;                       // bounded (~1 s): give up (wrong output) rather than hang the GPU
    uint32_t infl[2] = {need, 0u}, ph[2] = {0u, 0u};   // pieces requested by the round in flight in buffer b
    if constexpr (ABL & 8) {
      // a piece accepted from buffer b is never requested again, so no later round overwrites its slot: the sum below
      // may run while the other buffer's round is still in flight
      while (need && spins++ < (1 << 22)) {
#pragma unroll
        for (int b = 0; b < 2; b++) {
          if (infl[b] && mbar_test(b ? cbar_cp2 : cbar_cp, ph[b])) {
            ph[b] ^= 1u;
            uint32_t ok = 0;
            for (int q = 0; q < P - 1; q++)
              if ((infl[b] & need & (1u << q)) && tags_ok(b, q)) ok |= 1u << q;
            need &= ~ok;
            if (b) accb |= ok;
            infl[b] = 0u;
          }
        }
        if (!need) break;
        // a free buffer gets a new round right away when nothing is in flight, else ~0.75 us after the last issue
        const bool late = __shfl_sync(0xffffffffu, (int)(clock64() - tl > 1300), 0) != 0;
#pragma unroll
        for (int b = 0; b < 2; b++) {
          if (!infl[b] && (!(infl[0] | infl[1]) || late)) {
            issue_round(b, need); infl[b] = need; tl = clock64(); rounds++;
            break;
          }
        }
      }
    } else {
      for (;;) {
        mbar_wait(cbar_cp, ph[0]);
        ph[0] ^= 1u;
        uint32_t miss = 0;
        for (int q = 0; q < P - 1; q++)
          if ((need & (1u << q)) && !tags_ok(0, q)) miss |= 1u << q;
        need = miss;
        if (!need || ++spins > (1 << 20)) break;
        __nanosleep(128);
        issue_round(0, need); rounds++;
      }
      infl[0] = 0u;
    }
    if (dbg && lane == 0) dbg[c * 16 + 10] = gtime();
    for (int q = 0; q < P - 1; q++) {
      const int b = (accb >> q) & 1;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const unsigned long long* sp = cpart + (((size_t)b * P + q) * MT + i) * 128 + lane * 4;
        s[i][0] += __uint_as_float((uint32_t)sp[0]); s[i][1] += __uint_as_float((uint32_t)sp[1]);
        s[i][2] += __uint_as_float((uint32_t)sp[2]); s[i][3] += __uint_as_float((uint32_t)sp[3]);
        unsigned long long* d = (unsigned long long*)base_ll + ((size_t)q * MT + i) * 128 + lane * 4;
        asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(d), "l"(0ull), "l"(0ull) : "memory");
        asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(d + 2), "l"(0ull), "l"(0ull) : "memory");
      }
    }
    // strip e's escape corrections, C = the combined raw sum (bank b: records in lanes 0 .. neb[b] - 1)
#pragma unroll
    for (int bk = 0; bk < 2; bk++) {
#pragma unroll
      for (int G4 = 0; G4 < 4; G4++) {
        const int j0 = 8 * G4;
        if (j0 >= neb[bk]) break;
        const uint32_t ra = __shfl_sync(0xffffffffu, rw0[bk], (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, rw0[bk], (j0 + cc + 4) & 31);
        const uint32_t ha = __shfl_sync(0xffffffffu, rw1[bk], (j0 + cc) & 31), hb = __shfl_sync(0xffffffffu, rw1[bk], (j0 + cc + 4) & 31);
        const bool va = j0 + cc < neb[bk], vb = j0 + cc + 4 < neb[bk];
        const uint32_t pa = ve_pair(ha & 0xFFu, (ha >> 8) & 0xFFu, b7v), pb = ve_pair(hb & 0xFFu, (hb >> 8) & 0xFFu, b7v);
        uint32_t A[4];
        A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
        A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
        A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
        A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint32_t xa = xpv[bk][G4][i] & 0xFFFFu, xb = xpv[bk][G4][i] >> 16;
          mma16816(s[i], A, xa | (xa << 16), xb | (xb << 16));
        }
      }
    }
#pragma unroll
    for (int i = 0; i < MT; i++) xt[i * 32 + lane] = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
    __syncwarp();
    if (lane == 0) mbar_arrive(cbar);
    if (dbg && lane == 0) { dbg[c * 16 + 6] = gtime(); dbg[c * 16 + 7] = rounds; }
    // a round still in flight writes into this CTA's shared memory: drain it before the warp exits (off the path)
    if (infl[0]) mbar_wait(cbar_cp, ph[0]);
    if (infl[1]) mbar_wait(cbar_cp2, ph[1]);
    return;
  }
  // ---------------------------------------------------------------- main warps
  // W units through a per-warp cp.async ring of CP slots (each lane copies exactly the 48 B it decodes: no warp sync),
  // one commit group per unit (empty when there is nothing to load, so wait_group CP - 1 always means "unit n landed");
  // x fragments prefetched XS units deep in registers. Fully unrolled over the NU units: all slot indices are static.
  const bool hx = !(ABL & 16) && warp < np;          // this warp has an extra unit (k-block kp0 + warp of strip e)
  const size_t sstride = (size_t)G * NW * 1536;      // units in stream order [NU][G][NW][1536]
  const uint8_t* wl = w + ((size_t)c * NW + warp) * 1536 + lane * 16;
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  const __nv_bfloat16* xc = x + cc * 16;
  const uint32_t ring = ring0 + warp * (CP * 1536) + lane * 16;
  uint4 xv[XS][MT][2];
  auto kbof = [&](int n) { return n == 0 ? kp0 + warp : warp * KU + n - 1; };
  auto issue = [&](int n) {                          // unit n -> ring slot n % CP (one commit group, maybe empty)
    if (n < NU && !(n == 0 && !hx)) {
      const uint8_t* q = wl + (size_t)n * sstride;
      const uint32_t d = ring + (n % CP) * 1536;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(q) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(q + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(q + 1024) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  auto loadx = [&](int n) {                          // x fragments of unit n -> x slot n % XS
    if (n >= NU || (n == 0 && !hx)) return;
    const __nv_bfloat16* xq = xc + (size_t)kbof(n) * 64;
#pragma unroll
    for (int i = 0; i < MT; i++) { xv[n % XS][i][0] = ldx(xq + trow[i]); xv[n % XS][i][1] = ldx(xq + trow[i] + 8); }
  };
  float acc[MT][4], acx[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; acx[i][0] = acx[i][1] = acx[i][2] = acx[i][3] = 0.f; }
  // unit n: wait for its group, read the lane's 48 B, refill the slot with unit n + CP, decode, x, mma
  auto step = [&](int n, float (&a_)[MT][4]) {
    asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
    const uint32_t sa = ring + (n % CP) * 1536;
    uint4 u0, u1, u2;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u0.x), "=r"(u0.y), "=r"(u0.z), "=r"(u0.w) : "r"(sa) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u1.x), "=r"(u1.y), "=r"(u1.z), "=r"(u1.w) : "r"(sa + 512) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u2.x), "=r"(u2.y), "=r"(u2.z), "=r"(u2.w) : "r"(sa + 1024) : "memory");
    issue(n + CP);
    uint32_t a[16];
    const uint32_t lg[4] = {u0.x, u0.y, u0.z, u0.w}, lg8[4] = {u1.x, u1.y, u1.z, u1.w}, cw[4] = {u2.x, u2.y, u2.z, u2.w};
#pragma unroll
    for (int st = 0; st < 4; st++) {
      const uint32_t hg = (cw[st] & 0x87878787u) + base4;
      const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    uint32_t b[MT][8];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const uint4 q0 = xv[n % XS][i][0], q1 = xv[n % XS][i][1];
      b[i][0] = q0.x; b[i][1] = q0.y; b[i][2] = q0.z; b[i][3] = q0.w;
      b[i][4] = q1.x; b[i][5] = q1.y; b[i][6] = q1.z; b[i][7] = q1.w;
    }
    loadx(n + XS);
    order_point(m);
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) mma16816(a_[i], a + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
  };
  if constexpr (!(ABL & 32)) {
    if constexpr (ABL & 4) {   // XF: x fragments first, then the W burst
  #pragma unroll
      for (int n = 0; n < XS; n++) loadx(n);
      order_point(m);
  #pragma unroll
      for (int n = 0; n < CP; n++) issue(n);
    } else {
  #pragma unroll
      for (int n = 0; n < CP; n++) issue(n);
  #pragma unroll
      for (int n = 0; n < XS; n++) loadx(n);
    }
    order_point(m);
  #pragma unroll
    for (int n = 0; n < NU; n++) {
      if (n == 0) {
        // unit 0 = the extra unit (into acx), deposited raw for the helper right away; warps without one skip its group
        if (hx) {
          step(0, acx);
          if constexpr (!(ABL & 1)) {
  #pragma unroll
            for (int i = 0; i < MT; i++) xp[(warp * MT + i) * 32 + lane] = make_float4(acx[i][0], acx[i][1], acx[i][2], acx[i][3]);
            __syncwarp();
            if (lane == 0) mbar_arrive(xbar);
          } else {   // diagnostic: no publish, but unit 0's compute stays live (folded into the main sums)
  #pragma unroll
            for (int i = 0; i < MT; i++) { acc[i][0] += acx[i][0]; acc[i][1] += acx[i][1]; acc[i][2] += acx[i][2]; acc[i][3] += acx[i][3]; }
          }
        } else {
          asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
          issue(CP);
          loadx(XS);
        }
        if (dbg && threadIdx.x == 0) dbg[c * 16 + 1] = gtime();
      } else {
        step(n, acc);
      }
      if (comb && threadIdx.x == 0) asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(prog), "r"(n) : "memory");
    }
  } else {
    // RG (option 32, with HX): register-direct W as rd's m = 8 pick (ST 1 + next-early): each lane loads its unit's
    // 3 x 16 B straight into registers and issues the next unit's loads before decoding the current one (two units in
    // flight per warp); no shared-memory ring, no commit groups
    static_assert(ABL & 16, "RG needs HX (the main warps have no extra unit)");
    uint4 wn0, wn1, wn2;
    auto ldw3 = [&](int n) {
      const uint8_t* q = wl + (size_t)n * sstride;
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wn0.x), "=r"(wn0.y), "=r"(wn0.z), "=r"(wn0.w) : "l"(q));
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wn1.x), "=r"(wn1.y), "=r"(wn1.z), "=r"(wn1.w) : "l"(q + 512));
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wn2.x), "=r"(wn2.y), "=r"(wn2.z), "=r"(wn2.w) : "l"(q + 1024));
    };
    ldw3(1);
#pragma unroll
    for (int n = 1; n <= XS; n++) loadx(n);
    order_point(m);
    if (dbg && threadIdx.x == 0) dbg[c * 16 + 1] = gtime();
#pragma unroll
    for (int n = 1; n < NU; n++) {
      const uint4 u0 = wn0, u1 = wn1, u2 = wn2;      // this unit
      if (n + 1 < NU) ldw3(n + 1);                   // the next unit's loads, before this one's decode
      uint32_t a[16];
      const uint32_t lg[4] = {u0.x, u0.y, u0.z, u0.w}, lg8[4] = {u1.x, u1.y, u1.z, u1.w}, cw[4] = {u2.x, u2.y, u2.z, u2.w};
#pragma unroll
      for (int st = 0; st < 4; st++) {
        const uint32_t hg = (cw[st] & 0x87878787u) + base4;
        const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
      uint32_t b[MT][8];
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 q0 = xv[n % XS][i][0], q1 = xv[n % XS][i][1];
        b[i][0] = q0.x; b[i][1] = q0.y; b[i][2] = q0.z; b[i][3] = q0.w;
        b[i][4] = q1.x; b[i][5] = q1.y; b[i][6] = q1.z; b[i][7] = q1.w;
      }
      loadx(n + XS);
      order_point(m);
#pragma unroll
      for (int st = 0; st < 4; st++)
#pragma unroll
        for (int i = 0; i < MT; i++) mma16816(acc[i], a + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
      if (comb && threadIdx.x == 0) asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(prog), "r"(n) : "memory");
    }
  }
  // main-strip escapes (VE, as rd): this warp's records from the helper's bulk copy (long arrived)
  mbar_wait(rbar, 0);
  {
    uint32_t vr;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(vr) : "r"(s2u(recs + warp * 16 + (lane & 15))) : "memory");
    if (lane >= 16) vr = 0xFFFFFFFFu;
    const uint32_t valid = __ballot_sync(0xffffffffu, vr != 0xFFFFFFFFu);
    const int ne = __popc(valid);                    // records sit in lanes 0 .. ne - 1
    const __nv_bfloat16* xk0 = x + (size_t)warp * KU * 64;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
      const uint32_t pa = ve_pair((ra >> 14) & 0xFFu, (ra >> 22) & 0xFFu, b7v), pb = ve_pair((rb >> 14) & 0xFFu, (rb >> 22) & 0xFFu, b7v);
      uint32_t A[4];
      A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
      A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
      A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
      A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
      const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int t = 8 * i + g;
        unsigned short xa = 0, xb = 0;
        if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk0 + (size_t)t * K + ka));
        if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk0 + (size_t)t * K + kbb));
        mma16816(acc[i], A, (uint32_t)xa | ((uint32_t)xa << 16), (uint32_t)xb | ((uint32_t)xb << 16));
      }
    }
  }
  if (dbg && threadIdx.x == 0) dbg[c * 16 + 2] = gtime();
  // CTA reduction of the main strip (16 warps; the helper warp is not part of this barrier)
#pragma unroll
  for (int i = 0; i < MT; i++) red[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  constexpr int NI = MT * 32;
  if ((int)threadIdx.x < NI) {
    const int idx = threadIdx.x;
    float4 v = red[idx];
#pragma unroll
    for (int q = 1; q < NW; q++) { const float4 u = red[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = c * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  } else if (comb && (int)threadIdx.x >= 32 * 8 && (int)threadIdx.x < 32 * 8 + NI) {
    // combiner: strip e from the helper's sum (threads of warps 8.. so the main store above runs in parallel)
    const int idx = threadIdx.x - 32 * 8;
    mbar_wait(cbar, 0);
    const float4 v = xt[idx];
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = e * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
  if (dbg && threadIdx.x == 0) dbg[c * 16 + 3] = gtime();
}
}  // namespace qb3

#ifndef QB3_LIST
#define QB3_LIST(X) X(1, 2, 2, 8, 0) X(2, 2, 1, 8, 0)
#endif

// w: stream [NU][G][16][1536] uint8; esc [G][16][16] int32 (main records); escx [NE][2][64] int32 (extra-strip records:
// word 0 row | k << 4, word 1 hb | lb << 8); ll [NE P][MT][32][4] uint64 (zeroed once; tags reset by the kernel)
void qb3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor escx, torch::Tensor ll,
             int64_t base, int64_t G, int64_t P, int64_t MT, int64_t CP, int64_t XS, int64_t ABL, torch::Tensor dbg, int64_t pu) {
  const int m = x.size(0), K = x.size(1), N = out.size(1), KB = K / 64;
  TORCH_CHECK(m >= 1 && m <= 8 * MT && KB % 16 == 0 && N == (G + G / P) * 16 && K <= 8192 && P <= 32, "qb3: shape");
  TORCH_CHECK(ll.numel() >= (G / P) * P * MT * 32 * 4, "qb3: LL buffer");
  const int KU = KB / 16;
  auto st = at::cuda::getCurrentCUDAStream();
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
#define QB3X(mt, cp, xs, ku, abl)                                                                                     \
  if (MT == mt && CP == cp && XS == xs && KU == ku && ABL == abl) {                                                  \
    const int smem = qb3::smem_bytes(mt, cp, (int)P, abl);                                                                \
    auto kf = qb3::kern<mt, cp, xs, ku, abl>;                                                                        \
    static int smem_set_ = 0;                                                                                        \
    if (smem_set_ < smem) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); smem_set_ = smem; } \
    kf<<<(unsigned)G, (qb3::NW + 1) * 32, smem, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), \
        (__nv_bfloat16*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), (const uint32_t*)escx.data_ptr(),            \
        (unsigned long long*)ll.data_ptr(), dp, m, N, K, KB, (uint32_t)base * 0x01010101u, (int)P, (int)pu);         \
    cudaError_t e = cudaGetLastError();                                                                              \
    TORCH_CHECK(e == cudaSuccess, "qb3 launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  QB3_LIST(QB3X)
  TORCH_CHECK(false, "qb3: no instantiation MT=", MT, " CP=", CP, " XS=", XS, " KU=", KU, " ABL=", ABL);
}

#define RD_XLIST RDX(1, 1, 16, 1, 8, 8389349) RDX(1, 1, 16, 1, 8, 137447342197) RDX(2, 1, 4, 4, 8, 8438883)
// Register-direct GEMV / skinny GEMM for m <= 32 on 12-bit compressed weights (perm units in stream order, rd_stream).
// CTA = WK warps on one 16-row strip; warp w streams units [w KU, (w + 1) KU) of the strip's K range straight into
// registers (LDG, ST units in flight, no shared memory) and loads the matching x fragments with L1-cached loads, so
// the warps and CTAs of an SM share x through L1. mma.sync m16n8k16: A = decoded weights, B = x (MT n8 token tiles).
// Escapes: the true bf16 replaces the decoded value in the A registers (per-warp records, as sk15). The WK partial
// sums are added through shared memory at the end. S > 1: a cluster of S CTAs splits K (rank r: units [r KB / S, ..))
// and ranks > 0 push their partials into rank 0's receive buffer (st.async on its mbarrier).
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
// MINI (OPT 2097152): a mini reduction region (the mini rows' words ride inline after each warp's unit 0)
__host__ __device__ constexpr int slot_bytes(int OPT) { return 1536; }
__host__ __device__ constexpr int red_bytes0(int MT, int WK, int S, int RT, int WR, int OPT) {
  return (((OPT & 4) && S > 1) ? (WK * WR * RT * MT * 32 + (S - 1) * (WR * RT * MT * 32 / S)) * 16
                               : (WK + S - 1) * WR * RT * MT * 32 * 16) + ((OPT & 2097152) ? WK * WR * 32 * 16 : 0);
}
// + SWE (OPT 8388608): the side warp's [2][WR 16 rows][MT 8 tokens] float sums (cancel terms, then escape terms), then
// its staging area: x values [32 records][MT 8 tokens], then rows / w / -v of the 32 records
__host__ __device__ constexpr int red_bytes(int MT, int WK, int S, int RT, int WR, int OPT) {
  return red_bytes0(MT, WK, S, RT, WR, OPT) + ((OPT & 8388608) ? (2 * WR * 16 * MT * 8 + 32 * MT * 8 + 3 * 32) * 4 : 0);
}
__host__ __device__ constexpr int smem_bytes(int MT, int WK, int S, int RT, int CP, int WR, int OPT) {
  return red_bytes(MT, WK, S, RT, WR, OPT) + WK * WR * CP * RT * slot_bytes(OPT) + ((OPT & 131072) ? WK * WR * (RD_ESR * 4 + 16) : 0);
}
// rd_run code (its D9 argument) -> template parameters. Bits 0-5 as before (1 d9 decode, 2 XJ, 4 occupancy mode,
// 8 / 16 CP ring depth, 32 compile-time unit count); 64 no order points (OPT 1); 128 late escape load (OPT 2);
// 256 owner-distributed cluster sum (OPT 4); 512 next-early (OPT 8); 1024 (with 2): x before the decode (XJ 2);
// 2048 / 4096: WR = 1 << ((code >> 11) & 3); bits 13-16: explicit launch-bounds min blocks (0: occupancy rule);
// 131072 (with 2): x after the next-early weight loads (XJ 3); 262144: order point after the decode (OPT 16);
// 524288: no order point after the escape-record load (OPT 32)
__host__ __device__ constexpr int code_xj(long long c) {
  return ((c >> 1) & 1) ? (((c >> 17) & 1) ? 3 : ((c >> 10) & 1) ? 2 : 1) : 0;
}
__host__ __device__ constexpr int code_wr(long long c) { return 1 << ((c >> 11) & 3); }
__host__ __device__ constexpr int code_cp(long long c) { return (c >> 3) & 3; }
// code bits 24-27 (probes only): ablations OPT 128 no mma (A and x consumed by xor into the accumulators), 256 no decode
// (raw words as A), 512 no x loads (constant B), 1024 no escape patching
// code bit 21 (OPT 2048, F11): 11-bit units (1408 B: low bytes rows g / g + 8, then 8 + 4 code bytes per lane: sign + 2-bit
// exponent window); escapes (~1.3%: exponent outside the window, stored as offset 0) are fixed in the decoded high bytes
// by an xor through a per-warp shared-memory staging area; their 16-bit records (lane | byte << 5 | word << 7 | t << 10,
// true exponent b - 59 + t) sit in a per-warp block (16 count bytes, one per unit, then the records) of rs bytes, rs
// passed in bits 8+ of base (CP == 0, RT == 1, at most 16 units per warp)
// code bit 31 (OPT 131072, RS, with VE): each warp's VE records come by one 64-byte bulk copy (TMA, own mbarrier) into
// shared memory and are read after the loop. The records are a scattered side read that DRAM serves late (the weight
// stream's row hits go first): as a register load they shared a scoreboard with the first x fragments, and as a
// cp.async they joined unit 0's group, so either way the first unit waited ~1 us for them (qkv m=1 CP2)
// code bit 32 (OPT 262144, XF, CP > 0 without XJ): the ST x fragments are loaded before the cp.async W prologue (an
// order point in between); else ptxas may queue them behind the prologue's DRAM-bound LDGSTS burst (VE builds did)
// code bit 33 (OPT 524288, VEI, with VE): each warp's 16 VE record words sit right after its unit 0 in the stream
// (step 0 = [G][1536 + 64], then [KU - 1][G][1536]; rs = 64 in base bits 8+), loaded with unit 0: the records come
// from unit 0's DRAM rows instead of a scattered side read that the weight stream's row hits starve
// code bit 34 (OPT 1048576, VEG, with VEI): the x values of the VE correction are gathered at step 1 (records long
// arrived), so the post-loop pass has no loads left
// code bit 35 (OPT 2097152, MINI, S = RT = WR = 1, KUC = 8, N = 18 x CTAs): each CTA also computes two "mini" rows
// (escape-free 12-bit, N / 9 of them, rows permuted by the host): one extra mma per k16 step with A = the warp's x
// fragments (tokens as M) and B = the mini rows' 16 weights of lanes 0..7 (row lane / 4, k 16 (lane % 4) ..). The warp's
// mini words of all 8 units (1536 B) ride inline after its unit 0 (same DRAM rows: a separate per-step mini block was a
// late side read, +1.1 us at m=8 on the H100) and reach lanes 0..7 by 6 shuffles per step. qkv: 128 CTAs of 18 rows
// instead of 144 of 16 (12 SMs holding two). The host table behind the escape records maps output rows to W rows.
// H100: m=8 tie, m=1 +0.4 us vs the 144-CTA picks (the H100 shows no doubled-SM penalty; the H200 decides, probe bal1).
// code bit 37 (OPT 8388608, SWE, with VE): one extra side warp (warp NW) applies all VE corrections of the CTA: it loads
// every warp's records at t = 0, gathers their x values and adds x w / x (-v) into shared sums that the final
// reduction adds after the main partials (cancel terms first, so probe rows stay exact). The main warps carry no
// escape code at all (no record load, no post-loop pass): the escape-free diagnostic's loop on an exact plan.
// code bit 36 (OPT 4194304, MW, S = RT = WR = 1, KUC > 0, N = 18 x CTAs): two extra "mini" warps per CTA stream the
// CTA's two escape-free mini rows from their own units (after the main stream: [G][2][KB / 16][1536], lane l holds the
// 32 consecutive k 1024 u + 32 l .. of unit u: low bytes j 0..15 / 16..31, then 32 nibbles) and FMA them with x from L1;
// the 16 main warps run unchanged on the permuted main strips. 128 CTAs of 18 rows for qkv, no new work on the main warps.
__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 37) & 1) << 23) | (int)(((c >> 36) & 1) << 22) | (int)(((c >> 35) & 1) << 21) | (int)(((c >> 34) & 1) << 20) | (int)(((c >> 33) & 1) << 19) | (int)(((c >> 32) & 1) << 18) | (int)(((c >> 31) & 1) << 17) | ((c >> 6) & 15) | (((c >> 18) & 3) << 4) | (((c >> 20) & 1) << 6) | (((c >> 24) & 15) << 7) | (((c >> 21) & 1) << 11) | (((c >> 22) & 3) << 12) | (((c >> 28) & 1) << 14) | (((c >> 29) & 1) << 15) | (((c >> 30) & 1) << 16); }
__host__ __device__ constexpr int code_ob(long long c, int wk) {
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
// cp.async.wait_group with a count known only after unrolling (MW2's per-unit waits)
__device__ __forceinline__ void cp_wait_dyn(int n) {
  switch (n) {
    case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
    case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
    case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
    case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
    case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
    case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;
    case 6: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;
    case 7: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
    default: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
  }
}
template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32 + ((OPT & 4194304) ? 64 : 0) + ((OPT & 8388608) ? 32 : 0), OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                int m, int N, int K, int KB, uint32_t base4, int rs = 0) {
  extern __shared__ __align__(16) float red[];       // [WK][WR RT MT][32 lanes] float4 (+ S > 1: receive buffer)
  __shared__ __align__(8) uint64_t rbar;
  constexpr bool NOOP = OPT & 1, LATE_ESC = OPT & 2, OWNER = (OPT & 4) && S > 1, NE = (OPT & 8) && ST == 1 && CP == 0;
  constexpr bool OPD = OPT & 16;                     // order point after the decode
  constexpr bool NOEOP = OPT & 32;                   // no order point after the escape-record load
  constexpr bool XPF = OPT & 64;                     // code bit 20: each CTA bulk-prefetches its share of x into L2 first
  constexpr bool AB_NOMMA = OPT & 128, AB_NODEC = OPT & 256, AB_NOX = OPT & 512;   // probe ablations
  constexpr bool F11 = OPT & 2048;                   // 11-bit units + staged escape xor
  // probe ablations (code bits 22 / 23): 1 no record block (no wait, no planes); 2 wait + counts, no planes; 3 wait +
  // counts + plane reads, no scatter
  constexpr int F11A = (OPT >> 12) & 3;
  constexpr bool F11_NOREC = F11A == 1, F11_NOPL = F11A == 2, F11_NOSC = F11A == 3;
  // code bit 28 (F11D): deferred escape correction instead of the xor planes. Escapes decode to the window's bottom
  // value v; after the first ST group (its successors' loads in flight) every lane adds x w - x v for the escapes of its
  // fragment rows straight into its accumulators. Block: 8 count bytes (group g = rows g, g + 8), 8 pad, then 32-bit
  // records grouped by g: h | k << 1 (k within the warp's k range) | e7 << 14 | sign << 21 | low << 22
  // DEFER (code bit 28) also for the 12-bit units (ED): their ~1e-4 escapes make the in-loop patch code, not the work,
  // the expensive part; the same per-warp block format, offset-0 decode = base
  constexpr bool DEFER = OPT & 16384;
  constexpr bool ED = DEFER && !F11;
  constexpr bool F11D = F11 && DEFER;
  // code bit 29 (F11R): each warp's record block sits right after its unit 0 (stream: step 0 = [G][1408 + rs], then
  // [KU - 1][G][1408]) and is fetched right after that unit, so both arrive together (separately stored records arrive
  // at a random point of the initial DRAM burst and every warp waits for the later of the two)
  constexpr bool F11R = F11 && (OPT & 32768);
  // code bit 30 (EH, 12-bit units): every unit carries a 16-byte escape header (1552 B units): u16 count, then up to 7
  // u16 records lane | elem << 5 | d << 10 (true exponent e7 = base + 8 - d, sign kept). The header arrives with its
  // unit (no record list, no start-up dependency) and units without escapes (~86%) skip the patch on a uniform branch
  constexpr bool EH = !F11 && (OPT & 65536);
  // code bit 30 with F11 (F11S): shifted exponent pairing s = (e8 + 1) >> 1 = e7 + exp0 (code = s - b): the decoded high
  // byte is sign | s, then the low byte's top bit (exp0) is subtracted (after the escape xor, whose records hold s)
  constexpr bool F11S = F11 && (OPT & 65536);
  static_assert(!EH || (RT == 1 && CP == 0), "EH: RT 1, register path");
  // code bit 22 with 12-bit units (FX): the warp's escapes (~1-2 for its whole k range) as a header right after its unit
  // 0 (step 0 = [G][1536 + rs], rs = header bytes: u32 count, then u32 records row | k << 4 | hb << 14 | low << 22, k
  // within the warp's k range), loaded with unit 0; at step 0 the owner lanes add x w - x v into their accumulators
  // (x from L1: the warp just read those columns). No escape code in the steps, no separate record list.
  constexpr bool FX = !F11 && (OPT & 4096) && !(OPT & 8192);
  // code bit 23 without bit 27, 12-bit units (VE): escapes are corrected after the loop by one extra mma.sync per 8
  // escapes: virtual column pair j holds (w_j, -v_j) (v = the offset-0 decode, both exact bf16) in row rho_j, B holds
  // x[t][k_j] twice. Lane (g, c) owns pairs c and c + 4 of a group, so its A / B fragments are 2 records away: static
  // positions, no selects over registers. Records (RD_ER4 slots, lane i holds record i, loaded at the start and only
  // consumed after the loop): rho | k << 4 (within the warp's k range) | hb << 14 | low << 22. No escape code in the
  // steps and no start-up wait.
  constexpr bool VE = !F11 && (OPT & 8192) && !(OPT & 1024);
  static_assert(!VE || RT == 1, "VE: RT 1");
  // VE with code bit 22 (VEP): the x values the correction mma needs are gathered before the main loop (the records
  // come with the prologue loads), so the post-loop pass has no dependent global loads left. VEI / VEG: code bits 33 /
  // 34 (records inline after unit 0; the gather after the first ST group), see code_opt.
  constexpr bool VEI = VE && (OPT & 524288);
  constexpr bool VEG = VEI && (OPT & 1048576);       // VEI + x gather for the correction at step 1
  constexpr bool VEP = VE && (OPT & 4096) && !(OPT & 524288);
  constexpr bool RS = VE && (OPT & 131072);          // VE records via cp.async into shared memory, read after the loop
  constexpr bool XF = (OPT & 262144) && CP > 0 && !XJ;   // x fragments of the ST prologue slots before the CP prologue
  constexpr bool MINI = OPT & 2097152;               // + two mini rows per CTA (code bit 35, see code_opt)
#ifndef RD_MINI_ABL
#define RD_MINI_ABL 0
#endif
  static_assert(!MINI || (S == 1 && RT == 1 && WR == 1 && MT <= 2), "MINI: S = RT = WR = 1, MT <= 2");
  constexpr int SLB = slot_bytes(OPT);               // CP ring slot bytes
  static_assert(!(RS && VEP), "RS: records only after the loop");
  static_assert(!(RS && (OPT & 524288)), "RS and VEI exclude each other");
#ifdef RD_ER4
  static_assert(!(VEP || VEG) || RD_ESR <= 16, "VEP / VEG: at most 16 records per warp (two groups of 8)");
#endif
  static_assert(!FX || (RT == 1 && CP == 0), "FX: RT 1, register path");
  constexpr bool ERI = FX || VEI || MINI;            // step 0 = [G NW][unit 0 + inline words] (layout shared with F11R)
  constexpr bool ERI_REC = FX || VEI;                // escape records inline (else from esc)
  constexpr int XB0 = 0;
  constexpr bool AB_NOESC = (OPT & 1024) || F11 || ED || EH || FX || VE;   // (F11 / ED / EH / FX / VE have their own escape paths)
  static_assert(!F11 || RT == 1, "F11: RT 1");
  static_assert(!F11R || CP == 0, "F11R: register path");
  constexpr int UB = F11 ? 1408 : EH ? 1552 : 1536;  // bytes per unit (MINI: + 192 mini bytes in the step's mini block)
  constexpr int MALL = MINI ? 1536 : 0;              // MINI: the warp's mini words of all its units, inline after unit 0
  static_assert(!MINI || (!F11 && !EH && !FX && !ED), "MINI: 12-bit units, VE / RD_ER4 escape paths");
  static_assert(!MINI || KUC == 8, "MINI: 8 units per warp (mini block = 8 x 192 B)");
  constexpr bool MWX = OPT & 4194304;                // + two mini warps (code bit 36, see code_opt)
  static_assert(!MWX || (S == 1 && RT == 1 && WR == 1 && MT <= 2 && KUC > 0 && (KUC * WK) % 16 == 0 && KUC * WK <= 128 && !MINI && !RS && !F11 && !EH && !FX && !ED && !XPF),
                "MW: S = RT = WR = 1, MT <= 2, compile-time unit count, plain VE / VEI escape paths");
  __shared__ float mres_s[MWX ? 32 : 1];             // MW: [mini row][token] sums
  constexpr int NW = WK * WR;                        // warps per CTA
  constexpr int NI = WR * RT * MT * 32;              // float4 slots of one CTA's partial sums
  constexpr int OWN = NI / S;                        // OWNER: slots owned by each rank
  static_assert(!OWNER || NI % S == 0, "owner split");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  constexpr bool SWE = OPT & 8388608;                // code bit 37: VE corrections by one side warp (see code_opt)
  static_assert(!SWE || (VE && !VEI && !VEP && !RS && !MWX && !MINI && RT == 1 && NI <= NW * 32), "SWE: plain VE, RT 1");
  const bool mw = (MWX && warp >= NW) || (SWE && warp == NW);   // MW: a mini warp; SWE: the side warp (no main units)
  const int wk = WR > 1 ? warp / WR : warp;          // k-range of this warp (WR > 1: warp = wk WR + wr)
  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA's WR RT strips
  const int kb0 = (rank * KB) / S, KBc = ((rank + 1) * KB) / S - kb0;
  // KUC > 0: every warp has KUC units (host-checked), a compile-time trip count without per-slot exits
  const int u0 = (wk * KBc) / WK, nu = mw ? 0 : KUC ? KUC : ((wk + 1) * KBc) / WK - u0;   // this warp's units: k-blocks kb0 + u0 ..
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  // MINI: output rows from the host table behind the escape records (main: this thread's store rows g / g + 8 of the
  // strip; threads NI .. NI + 31: the CTA's two mini rows), loaded now, used by the stores at the end
  uint32_t rmA = 0u, rmB = 0u;
#ifdef RD_ER4
  if constexpr (MINI || MWX) {
    const uint32_t* tab = esc + (size_t)gridDim.x * NW * RD_ESR;
    if ((int)threadIdx.x < NI) { const int rr = strip * 16 + (int)((threadIdx.x & 31) >> 2); rmA = __ldg(tab + rr); rmB = __ldg(tab + rr + 8); }
    else if ((int)threadIdx.x < NI + 32) { rmA = __ldg(tab + gridDim.x * 16 + 2 * blockIdx.x); rmB = __ldg(tab + gridDim.x * 16 + 2 * blockIdx.x + 1); }
  }
#else
  static_assert(!MINI, "MINI: RD_ER4 layout");
#endif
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
  if constexpr (!LATE_ESC && !ERI_REC && !ED && !EH && !FX && !RS && !SWE) { if (lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
  // RS: [warp] 16-byte mbarrier slot + RD_ESR record words, behind the CP rings
  const uint32_t rs_bar = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + NW * CP * RT * SLB + warp * (RD_ESR * 4 + 16);
  const uint32_t rs_slot = rs_bar + 16 + (lane < RD_ESR ? lane : 0) * 4;
  if constexpr (RS) {
    if (lane == 0) {
      mbar_init(rs_bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(rs_bar, RD_ESR * 4);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(rs_bar + 16), "l"(esc + ((size_t)blockIdx.x * NW + warp) * RD_ESR), "r"(RD_ESR * 4), "r"(rs_bar) : "memory");
    }
  }
#else
  uint4 er4_ = make_uint4(0xFFFFFFFFu, 0u, 0u, 0u);
  if constexpr (!LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
#endif
  // F11: this warp's record block -> shared memory (cp.async, first thing; waited for before the first unit)
  // F11 shared memory sits behind the CP > 0 weight rings: planes (2 KB per warp), then the record blocks (rs per warp)
  const uint32_t f11_base = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + NW * CP * RT * SLB;
  const uint32_t f11_stg = f11_base + warp * 2048;
  const uint32_t f11_rec = f11_base + NW * 2048 + warp * rs;
  auto f11_fetch = [&](const uint8_t* src) {
    for (int c = lane; c < rs / 16; c += 32)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(f11_rec + c * 16), "l"(src + c * 16) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr ((F11 || ED) && !F11_NOREC && !F11R) f11_fetch((const uint8_t*)esc + ((size_t)blockIdx.x * NW + warp) * rs);
  if constexpr (KUC > 0 && !NOOP && !LATE_ESC && !NOEOP) order_point(m);   // else ptxas issues it after the W / x burst and unit 0 waits behind it
  // units in stream order [KU][G][RT][1536] (G = gridDim.x * NW warps): at step n the grid reads one contiguous span;
  // a warp's RT units of a step (its strips, one k-block) share one x fragment
  const size_t sstride = (size_t)gridDim.x * NW * RT * UB;
  // MINI: step 0 = [G NW][unit 0 + 1536 mini bytes (+ VEI records)]; ERI = MINI or a record layout
  const int ub0 = UB + MALL + ((F11R || FX || VEI) ? rs : XB0);   // F11R / FX / VEI: unit 0 + its warp's records
  const uint8_t* wl = (F11R || ERI) ? w + (size_t)gridDim.x * NW * ub0 + ((size_t)blockIdx.x * NW + warp) * UB + lane * 16 - sstride
                                    : w + ((size_t)blockIdx.x * NW + warp) * RT * UB + lane * 16;
  const uint8_t* wl0 = w + ((size_t)blockIdx.x * NW + warp) * ub0 + lane * 16;
  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  // XJ: only the weights are prefetched ST deep; the x fragments of a unit are loaded just before its mma (mostly L1
  // hits: the other warps / CTAs of the SM read the same k-blocks), so ST is not limited by MT x 8 registers per slot
  uint4 wv[ST][RT][EH ? 4 : 3];
  // MINI: the warp's mini block (1536 B: unit n, mini lane l < 8, word j < 6 in lane l + 8 (n % 4), register 6 (n / 4) + j),
  // loaded with unit 0 (same DRAM rows), handed to lanes 0..7 by 6 shuffles per step
  uint4 mall[MINI ? 3 : 1];
  uint32_t fxw = 0;                                  // FX: header word lane (0: count, i: record i - 1)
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
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + warp * CP * RT * SLB;
  auto issue_w = [&](int n) {
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint8_t* p = (ERI && n == 0) ? wl0 + r * UB : wl + (size_t)n * sstride + r * UB;
      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * SLB + lane * 16;
      if constexpr (F11) {   // 1408-byte unit: 88 chunks of 16 B over the warp
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
        if (lane < 24) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
      } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
      }
    }
  };
  auto load = [&](int slot, int n) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint8_t* p = ((F11R || ERI) && n == 0) ? wl0 : wl + (size_t)n * sstride + r * UB;
        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512);
        if constexpr (F11) {   // code bytes: 8 per lane at 1024, 4 per lane at 1280 (p includes lane * 16)
          uint32_t c0, c1, c2;
          asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "l"(p - lane * 8 + 1024));
          asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(c2) : "l"(p - lane * 12 + 1280));
          wv[slot][r][2] = make_uint4(c0, c1, c2, 0u);
        } else {
          wv[slot][r][2] = ldw(p + 1024);
          if constexpr (EH) wv[slot][r][EH ? 3 : 2] = ldw(p - lane * 16 + 1536);   // escape header (broadcast)

        }
      }
    }
    if (!XJ) loadx(slot, n);
  };
  if constexpr (XF) {
    LAYER_WAIT(); LAYER_TRIGGER();
#pragma unroll
    for (int s = 0; s < ST; s++) if (s < nu) loadx(s, s);
    order_point(m);
  }
  if constexpr (CP > 0) {
#pragma unroll
    for (int c = 0; c < CP; c++) {
      if (c < nu) issue_w(c);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
  // x is the only input a previous kernel writes (CP == 0 without XJ: the prologue loads W and x together, so the
  // hooks go before it; XJ: x is loaded inside the steps)
  if constexpr (!XF && (CP > 0 || !XJ)) { LAYER_WAIT(); LAYER_TRIGGER(); }
#pragma unroll
  for (int s = 0; s < ST; s++) {
    if (!XF && s < nu) load(s, s);
    if (F11R && !F11_NOREC && s == 0) f11_fetch(wl0 - lane * 16 + UB);
    if (FX && s == 0 && lane < rs / 4) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(fxw) : "l"(wl0 - lane * 12 + UB));
#ifdef RD_ER4
    if (VEI && s == 0 && lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(wl0 - lane * 12 + UB + MALL));
#endif
    if constexpr (MINI) { if (s == 0) { mall[0] = ldw(wl0 + UB); mall[1] = ldw(wl0 + UB + 512); mall[2] = ldw(wl0 + UB + 1024); } }
  }
  if constexpr (CP == 0 && XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
  if constexpr (!NOOP) order_point(m);
#ifdef RD_ER4
  if constexpr (LATE_ESC && !ERI_REC && !ED && !EH && !FX && !RS && !SWE) { if (lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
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
  float accm[4] = {0.f, 0.f, 0.f, 0.f};              // MINI: D[token g (+ 8)][mini row 2 cc (+ 1)]
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
  // VEP: gather the x values of this warp's (at most 16) VE records now; they arrive while the units stream (VEG: the
  // same gather after the first ST group, when the inline records have arrived with unit 0)
  uint32_t vpx[(VEP || VEG) ? 2 : 1][(VEP || VEG) ? MT : 1];
  auto vgather = [&]() {
#ifdef RD_ER4
    const uint32_t vr_ = er.x;
    const int ne_ = __popc(__ballot_sync(0xffffffffu, lane < RD_ESR && vr_ != 0xFFFFFFFFu));
    const __nv_bfloat16* xk_ = x + (size_t)(kb0 + u0) * 64;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int j0 = 8 * h;
      const uint32_t ra = __shfl_sync(0xffffffffu, vr_, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr_, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne_, vb = j0 + cc + 4 < ne_;
      const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int t = 8 * i + g;
        unsigned short xa = 0, xb = 0;
        if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk_ + (size_t)t * K + ka));
        if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk_ + (size_t)t * K + kbb));
        vpx[h][i] = (uint32_t)xa | ((uint32_t)xb << 16);
      }
    }
#endif
  };
  if constexpr (VEP) vgather();
  // probe (code bit 23 with 12-bit units, no escape patching): still wait for the record words before the loop
  if constexpr (!F11 && (OPT & 8192) && (OPT & 1024)) { if (__shfl_sync(0xffffffffu, er.x, 0) == 0x7ffffffeu) never(); }
  // F11: record counts per unit (lanes 0..15) and their exclusive prefix (record offsets). Escapes go through two
  // per-warp xor planes (unit n uses plane n & 1: word q of lane L at (q >> 2) 512 + L 16 + (q & 3) 4): the records of
  // unit n + 1 are scattered (red.xor) and its plane read into xr while unit n is processed, so a unit's decode only
  // adds 8 xors; a plane is zeroed again by its readers right after the read
  uint32_t f11_cnt = 0, f11_off = 0, xr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  const uint32_t b7 = base4 & 0x7Fu;
  auto f11_scatter = [&](int n) {   // records of unit n -> plane n & 1 (zero)
    const uint32_t on = __shfl_sync(0xffffffffu, f11_off, n & 15), cn = __shfl_sync(0xffffffffu, f11_cnt, n & 15);
    const uint32_t pl = f11_stg + (n & 1) * 1024;
    for (uint32_t i0 = 0; i0 < cn; i0 += 32) {
      if (i0 + lane < cn) {
        uint32_t rec;
        asm volatile("ld.shared.u16 %0, [%1];" : "=r"(rec) : "r"(f11_rec + 16 + 2 * (on + i0 + lane)) : "memory");
        const uint32_t q = (rec >> 7) & 7;
        const uint32_t xo = (b7 ^ (b7 - 59u + (rec >> 10))) & 0x7Fu;   // each escape owns its byte of the zero plane
        asm volatile("st.shared.u8 [%0], %1;" :: "r"(pl + (q >> 2) * 512 + (rec & 31) * 16 + (q & 3) * 4 + ((rec >> 5) & 3)), "r"(xo) : "memory");
      }
    }
  };
  auto f11_read = [&](int n) {      // plane n & 1 -> xr, then zero it (own words only)
    const uint32_t pl = f11_stg + (n & 1) * 1024 + lane * 16;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[0]), "=r"(xr[1]), "=r"(xr[2]), "=r"(xr[3]) : "r"(pl) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[4]), "=r"(xr[5]), "=r"(xr[6]), "=r"(xr[7]) : "r"(pl + 512) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(pl), "r"(0u) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(pl + 512), "r"(0u) : "memory");
  };
  if constexpr (F11 && !F11_NOREC && !F11D) {
    // zero both planes (own 64 B), counts + prefix, unit 0's records -> plane 0 -> xr
#pragma unroll
    for (int i = 0; i < 4; i++) asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(f11_stg + i * 512 + lane * 16), "r"(0u) : "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    if (lane < 16) asm volatile("ld.shared.u8 %0, [%1];" : "=r"(f11_cnt) : "r"(f11_rec + lane) : "memory");
    uint32_t inc = f11_cnt;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) { const uint32_t t = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += t; }
    f11_off = inc - f11_cnt;
    if constexpr (!F11_NOPL) {
      if constexpr (!F11_NOSC) f11_scatter(0);
      __syncwarp();
      f11_read(0);
    }
  }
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
    uint4 cur[NE ? RT : 1][EH ? 4 : 3];
    if constexpr (NE) {
      if constexpr (!XJ) take_x();
#pragma unroll
      for (int r = 0; r < RT; r++) { cur[r][0] = wv[s][r][0]; cur[r][1] = wv[s][r][1]; cur[r][2] = wv[s][r][2]; if constexpr (EH) cur[r][EH ? 3 : 2] = wv[s][r][EH ? 3 : 2]; }
      if (n + ST < nu) load(s, n + ST);
      if constexpr (XJ == 3) loadx(0, n);
      if constexpr (!NOOP) order_point(m);
    }
    if constexpr (CP > 0) {
      asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint32_t sb = ring + ((n % CP) * RT + r) * SLB + lane * 16;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][0].x), "=r"(wv[s][r][0].y), "=r"(wv[s][r][0].z), "=r"(wv[s][r][0].w) : "r"(sb) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][1].x), "=r"(wv[s][r][1].y), "=r"(wv[s][r][1].z), "=r"(wv[s][r][1].w) : "r"(sb + 512) : "memory");
        if constexpr (F11) {   // code words: 8 B per lane at 1024, 4 B per lane at 1280
          uint32_t c0, c1, c2;
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(sb - lane * 8 + 1024) : "memory");
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(c2) : "r"(sb - lane * 12 + 1280) : "memory");
          wv[s][r][2] = make_uint4(c0, c1, c2, 0u);
        } else {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][2].x), "=r"(wv[s][r][2].y), "=r"(wv[s][r][2].z), "=r"(wv[s][r][2].w) : "r"(sb + 1024) : "memory");
        }
      }
    }
    uint32_t a[RT][16];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];
      if constexpr (F11) {
        // high bytes of the 8 groups (step st = q / 2, row g / g + 8 = q & 1): words A0 / A1 / B hold groups (st 0 / 1 / 2,
        // row g) in bits 0-1 + sign bit 7 and (same st, row g + 8) in bits 3-4 + sign in bit 2 of the next byte; st 3's
        // offsets sit in bits 5-6 of A0 (row g) / A1 (row g + 8), their signs in bits 5 / 6 of B
        const uint32_t cA0 = u_[2].x, cA1 = u_[2].y, cB = u_[2].z;
        uint32_t h[8];
        h[0] = (cA0 & 0x83838383u) + base4; h[1] = (__funnelshift_r(cA0, cA0, 3) & 0x83838383u) + base4;
        h[2] = (cA1 & 0x83838383u) + base4; h[3] = (__funnelshift_r(cA1, cA1, 3) & 0x83838383u) + base4;
        h[4] = (cB & 0x83838383u) + base4;  h[5] = (__funnelshift_r(cB, cB, 3) & 0x83838383u) + base4;
        h[6] = ((__funnelshift_r(cA0, cA0, 5) & 0x03030303u) + base4) | (__funnelshift_l(cB, cB, 2) & 0x80808080u);
        h[7] = ((__funnelshift_r(cA1, cA1, 5) & 0x03030303u) + base4) | (__funnelshift_l(cB, cB, 1) & 0x80808080u);
        // escapes: unit n's xor plane (read a step ago); then the next unit's records go into the other plane
#pragma unroll
        for (int q = 0; q < 8; q++) h[q] ^= xr[q];
        const uint32_t lgF[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
        const uint32_t lg8F[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
        if constexpr (F11S) {
#pragma unroll
          for (int st = 0; st < 4; st++) { h[2 * st] -= (lgF[st] >> 7) & 0x01010101u; h[2 * st + 1] -= (lg8F[st] >> 7) & 0x01010101u; }
        }
#pragma unroll
        for (int st = 0; st < 4; st++) {
          a[r][4 * st + 0] = prmt(lgF[st], h[2 * st], 0x5140);
          a[r][4 * st + 1] = prmt(lg8F[st], h[2 * st + 1], 0x5140);
          a[r][4 * st + 2] = prmt(lgF[st], h[2 * st], 0x7362);
          a[r][4 * st + 3] = prmt(lg8F[st], h[2 * st + 1], 0x7362);
        }
        continue;
      }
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
      if constexpr (EH) {   // this unit's escapes (header loaded with it; the same for every lane)
        const uint4 hd = u_[EH ? 3 : 2];
        const uint32_t cnt = hd.x & 0xFFFFu;
        if (cnt) {
          const uint32_t rec7[7] = {hd.x >> 16, hd.y & 0xFFFFu, hd.y >> 16, hd.z & 0xFFFFu, hd.z >> 16, hd.w & 0xFFFFu, hd.w >> 16};
          const uint32_t b7e = base4 & 0x7Fu;
#pragma unroll
          for (int j = 0; j < 7; j++) {
            if ((uint32_t)j < cnt && lane == (int)(rec7[j] & 31u)) {
              const uint32_t e = (rec7[j] >> 5) & 31u, e7 = b7e + 8u - (rec7[j] >> 10), sh = (e & 1u) ? 24u : 8u;
#pragma unroll
              for (int q2 = 0; q2 < 16; q2++)
                if ((uint32_t)q2 == (e >> 1)) a[r][q2] = (a[r][q2] & ~(0x7Fu << sh)) | (e7 << sh);
            }
          }
        }
      }
    }
    if constexpr (FX) {
      if (n == 0) {
        const uint32_t cnt = __shfl_sync(0xffffffffu, fxw, 0);
        const uint32_t b7f = base4 & 0x7Fu;
        for (uint32_t j = 1; j <= cnt; j++) {      // uniform loop over the warp's escapes
          const uint32_t rr = __shfl_sync(0xffffffffu, fxw, j);
          if (g == (int)(rr & 7u)) {
            const uint32_t hbv = (rr >> 14) & 0xFFu, lbv = (rr >> 22) & 0xFFu, kk = (rr >> 4) & 1023u;
            const float wv_ = __uint_as_float(((hbv << 8) | lbv) << 16);
            const float vv_ = __uint_as_float(((((hbv & 0x80u) | b7f) << 8) | lbv) << 16);
            const int hh = (rr >> 3) & 1;
            const __nv_bfloat16* xk = x + (size_t)(kb0 + u0) * 64 + kk;
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
              for (int e = 0; e < 2; e++) {
                const int t = 8 * i + 2 * cc + e;
                if (t < m) {
                  unsigned short xs;
                  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(xk + (size_t)t * K));
                  const float xf = __uint_as_float((uint32_t)xs << 16);
                  acc[0][i][hh * 2 + e] = fmaf(xf, -vv_, fmaf(xf, wv_, acc[0][i][hh * 2 + e]));
                }
              }
          }
        }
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
    // MINI: decode the mini rows (their words sit in registers since unit 0, so after the next unit's loads). Lane
    // (g < 2, cc) holds row g's 16 weights at k 16 cc .. 16 cc + 15 of this k-block (the k order of its x fragment):
    // low bytes lm, code nibbles (step 2q in the low, 2q + 1 in the high nibble of byte j of word q)
    uint32_t mb[MINI ? 8 : 1];
    if constexpr (MINI && (RD_MINI_ABL & 2)) {
#pragma unroll
      for (int q = 0; q < 8; q++) mb[q] = 0u;
    } else if constexpr (MINI) {
      const uint32_t ma[12] = {mall[0].x, mall[0].y, mall[0].z, mall[0].w, mall[1].x, mall[1].y, mall[1].z, mall[1].w,
                               mall[2].x, mall[2].y, mall[2].z, mall[2].w};
      const int srcl = (lane & 7) + 8 * (n & 3);
      uint32_t mw[6];
#pragma unroll
      for (int j = 0; j < 6; j++) mw[j] = __shfl_sync(0xffffffffu, n < 4 ? ma[j] : ma[6 + j], srcl);
      const uint32_t lm[4] = {mw[0], mw[1], mw[2], mw[3]}, cm[2] = {mw[4], mw[5]};
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const uint32_t ha = ((cm[q] & 0x07070707u) + base4) | ((cm[q] & 0x08080808u) << 4);
        const uint32_t hb_ = (((cm[q] >> 4) & 0x07070707u) + base4) | (cm[q] & 0x80808080u);
        mb[4 * q + 0] = prmt(lm[2 * q], ha, 0x5140); mb[4 * q + 1] = prmt(lm[2 * q], ha, 0x7362);
        mb[4 * q + 2] = prmt(lm[2 * q + 1], hb_, 0x5140); mb[4 * q + 3] = prmt(lm[2 * q + 1], hb_, 0x7362);
      }
    }
    if constexpr (MINI && !(RD_MINI_ABL & 1)) {
#pragma unroll
      for (int st = 0; st < 4; st++) {
        // A = x (tokens g / g + 8 = the n-tile 0 / 1 fragments), B = the mini rows: D[token][mini row 2 cc + e]
        const uint32_t am[4] = {b[0][2 * st], MT > 1 ? b[MT > 1 ? 1 : 0][2 * st] : 0u, b[0][2 * st + 1], MT > 1 ? b[MT > 1 ? 1 : 0][2 * st + 1] : 0u};
        mma16816(accm, am, mb[2 * st], mb[2 * st + 1]);
      }
    }
    // F11 planes: the next unit's escapes, after this unit's loads and mma were issued (off the critical path)
    if constexpr (F11 && !F11D && !F11_NOREC && !F11_NOPL) {
      if (n + 1 < nu) {
        if constexpr (!F11_NOSC) f11_scatter(n + 1);
        __syncwarp();
        f11_read(n + 1);
      }
    }
  };
  auto f11d_pass = [&]() {
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    uint32_t c0, c1;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(f11_rec) : "memory");
    const uint64_t c64 = ((uint64_t)c1 << 32) | c0;
    const uint32_t cnt = (uint32_t)(c64 >> (8 * g)) & 0xFFu;
    uint32_t pre = 0;
#pragma unroll
    for (int q = 0; q < 7; q++) pre += (q < g) ? (uint32_t)(c64 >> (8 * q)) & 0xFFu : 0u;
    const bool split = m <= 2;          // MT 1: only lanes cc == 0 own tokens; the 4 lanes of a group share the records
    const uint32_t j0 = split ? (uint32_t)cc : 0u, js = split ? 4u : 1u;
    const __nv_bfloat16* xb = x + (size_t)(kb0 + u0) * 64;
    float sc[MT][4];
#pragma unroll
    for (int i = 0; i < MT; i++) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
    for (uint32_t j = j0; j < cnt; j += js) {
      uint32_t r;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(f11_rec + 16 + 4 * (pre + j)) : "memory");
      const uint32_t hh = r & 1u, k = (r >> 1) & 0x1FFFu, sg = (r >> 21) & 1u, lbv = (r >> 22) & 0xFFu;
      const uint32_t e7 = (r >> 14) & 127u;
      const float wv = __uint_as_float(((sg << 15) | (e7 << 8) | lbv) << 16);
      const float vv = __uint_as_float(((sg << 15) | (b7 << 8) | lbv) << 16);
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int t = split ? e : 8 * i + 2 * cc + e;
          if (t < m) {
            unsigned short xs;
            asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(xb + (size_t)t * K + k));
            const float xf = __uint_as_float((uint32_t)xs << 16);
            float& d = sc[i][hh * 2 + e];
            d = fmaf(xf, wv, d);
            d = fmaf(xf, -vv, d);
          }
        }
    }
    if (split) {
#pragma unroll
      for (int q = 0; q < 4; q++) { sc[0][q] += __shfl_xor_sync(0xffffffffu, sc[0][q], 1); sc[0][q] += __shfl_xor_sync(0xffffffffu, sc[0][q], 2); }
      if (cc == 0) { acc[0][0][0] += sc[0][0]; acc[0][0][1] += sc[0][1]; acc[0][0][2] += sc[0][2]; acc[0][0][3] += sc[0][3]; }
    } else {
#pragma unroll
      for (int i = 0; i < MT; i++) { acc[0][i][0] += sc[i][0]; acc[0][i][1] += sc[i][1]; acc[0][i][2] += sc[i][2]; acc[0][i][3] += sc[i][3]; }
    }
  };
  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");
#pragma unroll 1
    for (int n0 = 0; n0 < (mw ? 0 : KUC); n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) step(s, n0 + s);
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
    }
  } else {
    for (int n0 = 0; n0 < nu; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) {
        if (n0 + s >= nu) break;
        step(s, n0 + s);
      }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
    }
  }
#if defined(RD_PROBE_LATEWAIT) && defined(RD_ER4)
  if constexpr (AB_NOESC && !VE) { if (er.x == 0x7ffffffeu) never(); }   // probe: consume the record word after the loop
#endif
#ifdef RD_TL3
  RDT(6)   // (TL3 probes) loop end before the VE pass
#endif
  if constexpr (VE && !SWE) {
#ifdef RD_ER4
    uint32_t vr = er.x;
    if constexpr (RS) {
      __syncwarp();
      mbar_wait_cl(rs_bar, 0);
      uint32_t t_;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(t_) : "r"(rs_slot) : "memory");
      vr = lane < RD_ESR ? t_ : 0xFFFFFFFFu;
    }
    const uint32_t valid = __ballot_sync(0xffffffffu, lane < RD_ESR && vr != 0xFFFFFFFFu);
    const int ne = __popc(valid);                    // records sit in lanes 0 .. ne - 1
    const uint32_t b7v = base4 & 0x7Fu;
    const __nv_bfloat16* xk0 = x + (size_t)(kb0 + u0) * 64;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
      uint32_t A[4];
      auto pairof = [&](uint32_t r) {               // (w, -v) as bf16x2: low half column 2j, high half column 2j + 1
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t w = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
        return w | (nv << 16);
      };
      const uint32_t pa = pairof(ra), pb = pairof(rb);
      A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
      A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
      A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
      A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
      const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int t = 8 * i + g;
        unsigned short xa = 0, xb = 0;
        if constexpr (VEP || VEG) {
          const uint32_t pv = vpx[(j0 >> 3) & 1][i];
          xa = (unsigned short)(pv & 0xFFFFu); xb = (unsigned short)(pv >> 16);
        } else {
          if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk0 + (size_t)t * K + ka));
          if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk0 + (size_t)t * K + kbb));
        }
        const uint32_t b0 = (uint32_t)xa | ((uint32_t)xa << 16), b1 = (uint32_t)xb | ((uint32_t)xb << 16);
        mma16816(acc[0][i], A, b0, b1);
      }
    }
#endif
  }
  if constexpr (SWE) {
#ifdef RD_ER4
    if (mw) {
      // side warp: every record of the CTA (warp q's records sit in lanes 0 .. n_q - 1 of its RD_ESR slots), compacted
      // 32 per round: lane j takes record r0 + j and stages its x[t][k] (all loads at once), row, w and -v in shared
      // memory; then lane t walks the round's records in order and adds x (-v) and x w into the cancel / escape sums
      // of token t (one writer per sum: no atomics, a fixed order; products exact in FP32, one nonzero term per
      // probe-row output)
      constexpr int SWT = MT * 8, SWN = WR * 16 * SWT;
      float* swc = (float*)((char*)red + red_bytes0(MT, WK, S, RT, WR, OPT));
      float* sxs = swc + 2 * SWN;                    // [32][SWT] staged x
      int* srow = (int*)(sxs + 32 * SWT);            // [32] rows, then [32] w, [32] -v (floats)
      float* sw_ = (float*)(srow + 32);
      float* snv = sw_ + 32;
      for (int i = lane; i < 2 * SWN; i += 32) swc[i] = 0.f;
      uint32_t rr[NW];
#pragma unroll
      for (int q = 0; q < NW; q++) {
        rr[q] = 0xFFFFFFFFu;
        if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(rr[q]) : "l"(esc + ((size_t)blockIdx.x * NW + q) * RD_ESR + lane));
      }
      int tot = 0;
#pragma unroll
      for (int q = 0; q < NW; q++) tot += __popc(__ballot_sync(0xffffffffu, rr[q] != 0xFFFFFFFFu));
      const uint32_t b7v = base4 & 0x7Fu;
      for (int r0 = 0; r0 < tot; r0 += 32) {
        const int pos = r0 + lane, nr = min(32, tot - r0);
        uint32_t rec = 0xFFFFFFFFu;
        int qq = 0, pre = 0;
#pragma unroll
        for (int q = 0; q < NW; q++) {
          const int nq = __popc(__ballot_sync(0xffffffffu, rr[q] != 0xFFFFFFFFu));
          const uint32_t v_ = __shfl_sync(0xffffffffu, rr[q], (pos - pre) & 31);
          if (pos >= pre && pos < pre + nq) { rec = v_; qq = q; }
          pre += nq;
        }
        __syncwarp();
        if (rec != 0xFFFFFFFFu) {
          const int wkq = WR > 1 ? qq / WR : qq, wrq = WR > 1 ? qq % WR : 0;
          const int kq = (kb0 + (wkq * KBc) / WK) * 64 + (int)((rec >> 4) & 1023u);
          const uint32_t hb = (rec >> 14) & 0xFFu, lb = (rec >> 22) & 0xFFu;
          unsigned short xs[SWT];
#pragma unroll
          for (int t = 0; t < SWT; t++) {
            xs[t] = 0;
            if (t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs[t]) : "l"(x + (size_t)t * K + kq));
          }
#pragma unroll
          for (int t = 0; t < SWT; t++) sxs[lane * SWT + t] = __uint_as_float((uint32_t)xs[t] << 16);
          srow[lane] = wrq * 16 + (int)(rec & 15u);
          sw_[lane] = __uint_as_float(((hb << 8) | lb) << 16);
          snv[lane] = __uint_as_float(((((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb) << 16);
        }
        __syncwarp();
        if (lane < m && lane < SWT) {
          for (int j = 0; j < nr; j++) {
            const int rw = srow[j];
            const float xv = sxs[j * SWT + lane];
            swc[rw * SWT + lane] += xv * snv[j];
            swc[SWN + rw * SWT + lane] += xv * sw_[j];
          }
        }
        __syncwarp();
      }
    }
#endif
  }
  if constexpr (MWX) {
    if (mw) {
      // mini warp mr: row 16 G + 2 blockIdx + mr of the permuted matrix (escape-free), units after the main stream
      // MW2: every unit of the warp's row is cp.async'ed into its own shared-memory slot at t = 0 (one commit group
      // per unit, so unit u is consumed as soon as it lands); m == 1 prefetches the next unit's x one step ahead
      constexpr int MWU = KUC * WK / 16;              // mini units per row (K / 1024; host-checked KB == KUC WK)
      const int mr = warp - NW;
      const size_t mainb = (size_t)gridDim.x * NW * ((size_t)KUC * UB + (ub0 - UB));
      const uint8_t* mp = w + mainb + ((size_t)blockIdx.x * 2 + mr) * MWU * 1536 + lane * 16;
      const uint32_t msm = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + NW * CP * RT * SLB
                           + mr * MWU * 1536 + lane * 16;
#pragma unroll
      for (int u = 0; u < MWU; u++) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(msm + u * 1536), "l"(mp + (size_t)u * 1536) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(msm + u * 1536 + 512), "l"(mp + (size_t)u * 1536 + 512) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(msm + u * 1536 + 1024), "l"(mp + (size_t)u * 1536 + 1024) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
      const uint32_t b7m = base4 & 0x7Fu;
      float am[MT * 8];
#pragma unroll
      for (int t = 0; t < MT * 8; t++) am[t] = 0.f;
      uint4 xn[4];
      if (m == 1) { const __nv_bfloat16* q = x + lane * 32; xn[0] = ldx(q); xn[1] = ldx(q + 8); xn[2] = ldx(q + 16); xn[3] = ldx(q + 24); }
#pragma unroll 1
      for (int u = 0; u < MWU; u++) {
        cp_wait_dyn(MWU - 1 - u);
        uint4 q0, q1, q2;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(msm + u * 1536) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(msm + u * 1536 + 512) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q2.x), "=r"(q2.y), "=r"(q2.z), "=r"(q2.w) : "r"(msm + u * 1536 + 1024) : "memory");
        const uint32_t lbw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w}, nbw[4] = {q2.x, q2.y, q2.z, q2.w};
        float wf[32];
#pragma unroll
        for (int j = 0; j < 32; j++) {
          const uint32_t lb = (lbw[j >> 2] >> (8 * (j & 3))) & 0xFFu, nb = (nbw[j >> 3] >> (4 * (j & 7))) & 0xFu;
          const uint32_t hb = ((nb & 8u) << 4) | ((nb & 7u) + b7m);
          wf[j] = __uint_as_float(((hb << 8) | lb) << 16);
        }
        const int kb_ = u * 1024 + lane * 32;
        if (m == 1) {
          const uint32_t xw[16] = {xn[0].x, xn[0].y, xn[0].z, xn[0].w, xn[1].x, xn[1].y, xn[1].z, xn[1].w,
                                   xn[2].x, xn[2].y, xn[2].z, xn[2].w, xn[3].x, xn[3].y, xn[3].z, xn[3].w};
          if (u + 1 < MWU) { const __nv_bfloat16* q = x + kb_ + 1024; xn[0] = ldx(q); xn[1] = ldx(q + 8); xn[2] = ldx(q + 16); xn[3] = ldx(q + 24); }
          float sacc = am[0];
#pragma unroll
          for (int j = 0; j < 16; j++) {
            sacc = fmaf(wf[2 * j], __uint_as_float(xw[j] << 16), sacc);
            sacc = fmaf(wf[2 * j + 1], __uint_as_float(xw[j] & 0xFFFF0000u), sacc);
          }
          am[0] = sacc;
        } else {
#pragma unroll
        for (int t = 0; t < MT * 8; t++) {
          if (t < m) {
            const __nv_bfloat16* q = x + (size_t)t * K + kb_;
            const uint4 xa = ldx(q), xb = ldx(q + 8), xc = ldx(q + 16), xd = ldx(q + 24);
            const uint32_t xw[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w, xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
            float sacc = am[t];
#pragma unroll
            for (int j = 0; j < 16; j++) {
              sacc = fmaf(wf[2 * j], __uint_as_float(xw[j] << 16), sacc);
              sacc = fmaf(wf[2 * j + 1], __uint_as_float(xw[j] & 0xFFFF0000u), sacc);
            }
            am[t] = sacc;
          }
        }
        }
      }
#pragma unroll
      for (int t = 0; t < MT * 8; t++) {
        float v_ = am[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v_ += __shfl_xor_sync(0xffffffffu, v_, o);
        if (lane == 0 && t < 16) mres_s[mr * 16 + t] = v_;
      }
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
    for (int i = 0; i < MT; i++) if (!mw) r4[warp * (RT * MT * 32) + (r * MT + i) * 32 + lane] = make_float4(acc[r][i][0], acc[r][i][1], acc[r][i][2], acc[r][i][3]);
  if constexpr (MINI) r4[NW * NI + warp * 32 + lane] = make_float4(accm[0], accm[1], accm[2], accm[3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  RDT(3)
#ifdef RD_TL2
  long long ck0_ = clock64();
#endif
  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if constexpr (SWE) {   // side warp sums: rows (strip-in-CTA r) 16 r + g / + 8, tokens 8 i + 2 cc / + 1
      constexpr int SWT = MT * 8, SWN = WR * 16 * SWT;
      const float* swc = (const float*)((const char*)red + red_bytes0(MT, WK, S, RT, WR, OPT));
      const int ln_ = idx & 31, i_ = (idx >> 5) % MT, r_ = (idx >> 5) / MT;
      const float* cn = swc + (r_ * 16 + (ln_ >> 2)) * SWT + 8 * i_ + 2 * (ln_ & 3);
      v.x += cn[0]; v.y += cn[1]; v.z += cn[8 * SWT]; v.w += cn[8 * SWT + 1];
      v.x += cn[SWN]; v.y += cn[SWN + 1]; v.z += cn[SWN + 8 * SWT]; v.w += cn[SWN + 8 * SWT + 1];
    }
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
#ifdef RD_TL2
    long long ck1_ = 0;
    if (idx == 0) { asm volatile("" :: "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)); ck1_ = clock64(); rd_tl[blockIdx.x * 8 + 6] = ck1_ - ck0_; }
#endif
    const int rA = (MINI || MWX) ? (int)rmA : row, rB = (MINI || MWX) ? (int)rmB : row + 8;   // MINI / MW: rows through the host table
    if (tok < m) { out[(size_t)tok * N + rA] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + rB] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + rA] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + rB] = __float2bfloat16_rn(v.w); }
#ifdef RD_TL2
    if (idx == 0) rd_tl[blockIdx.x * 8 + 7] = clock64() - ck1_;
#endif
  }
  if constexpr (MWX) {    // threads NI .. NI + 31: the mini warps' row sums (j < m: row 0, token j; m <= j < 2 m: row 1)
    const int j = (int)threadIdx.x - NI;
    if (j >= 0 && j < 2 * m && j < 32) {
      const int r_ = j / m, t = j % m;
      out[(size_t)t * N + (r_ ? rmB : rmA)] = __float2bfloat16_rn(mres_s[r_ * 16 + t]);
    }
  }
  if constexpr (MINI) {   // threads NI .. NI + 31: the mini rows (lanes cc == 0 hold rows 0 / 1 of tokens g, g + 8)
    const int j = (int)threadIdx.x - NI;
    if (j >= 0 && j < 32) {
      const float4* rm4 = r4 + NW * NI;
      float4 v = rm4[j];
#pragma unroll
      for (int q = 1; q < NW; q++) { const float4 u = rm4[q * 32 + j]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      if ((j & 3) == 0) {
        const int t = j >> 2;
        if (t < m) { out[(size_t)t * N + rmA] = __float2bfloat16_rn(v.x); out[(size_t)t * N + rmB] = __float2bfloat16_rn(v.y); }
        if (MT > 1 && t + 8 < m) { out[(size_t)(t + 8) * N + rmA] = __float2bfloat16_rn(v.z); out[(size_t)(t + 8) * N + rmB] = __float2bfloat16_rn(v.w); }
      }
    }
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
  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
  const int rs = (int)(base >> 8);   // F11: bytes per warp record block
// D9 bit 5: compile-time unit count KB / (CS WK) (every warp the same; escape records issued first)
// (codes with bits >= 6 set only match the RDX list below)
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)                                                               \
  if ((D9 >> 6) == 0 && MT == mt && ST == stg && WK == wk && CS == cs && RT == rt && (D9 & 1) == d9 && ((D9 >> 1) & 1) == xj && \
      (((D9 >> 2) & 1) ? 32 / wk : 1) == ob && ((D9 >> 3) & 3) == cp &&                                               \
      (((D9 >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                               \
    auto kf = rd::kern<mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc>;                                                    \
    const int smem = (wk + cs - 1) * rt * mt * 32 * 16 + wk * cp * rt * 1536;                                       \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { kf<<<strips / rt, wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, 0); return; }        \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0);                                            \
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
    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0) + ((opt_ & 4194304) ? 2 * (int)(KB / 16) * 1536 : 0); \
    TORCH_CHECK(!(opt_ & (2048 | 16384)) || (rs > 0 && rs % 16 == 0 && KB / (cs * wk) <= 16), "rd F11 / ED: record block / units"); \
    const int strips_ = (opt_ & (2097152 | 4194304)) ? N / 18 : strips;   /* MINI / MW: 18 rows per CTA */       \
    TORCH_CHECK(strips_ % wr_ == 0, "rd: strips % WR");                                                              \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { kf<<<strips_ / wr_, wk * wr_ * 32 + ((opt_ & 4194304) ? 64 : 0) + ((opt_ & 8388608) ? 32 : 0), smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim = dim3(wk * wr_ * 32 + ((opt_ & 8388608) ? 32 : 0)); lc.dynamicSmemBytes = smem; \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs);                                           \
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
CPP_SRC = r"""void qb3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor escx, torch::Tensor ll, int64_t base, int64_t G, int64_t P, int64_t MT, int64_t CP, int64_t XS, int64_t ABL, torch::Tensor dbg, int64_t pu);
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);
"""
SHAPES = [(1, [(2, 1, 24, 1), (2, 1, 24, 2), (2, 1, 24, 3), (2, 2, 24, 2), (2, 1, 56, 2), (2, 2, 56, 1), (2, 1, 25, 0)]), (8, [(2, 1, 24, 1), (2, 1, 24, 2), (2, 1, 56, 1), (2, 1, 56, 2), (2, 2, 56, 1), (2, 1, 25, 0), (2, 1, 57, 0)]), (16, [(2, 1, 24, 1), (2, 2, 56, 1), (2, 1, 25, 0)])]
PICKS = {1: (1, 1, 16, 1, 137447342197), 8: (1, 1, 16, 1, 8389349), 16: (2, 1, 4, 4, 8438883)}
TLC = [(1, (2, 1, 24, 2)), (8, (2, 1, 24, 1)), (8, (2, 1, 56, 1))]
NEAR = [(3, (2, 1, 24, 2)), (5, (2, 1, 56, 1)), (9, (2, 1, 24, 1)), (13, (2, 2, 56, 1))]

_OUT = []
atexit.register(lambda: print("\n".join(["[QB-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


def mt_of(m):
    return 1 if m <= 8 else 2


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


def plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):
    """VE escape records for rd (code bit 23): per (CTA, warp) as plan_rd, record = row % 16 | k << 4 | hb << 14 |
    low << 22 with k within the warp's k range; [G * NW, ESR] int32, -1 sentinels."""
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
    G, NW = (S // WR) * CS, WK * WR
    gid = ((strip // WR) * CS + rank) * NW + w * WR + strip % WR
    kloc = n * 64 + cols % 64
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "VE: warp k range above 1024"
    rec = (rows % 16) | (kloc << 4) | (hb.long() << 14) | (lb.long() << 22)
    order = torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]
    cnt = torch.bincount(gid, minlength=G * NW)
    assert cnt.numel() == G * NW and int(cnt.max()) <= ESR, "VE: too many escapes in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * NW, ESR), -1, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def _slot_table(gid, words, ngroups, cap, fill):
    """records grouped by gid into [ngroups][cap] slots (in order); words = list of int64 tensors (one table each)."""
    order = torch.argsort(gid, stable=True)
    gid = gid[order]
    cnt = torch.bincount(gid, minlength=ngroups)
    mx = int(cnt.max()) if gid.numel() else 0
    if mx > cap:
        raise ValueError(f"qb3: {mx} escape records in one group (cap {cap})")
    start = torch.zeros(ngroups + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    tabs = []
    for wd, f in zip(words, fill):
        t = torch.full((ngroups, cap), f, dtype=torch.int64)
        t[gid, pos] = wd[order]
        tabs.append(t)
    return tabs, mx


def qb_pack3(comp, G=132, P=11):
    """v3 (src/m32qb3.cu): stream as qb_pack ([KU + 1][G][16][1536], step 0 = each warp's extra unit); esc [G][16][16]
    main-strip records (row % 16 | k << 4 | hb << 14 | lb << 22, k within the warp's k range); escx:
    extra-strip records per strip, at most 64 (escx [NE][2][64]: word 0 row % 16 | k << 4 with k within K, -1 = none;
    word 1 hb | lb << 8)."""
    units = comp["units"]
    S, KB = comp["S"], comp["KB"]
    NE = S - G
    assert NE * P == G and KB % 16 == 0 and comp["K"] <= 8192, "qb3: G = (S - G) P, KB % 16 == 0, K <= 8192"
    KU = KB // 16
    dev = units.device
    st = torch.zeros((KU + 1, G, 16, 1536), dtype=torch.uint8, device=dev)
    st[1:] = units[:G].view(G, 16, KU, 1536).permute(2, 0, 1, 3)
    kp = [(p * KB) // P for p in range(P + 1)]
    for c in range(G):
        e, p = G + c // P, c % P
        n = kp[p + 1] - kp[p]
        assert n <= 16, "qb3: a piece has more k-blocks than warps"
        st[0, c, :n] = units[e, kp[p]:kp[p + 1]]
    rows, cols = comp["rows"].cpu().long(), comp["cols"].cpu().long()
    hb, lb = comp["hb"].cpu().long(), comp["lb"].cpu().long()
    strip, kb = rows // 16, cols // 64
    ism = strip < G
    wm = kb[ism] // KU
    rec = (rows[ism] % 16) | ((cols[ism] - wm * KU * 64) << 4) | (hb[ism] << 14) | (lb[ism] << 22)
    (tab,), mx_main = _slot_table(strip[ism] * 16 + wm, [rec], G * 16, 16, [-1])
    ex = ~ism
    (t0, t1), mx_x = _slot_table(strip[ex] - G, [(rows[ex] % 16) | (cols[ex] << 4), hb[ex] | (lb[ex] << 8)], NE, 64, [-1, 0])
    esc = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32).contiguous().to(dev)
    escx = torch.stack([t0, t1], dim=1).to(torch.int32).contiguous().to(dev)
    # HX (option 16): each piece's records (row % 16 | k << 4 | hb << 14 | lb << 22, k within the piece, at most 32) in
    # slot 15 of its CTA's step-0 area (unused: np <= 15), loaded by the helper with its units
    assert max(kp[q + 1] - kp[q] for q in range(P)) <= 15, "qb3 HX: slot 15 must be free"
    kpt = torch.tensor(kp, dtype=torch.int64)
    kbx = kb[ex]
    px = torch.searchsorted(kpt, kbx, right=True) - 1
    recp = (rows[ex] % 16) | ((cols[ex] - kpt[px] * 64) << 4) | (hb[ex] << 14) | (lb[ex] << 22)
    (tp,), mx_p = _slot_table((strip[ex] - G) * P + px, [recp], G, 32, [-1])
    tp = torch.where(tp >= 2 ** 31, tp - 2 ** 32, tp).to(torch.int32).contiguous()
    st[0, :, 15, :128] = tp.view(torch.uint8).view(G, 128).to(dev)
    return dict(stream=st.contiguous(), esc=esc, escx=escx, G=G, P=P, NE=NE, max_main=mx_main, max_extra=mx_x, max_piece=mx_p)


def qb_ll(G=132, P=11, MT=2, device="cuda"):
    """LL exchange buffer for the extra pieces: [NE P][MT][32][4] 8-byte words (zeroed once; tags reset by the kernel)."""
    NE = G // P
    return torch.zeros(NE * P * MT * 32 * 4, dtype=torch.int64, device=device)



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


def _onehot(cols, m, K, dev):
    x = torch.zeros((m, K), device=dev)
    for i, c in enumerate(cols[:m]):
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)


def _check(fn, wd, ucols, m, dev):
    """one-hot rows on every distinct escape column (batches of m) bitwise vs the bf16-rounded FP64 reference; judge rule
    (rel L2 <= 1e-2, rows <= 5e-2 with the 0.1 floor, probe rows <= 1e-3) on normal / outlier inputs, 3 replays each."""
    N, K = wd.shape
    out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
    nbad = 0
    gen = torch.Generator().manual_seed(7)
    for b0 in range(0, len(ucols), m):
        cs = ucols[b0:b0 + m]
        cs = cs + torch.randint(K, (m - len(cs),), generator=gen).tolist()
        x = _onehot(cs, m, K, dev)
        out.fill_(float("nan")); fn(x, out); torch.cuda.synchronize()
        r = (x.double() @ wd.t()).to(torch.bfloat16).double()
        if float((out.double() - r).abs().nan_to_num(1e30).max()) != 0.0:
            nbad += 1
    if nbad:
        return False, f"{nbad} escape batches not exact"
    worst = 0.0
    for sd, outl in ((11, False), (13, True)):
        x = _inputs(m, sd, outl, dev, K)
        ref = x.double() @ wd.t()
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
    return True, f"exact ({(len(ucols) + m - 1) // m} esc batches) relL2 {worst:.1e}"


def _probe(weights, t_start):
    dev = weights["qkv_gate"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("qb_probe_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["qb3_run", "rd_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DRD_NO_LEGACY",
                                         "-DRD_ER4", "-DRD_ESR=16"],
                      extra_ldflags=["-lcuda"], verbose=False)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    _p(f"[QB] {torch.cuda.get_device_name(dev)} SMs {nsm} compiled {time.time() - t0:.0f}s")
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
    w = weights["qkv_gate"].contiguous()
    N, K = w.shape
    wd = w.double()
    comp = compress_bf16(w)
    KB, S = comp["KB"], comp["S"]
    ucols = torch.unique(comp["cols"]).tolist()
    pk = None
    if nsm != 132:
        _p(f"[QB] qb3 needs 132 SMs (has {nsm}): rd only")
    else:
        try:
            pk = qb_pack3(comp)
            _p(f"[QB] qkv escapes {comp['rows'].numel()} ({len(ucols)} cols); max per main warp {pk['max_main']}/16, "
               f"per piece {pk['max_piece']}/32")
        except Exception as ex:
            _p(f"[QB] qb_pack3 failed: {str(ex)[:150]}")
    ll = qb_ll(MT=2, device=dev)
    rdc = {}

    def qb_fn(m, c, dbg=None):
        cp, xs, opt, pu = c
        d = nodbg if dbg is None else dbg
        return lambda x, out: ext.qb3_run(pk["stream"], x, out, pk["esc"], pk["escx"], ll, comp["base"], 132, 11, mt_of(m), cp, xs, opt, d, pu)

    def rd_fn(m):
        MT, ST, WK, CS, code = PICKS[m]
        KU = KB // CS // WK
        if (WK, CS) not in rdc:
            un = comp["units"].view(S, CS, WK, KU, 1536).permute(3, 0, 1, 2, 4).reshape(KU, S * CS * WK, 1536).contiguous()
            esc = plan_rd_ve(S, KB, WK, CS, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu(), 1).to(dev)
            rdc[(WK, CS)] = (un, esc)
        un, esc = rdc[(WK, CS)]
        return lambda x, out: ext.rd_run(un, x, out, esc, KB, comp["base"], MT, ST, WK, CS, 1, code)

    # exactness: every config on every escape column; then all exact configs as graphs, interleaved replays
    ok_cfg = {}
    for m, cl in SHAPES:
        for c in [None] + cl:
            if c is not None and (pk is None or c[2] & 3):
                continue
            nm = "rd" + str(PICKS[m]) if c is None else f"qb3{c}"
            try:
                ok, msg = _check(rd_fn(m) if c is None else qb_fn(m, c), wd, ucols, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:120]
            ok_cfg[(m, c)] = ok
            _p(f"[QB] check m={m} {nm}: {'OK' if ok else 'FAIL'} {msg}")
    for m, c in NEAR:
        if pk is None or time.time() - t_start > 150:
            break
        try:
            ok, msg = _check(qb_fn(m, c), wd, ucols, m, dev)
        except Exception as ex:
            ok, msg = False, str(ex)[:120]
        _p(f"[QB] check near m={m} qb3{c}: {'OK' if ok else 'FAIL'} {msg}")
    if pk is not None:
        gl, keep = [], []
        for m, cl in SHAPES:
            for c in cl:
                if c[2] & 3 or not ok_cfg.get((m, c)):
                    continue
                x = _onehot(ucols[(7 * m + c[3]) % len(ucols):][:m] + ucols[:m], m, K, dev)
                out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
                r = (x.double() @ wd.t()).to(torch.bfloat16).double()
                keep.extend([x, out])
                gl.append((out, r, _graph(lambda f=qb_fn(m, c), x=x, out=out: f(x, out))))
        bad = 0
        for it in range(10):
            for out, r, g in (gl if it % 2 == 0 else gl[::-1]):
                out.fill_(float("nan")); g.replay(); torch.cuda.synchronize()
                bad += float((out.double() - r).abs().nan_to_num(1e30).max()) != 0.0
        _p(f"[QB] graph replays: {len(gl)} graphs x 10 interleaved, {bad} not exact")
        del gl, keep
    _p(f"[QB] checks done {time.time() - t_start:.0f}s")
    # timing per m (t = graph - gfix)
    for m, cl in SHAPES:
        if time.time() - t_start > 210:
            _p(f"[QB] time budget: skipping m={m}")
            continue
        named, keep = [], []
        for c in [None] + cl:
            if c is not None and (pk is None or not (c[2] & 3 or ok_cfg.get((m, c)))):
                continue
            if c is None and not ok_cfg.get((m, None)):
                continue
            f = rd_fn(m) if c is None else qb_fn(m, c)
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            nm = f"rd{PICKS[m]}" if c is None else f"qb3{c}" + (" DIAG" if c[2] & 3 else "")
            named.append((nm, _graph(lambda f=f, x=x, out=out: f(x, out))))
        gs = [g for _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm))
        base = [t for t, _, _, nm in rows if nm.startswith("rd")]
        _p(f"[QB] == qkv m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} x {RN} [min..max]; d = t - rd)")
        for t, a, b, nm in sorted(rows):
            _p(f"[QB] {t:6.2f} [{a:6.2f}..{b:6.2f}] d {t - base[0] if base else 0.0:+.2f} {nm}")
        del named, gs, keep
    # timelines (globaltimer per CTA, us from the first CTA start: min/median/max over CTAs, median of 9 replays)
    for m, c in TLC:
        if pk is None or time.time() - t_start > 240 or not ok_cfg.get((m, c)):
            continue
        try:
            dbg = torch.zeros(132 * 16, dtype=torch.int64, device=dev)
            f = qb_fn(m, c, dbg)
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            g = _graph(lambda: f(x, out))
            vals, rnds = [], []
            for _ in range(9):
                dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                a_ = dbg.view(132, 16).double()
                rnds.append(a_[:, 7].clone())
                vals.append(torch.where(a_ > 0, (a_ - a_[:, 0].min()) / 1e3, torch.full_like(a_, float("nan"))))
            v = torch.stack(vals).nanmedian(dim=0).values
            sms = len(set(int(s_) for s_ in dbg.view(132, 16)[:, 5].tolist()))
            comb = torch.tensor([i % 11 == 10 for i in range(132)], device=dev)

            def st3(k, sel=None):
                col = v[:, k] if sel is None else v[sel, k]
                col = col[~torch.isnan(col)]
                return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
            rc = torch.stack(rnds)[:, comb]
            _p(f"[QB] TL m={m} qb3{c} SMs {sms}: unit0 {st3(1)} | piece {st3(4)} | publish {st3(6, ~comb)} | r1 {st3(9, comb)} | "
               f"polled {st3(10, comb)} | combined {st3(6, comb)} (rounds {int(rc.max())}) | loop {st3(2)} | end {st3(3)}")
            del g
        except Exception as ex:
            _p(f"[QB] TL m={m} failed: {str(ex)[:120]}")
    _p(f"[QB] done {time.time() - t_start:.0f}s")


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
        _p(f"[QB] probe failed: {str(e)[:300]}")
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
