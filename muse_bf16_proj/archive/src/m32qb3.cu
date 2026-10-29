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
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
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
