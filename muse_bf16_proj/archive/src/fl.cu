// fl: small-m GEMV / skinny GEMM (m <= 8 now: MT = 1 n8 token tile) on 12-bit compressed weights (rd's unit format and
// D9 decode), with lockstep chunks streamed through a TMA (cp.async.bulk) shared-memory ring.
//
// CTA = NW consumer warps + 1 producer warp; it owns SPC whole 16-row strips (no cross-CTA reduction). WPS = NW / SPC
// warps per strip: warp w = sw WPS + kq takes NC units of strip sw, chunk c holding k-block c WPS + kq (KL 0,
// interleaved: chunk c = all of the CTA's strips x one contiguous k-range) or kq NC + c (KL 1, blocked as in rd: chunk c
// = all strips x WPS k-blocks NC apart). A chunk = the NW units of step c, stored contiguously (NW x 1536 B in warp
// order). A stage = UPS consecutive chunks (one bulk copy of SB = UPS NW 1536 B; PC 1: one copy per chunk, each on its
// own full barrier). One producer thread streams the CTA's NS = NC / UPS stages through an R-slot ring (full / empty
// mbarriers, the first R stages issued at t = 0); every consumer warp takes its unit of each chunk in lockstep, so
// per-warp DRAM skew cannot build up, and the whole CTA works on one chunk's k-blocks at a time (one x tile per chunk,
// shared by all warps of the CTA: the hook for m = 16 / 32, x tiles in the ring stage; KL 1 tiles need a 3-D tensor map).
// A slot is released as soon as the warps have its units in registers (decode and mma run after the release).
// Stream layout (fl_pack): CTA b's region = [records RB = NW ESR 4 B][stage 0]..[stage NS - 1] (SO 1: [G][records +
// stage 0], then [NS - 1][G][stage]); the records ride in stage 0's bulk copy (same DRAM rows, same barrier): a separate
// record read is a scattered side read that DRAM serves late behind the weight stream (rd's escape starvation).
// x modes (XM): even = L1-cached fragment loads (rd's ldx) XD = 1 + XM / 2 chunks ahead, chunk 0's issued before the
// weight stream starts; odd = all m rows in shared memory by one bulk copy at t = 0 (m = 1: 16 KB for K = 8192), the
// producer starting the weight stream at once (1), only after x landed (3), or after stage 0 is issued (5); 8 = x tiles
// in the ring: each stage's m x (UPS WPS 64) tile is copied right before the stage's weights, on the same barrier.
// H100 timelines: x read at t = 0 by every CTA arrives late (whole-x copy ~2.5 us, alone ~1.5 us; first L1 fragments up
// to ~5 us behind the weight burst) and the full ring blocks the producer meanwhile; 5 (stream stage 0, then wait for x)
// was the best compromise for qkv, per-stage tiles (8) were slower overall on the H100.
// Escapes (rd VE): an escape decodes as offset 0 (v); one mma per 8 escapes adds x w - x v (A = (w, -v) pairs in virtual
// k columns, B = x[t][k] twice). Records [CTA][NW][ESR] u32 = row % 16 | kl << 4 | hb << 14 | low << 22 (kl = c 64 +
// k % 64, -1 = none). smem x: the correction runs right after stage 0 (records and x in shared memory, off the tail);
// L1 x: its x values are gathered at stage NS - 2 (x is hot in L1 / L2 by then), the correction runs after the loop.
// Epilogue: every warp puts its partials into its own (consumed) unit area of the last ring slot, consumer barrier, the
// WPS partials of each strip are summed and stored as bf16.
// Weights stay lossless (12-bit units + exact escape correction), FP32 accumulation everywhere.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef FL_ABL
// diagnostics only (inexact): 1 no decode / mma, 2 no unit reads (wait + release only), 4 constant x (no x reads),
// 8 no VE pass, 16 no cross-warp reduction (each strip's first warp stores its own partial)
#define FL_ABL 0
#endif
namespace fl {
#define FL_DEV __device__ __forceinline__
FL_DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FL_DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
FL_DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
FL_DEV void bar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }
FL_DEV void bar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
// expected bytes without an arrive (a second copy group on a count-1 barrier: the phase's one arrive comes last)
FL_DEV void bar_expect_only(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
FL_DEV void bar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(ph) : "memory");
}
FL_DEV void bar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
// global -> shared bulk copy completing on an mbarrier (_ef: L2 evict-first hint for the streamed weights)
FL_DEV void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
FL_DEV void bulk_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
FL_DEV uint4 lds4(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
// x loads from global memory use plain ld.global, NOT the read-only path: in this kernel (bulk copies streaming into the
// SM's shared memory) ld.global.nc x fragment loads returned wrong data in ~1 of 150 launches under a back-to-back stress
// test (scratch/agent_fl/stress.py: one unit of one strip wrong, rerun of the same input correct; with or without a
// "memory" clobber), plain ld.global 0 of 1800. rd's identical .nc loads (no bulk copies) passed the same stress.
// FL_XLD 1 restores .nc (diagnostics only).
#ifndef FL_XLD
#define FL_XLD 0
#endif
FL_DEV uint4 ldx(const void* p) {
  uint4 v;
  if constexpr (FL_XLD == 1) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  else asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
FL_DEV unsigned short ldx16(const void* p) {
  unsigned short v;
  if constexpr (FL_XLD == 1) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
  else asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
#ifdef FL_TL
// per-CTA timeline [CTA][48] (globaltimer ns): 0 start, 1 stage 0 done (warp 0), 2 loop end (warp 0), 3 partials in
// shared memory (after the consumer barrier), 4 end (thread 0), 5 SM id, 6 loop end of the last consumer warp (max);
// 8 + s: stage s's full barrier passed (warp 0); 24 + s: stage s's copy issued (producer)
__device__ long long fl_tl[4096 * 48];
FL_DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
#define FLT(k) if (threadIdx.x == 0) { fl_tl[blockIdx.x * 48 + (k)] = gtime(); }
#define FLTW(k) if (lane == 0) { fl_tl[blockIdx.x * 48 + (k)] = gtime(); }
#else
#define FLT(k)
#define FLTW(k)
#endif

// shared memory: [barriers 256 B][records RB][ring R x SB][x: odd XM all of x (m K 2 B), XM 8 R tile slots (m UPS WPS
// 128 B each)]; the records sit right before slot 0, so the first stage's copy ([records][stage 0] in global memory)
// lands both with one bulk copy
template <int NW, int ESR>
__host__ __device__ constexpr int ring_off() { return 256 + NW * ESR * 4; }

template <int NW, int SPC, int NC, int UPS, int R, int XM, int ESR, int SO, int OB, int PC, int KL>
__global__ void __launch_bounds__((NW + 1) * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                           __nv_bfloat16* __restrict__ out, int m, int N, int K, uint32_t base4) {
  constexpr int WPS = NW / SPC;                      // warps per strip
  // k layout: KL 0 = interleaved (warp kq takes k-blocks c WPS + kq: chunk c = one contiguous k-range), KL 1 = blocked
  // (k-blocks kq NC + c, rd-like: chunk c's x is spread over all of x instead of one contiguous 2 KB that every CTA reads
  // at the same time). On the H100 KL 1 did not remove the late first x (see the x modes above).
  constexpr int KST = KL ? 1 : WPS;                  // k-block step from chunk to chunk
  constexpr int CB = NW * 1536;                      // chunk bytes (one unit per warp)
  constexpr int SB = UPS * CB;                       // stage bytes (one bulk copy; PC: UPS chunk copies, one barrier each)
  constexpr int NS = NC / UPS;                       // stages per CTA
  constexpr int RB = NW * ESR * 4;                   // record bytes per CTA
  constexpr int RO = ring_off<NW, ESR>();
  constexpr int XO = RO + R * SB;
  static_assert(NW % SPC == 0 && NC % UPS == 0 && NC <= 16, "fl: layout (record k_local = c 64 + k % 64 < 1024)");
  constexpr int NFB = PC ? R * UPS : R;              // full barriers (PC: one per chunk of a slot)
  static_assert((NFB + R + 1) * 8 <= 256 && R >= 1, "fl: barrier area");
  static_assert(ESR <= 16 && RB % 128 == 0, "fl: record slots (RB a multiple of 128 keeps the ring aligned)");
  extern __shared__ __align__(128) uint8_t sm[];
  const uint32_t sb = s2u(sm);
  const uint32_t fullb = sb, emptyb = sb + NFB * 8, xbar = emptyb + R * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  FLT(0)
#ifdef FL_TL
  if (threadIdx.x == 0) { uint32_t s_; asm volatile("mov.u32 %0, %%smid;" : "=r"(s_)); fl_tl[blockIdx.x * 48 + 5] = s_; }
#endif
  // stage s of this CTA in global memory (stage 0: the copy starts at the record block)
  auto stage_src = [&](int s) -> const uint8_t* {
    if constexpr (SO) return s == 0 ? w + (size_t)blockIdx.x * (RB + SB) : w + (size_t)gridDim.x * (RB + SB) + ((size_t)(s - 1) * gridDim.x + blockIdx.x) * SB;
    else return w + (size_t)blockIdx.x * (RB + (size_t)NS * SB) + (s == 0 ? 0 : RB + (size_t)s * SB);
  };
  constexpr bool XS = XM & 1;                        // all of x in shared memory
  constexpr bool XT = XM == 8;                       // x tiles in the ring: each stage's m x (UPS WPS 64) x tile rides with it
  constexpr bool XL = !XS && !XT;                    // x fragments by L1-cached loads
  constexpr int XWAIT = XS ? (XM >> 1) : 0;          // smem x: 0 stream at once, 1 x first, 2 x after stage 0's issue
  constexpr int XD = XL ? 1 + (XM >> 1) : 1;         // L1 x: fragment lookahead in chunks
  constexpr int XTR = UPS * WPS * 128;               // XT: bytes of one x row per stage
  static_assert(((XM >= 0 && XM <= 5) || XT) && XD <= 2, "fl: x mode");
  static_assert(!XT || KL == 0, "fl: x tiles need the interleaved k layout (a stage = one contiguous k-range)");
  if (warp == NW && lane == 0) {
    // serial init by one thread (parallel inits delayed the first loads), x copy first
#pragma unroll
    for (int i = 0; i < NFB; i++) bar_init(fullb + 8 * i, 1);
#pragma unroll
    for (int i = 0; i < R; i++) bar_init(emptyb + 8 * i, NW);
    bar_init(xbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (XS) {
      // two pieces, starting at a CTA-dependent offset: CTAs reading x from offset 0 in lockstep hot-spot its L2 slices
      const uint32_t xb = (uint32_t)(m * K * 2), off = ((uint32_t)blockIdx.x * 1024u) % xb;
      bar_expect(xbar, xb);
      bulk(sb + XO + off, (const uint8_t*)x + off, xb - off, xbar);
      if (off) bulk(sb + XO, x, off, xbar);
    }
  }
  // consumer setup: the L1 x fragments of the first XD chunks go out before the weight stream starts
  const int g = lane >> 2, cc = lane & 3;
  const int sw = warp / WPS, kq = warp % WPS;
  const int tr = min(g, m - 1);                      // token row of this lane's B fragment (tokens >= m: clamped, not stored)
  // L1 x: fragment of chunk c at xg + c WPS 64 (16 contiguous bf16 of row tr); smem x: the same fragment at xs + c WPS 128
  const int kb0 = KL ? kq * NC : kq;                 // this warp's k-block of chunk 0 (chunk c: kb0 + c KST)
  const __nv_bfloat16* xg = x + (size_t)tr * K + kb0 * 64 + cc * 16;
  const uint32_t xs = sb + XO + (uint32_t)((tr * K + kb0 * 64 + cc * 16) * 2);
  uint4 xq[XD][2];
#pragma unroll
  for (int d = 0; d < XD; d++) {
    xq[d][0] = xq[d][1] = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (XL && !(FL_ABL & 4)) { if (warp < NW && d < NC) { xq[d][0] = ldx(xg + d * KST * 64); xq[d][1] = ldx(xg + d * KST * 64 + 8); } }
  }
  __syncthreads();
  if (warp == NW) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      // stage s -> slot s % R: one copy (stage 0: records + stage), or (PC) one copy per chunk on its own barrier
      auto issue = [&](int s) {
        const int sl = s % R;
        if constexpr (XT) {
          // the stage's x tile first (m row pieces of UPS WPS 128 B; PC: per chunk), completing on the stage's barrier(s):
          // its bytes are registered without an arrive, the weight copy's arrive.expect_tx below is the phase's one arrive
          for (int u = 0; u < (PC ? UPS : 1); u++) {
            const uint32_t bar = fullb + 8 * (PC ? sl * UPS + u : sl), rb = PC ? WPS * 128 : XTR;
            bar_expect_only(bar, (uint32_t)m * rb);
            for (int r = 0; r < m; r++)
              bulk(sb + XO + (uint32_t)((sl * m + r) * XTR + u * WPS * 128), x + (size_t)r * K + (size_t)(s * UPS + u) * WPS * 64, rb, bar);
          }
        }
        if constexpr (PC) {
#pragma unroll
          for (int u = 0; u < UPS; u++) {
            const uint32_t bar = fullb + 8 * (sl * UPS + u);
            if (s == 0 && u == 0) { bar_expect(bar, RB + CB); bulk_ef(sb + 256, stage_src(0), RB + CB, bar, pol); }
            else { bar_expect(bar, CB); bulk_ef(sb + RO + sl * SB + u * CB, stage_src(s) + (s == 0 ? RB : 0) + u * CB, CB, bar, pol); }
          }
        } else {
          if (s == 0) { bar_expect(fullb, RB + SB); bulk_ef(sb + 256, stage_src(0), RB + SB, fullb, pol); }
          else { bar_expect(fullb + 8 * sl, SB); bulk_ef(sb + RO + sl * SB, stage_src(s), SB, fullb + 8 * sl, pol); }
        }
        FLTW(24 + s)
      };
      if constexpr (XWAIT == 1) bar_wait(xbar, 0);
      issue(0);
      if constexpr (XWAIT == 2) bar_wait(xbar, 0);
#pragma unroll
      for (int s = 1; s < (NS < R ? NS : R); s++) issue(s);
#pragma unroll 1
      for (int s = R; s < NS; s++) {
        bar_wait(emptyb + 8 * (s % R), ((s / R) - 1) & 1);
        issue(s);
      }
    }
    return;
  }
  // ---------------- consumer warps ----------------
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t ua = sb + RO + warp * 1536 + lane * 16;   // this lane's 16 B of its unit in chunk 0 of slot 0
  // VE escape records: lane i < ESR holds record i of this warp
  uint32_t vr = 0xFFFFFFFFu;
  int ne = 0;
  uint32_t vx[2] = {0u, 0u};                         // L1 x: x[g][k] of records (j0 + cc), (j0 + cc + 4), j0 = 0 / 8 (packed)
  const uint32_t b7 = base4 & 0x7Fu;
  auto kglob = [&](uint32_t r) -> int { const uint32_t kl = (r >> 4) & 1023u; return (kb0 + (int)(kl >> 6) * KST) * 64 + (int)(kl & 63u); };
  auto ve_pass = [&]() {
#pragma unroll
    for (int h = 0; h < (ESR + 7) / 8; h++) {        // at most two groups of 8 records (static: XM 0 keeps vx in registers)
      const int j0 = 8 * h;
      if (j0 >= ne) break;
      const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
      auto pairof = [&](uint32_t r) {                // (w, -v) as bf16x2: low half column 2j, high half column 2j + 1
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t wv = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7 << 8) | lb;
        return wv | (nv << 16);
      };
      const uint32_t pa = pairof(ra), pb = pairof(rb);
      uint32_t A[4];
      A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
      A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
      A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
      A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
      unsigned short xa = 0, xb = 0;
      if constexpr (XS) {
        if (va && g < m) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xa) : "r"(sb + XO + (uint32_t)((g * K + kglob(ra)) * 2)) : "memory");
        if (vb && g < m) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xb) : "r"(sb + XO + (uint32_t)((g * K + kglob(rb)) * 2)) : "memory");
      } else {
        const uint32_t pv = vx[h];
        xa = (unsigned short)(pv & 0xFFFFu); xb = (unsigned short)(pv >> 16);
      }
      const uint32_t b0 = (uint32_t)xa | ((uint32_t)xa << 16), b1 = (uint32_t)xb | ((uint32_t)xb << 16);
      mma16816(acc, A, b0, b1);
    }
  };
  constexpr int VG = NS >= 2 ? NS - 2 : 0;           // L1 x: stage at which the correction's x values are gathered
  if constexpr (XS) bar_wait(xbar, 0);
  // one unit (3 x 16 B of this lane) of chunk c: x fragment, D9 decode, 4 mma
  // XT: chunk c's x fragment from its stage's tile; read before the slot is released (the tile is recycled with it)
  auto lds_xtile = [&](const int c, uint4& x0, uint4& x1) {
    const uint32_t xa_ = sb + XO + (uint32_t)((((c / UPS) % R) * m + tr) * XTR + (c % UPS) * WPS * 128 + kq * 128 + cc * 32);
    x0 = lds4(xa_); x1 = lds4(xa_ + 16);
  };
  auto proc = [&](const int c, const uint4 q0, const uint4 q1, const uint4 q2, uint4 x0, uint4 x1) {
    if constexpr (FL_ABL & 4) { x0 = x1 = make_uint4(0x3f803f80u + c, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u); }
    else if constexpr (XS) { x0 = lds4(xs + c * KST * 128); x1 = lds4(xs + c * KST * 128 + 16); }
    else if constexpr (XT) { }   // x0 / x1 came with the stage
    else {
      // chunk c's fragment, then its slot refills with chunk c + XD's (L1-cached loads, XD chunks ahead)
      x0 = xq[c % XD][0]; x1 = xq[c % XD][1];
      if (c + XD < NC) { xq[c % XD][0] = ldx(xg + (c + XD) * KST * 64); xq[c % XD][1] = ldx(xg + (c + XD) * KST * 64 + 8); }
    }
    const uint32_t lg[4] = {q0.x, q0.y, q0.z, q0.w}, lg8[4] = {q1.x, q1.y, q1.z, q1.w}, cw[4] = {q2.x, q2.y, q2.z, q2.w};
    const uint32_t b[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    if constexpr (FL_ABL & 1) {   // probe: no decode / mma (the loads stay alive through an xor)
      acc[0] = __int_as_float(__float_as_int(acc[0]) ^ (int)(lg[0] ^ lg8[1] ^ cw[2] ^ cw[3] ^ b[0] ^ b[5]));
    } else {
#pragma unroll
      for (int st = 0; st < 4; st++) {
        // D9 code bytes: offset (row g) bits 0-2 + its sign bit 7, offset (row g + 8) bits 4-6 + its sign in bit 3 of the
        // next byte (cyclic): one 4-bit rotate lines both sign sets up at bit 7
        const uint32_t hg = (cw[st] & 0x87878787u) + base4;
        const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        uint32_t a[4];
        a[0] = prmt(lg[st], hg, 0x5140);
        a[1] = prmt(lg8[st], hg8, 0x5140);
        a[2] = prmt(lg[st], hg, 0x7362);
        a[3] = prmt(lg8[st], hg8, 0x7362);
        mma16816(acc, a, b[2 * st], b[2 * st + 1]);
      }
    }
  };
  auto lds_unit = [&](uint32_t up, uint4& q0, uint4& q1, uint4& q2, int s, int u) {
    if constexpr (FL_ABL & 2) { q0 = q1 = q2 = make_uint4(0x3f3f3f3fu + u, 0x12345678u, 0x9abcdef0u, s); }
    else { q0 = lds4(up); q1 = lds4(up + 512); q2 = lds4(up + 1024); }
  };
  auto read_records = [&]() {   // the records came with stage 0's first copy (they sit before slot 0)
    if (lane < ESR) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(vr) : "r"(sb + 256 + (warp * ESR + lane) * 4) : "memory");
    ne = __popc(__ballot_sync(0xffffffffu, vr != 0xFFFFFFFFu));
    if constexpr (FL_ABL & 8) ne = 0;
  };
#pragma unroll
  for (int s = 0; s < NS; s++) {
    const int sl = s % R;
    if constexpr (PC) {
      // chunk by chunk: wait for chunk u's copy, read it, (last chunk: release the slot), process it while the next lands
#pragma unroll
      for (int u = 0; u < UPS; u++) {
        bar_wait(fullb + 8 * (sl * UPS + u), (s / R) & 1);
        if (warp == 0 && u == 0) { FLTW(8 + s) }
        uint4 q0, q1, q2;
        lds_unit(ua + sl * SB + u * CB, q0, q1, q2, s, u);
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = x0;
        if constexpr (XT) lds_xtile(s * UPS + u, x0, x1);
        if (u == UPS - 1 && s + R < NS) { __syncwarp(); if (lane == 0) bar_arrive(emptyb + 8 * sl); }
        if (s == 0 && u == 0) read_records();
        proc(s * UPS + u, q0, q1, q2, x0, x1);
      }
    } else {
      bar_wait(fullb + 8 * sl, (s / R) & 1);
      if (warp == 0) { FLTW(8 + s) }
      // all of this warp's units of the stage -> registers, then release the slot at once (the hold time of a slot is the
      // shared-memory read of the stage, not its decode / mma); the reads are ordered before the arrive (__syncwarp + the
      // arrive's release semantics)
      uint4 q[UPS][3];
#pragma unroll
      uint4 xt[UPS][2];
#pragma unroll
      for (int u = 0; u < UPS; u++) {
        lds_unit(ua + sl * SB + u * CB, q[u][0], q[u][1], q[u][2], s, u);
        xt[u][0] = xt[u][1] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (XT) lds_xtile(s * UPS + u, xt[u][0], xt[u][1]);
      }
      if (s + R < NS) { __syncwarp(); if (lane == 0) bar_arrive(emptyb + 8 * sl); }
      if (s == 0) read_records();
#pragma unroll
      for (int u = 0; u < UPS; u++) proc(s * UPS + u, q[u][0], q[u][1], q[u][2], xt[u][0], xt[u][1]);
    }
    if (s == VG) {
      if constexpr (!XS) {   // gather the correction's x values (hot by now); the pass runs after the loop (no waits)
        if (ne > 0) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int j0 = 8 * h;
            const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
            unsigned short xa = 0, xb = 0;
            if (j0 + cc < ne && g < m) xa = ldx16(x + (size_t)g * K + kglob(ra));
            if (j0 + cc + 4 < ne && g < m) xb = ldx16(x + (size_t)g * K + kglob(rb));
            vx[h] = (uint32_t)xa | ((uint32_t)xb << 16);
          }
        }
      }
    }
    if (XS && s == 0) ve_pass();
    if (s == 0) { if (warp == 0) { FLT(1) } }
  }
  if constexpr (!XS) ve_pass();
  if (warp == 0) { FLT(2) }
#ifdef FL_TL
  { const long long t_ = gtime(); if (lane == 0) atomicMax((unsigned long long*)&fl_tl[blockIdx.x * 48 + 6], (unsigned long long)t_); }
#endif
  // ---------------- epilogue: partials -> own area of the last slot, consumer barrier, sum, store ----------------
  const uint32_t red = sb + RO + ((NS - 1) % R) * SB + (UPS - 1) * CB;   // chunk NC - 1's place: every warp has read its unit
  if constexpr (FL_ABL & 16) {   // probe: no cross-warp reduction (each strip's first warp stores its own partial)
    if (kq == 0) {
      const int row = (blockIdx.x * SPC + sw) * 16 + g, tok = 2 * cc;
      if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(acc[0]); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(acc[2]); }
      if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(acc[1]); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(acc[3]); }
    }
    return;
  }
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(red + warp * 1536 + lane * 16), "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]) : "memory");
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  FLT(3)
  if (threadIdx.x < SPC * 32) {
    const int sw_ = threadIdx.x >> 5, ln = threadIdx.x & 31;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < WPS; q++) {
      float4 t;
      asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(t.x), "=f"(t.y), "=f"(t.z), "=f"(t.w) : "r"(red + (sw_ * WPS + q) * 1536 + ln * 16) : "memory");
      v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
    }
    const int row = (blockIdx.x * SPC + sw_) * 16 + (ln >> 2), tok = 2 * (ln & 3);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
  FLT(4)
}
#undef FLT
#undef FLTW
}  // namespace fl

#ifdef FL_TL
torch::Tensor fl_tl_get(int64_t n) {
  auto t = torch::zeros({n * 48}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), fl::fl_tl, n * 48 * 8);
  return t.view({n, 48});
}
void fl_tl_reset() { static long long z[4096 * 48]; cudaMemcpyToSymbol(fl::fl_tl, z, sizeof(z)); }
#endif

#ifndef FL_LIST
// (NW, SPC, NC, UPS, R, XM, ESR, SO, OB, PC, KL): qkv (KB 128, 144 strips), pooler (KB 128, 256 strips), o (KB 16, 512)
#define FL_LIST(X) X(16, 1, 8, 1, 4, 0, 12, 0, 2, 0, 1) X(16, 2, 16, 2, 2, 1, 12, 0, 1, 0, 1) X(16, 4, 4, 1, 4, 1, 12, 0, 1, 0, 1)
#endif

// w: fl stream (fl_pack: per CTA [records][stages], records = [NW][ESR] VE words, -1 = none); base: 12-bit base exponent;
// cfg = NW | SPC << 8 | UPS << 16 | R << 24 | XM << 32 | ESR << 40 | SO << 48 | OB << 52 | PC << 56 | KL << 60 (fl_cfg)
void fl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t base, int64_t cfg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int NW = cfg & 255, SPC = (cfg >> 8) & 255, UPS = (cfg >> 16) & 255, R = (cfg >> 24) & 255;
  const int XM = (cfg >> 32) & 255, ESR = (cfg >> 40) & 255, SO = (cfg >> 48) & 15, OB = (cfg >> 52) & 15, PC = (cfg >> 56) & 15, KL = (cfg >> 60) & 7;
  TORCH_CHECK(m >= 1 && m <= 8, "fl: 1 <= m <= 8");
  TORCH_CHECK(K % 64 == 0 && N % 16 == 0 && NW > 0 && SPC > 0 && NW % SPC == 0, "fl: shape");
  const int KB = K / 64, WPS = NW / SPC;
  TORCH_CHECK(KB % WPS == 0 && (N / 16) % SPC == 0, "fl: layout");
  const int NC = KB / WPS;
  TORCH_CHECK(x.is_contiguous() && ((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "fl: x / w alignment");
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
#define FLX(nw, spc, nc, ups, r, xm, esr, so, ob, pc, kl)                                                                \
  if (NW == nw && SPC == spc && NC == nc && UPS == ups && R == r && XM == xm && ESR == esr && SO == so && OB == ob && PC == pc && KL == kl) { \
    auto kf = fl::kern<nw, spc, nc, ups, r, xm, esr, so, ob, pc, kl>;                                                            \
    const int smem = fl::ring_off<nw, esr>() + r * ups * nw * 1536 + ((xm & 1) ? ((m * K * 2 + 127) & ~127)                \
                     : xm == 8 ? r * m * ups * (nw / spc) * 128 : 0);                                                   \
    TORCH_CHECK(smem <= 232448, "fl: shared memory ", smem, " > 227 KB (smem x needs m K 2 bytes)");               \
    TORCH_CHECK(w.numel() == (int64_t)(N / 16 / spc) * (nw * esr * 4 + (nc / ups) * ups * nw * 1536), "fl: stream size"); \
    static int set_ = 0;                                                                                                 \
    if (smem > set_) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set_ = smem; }       \
    kf<<<(N / 16) / spc, (nw + 1) * 32, smem, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),  \
        (__nv_bfloat16*)out.data_ptr(), m, N, K, b4);                                                                    \
    return;                                                                                                              \
  }
  FL_LIST(FLX)
#undef FLX
  TORCH_CHECK(false, "fl: no instantiation NW=", NW, " SPC=", SPC, " NC=", NC, " UPS=", UPS, " R=", R, " XM=", XM, " ESR=", ESR, " SO=", SO, " OB=", OB, " PC=", PC, " KL=", KL);
}
