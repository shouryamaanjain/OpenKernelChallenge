// GEMM for 33 <= m <= 256 on 12-bit compressed weights (natural-k units, see compress_nat), wgmma with A = the decoded
// weights in registers (16 rows of a warp = one m16 slice of the m64 A operand) and B = the x tile in shared memory
// (TMA, MT tokens x 64 k, 128B swizzle). CTA = 4 strips (64 rows) x one K range: cluster rank r of CL takes k-blocks
// [r KB / CL, (r + 1) KB / CL). Two consumer warpgroups take the CTA's k-blocks alternately (phase q = local kb % 2),
// each with its own x sub-ring filled by producer lane q, so neither phase waits for the other. Warp s of a warpgroup
// streams the units of strip s of its phase through a per-warp cp.async ring. Escapes are exact: the true bf16 replaces
// the decoded value in the A registers. Epilogue: the two phases add through shared memory; with CL > 1 each rank owns
// 1 / CL of the (token, 8-row) groups and the others push their sums into its receive buffer (st.async completing on
// its mbarrier: no cluster-wide fence).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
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


namespace cg {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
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
DEV uint4 ldg128(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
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

// @@WGRS@@

constexpr int NCW = 8;           // consumer warps: 2 warpgroups (phases) x 4 strips
constexpr int NTH = (NCW + 1) * 32;

struct Params {
  const uint8_t* w;              // natural units [S][KB][1536]
  const uint32_t* esc;           // [G][8 warps][32 lanes][4]: word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte
  __nv_bfloat16* out;            // [m][N]
  int m, N, KB;
  uint32_t base4;
  long long* dbg;
  int ngrp;                      // strip groups (S / 4); grid = token tiles x ngrp x CL
  int xbytes;                    // bytes of one x tile TMA (box rows x 128 B)
};

template <int MT, int CL, int XS, int R>
struct Geo {
  static constexpr int XT = MT * 128;                   // x tile: MT tokens x 64 k
  static constexpr int XB = 2 * XS * XT;                // both phases' x rings
  static constexpr int RS = MT + 4;                     // red row stride (floats)
  static constexpr int RED = 2 * 64 * RS * 4;           // red[phase][row][token], after the main loop
  static constexpr int BODY = XB > RED ? XB : RED;
  static constexpr int WB = R >= 16 ? 0 : NCW * R * 1536;   // R >= 16: units go to registers (LDG), R - 16 in flight
  static constexpr int RB = NCW * 512;
  static constexpr int NG = MT * 8;                     // (token, 8-row group) pairs of the CTA's output
  static constexpr int NGO = (NG + CL - 1) / CL;
  static constexpr int NOWN = (4 + CL - 1) / CL;        // warps (16-row blocks) a rank owns at most: warp s -> rank s % CL
  static constexpr int WPART = 32 * (MT / 2) * 4;       // one warp's partial sums (fragment order)
  static constexpr int RECVB = CL > 1 ? (CL - 1) * NOWN * WPART : 0;
  static constexpr int SMEM = 1024 + BODY + WB + RB + RECVB + (4 * XS + 1) * 8 + 64;
};

template <int MT, int CL, int XS, int R>
__global__ void __launch_bounds__(NTH, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p,
                                               const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<MT, CL, XS, R>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::BODY, recs = wring + GG::WB;
  float* red = (float*)smem;                                       // aliases the x rings after the main loop
  float* recvb = (float*)(smem + GG::BODY + GG::WB + GG::RB);
  uint64_t* full = (uint64_t*)(smem + GG::BODY + GG::WB + GG::RB + GG::RECVB);
  uint64_t* empty = full + 2 * XS;
  uint64_t* rbar = empty + 2 * XS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, kp = c % CL, grp = (c / CL) % p.ngrp, t0 = (c / CL / p.ngrp) * MT;
  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
#define CG_TS(k) if (p.dbg && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + (k)] = t_; }
  CG_TS(0)
  if (tid == 0) {
    for (int i = 0; i < 2 * XS; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), 4); }
    if (CL > 1) {
      mbar_init(s2u(rbar), 1);
      // every other rank pushes its partial of each warp block this rank owns (warps s with s % CL == kp)
      mbar_expect_tx(s2u(rbar), (CL - 1) * ((4 - kp + CL - 1) / CL) * GG::WPART);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NCW) {
    // producer: lane q feeds phase q's sub-ring (slots q XS .. q XS + XS - 1) with the x tiles of k-blocks q, q + 2, ...
    if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (lane < 2) {
      const int q = lane;
      for (int j = 0; q + 2 * j < KBc; j++) {
        const int slot = q * XS + j % XS;
        if (j >= XS) mbar_wait(s2u(&empty[slot]), ((j / XS) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]);
        mbar_expect_tx(bar, p.xbytes);   // box rows: min(MT, m) rounded up to 8
        tma_2d(xring + slot * GG::XT, &xmap, (kb0 + q + 2 * j) * 64, t0, bar);
      }
    }
    return;
  }
  const int q = warp >> 2, s = warp & 3;           // phase, strip
  const int nu = (KBc - q + 1) / 2;                // units of this warp: local k-blocks q, q + 2, ...
  const int g = lane >> 2, cc = lane & 3;
  const uint8_t* wl = p.w + ((size_t)(grp * 4 + s) * p.KB + kb0 + q) * 1536 + lane * 16;
  constexpr bool LG = R >= 16;
  constexpr int RR = LG ? R - 16 : R;              // units in flight per warp
  const uint32_t ring = wring + warp * (RR * 1536);
  const uint32_t myrec = recs + warp * 512;
  cp16(myrec + lane * 16, p.esc + (((size_t)(grp * CL + kp) * NCW + warp) * 32 + lane) * 4);
  auto issue = [&](int n) {
    const uint32_t sbn = ring + (n % R) * 1536;
    const uint8_t* src = wl + (size_t)(2 * n) * 1536;
    cp16(sbn + lane * 16, src); cp16(sbn + 512 + lane * 16, src + 512); cp16(sbn + 1024 + lane * 16, src + 1024);
  };
  uint32_t wr[LG ? RR : 1][12];
  auto ldgu = [&](int n, uint32_t (&d)[12]) {
    const uint8_t* src = wl + (size_t)(2 * n) * 1536;
    const uint4 a0 = ldg128(src), a1 = ldg128(src + 512), a2 = ldg128(src + 1024);
    d[0] = a0.x; d[1] = a0.y; d[2] = a0.z; d[3] = a0.w; d[4] = a1.x; d[5] = a1.y; d[6] = a1.z; d[7] = a1.w;
    d[8] = a2.x; d[9] = a2.y; d[10] = a2.z; d[11] = a2.w;
  };
  if constexpr (LG) {
    cp_commit();
#pragma unroll
    for (int n = 0; n < RR; n++) if (n < nu) ldgu(n, wr[n]);
  } else {
#pragma unroll
    for (int n = 0; n < R; n++) {
      if (n < nu) issue(n);
      cp_commit();
    }
  }
  if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive barrier is set up
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; i++) acc[i] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0, prev_slot = 0;
  uint32_t aa[2][16];
  auto step = [&](int n, uint32_t (&wu)[12], uint32_t (&a)[16]) {
    const int slot = q * XS + n % XS;
    if (!LG) cp_wait<RR - 1>();
    if (n == 0) {
      if (LG) cp_wait<0>();
      __syncwarp();
      CG_TS(1)
      rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    uint32_t lg[4], lg8[4], cw[4];
    if constexpr (LG) {
#pragma unroll
      for (int j = 0; j < 4; j++) { lg[j] = wu[j]; lg8[j] = wu[4 + j]; cw[j] = wu[8 + j]; }
    } else {
      const uint32_t sbn = ring + (n % R) * 1536;
      const uint4 w0 = lds128(sbn + lane * 16), w1 = lds128(sbn + 512 + lane * 16), w2 = lds128(sbn + 1024 + lane * 16);
      lg[0] = w0.x; lg[1] = w0.y; lg[2] = w0.z; lg[3] = w0.w; lg8[0] = w1.x; lg8[1] = w1.y; lg8[2] = w1.z; lg8[3] = w1.w;
      cw[0] = w2.x; cw[1] = w2.y; cw[2] = w2.z; cw[3] = w2.w;
    }
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wv << 16)) : ((a[q2] & 0xFFFF0000u) | wv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if constexpr (LG) {
      if (n + RR < nu) ldgu(n + RR, wu);           // the unit is decoded: its registers take unit n + RR
    } else {
      if (n + R < nu) issue(n + R);                // the unit is in registers: its ring slot may refill
      cp_commit();
    }
    mbar_wait(s2u(&full[slot]), (n / XS) & 1);
    const uint32_t xt = xring + slot * GG::XT;
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; st++) wgmma_rs<MT>(acc, a + 4 * st, make_desc(xt + st * 32), (n | st) != 0);
    wg_commit();
    wg_wait<1>();
    if (n > 0 && lane == 0) mbar_arrive(s2u(&empty[prev_slot]));   // step n - 1 retired: its x slot may refill
    prev_slot = slot;
  };
  if constexpr (LG) {
    constexpr int U = RR % 2 ? 2 * RR : RR;        // lcm(RR, 2): static register indices
    for (int n0 = 0; n0 < nu; n0 += U) {
#pragma unroll
      for (int u = 0; u < U; u++) if (n0 + u < nu) step(n0 + u, wr[u % RR], aa[u % 2]);
    }
  } else {
    int n = 0;
    for (; n + 1 < nu; n += 2) { step(n, wr[0], aa[0]); step(n + 1, wr[0], aa[1]); }
    if (n < nu) step(n, wr[0], aa[0]);
  }
  wg_wait<0>();
  if (nu == 0) {
#pragma unroll
    for (int i = 0; i < MT / 2; i++) acc[i] = 0.f;
  }
  CG_TS(2)
  if constexpr (CL == 1) {
    // no K split: phase 1 hands its partial to phase 0 through shared memory in fragment order ([j][thread]: conflict
    // free), phase 0 adds, converts to bf16 into an [MT][64] tile and one thread stores it with TMA (rows >= m clipped)
    const int lt = tid & 127;
    float* pr = red;                                                   // [MT / 2][128] floats (aliases the x rings)
    __nv_bfloat16* tile = (__nv_bfloat16*)(red + (MT / 2) * 128);      // [MT][64] bf16
    asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");      // every TMA landed, every wgmma retired
    if (q == 1) {
#pragma unroll
      for (int j = 0; j < MT / 2; j++) pr[j * 128 + lt] = acc[j];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
    CG_TS(3)
    if (q == 0) {
      const int r0 = s * 16 + g;
#pragma unroll
      for (int j = 0; j < MT / 8; j++) {
        const int t = 8 * j + 2 * cc;
        const float v0 = acc[4 * j] + pr[(4 * j) * 128 + lt], v1 = acc[4 * j + 1] + pr[(4 * j + 1) * 128 + lt];
        const float v2 = acc[4 * j + 2] + pr[(4 * j + 2) * 128 + lt], v3 = acc[4 * j + 3] + pr[(4 * j + 3) * 128 + lt];
        // 128B-swizzled tile (the output map uses SWIZZLE_128B): 16-B chunk (row / 8) ^ (token % 8) of token row t
        auto tix = [&](int tt, int rr) { return tt * 64 + ((((rr >> 3) ^ (tt & 7)) << 3) | (rr & 7)); };
        tile[tix(t, r0)] = __float2bfloat16_rn(v0); tile[tix(t + 1, r0)] = __float2bfloat16_rn(v1);
        tile[tix(t, r0 + 8)] = __float2bfloat16_rn(v2); tile[tix(t + 1, r0 + 8)] = __float2bfloat16_rn(v3);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 2, 128;" ::: "memory");
      if (lt == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(grp * 64), "r"(t0), "r"(s2u(tile)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
    }
    CG_TS(7)
    if (p.dbg) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
    CG_TS(4)
    return;
  }
  // K split: phase 1 hands its partial to phase 0 (smem, fragment order); warp s of phase 0 then holds the CTA's sum of
  // rows 16 s .. 16 s + 15. Warp blocks are owned by rank s % CL: a non-owner pushes its block (st.async, fragment order)
  // into the owner's receive slot; an owner waits for the other ranks, adds, converts to bf16 into its own [MT][16] tile
  // and TMA-stores it (rows >= m clipped). No cross-warp step after the hand-over.
  {
    const int lt = tid & 127;
    float* pr = red;                                                   // [MT / 2][128] floats (aliases the x rings)
    asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
    if (q == 1) {
#pragma unroll
      for (int j = 0; j < MT / 2; j++) pr[j * 128 + lt] = acc[j];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
    CG_TS(3)
    if (q == 0) {
#pragma unroll
      for (int j = 0; j < MT / 2; j++) acc[j] += pr[j * 128 + lt];
      const int owner = s % CL, own = s / CL;                          // owner rank, slot among its owned blocks
      if (owner != kp) {
        const int sidx = (kp - owner - 1 + CL) % CL;                   // sender slot on the owner: 0 .. CL - 2
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                     : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWN + own) * GG::WPART)), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(owner));
#pragma unroll
        for (int j4 = 0; j4 < MT / 8; j4++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst + (uint32_t)((j4 * 32 + lane) * 16)), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]),
                          "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
        CG_TS(5)
      } else {
        mbar_wait(s2u(rbar), 0);
        CG_TS(6)
#pragma unroll
        for (int qq = 0; qq < CL - 1; qq++) {
          const float4* rp = (const float4*)(recvb + (qq * GG::NOWN + own) * (GG::WPART / 4));
#pragma unroll
          for (int j4 = 0; j4 < MT / 8; j4++) {
            const float4 u = rp[j4 * 32 + lane];
            acc[4 * j4] += u.x; acc[4 * j4 + 1] += u.y; acc[4 * j4 + 2] += u.z; acc[4 * j4 + 3] += u.w;
          }
        }
        // [MT tokens][16 rows] bf16 tile of this warp (32 B per token row), then one TMA store of box {16, MT}
        __nv_bfloat16* tile = (__nv_bfloat16*)(red + (MT / 2) * 128) + s * (MT * 16);
#pragma unroll
        for (int j = 0; j < MT / 8; j++) {
          const int t = 8 * j + 2 * cc;
          tile[t * 16 + g] = __float2bfloat16_rn(acc[4 * j]); tile[(t + 1) * 16 + g] = __float2bfloat16_rn(acc[4 * j + 1]);
          tile[t * 16 + g + 8] = __float2bfloat16_rn(acc[4 * j + 2]); tile[(t + 1) * 16 + g + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) {
          asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"((uint64_t)&omap), "r"(grp * 64 + s * 16), "r"(t0), "r"(s2u(tile)) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
      }
    }
  }
  CG_TS(7)
  if (p.dbg) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  CG_TS(4)
}

// kern2: 8 warps only (2 per SM sub-partition, so up to 255 registers per thread): no producer warp. Each phase
// warpgroup refills its own x sub-ring: after its wgmma of step n retired (empty barrier: 4 warps), its thread 0
// reissues that slot for local k-block q + 2 (n + XS). The weight units go straight to registers (LDG, RR units in
// flight per lane), so shared memory only carries x (TMA write + wgmma read). TT token tiles of MT tokens each:
// grid = TT x (S / 4) x CL, the two token tiles of one strip group read the same units (L2 hits for the second).
template <int MT, int CL, int XS>
struct Geo2 {
  static constexpr int XT = MT * 128;
  static constexpr int XB = 2 * XS * XT;
  static constexpr int RS = MT + 4;
  static constexpr int RED = 2 * 64 * RS * 4;
  static constexpr int BODY = XB > RED ? XB : RED;
  static constexpr int RB = 8 * 512;
  static constexpr int NG = MT * 8;
  static constexpr int NGO = (NG + CL - 1) / CL;
  static constexpr int RECVB = CL > 1 ? (CL - 1) * NGO * 32 : 0;
  static constexpr int SMEM = 1024 + BODY + RB + RECVB + (4 * XS + 1) * 8 + 64;
};

template <int MT, int CL, int XS, int RR>
__global__ void __launch_bounds__(256, 1) kern2(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, int ngrp) {
  using GG = Geo2<MT, CL, XS>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, recs = sb + GG::BODY;
  float* red = (float*)smem;
  float* recvb = (float*)(smem + GG::BODY + GG::RB);
  uint64_t* full = (uint64_t*)(smem + GG::BODY + GG::RB + GG::RECVB);
  uint64_t* empty = full + 2 * XS;
  uint64_t* rbar = empty + 2 * XS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, kp = c % CL, grp = (c / CL) % ngrp, tt = c / CL / ngrp;
  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
  const int t0 = tt * MT;
  CG_TS(0)
  const int q = warp >> 2, s = warp & 3;           // phase, strip
  const int nu = (KBc - q + 1) / 2;                // units of this warp: local k-blocks q, q + 2, ...
  if (tid == 0) {
    for (int i = 0; i < 2 * XS; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), 4); }
    if (CL > 1) {
      mbar_init(s2u(rbar), 1);
      mbar_expect_tx(s2u(rbar), (CL - 1) * (((kp + 1) * GG::NG) / CL - (kp * GG::NG) / CL) * 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const bool feeder = (tid & 127) == 0;            // thread 0 of each phase warpgroup feeds that phase's sub-ring
  if (feeder) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int j = 0; j < XS && j < nu; j++) {
      const uint32_t bar = s2u(&full[q * XS + j]);
      mbar_expect_tx(bar, GG::XT);
      tma_2d(xring + (q * XS + j) * GG::XT, &xmap, (kb0 + q + 2 * j) * 64, t0, bar);
    }
  }
  const int g = lane >> 2, cc = lane & 3;
  const uint8_t* wl = p.w + ((size_t)(grp * 4 + s) * p.KB + kb0 + q) * 1536 + lane * 16;
  const uint32_t myrec = recs + warp * 512;
  cp16(myrec + lane * 16, p.esc + (((size_t)(grp * CL + kp) * NCW + warp) * 32 + lane) * 4);
  cp_commit();
  uint32_t wr[RR][12];
  auto ldgu = [&](int n, uint32_t (&d)[12]) {
    const uint8_t* src = wl + (size_t)(2 * n) * 1536;
    const uint4 a0 = ldg128(src), a1 = ldg128(src + 512), a2 = ldg128(src + 1024);
    d[0] = a0.x; d[1] = a0.y; d[2] = a0.z; d[3] = a0.w; d[4] = a1.x; d[5] = a1.y; d[6] = a1.z; d[7] = a1.w;
    d[8] = a2.x; d[9] = a2.y; d[10] = a2.z; d[11] = a2.w;
  };
#pragma unroll
  for (int n = 0; n < RR; n++) if (n < nu) ldgu(n, wr[n]);
  if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; i++) acc[i] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  uint32_t aa[2][16];
  auto step = [&](int n, uint32_t (&wu)[12], uint32_t (&a)[16]) {
    const int slot = q * XS + n % XS;
    if (n == 0) {
      cp_wait<0>();
      __syncwarp();
      CG_TS(1)
      rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int st = 0; st < 4; st++) {
      const uint32_t cw = wu[8 + st];
      HG2(cw, b4, hg, hg8)
      a[4 * st + 0] = prmt(wu[st], hg, 0x5140);
      a[4 * st + 1] = prmt(wu[4 + st], hg8, 0x5140);
      a[4 * st + 2] = prmt(wu[st], hg, 0x7362);
      a[4 * st + 3] = prmt(wu[4 + st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wv << 16)) : ((a[q2] & 0xFFFF0000u) | wv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    if (n + RR < nu) ldgu(n + RR, wu);             // decoded: the registers take unit n + RR
    mbar_wait(s2u(&full[slot]), (n / XS) & 1);
    const uint32_t xt = xring + slot * GG::XT;
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; st++) wgmma_rs<MT>(acc, a + 4 * st, make_desc(xt + st * 32), (n | st) != 0);
    wg_commit();
    wg_wait<1>();
    if (n > 0) {
      // step n - 1 retired in this warp: release its slot; the feeder refills it once all 4 warps released it
      const int ps = q * XS + (n - 1) % XS;
      __syncwarp();
      if (lane == 0) mbar_arrive(s2u(&empty[ps]));
      const int nk = n - 1 + XS;
      if (feeder && nk < nu) {
        mbar_wait(s2u(&empty[ps]), ((n - 1) / XS) & 1);
        const uint32_t bar = s2u(&full[ps]);
        mbar_expect_tx(bar, GG::XT);
        tma_2d(xring + ps * GG::XT, &xmap, (kb0 + q + 2 * nk) * 64, t0, bar);
      }
    }
  };
  {
    constexpr int U = RR % 2 ? 2 * RR : RR;
    for (int n0 = 0; n0 < nu; n0 += U) {
#pragma unroll
      for (int u = 0; u < U; u++) if (n0 + u < nu) step(n0 + u, wr[u % RR], aa[u % 2]);
    }
  }
  wg_wait<0>();
  if (nu == 0) {
#pragma unroll
    for (int i = 0; i < MT / 2; i++) acc[i] = 0.f;
  }
  CG_TS(2)
  __syncthreads();
  {
    float* rq = red + q * 64 * GG::RS;
    const int r0 = s * 16 + g;
#pragma unroll
    for (int j = 0; j < MT / 8; j++) {
      const int t = 8 * j + 2 * cc;
      rq[r0 * GG::RS + t] = acc[4 * j]; rq[r0 * GG::RS + t + 1] = acc[4 * j + 1];
      rq[(r0 + 8) * GG::RS + t] = acc[4 * j + 2]; rq[(r0 + 8) * GG::RS + t + 1] = acc[4 * j + 3];
    }
  }
  __syncthreads();
  CG_TS(3)
  constexpr int NG = GG::NG, NGO = GG::NGO;
  const int og0 = CL > 1 ? (kp * NG) / CL : 0, og1 = CL > 1 ? ((kp + 1) * NG) / CL : NG;
  auto group_sum = [&](int o, float (&v)[8]) {
    const int t = o % MT, r8 = (o / MT) * 8;
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = red[(r8 + j) * GG::RS + t] + red[(64 + r8 + j) * GG::RS + t];
  };
  if (CL > 1) {
    for (int o = tid; o < NG; o += 256) {
      if (o >= og0 && o < og1) continue;
      float v[8];
      group_sum(o, v);
      const int owner = ((o + 1) * CL - 1) / NG;
      const int sidx = kp < owner ? kp : kp - 1;
      uint32_t dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(s2u(recvb) + (uint32_t)((sidx * NGO + o - (owner * NG) / CL) * 32)), "r"(owner));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(bar) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst + 16), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]), "r"(bar) : "memory");
    }
    CG_TS(5)
    mbar_wait(s2u(rbar), 0);
    CG_TS(6)
  }
  for (int o = og0 + tid; o < og1; o += 256) {
    const int t = o % MT, r8 = (o / MT) * 8;
    float v[8];
    group_sum(o, v);
    if (CL > 1) {
#pragma unroll
      for (int qq = 0; qq < CL - 1; qq++) {
        const float* rp = recvb + (qq * NGO + o - og0) * 8;
        const float4 a2 = *(const float4*)rp, b2 = *(const float4*)(rp + 4);
        v[0] += a2.x; v[1] += a2.y; v[2] += a2.z; v[3] += a2.w; v[4] += b2.x; v[5] += b2.y; v[6] += b2.z; v[7] += b2.w;
      }
    }
    if (t0 + t < p.m) {
      uint4 pk;
      __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]), h1 = __floats2bfloat162_rn(v[2], v[3]);
      __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]), h3 = __floats2bfloat162_rn(v[6], v[7]);
      pk.x = *(uint32_t*)&h0; pk.y = *(uint32_t*)&h1; pk.z = *(uint32_t*)&h2; pk.w = *(uint32_t*)&h3;
      *(uint4*)(p.out + (size_t)(t0 + t) * p.N + grp * 64 + r8) = pk;
    }
  }
  CG_TS(7)
  if (p.dbg) __syncthreads();
  CG_TS(4)
}
}  // namespace cg

static PFN_cuTensorMapEncodeTiled_v12000 cg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: natural units [S][KB][1536]; esc: plan_cg records; out [m][N] bf16
void cg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t CL, int64_t XS, int64_t R, torch::Tensor dbg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  cg::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.m = m; p.N = N; p.KB = (int)KB;
  p.base4 = (uint32_t)base * 0x01010101u;
  p.dbg = (dbg.defined() && dbg.numel()) ? (long long*)dbg.data_ptr() : nullptr;
  p.ngrp = (int)(S / 4);
  const int G = (int)(S / 4 * CL) * ((m + (int)MT - 1) / (int)MT);   // token tiles of MT
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  // m < MT: load only the real rows (rounded up to 8) instead of zero-filled out-of-bounds rows (slow TMA path); the
  // rest of the tile keeps stale data that only feeds output columns >= m, which are never stored
  const int brows = m >= MT ? (int)MT : ((m + 7) / 8) * 8;
  p.xbytes = brows * 128;
  cuuint32_t box[2] = {64, (cuuint32_t)brows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = cg_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  // output tile map (CL = 1 epilogue): [m][N] bf16, box 64 rows x MT tokens, 128B swizzle (conflict-free tile writes)
  CUtensorMap omap;
  cuuint64_t odims[2] = {(cuuint64_t)N, (cuuint64_t)m};
  cuuint64_t ostrides[1] = {(cuuint64_t)N * 2};
  // CL = 1: box 64 rows x MT tokens, 128B swizzle; CL > 1: one 16-row warp block per store, no swizzle
  cuuint32_t obox[2] = {CL == 1 ? 64u : 16u, (cuuint32_t)MT};
  r = cg_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), odims, ostrides, obox, estr,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, CL == 1 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                      CU_TENSOR_MAP_L2_PROMOTION_NONE,
                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (out) failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
#define CGL(mt, cl, xs, rr)                                                                                          \
  if (MT == mt && CL == cl && XS == xs && R == rr) {                                                                 \
    using GG = cg::Geo<mt, cl, xs, rr>;                                                                              \
    auto kf = cg::kern<mt, cl, xs, rr>;                                                                              \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }    \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(cg::NTH); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;    \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, map, p, omap);                                                       \
    TORCH_CHECK(e == cudaSuccess, "cg launch: ", cudaGetErrorString(e));                                             \
    return;                                                                                                          \
  }
#define CGL2(mt, cl, xs, rr)                                                                                         \
  if (MT == mt && CL == cl && XS == 100 + xs && R == rr) {                                                           \
    using GG = cg::Geo2<mt, cl, xs>;                                                                                 \
    auto kf = cg::kern2<mt, cl, xs, rr>;                                                                             \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }    \
    const int ngrp = (int)(S / 4), TT = (m + mt - 1) / mt;                                                           \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(TT * ngrp * cl)); lc.blockDim = dim3(256); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, map, p, ngrp);                                                       \
    TORCH_CHECK(e == cudaSuccess, "cg2 launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  CGL2(128, 1, 4, 3) CGL2(128, 2, 4, 3) CGL2(128, 3, 4, 3) CGL2(128, 1, 4, 4) CGL2(128, 2, 4, 4) CGL2(128, 3, 4, 4)
  CGL2(128, 1, 5, 3) CGL2(128, 2, 5, 3) CGL2(128, 1, 3, 4) CGL2(128, 2, 3, 4)
  CGL(128, 3, 3, 4) CGL(128, 1, 4, 4) CGL(128, 2, 4, 3) CGL(128, 1, 4, 6)
  CGL(128, 3, 4, 3) CGL(128, 3, 4, 4)


  TORCH_CHECK(false, "cg: no instantiation MT=", MT, " CL=", CL, " XS=", XS, " R=", R);
}
