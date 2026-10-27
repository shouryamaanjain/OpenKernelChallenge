// sab: swap-AB register-direct GEMM on 12-bit compressed weights for m <= 32 (decode 32).
// mma.sync m16n8k16 with the operands swapped: A = x (two m16 token tiles: tokens 0-15 and 16-31), B = W^T (an 8-row
// strip of W as the n8 side). A warp holds R strips (8 R rows) of one K range, so every x fragment it loads feeds 2 R
// mma (R = 8: 64 rows, 1 KB of x per 1.5 KB of weights; rd at MT = 4 needs 4 KB of x per 1.5 KB unit).
// Weights stream straight into registers (LDG, SG groups in flight, no shared memory); x goes through a per-warp
// cp.async ring in shared memory: each lane copies and reads back only its own 16 B chunks, so no barrier is needed.
// Unit = 1536 B = 32 weights per lane in rd's 12-bit format (low byte planes 0 / 1 + d9 code plane, the same decode):
// the 8 (strip, k16 step) B fragments of a lane. R = 4: unit = 4 strips x 2 steps (plane p = step p, word = strip);
// R = 8: unit = 8 strips x 1 step (plane p, word wd = strip wd + 4 p), two units per 32-k group.
// k order inside a 32-k group q: lane c's x run of token t is x[t][32 q + 8 c .. + 7] (one 16 B chunk); k16 step s uses
// positions 4 s .. 4 s + 3 of it (logical k 2c, 2c+1, 2c+8, 2c+9). The weight bytes use the same order.
// Escapes (~1.4e-4 of the weights): the true high byte replaces the decoded one in the B registers (per-warp records,
// r8's format: unit | lane << 8 | elem << 13 | hb << 18, sorted by unit).
// CTA = RG row groups x WK warps along K (warp = ks RG + rg); the WK partial sums meet in shared memory. S > 1: a
// cluster of S CTAs splits K (rank r: K range r K / S ..) with an owner-distributed DSMEM sum (as rx).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef SAB_ESR
#define SAB_ESR 32      // escape-record slots per warp (one word per lane)
#endif

namespace sab {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 ldw_ef(const void* p, uint64_t pol) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
template <bool CA>
DEV void cpx(uint32_t dst, const void* src, uint32_t n) {   // 16 B; zero fill beyond n source bytes (n = 0 or 16)
  if (CA) asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
// one unit (3 x 16 B per lane) -> 16 B-fragment registers: b[4 wd + p] / b[4 wd + p + 2] = (b0, b1) of plane p, word wd
DEV void decode(const uint4* u, uint32_t base4, uint32_t* b) {
  const uint32_t lg[4] = {u[0].x, u[0].y, u[0].z, u[0].w};
  const uint32_t lg8[4] = {u[1].x, u[1].y, u[1].z, u[1].w};
  const uint32_t cw[4] = {u[2].x, u[2].y, u[2].z, u[2].w};
#pragma unroll
  for (int st = 0; st < 4; st++) {
    // d9 code bytes: bits 0-2 offset (plane 0), bit 7 its sign; bits 4-6 offset (plane 1), its sign in bit 3 of the
    // next byte (cyclic): one 4-bit rotate lines both sign sets up at bit 7
    const uint32_t hg = (cw[st] & 0x87878787u) + base4;
    const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
    b[4 * st + 0] = prmt(lg[st], hg, 0x5140);
    b[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
    b[4 * st + 2] = prmt(lg[st], hg, 0x7362);
    b[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
  }
}

// OPT: 1 x copies through L1 (cp.async.ca; for RG > 1 the row groups of a K range share x lines), 2 no escape
// handling (diagnostic, NOT exact), 4 weights with an L2 evict-first hint, 8 x straight into registers (LDG, SG deep)
// instead of the shared-memory ring. Diagnostics (NOT exact): 16 no mma (operands xor-folded into the accumulators),
// 32 no x loads (constant A), 64 no decode (raw unit words as B).
// 128 (DESC) deferred escapes: no escape code between the decode and the mma; the escapes of group n are corrected at
// step n + DD (after its mma) by fp32 FMAs into the accumulators, acc += -x v, then += x w (v = the decoded value, w
// the true one; both exact bf16, so probe rows stay exact), with x read from the x ring, which keeps DD + 1 extra
// slots. Records (2 words, lane i holds record i, sorted by group): q | strip << 8 | row-in-strip << 11 | k offset in
// the group << 14, hb | lb << 8. The records are only needed DD groups after the start (no start-up wait).
// 256 (XROT) rotated k order: step n of a warp works on k group q = (n + rb) % KG (rb = the CTA's row block), so the
// CTAs of one K range do not all ask for the same x lines at the same time (units are packed in that order; records
// refer to steps)
// 512 (with 128): defer distance 1 instead of 2 (one ring slot less)
// 2048 (EIN) inline records: each warp's record words sit right after its step-0 units in the stream (step 0 =
// [G][UPG 1536 + RB], RB = 128 B, 256 B with DESC; steps n >= 1 = [G][UPG][1536] each), loaded right after them, so
// they arrive in the same DRAM bursts (a separate record array loses to the stream's row hits and arrives late)
// 4096 (TRE) last-finisher tree reduction instead of the end-of-kernel CTA barrier + shared-memory sum: the WK warps
// of a row group meet pairwise in a binary tree (shared-memory tickets); the first warp at a node publishes its sum and
// retires, the second adds it and moves up; the warp that completes the root holds the CTA sum of the row group in
// registers and stores bf16 (S > 1: pushes the other ranks' slots and adds what it owns) without a CTA barrier
// 1024 (UNEV) uneven K split: the K / 32 groups are split over the S ranks and then the WK warps of a rank as evenly as
// integer division allows (rank r: [r Q / S, (r + 1) Q / S), warp ks of it likewise); a warp runs kg <= KG groups
#ifdef SAB_TL
// per-CTA timeline (globaltimer, ns): 0 start, 1 prologue issued, 2 first group done, 3 loop end (warp 0), 4 partials
// in shared memory (after the CTA barrier), 5 end; 6 = SM id
__device__ long long sab_tl[4096 * 8];
__device__ long long sab_tlw[4096 * 32];   // per-warp loop end (SAB_TL)
#ifdef SAB_TLC   // SM cycles (clock64) instead of ns: only differences within one CTA are meaningful
#define SABT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory"); sab_tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define SABT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); sab_tl[blockIdx.x * 8 + (k)] = t_; }
#endif
#else
#define SABT(k)
#endif
template <int R, int SG, int WK, int RG, int S, int KG, int OPT>
__global__ void __launch_bounds__(RG * WK * 32, 1) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                       __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                       int m, int N, int K, uint32_t base4) {
  // owner-distributed cluster sum: rank o owns slots [o NI / S, (o + 1) NI / S) (uneven when S does not divide NI)
  constexpr int NW = RG * WK, UPG = R / 4, NI = RG * 2 * R * 32, OWN = (NI + S - 1) / S;
  constexpr bool XCA = OPT & 1, NOESC = (OPT & 2) || (OPT & 64), EF = OPT & 4, XR = OPT & 8;
  constexpr bool AB_NOMMA = OPT & 16, AB_NOX = OPT & 32, AB_NODEC = OPT & 64;
  constexpr bool DESC = (OPT & 128) && !NOESC;
  constexpr bool XROT = OPT & 256, UNEV = OPT & 1024, EIN = OPT & 2048;
  constexpr int RB = DESC ? 256 : 128, B0 = UPG * 1536 + RB;   // EIN: step-0 block per warp
  static_assert(!(XROT && UNEV), "XROT needs even ranges");
  constexpr int DD = (OPT & 512) ? 1 : 2, XS = (OPT & 128) ? SG + DD + 1 : SG;   // defer distance, x ring slots
  static_assert(!(DESC && XR), "DESC reads x from the ring");
  static_assert(R == 4 || R == 8, "R");
  static_assert(KG >= SG, "SG groups in flight");
  static_assert(UPG * KG < 255, "unit index fits the record byte");
  constexpr bool TRE = OPT & 4096;
  static_assert(!TRE || (WK & (WK - 1)) == 0, "TRE: WK a power of two");
  constexpr int NODES = WK - 1;                                // TRE tree nodes per row group
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sb = s2u(smem);
  // shared memory: x rings | [WK][NI] partial sums (TRE: [RG][NODES][2 R][32] node slots) | S > 1: [(S - 1)][OWN]
  // received partials | receive mbarrier | TRE: [RG][NODES][2] ticket / ready words
  float4* red = (float4*)(smem + (XR ? 0 : NW * XS * 2048));
  float4* recv = red + (TRE ? RG * NODES * 2 * R * 32 : WK * NI);
  const uint32_t rbar = s2u(recv + (S - 1) * OWN);
  int* tcnt = (int*)(recv + (S - 1) * OWN + 1);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int ks = warp / RG, rg = warp - ks * RG;
  const int rank = S > 1 ? (int)(blockIdx.x % S) : 0, rb = (int)(blockIdx.x / S);
  int kw0, kg;
  if constexpr (UNEV) {
    const int Q = K / 32, c0r = (rank * Q) / S, Qr = ((rank + 1) * Q) / S - c0r;
    const int c0 = c0r + (ks * Qr) / WK;
    kg = c0r + ((ks + 1) * Qr) / WK - c0;
    kw0 = 32 * c0;
  } else {
    kw0 = rank * (K / S) + ks * (K / (S * WK));
    kg = KG;
  }
  const int gw = blockIdx.x * NW + warp;
  SABT(0)
#ifdef SAB_TL
  if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); sab_tl[blockIdx.x * 8 + 6] = sm_; }
#endif
  if constexpr (TRE) {
    if (tid < 2 * RG * NODES) tcnt[tid] = 0;
    __syncthreads();                                         // (at t = 0: the tickets are zero before anyone finishes)
  }
  if (S > 1 && tid == 0) {
    mbar_init(rbar, 1);
    mbar_expect_tx(rbar, (S - 1) * (((rank + 1) * NI) / S - (rank * NI) / S) * 16);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // escape records of this warp first (lane i holds record i), then the weight and x prologue
  uint32_t er = 0xFFFFFFFFu, er1 = 0u;
  if constexpr (EIN || NOESC) {
  } else if constexpr (DESC) {
    if (lane < SAB_ESR) asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(er), "=r"(er1) : "l"(esc + ((size_t)gw * SAB_ESR + lane) * 2));
  } else if (!NOESC && lane < SAB_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(esc + (size_t)gw * SAB_ESR + lane));
  order_point(m);
  uint64_t pol = 0;
  if constexpr (EF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const size_t us = (size_t)gridDim.x * NW * 1536;            // units in stream order: unit n of warp gw at (n G + gw) 1536
  const uint8_t* wp = w + (size_t)gw * 1536 + lane * 16;
  // EIN: step 0 at w + gw B0, step n >= 1 at w + G B0 + ((n - 1) G + gw) UPG 1536
  const uint8_t* w0p = w + (size_t)gw * B0 + lane * 16;
  const uint8_t* wnp = w + (size_t)gridDim.x * NW * B0 + (size_t)gw * (UPG * 1536) + lane * 16;
  const size_t sN = (size_t)gridDim.x * NW * (UPG * 1536);
  const uint32_t xr0 = sb + warp * (XS * 2048);               // the warp's x ring
  const uint32_t xr = xr0 + lane * 16;                        // this lane's chunks in it
  const __nv_bfloat16* xs[4];
  uint32_t xn[4];
#pragma unroll
  for (int th = 0; th < 4; th++) {                            // th = 2 i + h: token 16 i + 8 h + g
    const int t = 16 * (th >> 1) + 8 * (th & 1) + g;
    xs[th] = x + (size_t)min(t, m - 1) * K + kw0 + 8 * c;
    xn[th] = t < m ? 16u : 0u;
  }
  uint4 wv[SG][UPG][3];
  uint4 xv[XR ? SG : 1][4];
  auto issue = [&](int slot, int n) {                         // group n -> slot: UPG units + the x chunk
#pragma unroll
    for (int u = 0; u < UPG; u++) {
      const uint8_t* p = EIN ? (n == 0 ? w0p + u * 1536 : wnp + (size_t)(n - 1) * sN + u * 1536) : wp + (size_t)(UPG * n + u) * us;
      if constexpr (EF) { wv[slot][u][0] = ldw_ef(p, pol); wv[slot][u][1] = ldw_ef(p + 512, pol); wv[slot][u][2] = ldw_ef(p + 1024, pol); }
      else { wv[slot][u][0] = ldw(p); wv[slot][u][1] = ldw(p + 512); wv[slot][u][2] = ldw(p + 1024); }
    }
    if constexpr (EIN && !NOESC) {
      if (n == 0 && lane < SAB_ESR) {                         // this warp's records, right behind its step-0 units
        const uint8_t* rp = w0p - lane * 16 + UPG * 1536;
        if constexpr (DESC) asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(er), "=r"(er1) : "l"(rp + lane * 8));
        else asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(rp + lane * 4));
      }
    }
    if constexpr (AB_NOX) {
    } else if constexpr (XR) {
#pragma unroll
      for (int th = 0; th < 4; th++) xv[XR ? slot : 0][th] = ldx(xs[th] + 32 * (XROT ? (n + rb) % KG : n));
    } else {
#pragma unroll
      for (int th = 0; th < 4; th++) cpx<XCA>(xr + (XS == SG ? slot : n % XS) * 2048 + th * 512, xs[th] + 32 * (XROT ? (n + rb) % KG : n), xn[th]);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int s = 0; s < SG; s++) issue(s, s);                   // (UNEV: the host checks kg >= SG for every warp)
  order_point(m);
  SABT(1)
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[2][R][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < R; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er, 0), rnext1 = DESC ? __shfl_sync(0xffffffffu, er1, 0) : 0u;
  int eidx = 0;
  const uint32_t b7 = base4 & 0x7Fu;
  // DESC: escapes of group ng (its x chunk is still in ring slot ng % XS)
  auto fix = [&](const int ng) {
    if ((rnext & 0xFFu) != (uint32_t)ng) return;
    __syncwarp();                                            // other lanes' cp.async data of the slot
    do {
      const int strip = (rnext >> 8) & 7, rr = (rnext >> 11) & 7, ko = (rnext >> 14) & 31;
      const uint32_t hbv = rnext1 & 0xFFu, lbv = (rnext1 >> 8) & 0xFFu;
      if (c == (rr >> 1)) {
        const float wf = __uint_as_float(((hbv << 8) | lbv) << 16);
        const float vf = __uint_as_float(((((hbv & 0x80u) | b7) << 8) | lbv) << 16);
        const uint32_t xa_ = xr0 + (ng % XS) * 2048 + (4 * g + (ko >> 3)) * 16 + (ko & 7) * 2;
        float xf[4];
#pragma unroll
        for (int th = 0; th < 4; th++) {
          uint32_t hv; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(hv) : "r"(xa_ + th * 512) : "memory");
          xf[th] = __uint_as_float(hv << 16);
        }
        const bool odd = rr & 1;
#pragma unroll
        for (int j = 0; j < R; j++) {
          if (j == strip) {
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
              for (int h = 0; h < 2; h++) {
                const float xv_ = xf[2 * i + h];
                if (odd) acc[i][j][2 * h + 1] = fmaf(xv_, wf, fmaf(-xv_, vf, acc[i][j][2 * h + 1]));
                else acc[i][j][2 * h] = fmaf(xv_, wf, fmaf(-xv_, vf, acc[i][j][2 * h]));
              }
          }
        }
      }
      eidx++;
      rnext = eidx < SAB_ESR ? __shfl_sync(0xffffffffu, er, eidx & 31) : 0xFFFFFFFFu;
      rnext1 = __shfl_sync(0xffffffffu, er1, eidx & 31);
    } while ((rnext & 0xFFu) == (uint32_t)ng);
  };
  auto step = [&](const int s, const int n) {
    uint4 xa[4];
    if constexpr (AB_NOX) {
#pragma unroll
      for (int th = 0; th < 4; th++) xa[th] = make_uint4(0x3f803f80u + n + th, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
    } else if constexpr (XR) {
#pragma unroll
      for (int th = 0; th < 4; th++) xa[th] = xv[XR ? s : 0][th];
    } else {
      asm volatile("cp.async.wait_group %0;" :: "n"(SG - 1) : "memory");
#pragma unroll
      for (int th = 0; th < 4; th++) xa[th] = lds128(xr + (XS == SG ? s : n % XS) * 2048 + th * 512);
    }
    uint32_t b[UPG][16];
#pragma unroll
    for (int u = 0; u < UPG; u++) {
      if constexpr (AB_NODEC) {
#pragma unroll
        for (int q = 0; q < 4; q++) { b[u][4 * q] = wv[s][u][0].x + q; b[u][4 * q + 1] = wv[s][u][1].y + q; b[u][4 * q + 2] = wv[s][u][2].z + q; b[u][4 * q + 3] = wv[s][u][q % 3].w; }
        b[u][1] ^= wv[s][u][0].y ^ wv[s][u][0].z ^ wv[s][u][0].w ^ wv[s][u][1].x ^ wv[s][u][1].z ^ wv[s][u][2].x ^ wv[s][u][2].y;
      } else {
        decode(wv[s][u], base4, b[u]);
      }
    }
    if (n + SG < (UNEV ? kg : KG)) issue(s, n + SG);
    else if constexpr (!XR && !AB_NOX) asm volatile("cp.async.commit_group;" ::: "memory");   // keep one group per step
    order_point(m);
    if constexpr (!NOESC && !DESC) {
#pragma unroll
      for (int u = 0; u < UPG; u++) {
        while ((rnext & 0xFFu) == (uint32_t)(UPG * n + u)) {   // this unit's escapes: lane L, element e
          const int L = (rnext >> 8) & 31, e = (rnext >> 13) & 31;
          const uint32_t hbv = (rnext >> 18) & 0xFFu;
          if (lane == L) {
#pragma unroll
            for (int q = 0; q < 16; q++)
              if (q == (e >> 1)) b[u][q] = (e & 1) ? ((b[u][q] & 0x00FFFFFFu) | (hbv << 24)) : ((b[u][q] & 0xFFFF00FFu) | (hbv << 8));
          }
          eidx++;
          rnext = eidx < SAB_ESR ? __shfl_sync(0xffffffffu, er, eidx & 31) : 0xFFFFFFFFu;
        }
      }
    }
#pragma unroll
    for (int u = 0; u < UPG; u++)
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const int stp = R == 8 ? u : p;                        // k16 step within the group
#pragma unroll
        for (int wd = 0; wd < 4; wd++) {
          const int strip = R == 8 ? wd + 4 * p : wd;
          const uint32_t b0 = b[u][4 * wd + p], b1 = b[u][4 * wd + p + 2];
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const uint4 lo = xa[2 * i], hi = xa[2 * i + 1];   // tokens 16 i + g, 16 i + 8 + g
            if constexpr (AB_NOMMA) {
              acc[i][strip][0] = __uint_as_float(__float_as_uint(acc[i][strip][0]) ^ b0 ^ (stp ? lo.z ^ hi.w : lo.x ^ hi.y));
              acc[i][strip][1] = __uint_as_float(__float_as_uint(acc[i][strip][1]) ^ b1 ^ (stp ? hi.z ^ lo.w : hi.x ^ lo.y));
            } else if (stp == 0) mma(acc[i][strip], lo.x, hi.x, lo.y, hi.y, b0, b1);
            else mma(acc[i][strip], lo.z, hi.z, lo.w, hi.w, b0, b1);
          }
        }
      }
    if constexpr (DESC) { if (n >= DD) fix(n - DD); }
  };
#pragma unroll 1
  for (int n0 = 0; n0 < (UNEV ? kg : KG); n0 += SG) {
#pragma unroll
    for (int s = 0; s < SG; s++) {
      if ((!UNEV && KG % SG == 0) || n0 + s < (UNEV ? kg : KG)) step(s, n0 + s);
      if (n0 == 0 && s == 0) { SABT(2) }
    }
  }
  if constexpr (DESC) {
#pragma unroll
    for (int q = (UNEV ? kg : KG) - DD; q < (UNEV ? kg : KG); q++) fix(q);
  }
  SABT(3)
#ifdef SAB_TL
  if (lane == 0) {
    long long t_;
#ifdef SAB_TLC
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory");
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
#endif
    sab_tlw[blockIdx.x * 32 + warp] = t_;
  }
#endif
  if constexpr (TRE) {
    bool top = true;
    int loff = 0;
#pragma unroll
    for (int L = 1; (1 << L) <= WK; L++) {
      const int node = loff + (ks >> L);
      loff += WK >> L;
      int* tk = tcnt + 2 * (rg * NODES + node);
      float4* slot = red + (rg * NODES + node) * (2 * R * 32) + lane;
      int t = 0;
      if (lane == 0) t = atomicAdd(tk, 1);
      t = __shfl_sync(0xffffffffu, t, 0);
      if (t == 0) {                                          // first at this node: publish the partial sum, retire
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
          for (int j = 0; j < R; j++) slot[(i * R + j) * 32] = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
        __threadfence_block();
        __syncwarp();
        if (lane == 0) atomicExch(tk + 1, 1);
        top = false;
        break;
      }
      if (lane == 0) {                                       // second: the sibling's sum is (being) published
        long long spins = 0;
        while (atomicAdd(tk + 1, 0) == 0) { if (++spins > (1ll << 31)) asm volatile("trap;"); }
      }
      __syncwarp();
      __threadfence_block();
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < R; j++) {
          const float4 v = slot[(i * R + j) * 32];
          acc[i][j][0] += v.x; acc[i][j][1] += v.y; acc[i][j][2] += v.z; acc[i][j][3] += v.w;
        }
    }
    if (!top) return;
    SABT(4)
    // this warp holds the CTA sum of row group rg: slot idx = (rg 2 R + i R + j) 32 + lane
    if constexpr (S > 1) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the owners' receive barriers are initialized
      bool owns = false;
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < R; j++) {
          const int idx = (rg * 2 * R + i * R + j) * 32 + lane;
          int o = (idx * S) / NI;
          if (idx < (o * NI) / S) o--;
          else if (idx >= ((o + 1) * NI) / S) o++;
          if (o == rank) { owns = true; continue; }
          const int ol = (o * NI) / S;
          uint32_t dst, bar;
          const uint32_t loc = s2u(recv + (rank < o ? rank : rank - 1) * OWN + (idx - ol));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar), "r"(o));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst), "f"(acc[i][j][0]), "f"(acc[i][j][1]), "f"(acc[i][j][2]), "f"(acc[i][j][3]), "r"(bar) : "memory");
        }
      if (__any_sync(0xffffffffu, owns)) mbar_wait_cl(rbar, 0);
      const int ol = (rank * NI) / S;
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < R; j++) {
          const int idx = (rg * 2 * R + i * R + j) * 32 + lane;
          if (idx < ol || idx >= ((rank + 1) * NI) / S) continue;
#pragma unroll
          for (int q = 0; q < S - 1; q++) {
            const float4 v = recv[q * OWN + (idx - ol)];
            acc[i][j][0] += v.x; acc[i][j][1] += v.y; acc[i][j][2] += v.z; acc[i][j][3] += v.w;
          }
          const int t0 = 16 * i + g, row = rb * (RG * 8 * R) + rg * (8 * R) + 8 * j + 2 * c;
          if (t0 < m) *(__nv_bfloat162*)(out + (size_t)t0 * N + row) = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
          if (t0 + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t0 + 8) * N + row) = __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
        }
    } else {
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < R; j++) {
          const int t0 = 16 * i + g, row = rb * (RG * 8 * R) + rg * (8 * R) + 8 * j + 2 * c;
          if (t0 < m) *(__nv_bfloat162*)(out + (size_t)t0 * N + row) = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
          if (t0 + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t0 + 8) * N + row) = __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
        }
    }
    SABT(5)
    return;
  }
  // partial sums: red[ks][(rg 2 R + i R + j) 32 + lane]
  {
    float4* my = red + ks * NI + rg * (2 * R * 32) + lane;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int j = 0; j < R; j++) my[(i * R + j) * 32] = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
  }
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  SABT(4)
  for (int idx = tid; idx < NI; idx += NW * 32) {
    float4 v = red[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 t = red[q * NI + idx]; v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w; }
    if constexpr (S > 1) {
      int o = (idx * S) / NI;
      if (idx < (o * NI) / S) o--;
      else if (idx >= ((o + 1) * NI) / S) o++;
      const int ol = (o * NI) / S;                        // first slot owned by o
      if (rank != o) {
        uint32_t dst, bar;
        const uint32_t loc = s2u(recv + (rank < o ? rank : rank - 1) * OWN + (idx - ol));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
        continue;
      }
      mbar_wait_cl(rbar, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 t = recv[q * OWN + (idx - ol)]; v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w; }
    }
    if (idx == 0) { SABT(7) }
    // idx = ((rg 2 + i) R + j) 32 + lane: D[token 16 i + g (+ 8)][row 8 j + 2 c (+ 1)]
    const int ln = idx & 31, jj = (idx >> 5) % R, ii = ((idx >> 5) / R) & 1, rgi = (idx >> 5) / (2 * R);
    const int t0 = 16 * ii + (ln >> 2), row = rb * (RG * 8 * R) + rgi * (8 * R) + 8 * jj + 2 * (ln & 3);
    if (t0 < m) *(__nv_bfloat162*)(out + (size_t)t0 * N + row) = __floats2bfloat162_rn(v.x, v.y);
    if (t0 + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t0 + 8) * N + row) = __floats2bfloat162_rn(v.z, v.w);
  }
  SABT(5)
  // no closing cluster barrier: an owner's receive barrier completes only after every push into it has landed
}

// ---------------------------------------------------------------------------------------------------------------------
// kdyn: sab with dynamic K balancing inside the CTA. The WK warps of a row group grab its Q = K / (32 S) k groups from a
// shared-memory counter (the first WK SG statically: slot s of warp ks = group s WK + ks), so a warp whose loads come
// back late does fewer groups instead of holding up the CTA (static split: ~1-1.2 us between the CTA's first and last
// warp on the H100). Units carry a 16 B escape header (unit stride 1552 B: count, then up to 5 records lane | elem << 5 |
// hb << 10, 3 bytes each) since any warp may process any group. Stream: [Q][CTAs][RG][UPG][1552]. OPT: 1 x through L1
// (.ca), 2 no escape handling (diagnostic). Cluster rank r owns the K / 32 groups [r Qt / S, (r + 1) Qt / S) (uneven
// when S does not divide them; Q = the largest share, the stream has holes past a rank's share)
template <int R, int SG, int WK, int RG, int S, int Q, int OPT>
__global__ void __launch_bounds__(RG * WK * 32, 1) kdyn(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                       __nv_bfloat16* __restrict__ out, int m, int N, int K, uint32_t base4) {
  constexpr int NW = RG * WK, UPG = R / 4, NI = RG * 2 * R * 32, OWN = (NI + S - 1) / S, UB = 1552;
  constexpr bool XCA = OPT & 1, NOESC = OPT & 2;
  static_assert(R == 4 || R == 8, "R");
  static_assert(Q >= WK * SG, "every warp starts with SG groups");
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sb = s2u(smem);
  float4* red = (float4*)(smem + NW * SG * 2048);            // [WK][NI] partial sums
  float4* recv = red + WK * NI;                               // S > 1: [(S - 1)][OWN]
  const uint32_t rbar = s2u(recv + (S - 1) * OWN);
  int* cnt = (int*)(recv + (S - 1) * OWN + 1);                // [RG] next group to hand out
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int ks = warp / RG, rg = warp - ks * RG;
  const int rank = S > 1 ? (int)(blockIdx.x % S) : 0, rb = (int)(blockIdx.x / S);
  const int Qt = K / 32, c0r = (rank * Qt) / S, Qr = ((rank + 1) * Qt) / S - c0r;   // this rank's k groups
  const int kc0 = 32 * c0r;
  SABT(0)
  if (tid < RG) cnt[tid] = WK * SG;
  if (S > 1 && tid == 0) {
    mbar_init(rbar, 1);
    mbar_expect_tx(rbar, (S - 1) * (((rank + 1) * NI) / S - (rank * NI) / S) * 16);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const uint8_t* wb = w + ((size_t)blockIdx.x * RG + rg) * UPG * UB + lane * 16;
  const size_t js = (size_t)gridDim.x * RG * UPG * UB;       // stride of one k group in the stream
  const uint32_t xr = sb + warp * (SG * 2048) + lane * 16;
  const __nv_bfloat16* xs[4];
  uint32_t xn[4];
#pragma unroll
  for (int th = 0; th < 4; th++) {
    const int t = 16 * (th >> 1) + 8 * (th & 1) + g;
    xs[th] = x + (size_t)min(t, m - 1) * K + kc0 + 8 * c;
    xn[th] = t < m ? 16u : 0u;
  }
  uint4 wv[SG][UPG][3], hv[SG][UPG];
  int jj[SG];
  auto issue = [&](int slot, int j) {
#pragma unroll
    for (int u = 0; u < UPG; u++) {
      const uint8_t* p = wb + (size_t)j * js + u * UB;
      wv[slot][u][0] = ldw(p); wv[slot][u][1] = ldw(p + 512); wv[slot][u][2] = ldw(p + 1024);
      if constexpr (!NOESC) hv[slot][u] = ldx(p - lane * 16 + 1536);   // the unit's escape header (same for all lanes)
    }
#pragma unroll
    for (int th = 0; th < 4; th++) cpx<XCA>(xr + slot * 2048 + th * 512, xs[th] + 32 * j, xn[th]);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int s = 0; s < SG; s++) { jj[s] = s * WK + ks; issue(s, jj[s]); }
  order_point(m);
  SABT(1)
  __syncthreads();                                            // counters set (t = 0)
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  int jnext = 0;                                              // the next group, grabbed one step ahead
  if (lane == 0) jnext = atomicAdd(cnt + rg, 1);
  jnext = __shfl_sync(0xffffffffu, jnext, 0);
  float acc[2][R][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < R; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
#pragma unroll 1
  for (;;) {
    bool fin = false;
#pragma unroll
    for (int s = 0; s < SG; s++) {
      if (jj[s] < 0) { fin = true; break; }
      asm volatile("cp.async.wait_group %0;" :: "n"(SG - 1) : "memory");
      uint4 xa[4];
#pragma unroll
      for (int th = 0; th < 4; th++) xa[th] = lds128(xr + s * 2048 + th * 512);
      uint32_t b[UPG][16];
      uint4 hd[UPG];
#pragma unroll
      for (int u = 0; u < UPG; u++) { decode(wv[s][u], base4, b[u]); hd[u] = hv[s][u]; }
      if (jnext < Qr) {
        issue(s, jnext);
        jj[s] = jnext;
        int t_ = 0;
        if (lane == 0) t_ = atomicAdd(cnt + rg, 1);
        jnext = __shfl_sync(0xffffffffu, t_, 0);
      } else {
        jj[s] = -1;
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
      order_point(m);
      if constexpr (!NOESC) {
#pragma unroll
        for (int u = 0; u < UPG; u++) {
          const uint32_t ne = hd[u].x & 0xFFu;
          if (ne) {                                           // uniform: the header is the same for every lane
            const uint32_t h[5] = {hd[u].x, hd[u].y, hd[u].z, hd[u].w, 0u};
#pragma unroll
            for (int i = 0; i < 5; i++) {
              if ((uint32_t)i < ne) {
                const int o = 1 + 3 * i;
                const uint32_t rec = __funnelshift_r(h[o >> 2], h[(o >> 2) + 1], 8 * (o & 3)) & 0xFFFFFFu;
                const int L = rec & 31, e = (rec >> 5) & 31;
                const uint32_t hbv = (rec >> 10) & 0xFFu;
                if (lane == L) {
#pragma unroll
                  for (int q = 0; q < 16; q++)
                    if (q == (e >> 1)) b[u][q] = (e & 1) ? ((b[u][q] & 0x00FFFFFFu) | (hbv << 24)) : ((b[u][q] & 0xFFFF00FFu) | (hbv << 8));
                }
              }
            }
          }
        }
      }
#pragma unroll
      for (int u = 0; u < UPG; u++)
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const int stp = R == 8 ? u : p;
#pragma unroll
          for (int wd = 0; wd < 4; wd++) {
            const int strip = R == 8 ? wd + 4 * p : wd;
            const uint32_t b0 = b[u][4 * wd + p], b1 = b[u][4 * wd + p + 2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
              const uint4 lo = xa[2 * i], hi = xa[2 * i + 1];
              if (stp == 0) mma(acc[i][strip], lo.x, hi.x, lo.y, hi.y, b0, b1);
              else mma(acc[i][strip], lo.z, hi.z, lo.w, hi.w, b0, b1);
            }
          }
        }
    }
    if (fin) break;
  }
  SABT(3)
#ifdef SAB_TL
  if (lane == 0) {
    long long t_;
#ifdef SAB_TLC
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) :: "memory");
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
#endif
    sab_tlw[blockIdx.x * 32 + warp] = t_;
  }
#endif
  {
    float4* my = red + ks * NI + rg * (2 * R * 32) + lane;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int j = 0; j < R; j++) my[(i * R + j) * 32] = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
  }
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  SABT(4)
  for (int idx = tid; idx < NI; idx += NW * 32) {
    float4 v = red[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 t = red[q * NI + idx]; v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w; }
    if constexpr (S > 1) {
      int o = (idx * S) / NI;
      if (idx < (o * NI) / S) o--;
      else if (idx >= ((o + 1) * NI) / S) o++;
      const int ol = (o * NI) / S;
      if (rank != o) {
        uint32_t dst, bar;
        const uint32_t loc = s2u(recv + (rank < o ? rank : rank - 1) * OWN + (idx - ol));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
        continue;
      }
      mbar_wait_cl(rbar, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 t = recv[q * OWN + (idx - ol)]; v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w; }
    }
    if (idx == 0) { SABT(7) }
    const int ln = idx & 31, jj2 = (idx >> 5) % R, ii = ((idx >> 5) / R) & 1, rgi = (idx >> 5) / (2 * R);
    const int t0 = 16 * ii + (ln >> 2), row = rb * (RG * 8 * R) + rgi * (8 * R) + 8 * jj2 + 2 * (ln & 3);
    if (t0 < m) *(__nv_bfloat162*)(out + (size_t)t0 * N + row) = __floats2bfloat162_rn(v.x, v.y);
    if (t0 + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t0 + 8) * N + row) = __floats2bfloat162_rn(v.z, v.w);
  }
  SABT(5)
}
}  // namespace sab

#ifndef SAB_LIST   // (R, SG, WK, RG, S, KG, OPT)
#define SAB_LIST(X) X(8, 4, 8, 1, 1, 16, 0)
#endif

#ifdef SAB_TL
torch::Tensor sab_tl_get(int64_t n) {   // first n CTAs' timeline rows [n][8] (int64), then [n][32] per-warp loop ends
  auto t = torch::empty({n * 40}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), sab::sab_tl, n * 8 * sizeof(long long));
  cudaMemcpyFromSymbol((char*)t.data_ptr() + n * 8 * sizeof(long long), sab::sab_tlw, n * 32 * sizeof(long long));
  return t;
}
void sab_tl_clear() { static long long z[4096 * 32]; cudaMemcpyToSymbol(sab::sab_tl, z, 4096 * 8 * sizeof(long long)); cudaMemcpyToSymbol(sab::sab_tlw, z, sizeof(z)); }
#endif

#ifndef SABD_LIST   // kdyn: (R, SG, WK, RG, S, Q, OPT)
#define SABD_LIST(X)
#endif

int64_t sab_smem(int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT) {
  if (OPT & 8192) {   // kdyn
    const int64_t NW = RG * WK, NI = RG * 2 * R * 32;
    return NW * SG * 2048 + WK * NI * 16 + (S - 1) * ((NI + S - 1) / S) * 16 + 16 + 4 * RG;
  }
  const int64_t NW = RG * WK, NI = RG * 2 * R * 32;
  const int64_t XS = (OPT & 128) ? SG + ((OPT & 512) ? 2 : 3) : SG;
  const bool tre = OPT & 4096;
  return ((OPT & 8) ? 0 : NW * XS * 2048) + (tre ? RG * (WK - 1) * 2 * R * 32 * 16 : WK * NI * 16) +
         (S - 1) * ((NI + S - 1) / S) * 16 + 16 + (tre ? 8 * RG * (WK - 1) : 0);
}

// units: [KU][G][1536] in stream order (G = CTAs x warps), esc: [G][SAB_ESR] records
void sab_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t R, int64_t SG,
             int64_t WK, int64_t RG, int64_t S, int64_t OPT) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int rows_cta = (int)(RG * 8 * R);
  const bool unev = OPT & 1024;
  TORCH_CHECK(m >= 1 && m <= 32 && N % rows_cta == 0 && K % 32 == 0, "sab: shape");
  if (!(OPT & 8192)) TORCH_CHECK(unev || K % (S * WK * 32) == 0, "sab: K split");
  const int Q = K / 32;
  // even: KG groups per warp; uneven: KG = the largest warp count, every warp needs >= SG groups
  const int KG = unev ? ((Q + S - 1) / S + WK - 1) / WK : (int)(K / (S * WK * 32));
  if (unev && !(OPT & 8192)) TORCH_CHECK((Q / S) / WK >= SG, "sab: uneven split leaves a warp with fewer than SG groups");
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
#define SABX(r, sg, wk, rg, s, kg, opt)                                                                              \
  if (R == r && SG == sg && WK == wk && RG == rg && S == s && KG == kg && OPT == opt) {                               \
    auto kf = sab::kern<r, sg, wk, rg, s, kg, opt>;                                                                  \
    const int smem = (int)sab_smem(r, sg, wk, rg, s, opt);                                                           \
    TORCH_CHECK(smem <= 232448, "sab: shared memory");                                                               \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                     \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)((N / rows_cta) * s)); lc.blockDim = dim3(rg * wk * 32); lc.dynamicSmemBytes = smem; \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = s; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                             \
    lc.attrs = at; lc.numAttrs = s > 1 ? 1 : 0;                                                                      \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, b4);                                        \
    TORCH_CHECK(e == cudaSuccess, "sab launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  if (OPT & 8192) {   // kdyn (OPT bits 0-12 are its own options)
    const int Qd = (K / 32 + (int)S - 1) / (int)S;           // the largest rank share
    TORCH_CHECK((K / 32) / S >= WK * SG, "sab dyn: a rank has fewer than WK SG groups");
#define SABDX(r, sg, wk, rg, s, q, opt)                                                                              \
    if (R == r && SG == sg && WK == wk && RG == rg && S == s && Qd == q && (OPT & 8191) == opt) {                    \
      auto kf = sab::kdyn<r, sg, wk, rg, s, q, opt>;                                                                 \
      const int smem = (int)sab_smem(r, sg, wk, rg, s, 8192);                                                        \
      TORCH_CHECK(smem <= 232448, "sab dyn: shared memory");                                                         \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                   \
      cudaLaunchConfig_t lc = {};                                                                                    \
      lc.gridDim = dim3((unsigned)((N / rows_cta) * s)); lc.blockDim = dim3(rg * wk * 32); lc.dynamicSmemBytes = smem; \
      lc.stream = st;                                                                                                \
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                     \
      at[0].val.clusterDim.x = s; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
      lc.attrs = at; lc.numAttrs = s > 1 ? 1 : 0;                                                                    \
      cudaError_t e = cudaLaunchKernelEx(&lc, kf, wp, xp, op, m, N, K, b4);                                          \
      TORCH_CHECK(e == cudaSuccess, "sab dyn launch: ", cudaGetErrorString(e));                                      \
      return;                                                                                                        \
    }
    SABD_LIST(SABDX)
    TORCH_CHECK(false, "sab dyn: no instantiation R=", R, " SG=", SG, " WK=", WK, " RG=", RG, " S=", S, " Q=", Qd, " OPT=", OPT);
  }
  SAB_LIST(SABX)
  TORCH_CHECK(false, "sab: no instantiation R=", R, " SG=", SG, " WK=", WK, " RG=", RG, " S=", S, " KG=", KG, " OPT=", OPT);
}
