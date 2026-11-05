// qb (agent_m32, Oct 29): qkv small-m GEMV / skinny GEMM (m <= 16) on rd's 12-bit perm units (compress_bf16, d9 code
// layout), balanced over exactly G CTAs (132 on the H200). The qkv matrix has NS = 144 16-row strips: CTA c computes
// main strip c over all KB k-blocks, plus piece p = c % P of extra strip e = G + c / P (P = G / (NS - G) = 11 pieces of
// k-blocks [p KB / P, (p + 1) KB / P)). The 144-CTA rd layout puts two CTAs on 12 SMs (they end ~0.6-0.9 us late);
// here every SM gets the same work (KB + KB / P units).
// 16 main warps: warp w streams one extra unit first (w < np, k-block kp0 + w of strip e), then its KU = KB / 16 main
// units through a per-warp cp.async ring (CP = 3 units in flight), x fragments through L1 (XS deep), mma.sync.
// Extra pieces are published early, without fences: a warp corrects its extra unit's escapes right away, writes its
// partial to shared memory and arrives on xbar; helper warp 16 sums the np partials and stores the CTA's piece partial
// as 8-byte LL words (FP32 value, tag 1). In the combiner CTA of strip e (piece P - 1) the helper then polls the other
// P - 1 pieces (ld.relaxed.gpu, published ~1-2 us after the start, so long ready), sums them into shared memory, resets
// their tags (0 = consumed, for the next call) and arrives on cbar; the main epilogue stores strip e after its own.
// Escapes: VE (as rd): main-strip records corrected after the loop, extra-unit records right after that unit.
// No cross-CTA wait sits on any warp's streaming path; the only one (the combiner helper) polls data published early.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace qb {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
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
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
// never taken; ends the basic block so the loads above issue where written (as rd)
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}

// ABL (diagnostics, inexact): 1 no extra publish / combine (pieces dropped), 2 no extra units at all (main only)
template <int MT, int CP, int XS, int KU, int ABL>
__global__ void __launch_bounds__(17 * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
     const uint32_t* __restrict__ esc, unsigned long long* __restrict__ ll, long long* __restrict__ dbg,
     int m, int N, int K, int KB, uint32_t base4, int P) {
  constexpr int NW = 16, NU = KU + 1;                // units per warp: the extra slot + KU main units
  static_assert(NU % 3 == 0 && CP == 3 && (XS == 1 || XS == 3), "unrolled by 3: CP 3, XS 1 or 3");
  extern __shared__ __align__(16) float4 sm4[];
  float4* red = sm4;                                 // [NW][MT][32] main partials
  float4* xp = red + NW * MT * 32;                   // [NW][MT][32] extra partials
  float4* xt = xp + NW * MT * 32;                    // [MT][32] the combined extra strip (combiner)
  // then the W rings [NW][CP][1536], the combiner's piece copies [P][MT][32][4] u64, and the 3 mbarriers (in dynamic
  // shared memory: static __shared__ would shift the dynamic base and misalign the cp.async ring)
  const uint32_t bars0 = s2u(xt + MT * 32) + NW * CP * 1536 + P * MT * 32 * 4 * 8;
  const uint32_t xbar = bars0, cbar = bars0 + 8, cbar_cp = bars0 + 16;
  const int c = blockIdx.x, G = gridDim.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int e = G + c / P, p = c % P;
  const int kp0 = (p * KB) / P, np = (ABL & 2) ? 0 : ((p + 1) * KB) / P - kp0;
  const bool comb = !(ABL & 3) && p == P - 1;
  const uint32_t b7v = base4 & 0x7Fu;
  if (threadIdx.x == 0) {
    mbar_init(xbar, np > 0 ? np : 1);
    mbar_init(cbar, 1);
    mbar_init(cbar_cp, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (dbg) { dbg[c * 8 + 0] = gtime(); uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); dbg[c * 8 + 5] = sm_; }
  }
  __syncthreads();
  // VE corrections for the records in lanes [L0, L0 + 16) of vr (rows of a 16-row strip, k within [kbase 64, ..)):
  // virtual column pairs (w, -v), B = x[t][k] twice; the hardware sums the exact products (as rd)
  auto ve = [&](float (&acc)[MT][4], uint32_t vr, int L0, int kbase) {
    const uint32_t valid = __ballot_sync(0xffffffffu, lane >= L0 && lane < L0 + 16 && vr != 0xFFFFFFFFu);
    const int ne = __popc(valid);
    const __nv_bfloat16* xk0 = x + (size_t)kbase * 64;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, vr, (L0 + j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (L0 + j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
      auto pairof = [&](uint32_t r) {
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t w_ = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
        return w_ | (nv << 16);
      };
      const uint32_t pa = pairof(ra), pb = pairof(rb);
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
  };
  float* llf = nullptr;
  (void)llf;
  if (warp == NW) {
    // ---------------------------------------------------------------- helper warp: publish / combine the extra pieces
    if (ABL & 3) return;
    mbar_wait(xbar, 0);
    if (dbg && lane == 0) dbg[c * 8 + 4] = gtime();
    float4 s[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      s[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int q = 0; q < np; q++) { const float4 u = xp[(q * MT + i) * 32 + lane]; s[i].x += u.x; s[i].y += u.y; s[i].z += u.z; s[i].w += u.w; }
    }
    unsigned long long* mine = ll + ((size_t)((e - G) * P + p) * MT * 32) * 4;
    if (!comb) {
#pragma unroll
      for (int i = 0; i < MT; i++) {
        unsigned long long* d = mine + (i * 32 + lane) * 4;
        const unsigned long long w0 = (1ull << 32) | __float_as_uint(s[i].x), w1 = (1ull << 32) | __float_as_uint(s[i].y);
        const unsigned long long w2 = (1ull << 32) | __float_as_uint(s[i].z), w3 = (1ull << 32) | __float_as_uint(s[i].w);
        asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(d), "l"(w0), "l"(w1) : "memory");
        asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(d + 2), "l"(w2), "l"(w3) : "memory");
      }
      if (dbg && lane == 0) dbg[c * 8 + 6] = gtime();
      return;
    }
    // combiner: the other P - 1 pieces of strip e (published early): bulk-copy every piece still needed into shared
    // memory (one TMA bulk copy each, all in flight), check the tags there, re-copy only pieces not yet published
    // (tag 0), then sum and reset their tags in global memory (consumed) for the next call
    unsigned long long* cpart = (unsigned long long*)(xt + MT * 32 + NW * CP * 1536 / 16);   // [P][MT][32][4]
    const unsigned long long* base_ll = ll + ((size_t)((e - G) * P) * MT * 32) * 4;
    constexpr int PB = MT * 32 * 4 * 8;                // bytes per piece
    uint32_t need = (1u << (P - 1)) - 1u;              // pieces 0 .. P - 2 (this CTA is piece P - 1)
    uint32_t ph = 0;
    // bounded wait (~1 s): the producers never wait on anything, so a miss this long means a protocol bug; give up
    // (wrong output, caught by the checks) rather than hang the GPU
    int spins = 0;
    while (need && spins++ < (1 << 22)) {
      if (lane == 0) {
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(cbar_cp), "r"((uint32_t)(__popc(need) * PB)) : "memory");
        for (int q = 0; q < P - 1; q++)
          if (need & (1u << q))
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(s2u(cpart + (size_t)q * MT * 32 * 4)), "l"(base_ll + (size_t)q * MT * 32 * 4), "r"((uint32_t)PB), "r"(cbar_cp) : "memory");
      }
      mbar_wait(cbar_cp, ph);
      ph ^= 1u;
      uint32_t miss = 0;
      for (int q = 0; q < P - 1; q++) {
        if (!(need & (1u << q))) continue;
        bool ok = true;
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int k = 0; k < 4; k++) ok = ok && ((cpart[((size_t)q * MT + i) * 128 + lane * 4 + k] >> 32) == 1ull);
        if (__any_sync(0xffffffffu, !ok)) miss |= 1u << q;
      }
      need = miss;
      if (need) __nanosleep(256);
    }
    for (int q = 0; q < P - 1; q++) {
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const unsigned long long* sp = cpart + ((size_t)q * MT + i) * 128 + lane * 4;
        s[i].x += __uint_as_float((uint32_t)sp[0]); s[i].y += __uint_as_float((uint32_t)sp[1]);
        s[i].z += __uint_as_float((uint32_t)sp[2]); s[i].w += __uint_as_float((uint32_t)sp[3]);
        unsigned long long* d = (unsigned long long*)base_ll + ((size_t)q * MT + i) * 128 + lane * 4;
        asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(d), "l"(0ull), "l"(0ull) : "memory");
        asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(d + 2), "l"(0ull), "l"(0ull) : "memory");
      }
    }
#pragma unroll
    for (int i = 0; i < MT; i++) xt[i * 32 + lane] = s[i];
    __syncwarp();
    if (lane == 0) mbar_arrive(cbar);
    if (dbg && lane == 0) { dbg[c * 8 + 6] = gtime(); dbg[c * 8 + 7] = spins; }
    return;
  }
  // ---------------------------------------------------------------- main warps
  // W units through a per-warp cp.async ring of CP slots (each lane copies exactly the 48 B it decodes: no warp sync),
  // one commit group per unit (empty when there is nothing to load, so wait_group CP - 1 always means "unit n landed");
  // x fragments prefetched XS units deep in registers. Unrolled by 3 (NU = 9): every slot index is static.
  const bool hx = warp < np;                         // this warp has an extra unit (k-block kp0 + warp of strip e)
  const size_t sstride = (size_t)G * NW * 1536;      // units in stream order [NU][G][NW][1536]
  const uint8_t* wl = w + ((size_t)c * NW + warp) * 1536 + lane * 16;
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  const __nv_bfloat16* xc = x + cc * 16;
  // records: lane l holds word l of this warp's 32 (0..15 main strip, k within [warp KU 64, + KU 64); 16..23 extra unit)
  uint32_t vr;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(vr) : "l"(esc + ((size_t)c * NW + warp) * 32 + lane));
  const uint32_t ring = s2u(xt + MT * 32) + warp * (CP * 1536) + lane * 16;
  uint4 xv[XS][MT][2];
  auto kbof = [&](int n) { return n == 0 ? kp0 + warp : warp * KU + n - 1; };
  auto issue = [&](int n, int r) {                   // unit n -> ring slot r = n % CP (one commit group, maybe empty)
    if (n < NU && !(n == 0 && !hx)) {
      const uint8_t* q = wl + (size_t)n * sstride;
      const uint32_t d = ring + r * 1536;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(q) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(q + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(q + 1024) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  auto loadx = [&](int xs, int n) {
    if (n >= NU || (n == 0 && !hx)) return;
    const __nv_bfloat16* xq = xc + (size_t)kbof(n) * 64;
#pragma unroll
    for (int i = 0; i < MT; i++) { xv[xs][i][0] = ldx(xq + trow[i]); xv[xs][i][1] = ldx(xq + trow[i] + 8); }
  };
  float acc[MT][4], acx[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; acx[i][0] = acx[i][1] = acx[i][2] = acx[i][3] = 0.f; }
  // unit n: wait for its group, read the lane's 48 B, refill the slot with unit n + CP, decode, x, mma
  auto step = [&](int n, int r, float (&a_)[MT][4]) {   // r = n % 3 (static at every call site)
    asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
    const uint32_t sa = ring + r * 1536;
    uint4 u0, u1, u2;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u0.x), "=r"(u0.y), "=r"(u0.z), "=r"(u0.w) : "r"(sa) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u1.x), "=r"(u1.y), "=r"(u1.z), "=r"(u1.w) : "r"(sa + 512) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u2.x), "=r"(u2.y), "=r"(u2.z), "=r"(u2.w) : "r"(sa + 1024) : "memory");
    issue(n + CP, r);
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
    const int xs = XS == 1 ? 0 : r;
    uint32_t b[MT][8];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      b[i][0] = xv[xs][i][0].x; b[i][1] = xv[xs][i][0].y; b[i][2] = xv[xs][i][0].z; b[i][3] = xv[xs][i][0].w;
      b[i][4] = xv[xs][i][1].x; b[i][5] = xv[xs][i][1].y; b[i][6] = xv[xs][i][1].z; b[i][7] = xv[xs][i][1].w;
    }
    loadx(xs, n + XS);
    order_point(m);
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) mma16816(a_[i], a + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
  };
#pragma unroll
  for (int n = 0; n < CP; n++) issue(n, n);
#pragma unroll
  for (int n = 0; n < XS; n++) loadx(n, n);
  order_point(m);
  // unit 0 = the extra unit (into acx), right away corrected, deposited for the helper; then the main units
  if (hx) {
    step(0, 0, acx);
    if constexpr (!(ABL & 1)) {
      ve(acx, vr, 16, kp0 + warp);
#pragma unroll
      for (int i = 0; i < MT; i++) xp[(warp * MT + i) * 32 + lane] = make_float4(acx[i][0], acx[i][1], acx[i][2], acx[i][3]);
      __syncwarp();
      if (lane == 0) mbar_arrive(xbar);
    }
  } else {
    asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
    issue(CP, 0);
    loadx(0, XS);
  }
  if (dbg && threadIdx.x == 0) dbg[c * 8 + 1] = gtime();
  step(1, 1, acc); step(2, 2, acc);
#pragma unroll 1
  for (int n0 = 3; n0 < NU; n0 += 3) {
    step(n0, 0, acc); step(n0 + 1, 1, acc); step(n0 + 2, 2, acc);
  }
  ve(acc, vr, 0, warp * KU);
  if (dbg && threadIdx.x == 0) dbg[c * 8 + 2] = gtime();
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
  if (dbg && threadIdx.x == 0) dbg[c * 8 + 3] = gtime();
}
}  // namespace qb

#ifndef QB_LIST
#define QB_LIST(X) X(1, 3, 3, 8, 0) X(2, 3, 1, 8, 0)
#endif

// w: stream [NU][G][16][1536] uint8; esc [G][16][32] int32; ll [NE P][MT][32][4] uint64 (zeroed once); (MT, XS, ABL)
void qb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ll, int64_t base,
            int64_t G, int64_t P, int64_t MT, int64_t XS, int64_t ABL, torch::Tensor dbg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1), KB = K / 64;
  TORCH_CHECK(m <= 8 * MT && KB % 16 == 0 && N == (G + G / P) * 16, "qb: shape");
  const int KU = KB / 16;
  auto st = at::cuda::getCurrentCUDAStream();
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
#define QBX(mt, cp, xs, ku, abl)                                                                                      \
  if (MT == mt && XS == xs && KU == ku && ABL == abl) {                                                              \
    const int smem = (2 * 16 * mt + mt) * 32 * 16 + 16 * cp * 1536 + (int)P * mt * 32 * 4 * 8 + 32;                 \
    auto kf = qb::kern<mt, cp, xs, ku, abl>;                                                                         \
    static bool init_ = false;                                                                                       \
    if (!init_) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init_ = true; }       \
    kf<<<(unsigned)G, 17 * 32, smem, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),         \
        (__nv_bfloat16*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), (unsigned long long*)ll.data_ptr(), dp,     \
        m, N, K, KB, (uint32_t)base * 0x01010101u, (int)P);                                                          \
    cudaError_t e = cudaGetLastError();                                                                              \
    TORCH_CHECK(e == cudaSuccess, "qb launch: ", cudaGetErrorString(e));                                             \
    return;                                                                                                          \
  }
  QB_LIST(QBX)
  TORCH_CHECK(false, "qb: no instantiation MT=", MT, " XS=", XS, " KU=", KU, " ABL=", ABL);
}
