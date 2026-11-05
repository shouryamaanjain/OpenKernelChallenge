#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cuda_bf16.h>
#include <stdint.h>

namespace d1k {

constexpr int HD = 4096;
constexpr int NCW = 8;
static_assert(D1_SSPR >= 1 && D1_SSPR <= 16, "D1_SSPR");
constexpr int W_PROD = NCW;
constexpr int W_AUX = NCW + 1;
constexpr int W_RED = NCW + 2;
#ifndef D1_NRED
#define D1_NRED 1  // reducer warps (warps W_RED .. W_RED + NRED - 1): one per SM sub-partition, unit n -> reducer n % NRED
#endif
constexpr int NRED = D1_NRED;
constexpr int NTHREADS = (NCW + 2 + NRED) * 32;
constexpr int GRAN = 1152;
constexpr int GPW = 32 / NCW;  // granules (128 K) per consumer warp
constexpr int STAGE = 32 * GRAN;
constexpr int TMA_B = STAGE;
#ifndef D1_NSLOT
#define D1_NSLOT 4
#endif
#ifndef D1_DEPTH
#define D1_DEPTH 2
#endif
constexpr int NSLOT = D1_NSLOT;
constexpr int DEPTH = D1_DEPTH;
constexpr int NPP = 1;
#ifndef D1_NPART
#define D1_NPART 8
#endif
constexpr int NPART = D1_NPART;  // partial-sum buffers (one item each)
#ifndef D1_MAXE
#define D1_MAXE 8
#endif
constexpr int MAXE = D1_MAXE;  // (experiments only: below 8 a token with more local routes is computed wrong)
constexpr int MAXU1 = 16;  // phase-1 units per CTA: ceil(256 * 8 / 132)
constexpr int KPW = HD / NCW;
constexpr int JPW = 2 * GPW;  // 64-K B groups per consumer warp
constexpr unsigned FULL = 0xffffffffu;

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* topw;
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;  // [2][8][HD]
  __nv_bfloat16* zbuf;   // [2][8][HD]
  float* ssp;            // [2][8][256]: per W2 m-tile, sum over its 16 rows of (z (1 + w))^2
  __nv_bfloat16* out;    // [HD]
  int* ctrl;             // [0]: CTA exits so far
  unsigned long long* trace;
  int local_start;
};

struct Misc {
  int E, par, routed, progress, bwait, cdone, pwok, dq;
  int ek[MAXE];
  int slot[MAXE];
  float tw[MAXE];
  float g1[MAXE];
  float g2[MAXE];
  int bflag[2 * MAXE];
  int wt[NCW], wc[NCW];  // per consumer warp: the expert of its latest B switch (target; copied into registers)
  int pq[NPART];  // the unit (queue index; -1 = end) whose partial sums sit in partial buffer b
  int desc[NSLOT];
  float cred[NCW][MAXE];
};

constexpr int RING_OFF = 0;
constexpr int BBUF_OFF = RING_OFF + NSLOT * STAGE;
#ifndef D1_AUXNS
#define D1_AUXNS 64  // the aux warp's trigger poll interval (ns)
#endif
#ifndef D1_NBB
#define D1_NBB 3  // phase-1 B buffers (8 KB, one expert each), a ring: expert k in buffer k % NBB
#endif
constexpr int NBB = D1_NBB;
constexpr int PART_OFF = BBUF_OFF + NBB * HD * 2;
constexpr int BAR_OFF = PART_OFF + NPART * NCW * 16 * NPP * 4;
constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8;
constexpr int PW_OFF = (MISC_OFF + (int)sizeof(Misc) + 15) & ~15;
constexpr int SMEM_BYTES = PW_OFF + HD * 2;  // the post-norm weight w (bf16, exact: (1 + w) - 1); 1 + w formed in fp32

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_rel(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAITS_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "@!p bra WAITS_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity), "n"(1000000)
      : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define WD_DECL
#define WD_CHECK(tag) do { } while (0)
#define TR(i) do { } while (0)

__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
constexpr uint32_t SENT2 = 0xFFFFFFFFu;
__device__ __forceinline__ bool has_sent(uint32_t w) { return (w & 0xFFFFu) == 0xFFFFu || (w >> 16) == 0xFFFFu; }
__device__ __forceinline__ uint4 ldcg_v(const uint4* p) {  // (D1_BPIPE: a volatile L2 load, issue order kept)
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ bool has_sent4(const uint4& v) {
  return has_sent(v.x) | has_sent(v.y) | has_sent(v.z) | has_sent(v.w);
}
__device__ __forceinline__ __nv_bfloat16 to_bf16(float f) {
  __nv_bfloat16 h = __float2bfloat16(f);
  if (__bfloat16_as_ushort(h) == 0xFFFFu) h = __ushort_as_bfloat16(0x7FFFu);
  return h;
}
// E5M3 scale bytes of rows g / g + 8 -> bf16x2 (row g low, row g + 8 high) of sf * 2^119
__device__ __forceinline__ uint32_t scale2p(uint32_t word, int byte, uint32_t k16) {
  return __byte_perm(word, 0, 0x4040u | byte | ((byte + 1) << 8)) * k16 + 0x70007000u;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dequant_p(uint32_t q, uint32_t Sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = bmul2l(q & 0x81C081C0u, Sp);
  a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
  a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
  a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// one 36 KB unit: this warp's 4 granules (512 K) of the m-tile's 16 rows against its B fragments
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2],
                                          float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sp = scale2p(sw, jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}



// the unit queue of one call: q < 512 E = W13 m-tile (q & 511) of expert q >> 9, then W2 m-tile (j & 255) of expert
// j >> 8, j = q - 512 E. Each CTA takes units b and b + G first (static), then claims q = 2 G + atomicAdd(claim, 1)
// in order: every CTA's sequence is ascending (expert-major, W13 before W2) and the end balances to about a unit.
#ifndef D1_PERM
#define D1_PERM 37  // odd multiplier: the m-tile order inside each 256-tile half (1 = in order)
#endif
#ifndef D1_PERMLO
#define D1_PERMLO D1_PERM
#endif
__device__ __forceinline__ void unit_dec(int q, int E, int& kind, int& k, int& mt) {
  const int perm = E <= D1_RTE ? D1_PERMLO : D1_PERM;
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * perm) & 255); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = (j * perm) & 255; }
}


// out = sum_k tw_k rsqrt(ss_k / HD + eps) z_k (1 + w) for features [32 b, 32 b + 32): once every route's z values of
// them and every W2 m-tile's partial sum of squares are written (sentinel-polled). It runs once per call, after the
// judge's L2 flush: the aux warp runs it dry (dry = true: no polling, no store) right after the routing so that the
// real pass by consumer warp 0, at the very end, finds its instructions in the SM's caches. Arguments by value only
// (a reference to the kernel's parameter block costs a stack frame).
__device__ __noinline__ void d1k_combine(const __nv_bfloat16* zbuf, const float* ssp, __nv_bfloat16* out,
                                          const int* slots, const float* tws, const __nv_bfloat16* pws, int E, int par,
                                          bool dry, int cb, unsigned long long* egp = nullptr,
                                          const int* cnt = nullptr) {
  const int lane = threadIdx.x & 31;
  const int f = 32 * cb + lane;
  const float pwf = 1.f + __bfloat162float(pws[f]);
  float zf[MAXE], sq[MAXE];
  // D1_CHOIST: the routes' rows once, before the poll loop (re-read per poll they cost a shared-window base
  // computation and an LDS per route on every iteration of the call's critical tail)
  int rowk[MAXE];
#pragma unroll
  for (int k = 0; k < MAXE; k++) rowk[k] = k < E ? par * 8 + slots[k] : 0;
  // D1_CPOLL2 (E <= 4, 91% of bs-1 routings): every route's z / ssp loads are issued before any of them is checked
  // (rows of routes >= E repeat route 0's: harmless duplicates, no branches), so a poll costs one L2 round trip for
  // all routes; the per-route form below waited for each route's loads before issuing the next route's
  bool cp2 = false;
  if (!dry && E <= 4) {
    cp2 = true;
#pragma unroll
    for (int k = 4; k < MAXE; k++) { zf[k] = 0.f; sq[k] = 0.f; }
#pragma unroll 1
    for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
      unsigned short zb[4];
      uint4 s0[4], s1[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        // D1_CPOLL3: only the real routes' loads (predicated on the uniform E, consumed in the loop below)
        zb[k] = 0;
        s0[k] = make_uint4(0u, 0u, 0u, 0u);
        s1[k] = s0[k];
        if (k < E) {
          const size_t row = (size_t)rowk[k];
          zb[k] = __ldcg(reinterpret_cast<const unsigned short*>(zbuf + row * HD + f));
          s0[k] = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane);
          s1[k] = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane + 1);
        }
      }
      bool st = false;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const bool v = k < E;
        st |= v & ((zb[k] == 0xFFFFu) | (s0[k].x == SENT2) | (s0[k].y == SENT2) | (s0[k].z == SENT2) |
                   (s0[k].w == SENT2) | (s1[k].x == SENT2) | (s1[k].y == SENT2) | (s1[k].z == SENT2) |
                   (s1[k].w == SENT2));
        zf[k] = v ? __bfloat162float(__ushort_as_bfloat16(zb[k])) : 0.f;
        sq[k] = v ? __uint_as_float(s0[k].x) + __uint_as_float(s0[k].y) + __uint_as_float(s0[k].z) +
                    __uint_as_float(s0[k].w) + __uint_as_float(s1[k].x) + __uint_as_float(s1[k].y) +
                    __uint_as_float(s1[k].z) + __uint_as_float(s1[k].w)
                  : 0.f;
      }
      if (!__any_sync(FULL, st)) break;
      __nanosleep(ns);
    }
  }
  if (!cp2)
#pragma unroll 1
  for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
    bool st = false;
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      zf[k] = 0.f;
      sq[k] = 0.f;
      if (k < E && !dry) {
        const size_t row = (size_t)rowk[k];
        const unsigned short zb = __ldcg(reinterpret_cast<const unsigned short*>(zbuf + row * HD + f));
        const uint4 s0 = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane);
        const uint4 s1 = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane + 1);
        st |= (zb == 0xFFFFu) | (s0.x == SENT2) | (s0.y == SENT2) | (s0.z == SENT2) | (s0.w == SENT2) |
              (s1.x == SENT2) | (s1.y == SENT2) | (s1.z == SENT2) | (s1.w == SENT2);
        zf[k] = __bfloat162float(__ushort_as_bfloat16(zb));
        sq[k] = __uint_as_float(s0.x) + __uint_as_float(s0.y) + __uint_as_float(s0.z) + __uint_as_float(s0.w) +
                __uint_as_float(s1.x) + __uint_as_float(s1.y) + __uint_as_float(s1.z) + __uint_as_float(s1.w);
      }
    }
    if (!__any_sync(FULL, st)) break;
    __nanosleep(ns);
  }
  float o = 0.f;
  // D1_CRED: the routes' warp sums in lockstep (one 5-step butterfly for all routes: their shuffles are independent),
  // 4 routes when E <= 4 (91% of bs-1 routings), else 8; the per-route form ran 8 dependent 5-shuffle chains in
  // series (~1500 cycles on the call's critical tail)
  {
    float a[MAXE];
    float tw[MAXE];
#pragma unroll
    for (int k = 0; k < MAXE; k++) { a[k] = sq[k]; tw[k] = k < E ? tws[k] : 0.f; }
    if (E <= 4) {
#pragma unroll
      for (int x = 16; x > 0; x >>= 1) {
#pragma unroll
        for (int k = 0; k < 4; k++) a[k] += __shfl_xor_sync(FULL, a[k], x);
      }
    } else {
#pragma unroll
      for (int x = 16; x > 0; x >>= 1) {
#pragma unroll
        for (int k = 0; k < MAXE; k++) a[k] += __shfl_xor_sync(FULL, a[k], x);
      }
    }
#pragma unroll
    for (int k = 0; k < MAXE; k++) o += tw[k] * rsqrtf(a[k] * (1.f / HD) + 1e-8f) * zf[k];
  }
  if (!dry) out[f] = __float2bfloat16(o * pwf);
}


#ifndef D1_MINB
#define D1_MINB 1
#endif
__global__ void __launch_bounds__(NTHREADS, D1_MINB) d1k_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  Misc& M = *reinterpret_cast<Misc*>(smem + MISC_OFF);
  const uint32_t ring_s = smem_u32(smem + RING_OFF), bars = smem_u32(smem + BAR_OFF);
  const uint32_t bfull = bars, bempty = bars + NSLOT * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  // every first load in flight before the set-up barrier: routing ids, weights, global scales and the call
  // generation (producer warp), phase 0's B fragments = x[0] (consumer warps, lanes of token column 0)
  int id = -1, gen = 0;
  float twv = 0.f, g1v = 0.f, g2v = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const int kbase = warp * KPW + 16 * c;
  uint4 bq[JPW][2];
  if (warp == W_PROD) {
    id = lane < 8 ? __ldg(p.ids + lane) : -1;
    twv = lane < 8 ? __ldg(p.topw + lane) : 0.f;
    g1v = __ldg(p.gs1 + lane);
    g2v = __ldg(p.gs2 + lane);
    gen = lane == 0 ? ld_relaxed_gpu(p.ctrl) : 0;
  } else if (warp < NCW) {
    const uint4* src = reinterpret_cast<const uint4*>(p.x + kbase);
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = g == 0 ? __ldg(src + j * 8) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = g == 0 ? __ldg(src + j * 8 + 1) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid == 0) {
    TR(0);
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bfull + s * 8, 1);
      mbar_init(bempty + s * 8, NCW);
    }
    for (int s = 0; s < NPART; s++) {
      mbar_init(bars + (2 * NSLOT + s) * 8, NCW);     // partial sums of a unit posted (every consumer warp)
      mbar_init(bars + (2 * NSLOT + NPART + s) * 8, 1);  // read by the reducer
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    M.routed = 0;
    M.progress = -1;
    M.bwait = 0;
    M.cdone = 0;
    M.pwok = 0;
    M.dq = -1;
  }
  if (tid < 2 * MAXE) M.bflag[tid] = 0;
  if (tid < NCW) { M.wt[tid] = -1; M.wc[tid] = -1; }
  __syncthreads();

  if (warp == W_PROD) {
    const int le = id - p.local_start;
    const bool loc = lane < 8 && (unsigned)le < 32u;
    const unsigned m = __ballot_sync(FULL, loc);
    const int E = min(__popc(m), MAXE);
    const int rk = __popc(m & ((1u << lane) - 1u));
    const float g1e = __shfl_sync(FULL, g1v, loc ? le : 0), g2e = __shfl_sync(FULL, g2v, loc ? le : 0);
    if (loc && rk < MAXE) {
      M.ek[rk] = le; M.slot[rk] = lane; M.tw[rk] = twv; M.g1[rk] = g1e; M.g2[rk] = g2e;
    }
    const int par = (int)(((unsigned)gen / (unsigned)G) & 1u);
    if (lane == 0) { M.E = E; M.par = par; }
    __syncwarp();
    if (lane == 0) {
      st_release_cta(&M.routed, 1);
      int* claim = p.ctrl + 8 + par;
      if (b == 0) p.ctrl[8 + (par ^ 1)] = 0;  // the next call's counter (the previous call used it)
      const int U = 768 * E / NPP;  // queue entries: units (D1_PAIR: items of two units)
#ifndef D1_NCLAIM
#define D1_NCLAIM 1
#endif
#ifndef D1_ENDX
#define D1_ENDX 2  // the queue's last D1_ENDX x G units: claimed just in time, at most D1_ENDD stages in flight
#endif
#ifndef D1_ENDD
#define D1_ENDD 1
#endif
      // claims in flight (D1_NCLAIM, <= 3): their results come back while the producer waits for free slots
      int cq0 = 1 << 20, cq1 = 1 << 20, cq2 = 1 << 20, npend = 0;
      const int nstat = E <= D1_RTE ? D1_NSTAT : D1_NSTATHI;  // D1_RTE: static entries per CTA by E
      if (U > nstat * G) {
        cq0 = atomicAdd(claim, 1); npend = 1;
        if (D1_NCLAIM > 1) { cq1 = atomicAdd(claim, 1); npend = 2; }
        if (D1_NCLAIM > 2) { cq2 = atomicAdd(claim, 1); npend = 3; }
      }
      bool endm = false;
      const uint64_t pol = l2_evict_first();
      int n = 0;
      int* descs = M.desc;
      int pk2 = -1;  // D1_LEAN: the expert of the previous W2 unit issued (every consumer warp sees the same order)
#pragma unroll 1
      for (int t = 0;; t++) {
        const int slot = n % NSLOT;
        if (n >= NSLOT) mbar_wait_s(bempty + slot * 8, (uint32_t)((n / NSLOT) - 1) & 1u);
        int q;
        if (t < nstat) {
          q = b + G * t;
        } else if (npend > 0) {
          q = nstat * G + cq0;  // the oldest claim
          cq0 = cq1; cq1 = cq2; npend--;
          if (q >= U - D1_ENDX * G) {
            endm = true;  // no new claims ahead: the pending ones, then just in time
          } else {
            const int c = atomicAdd(claim, 1);
            if (npend == 0) cq0 = c; else if (npend == 1) cq1 = c; else cq2 = c;
            npend++;
          }
        } else {
          // end zone: claim only now (a slot is free and at most D1_ENDD - 1 stages are in flight), so that every
          // CTA holds few units when the queue runs dry and the fast SMs take the rest
          if (n >= D1_ENDD) mbar_wait_s(bfull + ((n - D1_ENDD) % NSLOT) * 8, (uint32_t)((n - D1_ENDD) / NSLOT) & 1u);
          q = nstat * G + atomicAdd(claim, 1);
        }
        if (q >= U) {
          descs[slot] = -1;  // end of this CTA's units: a plain arrival completes the slot's phase
          mbar_arrive(bfull + slot * 8);
          break;
        }
        int kind, k, mt;
        unit_dec(q, E, kind, k, mt);
        if (!endm && n >= DEPTH) mbar_wait_s(bfull + ((n - DEPTH) % NSLOT) * 8, (uint32_t)((n - DEPTH) / NSLOT) & 1u);
        const int e = M.ek[k];
        const uint8_t* src = kind == 1 ? p.w1 + ((size_t)e * 512 + mt) * STAGE : p.w2 + ((size_t)e * 256 + mt) * STAGE;
        // q (bits 0-26), the expert k (27-29) and a B-switch flag (30): the consumers skip unit_dec and the compare
        const bool sw = kind == 2 && k != pk2;
        if (kind == 2) pk2 = k;
        descs[slot] = q | (k << 27) | (sw ? (1 << 30) : 0);
        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
        if (n == 0) TR(1);
        n++;
      }
    }
  } else if (warp >= W_RED) {
    // the reducer: per unit, the 8 consumer warps' partial sums -> the 16 rows -> epilogue (SwiGLU into inter, or
    // z = y * gs and the m-tile's partial sum of squares of z (1 + w))
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;
    const float* partb = reinterpret_cast<const float*>(smem + PART_OFF);
    const uint32_t bpfull = bars + 2 * NSLOT * 8, bpempty = bpfull + NPART * 8;
    // D1_REDLEAN: (1 + w) readiness checked once; progress as a plain shared store (ascending: one reducer warp)
    bool pwr = false;
    const uint32_t prog_s = smem_u32(&M.progress);
#pragma unroll 1
    for (int n = warp - W_RED;; n += NRED) {
      const int pb = n % NPART;
      mbar_wait_s(bpfull + pb * 8, (uint32_t)(n / NPART) & 1u);
      const int q = M.pq[pb];
      if (q < 0) {
        if (lane == 0 && warp == W_RED) TR(13);
        break;
      }
      float v = 0.f;
      if (lane < 16) {
#pragma unroll
        for (int w = 0; w < NCW; w++) v += partb[(pb * NCW + w) * 16 + lane];
      }
      const int hl = lane, hb = 0;
      __syncwarp();
      if (lane == 0) mbar_arrive(bpempty + pb * 8);  // (the partials are in registers)
      int kind, k, mt;
      unit_dec(q + (hb >> 4), E, kind, k, mt);  // (D1_PAIR: per half warp; kind and expert are the same)
      const int sl = M.slot[k];
      if (kind == 1) {
        const float up = __shfl_sync(FULL, v, hb | ((lane & 7) + 8));
        if (hl < 8) {
          const float gsc = M.g1[k];
          const float ga = v * gsc, ua = up * gsc;
          p.inter[(size_t)(par * 8 + sl) * HD + 8 * mt + hl] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
        }
      } else {
        const __nv_bfloat16 zb = to_bf16(v * M.g2[k]);  // y * gs; (1 + w) is applied in the combine
        float u = 0.f;
        if (!pwr) { while (!ld_acquire_cta(&M.pwok)) __nanosleep(32); pwr = true; }
        if (hl < 16) {
          p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + hl] = zb;
          u = __bfloat162float(zb) * (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF)[16 * mt + hl]));
          u *= u;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) u += __shfl_xor_sync(FULL, u, o);
        if (hl < D1_SSPR) p.ssp[(size_t)hl * 4096 + (size_t)(par * 8 + sl) * 256 + mt] = u;  // (each half's 16 lanes hold its sum)
      }
      __syncwarp();
      if (lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(prog_s), "r"(q + NPP - 1) : "memory");
    }
  } else if (warp == W_AUX) {
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;
    // restore the other copy's rows (written by the previous call) to the sentinel: 2 x 8 rows x 8 KB over the grid
    {
      uint4* ip = reinterpret_cast<uint4*>(p.inter + (size_t)((par ^ 1) * 8) * HD);
      uint4* zp = reinterpret_cast<uint4*>(p.zbuf + (size_t)((par ^ 1) * 8) * HD);
      const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
      for (int u = b * 32 + lane; u < 8 * HD / 8; u += G * 32) { ip[u] = sv; zp[u] = sv; }
      for (int u = b * 32 + lane; u < D1_SSPR * (8 * 256 / 4); u += G * 32)
        reinterpret_cast<uint4*>(p.ssp + (size_t)(u / 512) * 4096 + (size_t)((par ^ 1) * 8) * 256)[u % 512] = sv;
    }
    // D1_PFW: this call's partial-write targets into L2 (one 128-B line per lane-step over the grid): the E inter rows
    // (64 lines each) and the SSPR x E ssp segments (8 lines each)
    {
      const int ni = E * 64, ns = D1_SSPR * E * 8;
      for (int i = b * 32 + lane; i < ni + ns; i += G * 32) {
        const char* a;
        if (i < ni) {
          a = reinterpret_cast<const char*>(p.inter + (size_t)(par * 8 + M.slot[i >> 6]) * HD) + (i & 63) * 128;
        } else {
          const int j = i - ni, rp = j / (E * 8), rr = (j >> 3) % E;
          a = reinterpret_cast<const char*>(p.ssp + (size_t)rp * 4096 + (size_t)(par * 8 + M.slot[rr]) * 256) + (j & 7) * 128;
        }
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
      }
    }
    // (1 + w): the W2 epilogues' partial sums of squares and the combine read it from shared memory
    {
      __nv_bfloat162* pw2 = reinterpret_cast<__nv_bfloat162*>(smem + PW_OFF);
#pragma unroll 1
      for (int i0 = 0; i0 < HD / 4; i0 += 32 * 8) {  // 8 loads per lane in flight per round trip
        float4 w4[8];
#pragma unroll
        for (int j = 0; j < 8; j++) w4[j] = __ldg(reinterpret_cast<const float4*>(p.postw) + i0 + 32 * j + lane);  // 1 + w
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int i = i0 + 32 * j + lane;
          pw2[2 * i] = __floats2bfloat162_rn(w4[j].x - 1.f, w4[j].y - 1.f);  // w again, exactly
          pw2[2 * i + 1] = __floats2bfloat162_rn(w4[j].z - 1.f, w4[j].w - 1.f);
        }
      }
      __syncwarp();
      if (lane == 0) st_release_cta(&M.pwok, 1);
    }
    if (b < HD / 32)  // warm the end's code (same instructions as consumer warp 0's real pass)
      d1k_combine(p.zbuf, p.ssp + (size_t)(b % D1_SSPR) * 4096, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, true, b);
    // phase 1's B operand, per expert and K half: expert k's inter features [2048 h, 2048 h + 2048) come from its
    // W13 m-tiles [256 h, 256 h + 256), queue units [512 k + 256 h, 512 k + 256 h + 256): once this CTA's own units
    // have passed them, poll them (sentinel-checked) into shared memory; consumer warps 4 h .. 4 h + 3 read them
    unsigned char* bbuf = smem + BBUF_OFF;
#pragma unroll 1
    for (int kh = 0; kh < 2 * E; kh++) {
      const int k = kh >> 1, h = kh & 1;
      {
        WD_DECL
        const int thr = 512 * k + 256 * h + 255;
        const int dqthr = thr;
        while (ld_acquire_cta(&M.progress) < thr && ld_acquire_cta(&M.dq) <= dqthr && !ld_acquire_cta(&M.bwait) &&
               ld_acquire_cta(&M.cdone) < NCW) { __nanosleep(D1_AUXNS); WD_CHECK("aux-trigger"); }
      }
      if (ld_acquire_cta(&M.cdone) >= NCW) break;  // every consumer warp is done: no more B needed
      if (h == 0 && k >= NBB) {
        // buffer k % NBB still holds expert k - NBB: wait until no consumer warp can need it (its latest switch is
        // past it, or it has copied it into registers); a warp blocked on a later expert's B counts as past
        const int ko = k - NBB;
        WD_DECL
        for (;;) {
          bool ok = true;
          if (lane < NCW) ok = ld_acquire_cta(&M.wt[lane]) > ko || ld_acquire_cta(&M.wc[lane]) == ko;
          if (__all_sync(FULL, ok)) break;
          __nanosleep(64);
          WD_CHECK("aux-bring");
        }
      }
      if (lane == 0 && kh == 2 * E - 1) TR(10);
      const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(par * 8 + M.slot[k]) * HD + 2048 * h);
      uint4 v[8];
      WD_DECL
#pragma unroll 1
      for (int ns = 64;; ns = min(ns * 2, 512)) {
        WD_CHECK("aux-poll");
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __ldcg(src + lane + 32 * i);
        bool st = false;
#pragma unroll
        for (int i = 0; i < 8; i++) st |= has_sent4(v[i]);
        if (!__any_sync(FULL, st)) break;
        __nanosleep(ns);
      }
      uint4* dst = reinterpret_cast<uint4*>(bbuf + (size_t)(k % NBB) * HD * 2 + 4096 * h);
#pragma unroll
      for (int i = 0; i < 8; i++) dst[lane + 32 * i] = v[i];
      __syncwarp();
      if (lane == 0) { st_release_cta(&M.bflag[kh], 1); if (kh == 2 * E - 1) TR(5); }
    }
  } else {
    // consumer warps: phase 0's B fragments (x[0]) are in flight since entry; then the units
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;
    float* partb = reinterpret_cast<float*>(smem + PART_OFF);
    const uint32_t bpfull = bars + 2 * NSLOT * 8, bpempty = bpfull + NPART * 8;
    const unsigned char* ring = smem + RING_OFF;
    const volatile int* descs = M.desc;
    const int hw = warp / (NCW / 2);  // this warp's K half (its K slice lies in features [2048 hw, 2048 hw + 2048))
    int curk = -1, n = 0;
    const uint32_t dq_s = smem_u32(&M.dq);  // D1_DQA: the progress word's shared address, once (not a generic store per unit)
#pragma unroll 1
    for (;; n += NPP) {
      const int slot = n % NSLOT;
      mbar_wait(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
      const int qd = descs[slot];
      if (qd < 0) break;
      const int q = qd & 0x07ffffff;  // (D1_PAIR: the item's first unit)
      // the aux warp's B trigger: this CTA started unit q (ascending per CTA: a plain store)
      if (warp == 0 && lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(dq_s), "r"(q + NPP - 1) : "memory");
      if (n == 0 && warp == 0 && lane == 0) TR(2);
      if (n < 16 && warp == 0 && lane == 0) TR(16 + n);
      if (qd & (1 << 30)) {
        const int k = (qd >> 27) & 7;
        if (curk < 0 && warp == 0 && lane == 0) TR(8);
        if (lane == 0) st_release_cta(&M.wt[warp], k);  // (no earlier expert's buffer is needed by this warp again)
        if (!ld_acquire_cta(&M.bflag[2 * k + hw])) {
          if (warp == 0 && lane == 0) TR(6);
          if (lane == 0) st_release_cta(&M.bwait, 1);
          WD_DECL
          while (!ld_acquire_cta(&M.bflag[2 * k + hw])) { __nanosleep(32); WD_CHECK("cons-B"); }
        }
        const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + kbase / 8;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq[j][0] = g == 0 ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();
        if (lane == 0) st_release_cta(&M.wc[warp], k);  // this warp's copy is done: the buffer may be reused
        if (curk < 0 && warp == 0 && lane == 0) TR(9);
        curk = k;
      }
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot * 8);
      // post this warp's partial sums of the unit's 16 rows (token column 0) for the reducer warp
      const int ni = n / NPP;  // (D1_PAIR: items)
      const int pb = ni % NPART;
      if (ni >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((ni / NPART) - 1) & 1u);
      float* part = partb + (pb * NCW + warp) * 16 * NPP;
      if (c == 0) { part[g] = acc[0]; part[8 + g] = acc[2]; }
      if (warp == 0 && lane == 0) M.pq[pb] = q;
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bpfull + pb * 8);
    }
    n /= NPP;  // (D1_PAIR: the partial buffers count items)
#pragma unroll 1
    for (int r = 0; r < NRED; r++, n++) {  // end of the units: an end marker for every reducer warp
      const int pb = n % NPART;
      if (n >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((n / NPART) - 1) & 1u);
      if (warp == 0 && lane == 0) M.pq[pb] = -1;
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bpfull + pb * 8);
    }
    if (warp == 0 && lane == 0) TR(3);
    if (lane == 0) st_release_cta(&M.wt[warp], 1 << 20);
    if (lane == 0) { __threadfence_block(); atomicAdd(&M.cdone, 1); }  // every consumer warp: the aux warp stops at NCW
    // combine, distributed: warp 0 of CTA c < 128 finalizes features [32 c, 32 c + 32) (d1k_combine)
    if (warp == 0 && b < HD / 32) {
      while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
      for (int cb = b; cb < HD / 32; cb += G)  // (grids below 128 CTAs: H200 emulation runs)
        d1k_combine(p.zbuf, p.ssp + (size_t)(cb % D1_SSPR) * 4096, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, false, cb,
                    nullptr,
                    nullptr);
      if (lane == 0) TR(7);
    }
  }
  __syncthreads();
  // D1_ONEGEN: one generation step per call (CTA 0 adds G) instead of one same-address atomic per CTA at exit (the
  // next call is stream-ordered after this one, and every CTA read the generation at its start)
  if (tid == 0 && b == 0) atomicAdd(p.ctrl, G);
}

}  // namespace d1k

void d1k_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor trace, int64_t grid, torch::Tensor ssp) {
  d1k::Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.zbuf = reinterpret_cast<__nv_bfloat16*>(zbuf.data_ptr());
  p.ssp = ssp.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ctrl = ctrl.data_ptr<int>();
  p.trace = reinterpret_cast<unsigned long long*>(trace.data_ptr());
  p.local_start = (int)local_start;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(d1k::d1k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, d1k::SMEM_BYTES);
    init = true;
  }
  d1k::d1k_kernel<<<(int)grid, d1k::NTHREADS, d1k::SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
}
