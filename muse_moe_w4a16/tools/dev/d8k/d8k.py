"""D8K: the bs-1 kernel (D1K) generalized to 2..8 tokens.

D1K's m16n8k16 MMA has 8 token columns and uses one at bs 1. Here every column is a token: phase 0 (W13) computes all
M tokens for every routed expert (the extra columns cost nothing per unit), so phase 0's B operand is x of all M
tokens, loaded into registers once at kernel entry, before the routing is known (no B reload at any expert switch).
Phase 1 (W2) takes the expert's routed tokens as compacted columns; their inter rows are polled (sentinel-checked) by
the aux warp into a shared ring of NROW 8 KB row slots as soon as this CTA's own share of the expert's W13 units is
done, and consumer warps copy their K slice of them into registers at the switch. Routes are expert-major (tokens
ascending): inter / zbuf rows and ssp segments are per route. The combine is per token: consumer warp t of CTA c < 128
finalizes token t's features [32 c, 32 c + 32). Everything else (unit queue, claims, slots, reducer protocol, sentinel
copies by parity, D1_PFW pre-fill, (1 + w) in shared memory) is D1K's production code path."""

D8K_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace d8k {

constexpr int HD = 4096;
constexpr int NCW = 8;
#ifndef D1_SSPR
#define D1_SSPR 16
#endif
constexpr int W_PROD = NCW;
constexpr int W_AUX = NCW + 1;
constexpr int W_RED = NCW + 2;
#ifndef D8_NRED
#define D8_NRED 1  // reducer warps (W_RED .. W_RED + NRED - 1): unit n -> reducer n % NRED
#endif
constexpr int NRED = D8_NRED;
constexpr int NTHREADS = (NCW + 2 + NRED) * 32;
constexpr int GRAN = 1152;
constexpr int GPW = 32 / NCW;
constexpr int STAGE = 32 * GRAN;
constexpr int TMA_B = STAGE;
#ifndef D8_NSLOT
#define D8_NSLOT 3
#endif
#ifndef D1_DEPTH
#define D1_DEPTH 2
#endif
constexpr int NSLOT = D8_NSLOT;
constexpr int DEPTH = D1_DEPTH;
#ifndef D8_NPART
#define D8_NPART 8
#endif
constexpr int NPART = D8_NPART;
constexpr int MAXT = 8;    // tokens
constexpr int MAXE = 32;   // distinct local experts
constexpr int MAXR = 64;   // local routes
constexpr int MAXRT = 8;   // local routes of one token
#ifndef D8_NROW
#define D8_NROW 8
#endif
constexpr int NROW = D8_NROW;  // phase-1 B row slots (8 KB): >= the most tokens one expert can have (8)
static_assert(NROW >= MAXT, "NROW");
constexpr int SSPW = 2 * MAXR * 256;  // floats per ssp replica
constexpr int KPW = HD / NCW;
constexpr int JPW = 2 * GPW;
constexpr unsigned FULL = 0xffffffffu;
#ifndef D1_PMAX
#define D1_PMAX 32
#endif
#ifndef D1_NSTAT
#define D1_NSTAT 2
#endif
#ifndef D1_NSTATHI
#define D1_NSTATHI 9
#endif
#ifndef D1_RTE
#define D1_RTE 2
#endif

struct Params {
  int* dbg;  // D8_WD: pinned host memory (UVA)
  const __nv_bfloat16* x;
  const int* ids;
  const float* topw;
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;  // [2][MAXR][HD]
  __nv_bfloat16* zbuf;   // [2][MAXR][HD]
  float* ssp;            // [SSPR][2][MAXR][256]
  __nv_bfloat16* out;    // [M][HD]
  int* ctrl;             // [0]: generation, [8 + par]: claim counter, [24 + par]: routes of the call with that parity
  int local_start;
  int M;
};

struct Misc {
  int E, R, par, routed, progress, bwait, cdone, pwok, dq;
  int ek[MAXE];
  int nk[MAXE];
  int rb[MAXE + 1];
  float g1[MAXE];
  float g2[MAXE];
  int cnt[32];
  int cnt0[32];
  int rexp[MAXR];
  signed char rmap[MAXE * MAXT];  // (expert slot, token) -> route, -1 if not routed
  int trow[MAXT][MAXRT];  // token t's routes as zbuf / ssp rows (par * MAXR + r)
  float trw[MAXT][MAXRT];
  int ntr[MAXT];
  int bflag[2 * MAXE];
  int wt[NCW], wc[NCW];
  int pq[NPART];
  int desc[NSLOT];
};

constexpr int RING_OFF = 0;
constexpr int BROW_OFF = RING_OFF + NSLOT * STAGE;
#ifndef D1_AUXNS
#define D1_AUXNS 64
#endif
constexpr int PART_OFF = BROW_OFF + NROW * HD * 2;
constexpr int BAR_OFF = PART_OFF + NPART * NCW * 32 * 16;
constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8;
constexpr int PW_OFF = (MISC_OFF + (int)sizeof(Misc) + 15) & ~15;
#ifdef D8_NOPW
constexpr int SMEM_BYTES = PW_OFF;
#else
constexpr int SMEM_BYTES = PW_OFF + HD * 2;
#endif
static_assert(SMEM_BYTES <= 232448, "D8K shared memory");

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
#ifdef D8_WD
__device__ int* g_dbg;
#define WD_DECL int wd_ = 0;
#define WD_CHECK(tag, extra) do { if (++wd_ > (1 << 22)) { int* d_ = g_dbg + (blockIdx.x * 16 + (threadIdx.x >> 5)) * 4; \
  ((volatile int*)d_)[0] = (tag); ((volatile int*)d_)[1] = (int)(threadIdx.x & 31); ((volatile int*)d_)[2] = (extra); \
  ((volatile int*)d_)[3] = 1; __threadfence_system(); __trap(); } } while (0)
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
#define MBAR_WAIT(bar, par, tag) do { WD_DECL while (!mbar_try((bar), (par))) { WD_CHECK((tag), (int)(par)); } } while (0)
#else
#define WD_DECL
#define WD_CHECK(tag, extra) do { } while (0)
#define MBAR_WAIT(bar, par, tag) mbar_wait((bar), (par))
#endif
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
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
constexpr uint32_t SENT2 = 0xFFFFFFFFu;
__device__ __forceinline__ bool has_sent(uint32_t w) { return (w & 0xFFFFu) == 0xFFFFu || (w >> 16) == 0xFFFFu; }
__device__ __forceinline__ bool has_sent4(const uint4& v) {
  return has_sent(v.x) | has_sent(v.y) | has_sent(v.z) | has_sent(v.w);
}
__device__ __forceinline__ __nv_bfloat16 to_bf16(float f) {
  __nv_bfloat16 h = __float2bfloat16(f);
  if (__bfloat16_as_ushort(h) == 0xFFFFu) h = __ushort_as_bfloat16(0x7FFFu);
  return h;
}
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
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2],
                                          float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);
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

#ifndef D1_PERM
#define D1_PERM 37
#endif
__device__ __forceinline__ void unit_dec(int q, int E, int& kind, int& k, int& mt) {
  const int perm = D1_PERM;
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * perm) & 255); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = (j * perm) & 255; }
}

// one token's features [32 cb, 32 cb + 32): out = sum_k tw_k rsqrt(ss_k / HD + eps) z_k (1 + w), once every one of its
// routes' z values and partial sums of squares are written (sentinel-polled; one L2 round trip per poll)
__device__ __noinline__ void d8k_combine(const __nv_bfloat16* zbuf, const float* ssp, __nv_bfloat16* out,
                                          const int* rows, const float* tws, const __nv_bfloat16* pws, int E,
                                          bool dry, int cb) {
  const int lane = threadIdx.x & 31;
  const int f = 32 * cb + lane;
#ifdef D8_NOPW
  const float pwf = __ldg(reinterpret_cast<const float*>(pws) + f);  // (D8_NOPW: pws is p.postw, fp32 1 + w)
#else
  const float pwf = 1.f + __bfloat162float(pws[f]);
#endif
  float zf[MAXRT], sq[MAXRT];
  int rowk[MAXRT];
#pragma unroll
  for (int k = 0; k < MAXRT; k++) { rowk[k] = k < E ? rows[k] : 0; zf[k] = 0.f; sq[k] = 0.f; }
#pragma unroll 1
  WD_DECL
  for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
    if (dry) break;
    WD_CHECK(51, cb);
    unsigned short zb[MAXRT];
    uint4 s0[MAXRT], s1[MAXRT];
#pragma unroll
    for (int k = 0; k < MAXRT; k++) {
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
    for (int k = 0; k < MAXRT; k++) {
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
  float o = 0.f;
  {
    float a[MAXRT];
    float tw[MAXRT];
#pragma unroll
    for (int k = 0; k < MAXRT; k++) { a[k] = sq[k]; tw[k] = k < E ? tws[k] : 0.f; }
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
        for (int k = 0; k < MAXRT; k++) a[k] += __shfl_xor_sync(FULL, a[k], x);
      }
    }
#pragma unroll
    for (int k = 0; k < MAXRT; k++) o += tw[k] * rsqrtf(a[k] * (1.f / HD) + 1e-8f) * zf[k];
  }
  if (!dry) out[f] = __float2bfloat16(o * pwf);
}

#ifdef D8_NOPW
#define PWS_ARG reinterpret_cast<const __nv_bfloat16*>(p.postw)
#else
#define PWS_ARG reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF)
#endif
__global__ void __launch_bounds__(NTHREADS, 1) d8k_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  Misc& M = *reinterpret_cast<Misc*>(smem + MISC_OFF);
  const uint32_t ring_s = smem_u32(smem + RING_OFF), bars = smem_u32(smem + BAR_OFF);
  const uint32_t bfull = bars, bempty = bars + NSLOT * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  const int Mt = p.M;
#ifdef D8_WD
  if (threadIdx.x == 0) g_dbg = p.dbg;
#endif
  int id0 = -1, id1 = -1, gen = 0;
  float tw0 = 0.f, tw1 = 0.f, g1v = 0.f, g2v = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const int kbase = warp * KPW + 16 * c;
  uint4 bq[JPW][2];
  if (warp == W_PROD) {
    const int n8 = Mt * 8;
    id0 = lane < n8 ? __ldg(p.ids + lane) : -1;
    id1 = lane + 32 < n8 ? __ldg(p.ids + lane + 32) : -1;
    tw0 = lane < n8 ? __ldg(p.topw + lane) : 0.f;
    tw1 = lane + 32 < n8 ? __ldg(p.topw + lane + 32) : 0.f;
    g1v = __ldg(p.gs1 + lane);
    g2v = __ldg(p.gs2 + lane);
    gen = lane == 0 ? ld_relaxed_gpu(p.ctrl) : 0;
  } else if (warp < NCW) {
    // phase 0's B fragments: token column g = token g, the same for every expert
    const bool v = g < Mt;
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(v ? g : 0) * HD + kbase);
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = v ? __ldg(src + j * 8) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = v ? __ldg(src + j * 8 + 1) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bfull + s * 8, 1);
      mbar_init(bempty + s * 8, NCW);
    }
    for (int s = 0; s < NPART; s++) {
      mbar_init(bars + (2 * NSLOT + s) * 8, NCW);
      mbar_init(bars + (2 * NSLOT + NPART + s) * 8, 1);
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
  if (tid < 32) { M.cnt[tid] = 0; M.cnt0[tid] = 0; }
  for (int i = tid; i < MAXE * MAXT; i += NTHREADS) M.rmap[i] = -1;
  __syncthreads();

  if (warp == W_PROD) {
    // routing: experts ascending, each expert's routes by token (ids in order); route r = rb[k] + rank
    const int le0 = id0 - p.local_start, le1 = id1 - p.local_start;
    const bool l0 = id0 >= 0 && (unsigned)le0 < 32u, l1 = id1 >= 0 && (unsigned)le1 < 32u;
    if (l0) atomicAdd(&M.cnt[le0], 1);
    if (l1) atomicAdd(&M.cnt[le1], 1);
    __syncwarp();
    const int cn = M.cnt[lane];
    const unsigned act = __ballot_sync(FULL, cn > 0);
    const int E = __popc(act);
    const int kl = __popc(act & ((1u << lane) - 1u));
    int incl = cn;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(FULL, incl, d);
      if (lane >= d) incl += t;
    }
    const int R = __shfl_sync(FULL, incl, 31);
    if (cn > 0) { M.ek[kl] = lane; M.nk[kl] = cn; M.rb[kl] = incl - cn; M.g1[kl] = g1v; M.g2[kl] = g2v; }
    gen = __shfl_sync(FULL, gen, 0);  // (only lane 0 loaded it; every lane writes parity-dependent rows below)
    const int par = (int)(((unsigned)gen / (unsigned)G) & 1u);
    if (lane == 0) { M.rb[E] = R; M.E = E; M.R = R; M.par = par; }
    // the slot of each id's expert, its rank among the expert's ids before it (pass 0: ids 0-31, pass 1: 32-63)
    const int k0 = __shfl_sync(FULL, kl, l0 ? le0 : 0), k1 = __shfl_sync(FULL, kl, l1 ? le1 : 0);
    const int rb0 = __shfl_sync(FULL, incl - cn, l0 ? le0 : 0), rb1 = __shfl_sync(FULL, incl - cn, l1 ? le1 : 0);
    const unsigned lt = (1u << lane) - 1u;
    const unsigned m0 = __match_any_sync(FULL, l0 ? le0 : 32 + lane);
    const int r0 = rb0 + __popc(m0 & lt);
    if (l0 && lane == __ffs(m0) - 1) M.cnt0[le0] = __popc(m0);
    __syncwarp();
    const unsigned m1 = __match_any_sync(FULL, l1 ? le1 : 32 + lane);
    const int r1 = rb1 + (l1 ? M.cnt0[le1] : 0) + __popc(m1 & lt);
    // token t = id / 8: its local routes in slot order (8 consecutive lanes of one pass)
    const unsigned b0 = __ballot_sync(FULL, l0), b1 = __ballot_sync(FULL, l1);
    const int tsh = (lane >> 3) << 3;
    const unsigned tm = 0xFFu << tsh;
    if (l0) {
      const int t = lane >> 3, j = __popc(b0 & tm & lt);
      M.rexp[r0] = k0;
      M.rmap[k0 * MAXT + t] = r0;
      M.trow[t][j] = par * MAXR + r0;
      M.trw[t][j] = tw0;
    }
    if (l1) {
      const int t = 4 + (lane >> 3), j = __popc(b1 & tm & lt);
      M.rexp[r1] = k1;
      M.rmap[k1 * MAXT + t] = r1;
      M.trow[t][j] = par * MAXR + r1;
      M.trw[t][j] = tw1;
    }
    if ((lane & 7) == 0) {
      M.ntr[lane >> 3] = __popc(b0 & tm);
      M.ntr[4 + (lane >> 3)] = __popc(b1 & tm);
    }
    __syncwarp();
    if (lane == 0) {
      st_release_cta(&M.routed, 1);
      int* claim = p.ctrl + 8 + par;
      if (b == 0) { p.ctrl[8 + (par ^ 1)] = 0; p.ctrl[24 + par] = R; }
      const int U = 768 * E;
      int cq0 = 1 << 20, npend = 0;
      const int nstat = E <= D1_RTE ? D1_NSTAT : D1_NSTATHI;
      if (U > nstat * G) { cq0 = atomicAdd(claim, 1); npend = 1; }
      bool endm = false;
      const uint64_t pol = l2_evict_first();
      int n = 0;
      int* descs = M.desc;
      int pk2 = -1;
#pragma unroll 1
      for (int t = 0;; t++) {
        const int slot = n % NSLOT;
        if (n >= NSLOT) MBAR_WAIT(bempty + slot * 8, (uint32_t)((n / NSLOT) - 1) & 1u, 11);
        int q;
        if (t < nstat) {
          q = b + G * t;
        } else if (npend > 0) {
          q = nstat * G + cq0;
          npend = 0;
          if (q >= U - 2 * G) {
            endm = true;
          } else {
            cq0 = atomicAdd(claim, 1);
            npend = 1;
          }
        } else {
          if (n >= 1) MBAR_WAIT(bfull + ((n - 1) % NSLOT) * 8, (uint32_t)((n - 1) / NSLOT) & 1u, 12);
          q = nstat * G + atomicAdd(claim, 1);
        }
        if (q >= U) {
          descs[slot] = -1;
          mbar_arrive(bfull + slot * 8);
          break;
        }
        int kind, k, mt;
        unit_dec(q, E, kind, k, mt);
        if (!endm && n >= DEPTH) MBAR_WAIT(bfull + ((n - DEPTH) % NSLOT) * 8, (uint32_t)((n - DEPTH) / NSLOT) & 1u, 13);
        const int e = M.ek[k];
        const uint8_t* src = kind == 1 ? p.w1 + ((size_t)e * 512 + mt) * STAGE : p.w2 + ((size_t)e * 256 + mt) * STAGE;
        const bool sw = kind == 2 && k != pk2;
        if (kind == 2) pk2 = k;
        descs[slot] = q | (k << 16) | (sw ? (1 << 30) : 0);
        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
        n++;
      }
    }
  } else if (warp >= W_RED) {
    // the reducer: per unit, the 8 consumer warps' fragments (lane l of every warp holds rows g, g + 8 at token
    // columns 2c, 2c + 1) -> epilogue: SwiGLU into the routed tokens' inter rows, or z (and its partial sums of squares)
    { WD_DECL while (!ld_acquire_cta(&M.routed)) { __nanosleep(32); WD_CHECK(1, 0); } }
    const int E = M.E, par = M.par;
    const float4* partb = reinterpret_cast<const float4*>(smem + PART_OFF);
    const uint32_t bpfull = bars + 2 * NSLOT * 8, bpempty = bpfull + NPART * 8;
    bool pwr = false;
    const uint32_t prog_s = smem_u32(&M.progress);
    const __nv_bfloat16* pws = PWS_ARG;
#pragma unroll 1
    for (int n = warp - W_RED;; n += NRED) {
      const int pb = n % NPART;
      MBAR_WAIT(bpfull + pb * 8, (uint32_t)(n / NPART) & 1u, 21);
      const int q = M.pq[pb];
      if (q < 0) break;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NCW; w++) {
        const float4 a = partb[(pb * NCW + w) * 32 + lane];
        v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bpempty + pb * 8);
      int kind, k, mt;
      unit_dec(q, E, kind, k, mt);
      if (kind == 1) {
        const float gsc = M.g1[k];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int tok = 2 * c + h;
          const int r = M.rmap[k * MAXT + tok];
          if (r >= 0) {
            const float ga = (h ? v.y : v.x) * gsc, ua = (h ? v.w : v.z) * gsc;
            p.inter[(size_t)(par * MAXR + r) * HD + 8 * mt + g] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
          }
        }
      } else {
        if (!pwr) { WD_DECL while (!ld_acquire_cta(&M.pwok)) { __nanosleep(32); WD_CHECK(22, 0); } pwr = true; }
        const float gsc = M.g2[k];
        const int nk = M.nk[k], rb = M.rb[k];
#ifdef D8_NOPW
        const float pw0 = __ldg(p.postw + 16 * mt + g), pw1 = __ldg(p.postw + 16 * mt + g + 8);
#else
        const float pw0 = 1.f + __bfloat162float(pws[16 * mt + g]), pw1 = 1.f + __bfloat162float(pws[16 * mt + g + 8]);
#endif
        float u[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int col = 2 * c + h;
          const __nv_bfloat16 z0 = to_bf16((h ? v.y : v.x) * gsc), z1 = to_bf16((h ? v.w : v.z) * gsc);
          u[h] = 0.f;
          if (col < nk) {
            __nv_bfloat16* zr = p.zbuf + (size_t)(par * MAXR + rb + col) * HD + 16 * mt;
            zr[g] = z0;
            zr[g + 8] = z1;
            const float a0 = __bfloat162float(z0) * pw0, a1 = __bfloat162float(z1) * pw1;
            u[h] = a0 * a0 + a1 * a1;
          }
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          u[0] += __shfl_xor_sync(FULL, u[0], o);
          u[1] += __shfl_xor_sync(FULL, u[1], o);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int col = 2 * c + h;
          if (col < nk) {
#pragma unroll
            for (int rr = 0; rr < 2; rr++) {
              const int rep = 2 * g + rr;
              if (rep < D1_SSPR) p.ssp[(size_t)rep * SSPW + (size_t)(par * MAXR + rb + col) * 256 + mt] = u[h];
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) {
        if (NRED == 1) asm volatile("st.shared.u32 [%0], %1;" ::"r"(prog_s), "r"(q) : "memory");
        else atomicMax(&M.progress, q);
      }
    }
  } else if (warp == W_AUX) {
    { WD_DECL while (!ld_acquire_cta(&M.routed)) { __nanosleep(32); WD_CHECK(1, 0); } }
    const int E = M.E, par = M.par, R = M.R;
    // restore the other copy's rows (the previous call's routes) to the sentinel, over the grid
    {
      const int Rp = min(ld_relaxed_gpu(p.ctrl + 24 + (par ^ 1)), MAXR);
      uint4* ip = reinterpret_cast<uint4*>(p.inter + (size_t)((par ^ 1) * MAXR) * HD);
      uint4* zp = reinterpret_cast<uint4*>(p.zbuf + (size_t)((par ^ 1) * MAXR) * HD);
      const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
      for (int u = b * 32 + lane; u < Rp * HD / 8; u += G * 32) { ip[u] = sv; zp[u] = sv; }
      for (int u = b * 32 + lane; u < D1_SSPR * Rp * 64; u += G * 32) {  // 64 uint4 per route row of 256 floats
        const int rep = u / (Rp * 64), w = u % (Rp * 64);
        reinterpret_cast<uint4*>(p.ssp + (size_t)rep * SSPW + (size_t)((par ^ 1) * MAXR) * 256)[w] = sv;
      }
    }
    // this call's partial-write targets into L2: the R inter rows (64 lines each), the SSPR x R ssp rows (8 lines each)
    {
      const int ni = R * 64, ns = D1_SSPR * R * 8;
      for (int i = b * 32 + lane; i < ni + ns; i += G * 32) {
        const char* a;
        if (i < ni) {
          a = reinterpret_cast<const char*>(p.inter + (size_t)(par * MAXR + (i >> 6)) * HD) + (i & 63) * 128;
        } else {
          const int j = i - ni, rp = j / (R * 8), rr = (j >> 3) % R;
          a = reinterpret_cast<const char*>(p.ssp + (size_t)rp * SSPW + (size_t)(par * MAXR + rr) * 256) + (j & 7) * 128;
        }
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
      }
    }
    // (1 + w) into shared memory (the W2 epilogues and the combine read it there)
#ifdef D8_NOPW
    if (lane == 0) st_release_cta(&M.pwok, 1);
    if (false)
#endif
    {
      __nv_bfloat162* pw2 = reinterpret_cast<__nv_bfloat162*>(smem + PW_OFF);
#pragma unroll 1
      for (int i0 = 0; i0 < HD / 4; i0 += 32 * 8) {
        float4 w4[8];
#pragma unroll
        for (int j = 0; j < 8; j++) w4[j] = __ldg(reinterpret_cast<const float4*>(p.postw) + i0 + 32 * j + lane);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int i = i0 + 32 * j + lane;
          pw2[2 * i] = __floats2bfloat162_rn(w4[j].x - 1.f, w4[j].y - 1.f);
          pw2[2 * i + 1] = __floats2bfloat162_rn(w4[j].z - 1.f, w4[j].w - 1.f);
        }
      }
      __syncwarp();
      if (lane == 0) st_release_cta(&M.pwok, 1);
    }
    if (b < HD / 32)  // warm the end's code
      d8k_combine(p.zbuf, p.ssp, p.out, &M.trow[0][0], &M.trw[0][0], PWS_ARG,
                  M.ntr[0], true, b);
    // phase 1's B operand, per expert and K half: the expert's routed tokens' inter rows (route rb[k] + i in row slot
    // (rb[k] + i) % NROW), polled into shared memory once this CTA's own share of the expert's W13 units is done
    unsigned char* brow = smem + BROW_OFF;
#pragma unroll 1
    for (int kh = 0; kh < 2 * E; kh++) {
      const int k = kh >> 1, h = kh & 1;
      {
        const int thr = 512 * k + 256 * h + 255;
        WD_DECL
        while (ld_acquire_cta(&M.progress) < thr && ld_acquire_cta(&M.dq) <= thr && !ld_acquire_cta(&M.bwait) &&
               ld_acquire_cta(&M.cdone) < NCW) { __nanosleep(D1_AUXNS); WD_CHECK(31, kh); }
      }
      if (ld_acquire_cta(&M.cdone) >= NCW) break;
      const int nk = M.nk[k], rb = M.rb[k];
      if (h == 0) {
        // the row slots of expert k held routes rb - NROW .. rb + nk - 1 - NROW: wait until no consumer warp needs
        // the newest of them (its expert ko: every warp is past it or has copied it)
        const int lastr = rb + nk - 1 - NROW;
        if (lastr >= 0) {
          const int ko = M.rexp[lastr];
          WD_DECL
          for (;;) {
            WD_CHECK(32, k * 100 + ko);
            bool ok = true;
            if (lane < NCW) ok = ld_acquire_cta(&M.wt[lane]) > ko || ld_acquire_cta(&M.wc[lane]) == ko;
            if (__all_sync(FULL, ok)) break;
            __nanosleep(64);
          }
        }
      }
#pragma unroll 1
      for (int i0 = 0; i0 < nk; i0 += 2) {  // two rows per round trip
        const int n2 = min(2, nk - i0);
        uint4 v[2][8];
#pragma unroll 1
        WD_DECL
        for (int ns = 64;; ns = min(ns * 2, 512)) {
          WD_CHECK(33, kh * 100 + i0);
          bool st = false;
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(par * MAXR + rb + i0 + (i < n2 ? i : 0)) * HD + 2048 * h);
#pragma unroll
            for (int j = 0; j < 8; j++) v[i][j] = __ldcg(src + lane + 32 * j);
#pragma unroll
            for (int j = 0; j < 8; j++) st |= has_sent4(v[i][j]);
          }
          if (!__any_sync(FULL, st)) break;
          __nanosleep(ns);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
          if (i < n2) {
            uint4* dst = reinterpret_cast<uint4*>(brow + (size_t)((rb + i0 + i) % NROW) * HD * 2 + 4096 * h);
#pragma unroll
            for (int j = 0; j < 8; j++) dst[lane + 32 * j] = v[i][j];
          }
        }
      }
      __syncwarp();
      if (lane == 0) st_release_cta(&M.bflag[kh], 1);
    }
  } else {
    // consumer warps
    { WD_DECL while (!ld_acquire_cta(&M.routed)) { __nanosleep(32); WD_CHECK(1, 0); } }
    const int par = M.par;
    float4* partb = reinterpret_cast<float4*>(smem + PART_OFF);
    const uint32_t bpfull = bars + 2 * NSLOT * 8, bpempty = bpfull + NPART * 8;
    const unsigned char* ring = smem + RING_OFF;
    const volatile int* descs = M.desc;
    const int hw = warp / (NCW / 2);
    const uint32_t dq_s = smem_u32(&M.dq);
    int n = 0;
#pragma unroll 1
    for (;; n++) {
      const int slot = n % NSLOT;
      MBAR_WAIT(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u, 41);
      const int qd = descs[slot];
      if (qd < 0) break;
      const int q = qd & 0xFFFF;
      if (warp == 0 && lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(dq_s), "r"(q) : "memory");
      if (qd & (1 << 30)) {
        const int k = (qd >> 16) & 31;
        if (lane == 0) st_release_cta(&M.wt[warp], k);
        if (!ld_acquire_cta(&M.bflag[2 * k + hw])) {
          if (lane == 0) st_release_cta(&M.bwait, 1);
          WD_DECL
          while (!ld_acquire_cta(&M.bflag[2 * k + hw])) { __nanosleep(32); WD_CHECK(42, k); }
        }
        const int nk = M.nk[k], rb = M.rb[k];
        const bool v = g < nk;
        const uint4* bb = reinterpret_cast<const uint4*>(smem + BROW_OFF + (size_t)((rb + (v ? g : 0)) % NROW) * HD * 2) + kbase / 8;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq[j][0] = v ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = v ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();
        if (lane == 0) st_release_cta(&M.wc[warp], k);
      }
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot * 8);
      const int pb = n % NPART;
#ifdef D8_PEK
      // D8_PEK: one partial-buffer wait per D8_PEK items (the single reducer frees buffers in item order)
      static_assert(NRED == 1 && NPART >= D8_PEK && D8_PEK >= 1, "D8_PEK: one in-order reducer warp");
      if (n % D8_PEK == 0) {
        const int pm = n + D8_PEK - 1 - NPART;
        if (pm >= 0) MBAR_WAIT(bpempty + (pm % NPART) * 8, (uint32_t)(pm / NPART) & 1u, 43);
      }
#else
      if (n >= NPART) MBAR_WAIT(bpempty + pb * 8, (uint32_t)((n / NPART) - 1) & 1u, 43);
#endif
      partb[(pb * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      if (warp == 0 && lane == 0) M.pq[pb] = q;
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bpfull + pb * 8);
    }
#pragma unroll 1
    for (int r = 0; r < NRED; r++, n++) {  // an end marker for every reducer warp
      const int pb = n % NPART;
      if (n >= NPART) MBAR_WAIT(bpempty + pb * 8, (uint32_t)((n / NPART) - 1) & 1u, 43);
      if (warp == 0 && lane == 0) M.pq[pb] = -1;
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bpfull + pb * 8);
    }
    if (lane == 0) st_release_cta(&M.wt[warp], 1 << 20);
    if (lane == 0) { __threadfence_block(); atomicAdd(&M.cdone, 1); }
    // combine, distributed: consumer warp t (< M) of CTA c < 128 finalizes token t's features [32 c, 32 c + 32)
    if (warp < Mt && b < HD / 32) {
      while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
      for (int cb = b; cb < HD / 32; cb += G)
        d8k_combine(p.zbuf, p.ssp + (size_t)(cb % D1_SSPR) * SSPW, p.out + (size_t)warp * HD, &M.trow[warp][0],
                    &M.trw[warp][0], PWS_ARG, M.ntr[warp], false, cb);
    }
  }
  __syncthreads();
  if (tid == 0 && b == 0) atomicAdd(p.ctrl, G);
}

}  // namespace d8k

void d8k_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, int64_t grid, torch::Tensor ssp, int64_t dbg) {
  d8k::Params p;
  p.dbg = reinterpret_cast<int*>(dbg);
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
  p.local_start = (int)local_start;
  p.M = (int)x.size(0);
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(d8k::d8k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, d8k::SMEM_BYTES);
    init = true;
  }
  d8k::d8k_kernel<<<(int)grid, d8k::NTHREADS, d8k::SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
}
"""

D8K_CPP = r"""
void d8k_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, int64_t grid, torch::Tensor ssp, int64_t dbg);
"""

D8K_FLAGS = ["-DD1_PMAX=32", "-DD1_SSPR=16", "-DD1_NSTAT=2", "-DD1_RTE=2", "-DD1_NSTATHI=9"]
_D8K_MODS = {}


def d8k_module(flags=None):
    import re
    from torch.utils.cpp_extension import load_inline
    fl = tuple(D8K_FLAGS if flags is None else flags)
    if fl not in _D8K_MODS:
        name = "d8k_v1" + "".join(re.sub(r"\W", "_", f.replace("-D", "_")) for f in fl)
        _D8K_MODS[fl] = load_inline(name, cpp_sources=D8K_CPP, cuda_sources=D8K_CUDA, functions=["d8k_forward"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                                                       "-lineinfo"] + list(fl), verbose=False)
    return _D8K_MODS[fl]


def d8k_state(device):
    import torch
    return {
        "inter": torch.full((2 * 64, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "zbuf": torch.full((2 * 64, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "ssp": torch.full((16 * 2 * 64 * 256,), -1, dtype=torch.int32, device=device).view(torch.float32),
        "ctrl": torch.zeros((64,), dtype=torch.int32, device=device),
    }


def d8k_run(mod, data, own, d8, out):
    mod.d8k_forward(data["hidden_states"], data["topk_ids"], data["topk_weights"], data["config"]["local_start"],
                    own["w1"], own["w2"], own["gs1"], own["gs2"], own["postw"], d8["inter"], d8["zbuf"], out, d8["ctrl"],
                    own["grid"], d8["ssp"], d8.get("dbgp", 0))
    return out
