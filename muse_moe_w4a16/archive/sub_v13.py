# okc: problem=muse_moe_w4a16
"""Routed experts (NVFP4 weights, BF16 activations) in one persistent CUDA kernel.

One CTA per SM: a producer warp streams weight stages (one 16-row m-tile x full K = 36 KB) with TMA
bulk copies into a shared-memory ring, and 8 consumer warps split each stage's K (512 each), decode
E2M1 with shifts and masks (the bf16 exponent bias is folded into the block scale) and run mma.sync
m16n8k16 (weights as A, up to 8 tokens as N, FP32 accumulators).

Units (expert, m-tile, chunk of <= 8 tokens) come from a queue (static first slots, then an atomic
counter): all W13 units first (experts heaviest first), then all W2 units. Each warp stores its
partial sums to shared memory; a rotating reducer warp adds the 8 partials and runs the epilogue
(SwiGLU into `inter`, or the post-expert scale (1 + w), BF16 rounding and per-pair sums of squares).
W2 units wait until every CTA has finished its W13 units (one fence per warp at that point), while
the producer keeps streaming. A grid barrier precedes the normalized weighted sum per token.

prepare() repacks the weights losslessly: per (m-tile, 512-wide K piece) 4 KB of codes laid out so a
lane's 32-bit word holds its 8 E2M1 codes of one mma k-step in decode-friendly bit positions, and
512 B of block scales re-encoded as E5M3 of sf * 2^7 (exact).
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
constexpr int NCW = 8;                       // consumer warps
constexpr int NTHREADS = (NCW + 2) * 32;     // + producer warp + helper warp
constexpr int GRAN = 2304;                   // one m-tile x 256 K: 2048 B codes + 256 B scales
constexpr int STAGE = 16 * GRAN;             // 36 KB: one m-tile x full K, or 16 m-tiles x 256 K
constexpr int NSLOT = 4;
constexpr int MAXM = 1024;
constexpr int MAXPAIRS = MAXM * TOPK;
constexpr int CHUNK = 8;                     // regime A: tokens per unit (one n-tile)
constexpr int CHUNKB = 16;                   // regime B: tokens per unit (two n-tiles)
constexpr int RB = 16;                       // regime B: m-tiles per unit (two per consumer warp), = stages
constexpr int NMT1 = 512, NMT2 = 256;        // m-tiles per expert: W13 (8 gate + 8 up rows each), W2
constexpr unsigned FULL = 0xffffffffu;

// control words in global memory (zero between calls)
constexpr int C_QUEUE = 0, C_EXIT = 1, C_CNT1 = 64, C_CNT2 = 96;  // cnt1/cnt2: finished units per expert (hints)

struct Desc {
  int kind;   // 0 stop, 1 W13, 2 W2
  int e, mt, col0, ncols;
  int reg;    // 0: regime A (one m-tile, K split over warps), 1: regime B (RB m-tiles, one per warp)
  int st;     // regime B: stage (512-wide K piece) within the unit
  int ch;     // chunk index within the expert
};

struct Sched {
  int cnt[NEXP];
  int off[NEXP + 1];
  int order[NEXP];
  int nch[NEXP];      // per order index: chunks, regime, units per chunk, unit cost (stages)
  int reg[NEXP];
  int upc1[NEXP], upc2[NEXP], ucost[NEXP];
  int ub1[NEXP + 1];  // unit starts per order index (W13 / W2)
  int ub2[NEXP + 1];
  int cs1[NEXP + 1];  // cost starts per order index
  int cs2[NEXP + 1];
  int ctot1, ctot2;
  unsigned char vflag[NEXP][64];  // regime B: inter rows of (expert, chunk) verified complete (W2 B operand)
  int nv;                         // helper's verification list (this CTA's regime-B W2 chunks)
  int vlist[32];
  int wcnt[NCW][NEXP];
  int wpos[NCW][NEXP];
  int n_active, total1, total2;
  float cred[2][NCW][TOPK];  // combine: per-warp partial sums of squares, per local slot
  float gs1[NEXP], gs2[NEXP];  // global scales (x 2^7)
  alignas(16) float postw[HD];  // 1 + post_norm_w
  int nche[NEXP];            // chunks per expert (by expert id)
  int ready1[NEXP];          // cnt1 / cnt2 of the expert reached its total (set by the helper warp)
  int ready2[NEXP];
  unsigned short pairs[MAXPAIRS];
};

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;             // partial sums [2][NCW][32 lanes] float4
constexpr int BAR_OFF = PART_OFF + 2 * NCW * 32 * 16;
constexpr int NBARS = 3 * NSLOT + 4;                           // full, empty, desc per slot; part full/empty x2
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* topw;
  int M, local_start;
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;
  __nv_bfloat16* zbuf;
  float* ss;
  __nv_bfloat16* out;
  int* ctrl;
};

#ifdef MOE_TRACE
__device__ unsigned long long g_trace[132 * 128];
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define TRACE(slot) do { g_trace[blockIdx.x * 128 + (slot)] = gtime(); } while (0)
#else
#define TRACE(slot) do {} while (0)
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
#ifdef RELAXED_ARRIVE
  // shared-memory handoffs only: CTA fence (cheap) + relaxed arrive, so outstanding global stores
  // of this thread do not hold the arrive back
  asm volatile("fence.acq_rel.cta;\n\tmbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
#else
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
#endif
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
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
__device__ __forceinline__ void prefetch_l1(const void* p) {
  asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// wait until a completion counter (a hint: data is verified separately) reaches target
__device__ __forceinline__ void wait_count(const int* p, int target) {
  int ns = 128;
  while (ld_relaxed(p) < target) {
    __nanosleep(ns);
    ns = min(ns * 2, 1024);
  }
}
__device__ __forceinline__ int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (with the 2^126 code bias,
// code * scale = value * 2^-7)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// inter / zbuf rows hold 0xFFFF (a bf16 NaN no computation here produces) until written; readers poll.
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

// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled.
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2((q << 3) & 0x81C081C0u, Sh);
  a2 = hmul2((q << 6) & 0x81C081C0u, Sg);
  a3 = hmul2(((q >> 3) & 0x01800180u) | ((q >> 7) & 0x00400040u) | ((q << 1) & 0x80008000u), Sh);
}

// warp 0: expert order (heaviest first), pair-list offsets, unit prefix sums
__device__ void build_order(Sched& S, int lane) {
  const int n = S.cnt[lane];
  const int key = (n << 5) | (31 - lane);
  int rank = 0;
#pragma unroll 8
  for (int k = 0; k < 32; k++) rank += __shfl_sync(FULL, key, k) > key;
  const int n_active = __popc(__ballot_sync(FULL, n > 0));
  if (n > 0) S.order[rank] = lane;
  int incl = n;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  S.off[lane] = incl - n;
  if (lane == 31) S.off[NEXP] = incl;
  __syncwarp();
  int nch = 0, u1 = 0, u2 = 0, c1 = 0, c2 = 0, rg = 0, up1 = 0, up2 = 0, uc = 1;
  if (lane < n_active) {
    const int ne = S.cnt[S.order[lane]];
#ifdef MOE_NO_REGB
    rg = 0;
#else
    rg = ne > CHUNK;
#endif
    nch = (ne + (rg ? CHUNKB : CHUNK) - 1) / (rg ? CHUNKB : CHUNK);
    up1 = rg ? NMT1 / RB : NMT1;
    up2 = rg ? NMT2 / RB : NMT2;
    uc = rg ? RB : 1;
    u1 = up1 * nch; u2 = up2 * nch;
    c1 = u1 * uc; c2 = u2 * uc;
  }
  int i1 = u1, i2 = u2, j1 = c1, j2 = c2;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t1 = __shfl_up_sync(FULL, i1, d), t2 = __shfl_up_sync(FULL, i2, d);
    const int k1 = __shfl_up_sync(FULL, j1, d), k2 = __shfl_up_sync(FULL, j2, d);
    if (lane >= d) { i1 += t1; i2 += t2; j1 += k1; j2 += k2; }
  }
  S.nch[lane] = nch;
  S.reg[lane] = rg;
  S.upc1[lane] = up1;
  S.upc2[lane] = up2;
  S.ucost[lane] = uc;
  {  // per expert id: chunk count (completion-counter targets)
    const int ne = S.cnt[lane];
#ifdef MOE_NO_REGB
    S.nche[lane] = (ne + CHUNK - 1) / CHUNK;
#else
    S.nche[lane] = ne > CHUNK ? (ne + CHUNKB - 1) / CHUNKB : (ne + CHUNK - 1) / CHUNK;
#endif
  }
  S.ready1[lane] = 0;
  S.ready2[lane] = 0;
  S.ub1[lane] = i1 - u1;
  S.ub2[lane] = i2 - u2;
  S.cs1[lane] = j1 - c1;
  S.cs2[lane] = j2 - c2;
  if (lane == 31) {
    S.ub1[NEXP] = i1;
    S.ub2[NEXP] = i2;
    S.cs1[NEXP] = j1;
    S.cs2[NEXP] = j2;
    S.total1 = i1;
    S.total2 = i2;
    S.ctot1 = j1;
    S.ctot2 = j2;
    S.n_active = n_active;
  }
}

// consumer warps: per-expert pair lists in token order (deterministic, identical in every CTA)
__device__ void build_pairs(Sched& S, const Params& p, int warp, int lane) {
  const int npairs = p.M * TOPK;
  const int seg = ((npairs + NCW - 1) / NCW + 31) / 32 * 32;
  const int beg = warp * seg, end = min(npairs, beg + seg);
  S.wcnt[warp][lane] = 0;
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    int e = NEXP;
    if (i < end) {
      const int le = p.ids[i] - p.local_start;
      if ((unsigned)le < (unsigned)NEXP) e = le;
    }
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[warp][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  {
    int base = S.off[lane];
    for (int w = 0; w < warp; w++) base += S.wcnt[w][lane];
    S.wpos[warp][lane] = base;
  }
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    int e = NEXP;
    if (i < end) {
      const int le = p.ids[i] - p.local_start;
      if ((unsigned)le < (unsigned)NEXP) e = le;
    }
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP) {
      const int rank = __popc(m & ((1u << lane) - 1));
      S.pairs[S.wpos[warp][e] + rank] = (unsigned short)i;
    }
    __syncwarp();
    if (e < NEXP && lane == __ffs(m) - 1) S.wpos[warp][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}

__device__ __forceinline__ void decode_unit(const Sched& S, int u, Desc& d) {
  int r;
  const int* ub;
  const int* upc;
  if (u < S.total1) { d.kind = 1; r = u; ub = S.ub1; upc = S.upc1; }
  else if (u < S.total1 + S.total2) { d.kind = 2; r = u - S.total1; ub = S.ub2; upc = S.upc2; }
  else { d.kind = 0; return; }
  int lo = 0, hi = S.n_active - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (ub[mid] <= r) lo = mid; else hi = mid - 1;
  }
  d.e = S.order[lo];
  d.reg = S.reg[lo];
  d.st = 0;
  const int nch = S.nch[lo];
  r -= ub[lo];
  const int ch = r / upc[lo];  // chunk-major: a CTA's units of one expert-chunk share B
  d.ch = ch;
  d.mt = r - ch * upc[lo];     // regime A: m-tile; regime B: block of RB m-tiles
  const int n = S.cnt[d.e];
  d.col0 = ch * n / nch;
  d.ncols = (ch + 1) * n / nch - d.col0;
}

// First unit (index within GEMM g) whose cost-start is >= X: contiguous, cost-balanced ranges per CTA.
__device__ __forceinline__ int first_unit(const Sched& S, int g, int X) {
  const int* cs = g == 1 ? S.cs1 : S.cs2;
  const int* ub = g == 1 ? S.ub1 : S.ub2;
  if (X >= (g == 1 ? S.ctot1 : S.ctot2)) return g == 1 ? S.total1 : S.total2;
  int lo = 0, hi = S.n_active - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (cs[mid] <= X) lo = mid; else hi = mid - 1;
  }
  return ub[lo] + (X - cs[lo] + S.ucost[lo] - 1) / S.ucost[lo];
}

// Static schedule: cost-balanced contiguous ranges of the W13 units, then of the W2 units.
__device__ void producer(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s) {
  const int G = gridDim.x, b = blockIdx.x;
  const int lo1 = first_unit(S, 1, b * S.ctot1 / G), hi1 = first_unit(S, 1, (b + 1) * S.ctot1 / G);
  const int lo2 = first_unit(S, 2, b * S.ctot2 / G), hi2 = first_unit(S, 2, (b + 1) * S.ctot2 / G);
  int n = 0;
  for (int k = 0;; k++) {
    const int u = k < hi1 - lo1 ? lo1 + k : (k - (hi1 - lo1) < hi2 - lo2 ? S.total1 + lo2 + k - (hi1 - lo1) : 0x7fffffff);
    Desc d;
    decode_unit(S, u, d);
    const int nst = d.kind == 0 ? 1 : (d.reg ? RB : 1);
    for (int st = 0; st < nst; st++, n++) {
      const int slot = n % NSLOT;
      const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
                     descb = bars_s + (2 * NSLOT + slot) * 8;
      mbar_wait(empty, ((n / NSLOT) & 1) ^ 1);
      d.st = st;
      descs[slot] = d;
      mbar_arrive(descb);
      if (d.kind == 0) break;
      mbar_expect_tx(full, STAGE);
      const uint8_t* base = d.kind == 1 ? p.w1 + (size_t)d.e * NMT1 * STAGE : p.w2 + (size_t)d.e * NMT2 * STAGE;
      if (!d.reg) {
        tma_load(ring_s + slot * STAGE, base + (size_t)d.mt * STAGE, STAGE, full);
      } else {
#pragma unroll 1
        for (int i = 0; i < RB; i++)
          tma_load(ring_s + slot * STAGE + i * GRAN, base + ((size_t)(d.mt * RB + i) * 16 + st) * GRAN, GRAN, full);
      }
    }
    if (d.kind == 0) break;
  }
}

// Helper warp: lane e polls expert e's completion counters (hints) and raises the CTA's ready flags; then it
// checks the inter rows of this CTA's regime-B W2 chunks for leftover sentinels, so consumers can skip the check.
__device__ void helper(const Params& p, Sched& S, int lane) {
  const bool active = S.cnt[lane] > 0;
  const int t1 = NMT1 * S.nche[lane], t2 = NMT2 * S.nche[lane];
  bool done1 = !active, done2 = !active;
  // this CTA's regime-B W2 chunks (consecutive units share a chunk)
  if (lane == 0) {
    const int G = gridDim.x, b = blockIdx.x;
    const int lo2 = first_unit(S, 2, b * S.ctot2 / G), hi2 = first_unit(S, 2, (b + 1) * S.ctot2 / G);
    int nv = 0, last = -1;
    for (int u = lo2; u < hi2; u++) {
      Desc d;
      decode_unit(S, S.total1 + u, d);
      const int key = (d.e << 8) | d.ch;
      if (d.reg && key != last && nv < 32) { S.vlist[nv++] = key; last = key; }
    }
    S.nv = nv;
  }
  __syncwarp();
  const int nv = S.nv;
  unsigned vdone = 0;  // bit k: list entry k verified
  for (;;) {
    if (!done1 && ld_relaxed(p.ctrl + C_CNT1 + lane) >= t1) {
      *reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
      done1 = true;
    }
    if (!done2 && ld_relaxed(p.ctrl + C_CNT2 + lane) >= t2) {
      *reinterpret_cast<volatile int*>(&S.ready2[lane]) = 1;
      done2 = true;
    }
    __syncwarp();
    for (int k = 0; k < nv; k++) {
      if (vdone >> k & 1) continue;
      const int e = S.vlist[k] >> 8, ch = S.vlist[k] & 255;
      if (!*reinterpret_cast<volatile int*>(&S.ready1[e])) continue;
      const int n = S.cnt[e], nch = S.nche[e];
      const int c0 = ch * n / nch, c1 = (ch + 1) * n / nch;
      bool stale = false;
      for (int col = c0; col < c1; col++) {
        const uint4* row = reinterpret_cast<const uint4*>(p.inter + (size_t)S.pairs[S.off[e] + col] * HD);
#pragma unroll 4
        for (int i = lane; i < HD / 8; i += 32) stale |= has_sent4(__ldcg(row + i));
      }
      if (!__any_sync(FULL, stale)) {
        vdone |= 1u << k;
        if (lane == 0) *reinterpret_cast<volatile unsigned char*>(&S.vflag[e][ch]) = 1;
      }
    }
    if (__all_sync(FULL, done1 && done2) && vdone == (nv == 32 ? 0xffffffffu : (1u << nv) - 1)) break;
    __nanosleep(200);
  }
}

__device__ __forceinline__ void load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
                                       uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const bool valid = g < d.ncols;
  const int pair = valid ? (int)S.pairs[S.off[d.e] + d.col0 + g] : 0;
  const int kbase = warp * 512 + 16 * c;
  if (d.kind == 1) {
    const __nv_bfloat16* src = p.x + (size_t)(pair >> 3) * HD + kbase;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
  } else {
    const __nv_bfloat16* src = p.inter + (size_t)pair * HD + kbase;
#ifdef NO_HELPER
    if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) {
      if (lane == 0) {
        wait_count(p.ctrl + C_CNT1 + d.e, NMT1 * S.nche[d.e]);
        *reinterpret_cast<volatile int*>(&S.ready1[d.e]) = 1;
      }
      __syncwarp();
    }
#else
    while (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) __nanosleep(64);
#endif
    int ns = 64;
    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
          bq[j][0] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        } else {
          bq[j][0] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        }
        stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
      }
      if (!__any_sync(FULL, stale)) break;
      __nanosleep(ns);
      ns = min(ns * 2, 512);
    }
  }
}

// Warm L1 with this warp's B rows of an upcoming unit (W2 rows only once the expert's W13 count is complete).
__device__ __forceinline__ void prefetch_b(const Params& p, Sched& S, const Desc& d, int warp, int lane) {
  const int g = lane >> 2, c = lane & 3;
  if (g >= d.ncols) return;
  const int pair = (int)S.pairs[S.off[d.e] + d.col0 + g];
  const __nv_bfloat16* src;
  if (d.kind == 1) {
    src = p.x + (size_t)(pair >> 3) * HD;
  } else {
    if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) return;
    src = p.inter + (size_t)pair * HD;
  }
  // this warp's 512 elements of the row = 8 lines of 128 B; lanes (g, c) take lines 2c, 2c + 1
  src += warp * 512 + c * 128;
  prefetch_l1(src);
  prefetch_l1(src + 64);
}

// this warp's K slice (piece `warp`) of one stage
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                          float (&acc)[4]) {
  const unsigned char* gr = st_smem + 2 * warp * GRAN;  // granules 2w, 2w + 1: K [512 w, 512 w + 512)
  const uint2 s0 = *reinterpret_cast<const uint2*>(gr + 2048 + lane * 8);
  const uint2 s1 = *reinterpret_cast<const uint2*>(gr + GRAN + 2048 + lane * 8);
  const uint4 sv = make_uint4(s0.x, s0.y, s1.x, s1.y);
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint4 q4 = *reinterpret_cast<const uint4*>(gr + (j >> 2) * GRAN + (j & 3) * 512 + lane * 16);
    const uint32_t sw = sel4(sv, j >> 1);
    const uint32_t Sg = scale2(sw, (j & 1) * 2), Sh = scale2(sw, (j & 1) * 2 + 1);
#pragma unroll
    for (int s = 0; s < 4; s++) {
      uint32_t a0, a1, a2, a3;
      dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
      const uint4& b = bq[j][s >> 1];
      mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}

// Regime B: this warp's two m-tiles (w, w + 8) over one 256-wide K granule (stage), NT n-tiles; B rows streamed
// per 64-wide chunk and shared by both m-tiles.
template <int NT>
__device__ __forceinline__ void stage_mma_b(const unsigned char* st_smem, int warp, int lane,
                                            const __nv_bfloat16* const (&brow)[2], const bool (&valid)[2], int kofs,
                                            float (&acc)[2][2][4]) {
  const int c = lane & 3;
  const unsigned char* g0 = st_smem + warp * GRAN;
  const unsigned char* g1 = st_smem + (warp + 8) * GRAN;
  const uint2 sv0 = *reinterpret_cast<const uint2*>(g0 + 2048 + lane * 8);
  const uint2 sv1 = *reinterpret_cast<const uint2*>(g1 + 2048 + lane * 8);
  uint4 bb[2][NT][2];
#pragma unroll
  for (int j = 0; j < 5; j++) {
    if (j < 4) {  // prefetch chunk j into buffer j & 1
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        if (valid[nt]) {
          const uint4* s = reinterpret_cast<const uint4*>(brow[nt] + kofs + j * 64 + 16 * c);
          bb[j & 1][nt][0] = __ldca(s);
          bb[j & 1][nt][1] = __ldca(s + 1);
        } else {
          bb[j & 1][nt][0] = make_uint4(0, 0, 0, 0);
          bb[j & 1][nt][1] = make_uint4(0, 0, 0, 0);
        }
      }
    }
    if (j == 0) continue;
    const int jj = j - 1;
    const uint4 qa = *reinterpret_cast<const uint4*>(g0 + jj * 512 + lane * 16);
    const uint4 qb = *reinterpret_cast<const uint4*>(g1 + jj * 512 + lane * 16);
    const uint32_t swa = (jj >> 1) ? sv0.y : sv0.x, swb = (jj >> 1) ? sv1.y : sv1.x;
    const uint32_t Sga = scale2(swa, (jj & 1) * 2), Sha = scale2(swa, (jj & 1) * 2 + 1);
    const uint32_t Sgb = scale2(swb, (jj & 1) * 2), Shb = scale2(swb, (jj & 1) * 2 + 1);
#pragma unroll
    for (int s = 0; s < 4; s++) {
      uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
      dequant(sel4(qa, s), Sga, Sha, a0, a1, a2, a3);
      dequant(sel4(qb, s), Sgb, Shb, b0, b1, b2, b3);
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        const uint4& b = bb[jj & 1][nt][s >> 1];
        const uint32_t x0 = (s & 1) ? b.z : b.x, x1 = (s & 1) ? b.w : b.y;
        mma16816(acc[0][nt], a0, a1, a2, a3, x0, x1);
        mma16816(acc[1][nt], b0, b1, b2, b3, x0, x1);
      }
    }
  }
}

// Regime B epilogue: this warp's m-tiles d.mt * RB + warp + 8 i (i = 0, 1), NT n-tiles of the chunk.
template <int NT>
__device__ __forceinline__ void epilogue_b(const Params& p, const Sched& S, const Desc& d, int warp, int lane,
                                           const float (&acc)[2][2][4]) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int ca = nt * 8 + 2 * c, cb = ca + 1;
    const int pa = ca < d.ncols ? (int)S.pairs[base + ca] : -1;
    const int pb = cb < d.ncols ? (int)S.pairs[base + cb] : -1;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int mt = d.mt * RB + warp + 8 * i;
      if (d.kind == 1) {
        const float gsc = S.gs1[d.e];
        const int f = 8 * mt + g;
        const float ga = acc[i][nt][0] * gsc, gb = acc[i][nt][1] * gsc, ua = acc[i][nt][2] * gsc, ub = acc[i][nt][3] * gsc;
        if (pa >= 0) p.inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
        if (pb >= 0) p.inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
      } else {
        const float gsc = S.gs2[d.e];
        const int f0 = 16 * mt + g, f1 = f0 + 8;
        const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;
        if (pa >= 0) {
          p.zbuf[(size_t)pa * HD + f0] = to_bf16(acc[i][nt][0] * w0);
          p.zbuf[(size_t)pa * HD + f1] = to_bf16(acc[i][nt][2] * w1);
        }
        if (pb >= 0) {
          p.zbuf[(size_t)pb * HD + f0] = to_bf16(acc[i][nt][1] * w0);
          p.zbuf[(size_t)pb * HD + f1] = to_bf16(acc[i][nt][3] * w1);
        }
      }
    }
  }
  __syncwarp();
  if (lane == 0) atomicAdd(p.ctrl + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 2);
}

__device__ __forceinline__ void epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const int ca = 2 * c, cb = ca + 1;
  const int pa = ca < d.ncols ? (int)S.pairs[base + ca] : -1;
  const int pb = cb < d.ncols ? (int)S.pairs[base + cb] : -1;
  if (d.kind == 1) {
    const float gsc = S.gs1[d.e];
    const int f = 8 * d.mt + g;
    const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;
    if (pa >= 0) p.inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
    if (pb >= 0) p.inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
  } else {
    const float gsc = S.gs2[d.e];
    const int f0 = 16 * d.mt + g, f1 = f0 + 8;
    const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;
    if (pa >= 0) {
      p.zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
      p.zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
    }
    if (pb >= 0) {
      p.zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
      p.zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
    }
  }
  __syncwarp();
  if (lane == 0) atomicAdd(p.ctrl + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);
}

__device__ void consumer(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring, float4* part,
                         uint32_t bars_s, int warp, int lane) {
  uint4 bq[8][2];
  int key_prev = -1;
  const __nv_bfloat16* brow[2];  // regime B: B rows (this lane's column of each n-tile)
  bool bvalid[2];
  float accb[2][2][4];
  int ru = 0;                    // regime A units seen (partial-sum buffer / reducer rotation)
  for (int n = 0;; n++) {
    const int slot = n % NSLOT;
    const uint32_t parity = (n / NSLOT) & 1;
    mbar_wait(bars_s + (2 * NSLOT + slot) * 8, parity);
    const Desc d = descs[slot];
    if (d.kind == 0) break;
    if (d.reg) {
      // regime B: stage d.st of a unit of RB m-tiles; this warp owns m-tile d.mt * RB + warp over the full K
      if (d.st == 0) {
        const int g = lane >> 2;
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
          const int col = nt * 8 + g;
          bvalid[nt] = col < d.ncols;
          const int pair = bvalid[nt] ? (int)S.pairs[S.off[d.e] + d.col0 + col] : 0;
          brow[nt] = d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + (size_t)pair * HD;
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
          for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int k = 0; k < 4; k++) accb[i][nt][k] = 0.f;
        if (d.kind == 2)
          while (!*reinterpret_cast<volatile unsigned char*>(&S.vflag[d.e][d.ch])) __nanosleep(64);
      }
      {  // warm L1 with this lane's B lines of the next stage (the next unit's first stage after the last)
        const int c = lane & 3, kn = 256 * ((d.st + 1) & (RB - 1)) + 16 * c;
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
          if (bvalid[nt])
#pragma unroll
            for (int j = 0; j < 4; j++) prefetch_l1(brow[nt] + kn + j * 64);
      }
      if (warp == 0 && lane == 0 && n < 40) TRACE(64 + n);
      mbar_wait(bars_s + slot * 8, parity);
      if (warp == 0 && lane == 0 && n < 24) TRACE(104 + n);
      stage_mma_b<2>(ring + slot * STAGE, warp, lane, brow, bvalid, 256 * d.st, accb);
      __syncwarp();
      if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
      if (d.st == RB - 1) epilogue_b<2>(p, S, d, warp, lane, accb);
      continue;
    }
    if (n == 0 && lane == 0 && warp < 2) TRACE(54 + warp * 5);
    const int key = (d.kind << 24) | (d.e << 16) | d.col0;
    if (key != key_prev) {
      load_b(p, S, d, warp, lane, bq);
      key_prev = key;
      if (n == 0 && warp < 2) {
        uint32_t t = bq[7][1].w;  // force the B loads to complete
        asm volatile("" :: "r"(t));
      }
    }
    if (n == 0 && lane == 0 && warp < 2) TRACE(55 + warp * 5);
    {  // next unit's descriptor, if the producer has written it: warm L1 with its B rows on a key change
      const int ns_ = (n + 1) % NSLOT;
      if (mbar_try(bars_s + (2 * NSLOT + ns_) * 8, ((n + 1) / NSLOT) & 1)) {
        const Desc dn = descs[ns_];
        if (dn.kind != 0 && !dn.reg && ((dn.kind << 24) | (dn.e << 16) | dn.col0) != key) prefetch_b(p, S, dn, warp, lane);
      }
    }
    if (n < 2 && lane == 0) TRACE(64 + 8 * n + warp);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    mbar_wait(bars_s + slot * 8, parity);
    if (n < 2 && lane == 0) TRACE(80 + 8 * n + warp);
    if (warp == 0 && lane == 0 && n < 30) TRACE(2 + n);
    stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
    if (n == 0 && lane == 0 && warp < 2) { asm volatile("" :: "f"(acc[0] + acc[3])); TRACE(56 + warp * 5); }
    __syncwarp();
    if (n < 2 && lane == 0) TRACE(96 + 8 * n + warp);
    if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
    // partial sums -> buffer ru % 2; reducer warp ru % NCW adds them up and runs the epilogue
    const int b = ru & 1;
    const uint32_t pfull = bars_s + (3 * NSLOT + b) * 8, pempty = bars_s + (3 * NSLOT + 2 + b) * 8;
    mbar_wait(pempty, ((ru >> 1) & 1) ^ 1);
    part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncwarp();
    if (lane == 0) mbar_arrive(pfull);
    if (n == 0 && lane == 0 && warp < 2) TRACE(57 + warp * 5);
    const int rn = ru++;
    if (warp == rn % NCW) {
      mbar_wait(pfull, (rn >> 1) & 1);
      if (n == 0 && lane == 0) TRACE(58);
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < NCW; w++) {
        const float4 t = part[(b * NCW + w) * 32 + lane];
        v[0] += t.x; v[1] += t.y; v[2] += t.z; v[3] += t.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(pempty);
      epilogue(p, S, d, lane, v);
    }
  }
}

// out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid; consumer warp w takes
// features [512 w, 512 w + 512), 16 per lane. Polls z until complete, then resets z and inter to the sentinel.
__device__ void combine(const Params& p, Sched& S, int warp, int lane) {
  int it = 0;
  for (int t = blockIdx.x; t < p.M; t += gridDim.x, it++) {
    int e = -1;
    float w = 0.f;
    if (lane < TOPK) {
      e = p.ids[t * TOPK + lane] - p.local_start;
      if ((unsigned)e >= (unsigned)NEXP) e = -1;
      else w = p.topw[t * TOPK + lane];
    }
#ifdef NO_HELPER
    if (e >= 0) wait_count(p.ctrl + C_CNT2 + e, NMT2 * S.nche[e]);
#else
    if (e >= 0) while (!*reinterpret_cast<volatile int*>(&S.ready2[e])) __nanosleep(64);
#endif
    __syncwarp();
    int ok[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; j++) ok[j] = __shfl_sync(FULL, e, j) >= 0;
    const int f = warp * 512 + lane * 16;
    uint4 z[TOPK][2];
    float* cred = S.cred[it & 1][warp];
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      if (!ok[j]) continue;
      const __nv_bfloat16* zp = p.zbuf + (size_t)(t * TOPK + j) * HD + f;
      int ns = 64;
      for (;;) {
        z[j][0] = __ldcg(reinterpret_cast<const uint4*>(zp));
        z[j][1] = __ldcg(reinterpret_cast<const uint4*>(zp + 8));
        if (!__any_sync(FULL, has_sent4(z[j][0]) | has_sent4(z[j][1]))) break;
        __nanosleep(ns);
        ns = min(ns * 2, 512);
      }
      float s = 0.f;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z[j][h]);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 a = __bfloat1622float2(zz[q]);
          s += a.x * a.x + a.y * a.y;
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) cred[j] = s;
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    float coef = 0.f;
    if (lane < TOPK && e >= 0) {
      float tot = 0.f;
#pragma unroll
      for (int ww = 0; ww < NCW; ww++) tot += S.cred[it & 1][ww][lane];
      coef = w * rsqrtf(tot * (1.f / HD) + 1e-8f);
    }
    float o[16];
#pragma unroll
    for (int q = 0; q < 16; q++) o[q] = 0.f;
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      const float cf = __shfl_sync(FULL, coef, j);
      if (!ok[j]) continue;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z[j][h]);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 a = __bfloat1622float2(zz[q]);
          o[8 * h + 2 * q] += cf * a.x;
          o[8 * h + 2 * q + 1] += cf * a.y;
        }
      }
    }
    uint4 ov[2];
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int q = 0; q < 8; q++) oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
    op[0] = ov[0];
    op[1] = ov[1];
    // every W2 unit of these pairs is done (their z is complete): clear z and inter for the next call
    const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      if (!ok[j]) continue;
      uint4* zp = reinterpret_cast<uint4*>(p.zbuf + (size_t)(t * TOPK + j) * HD + f);
      uint4* ip = reinterpret_cast<uint4*>(p.inter + (size_t)(t * TOPK + j) * HD + f);
      zp[0] = sv; zp[1] = sv; ip[0] = sv; ip[1] = sv;
    }
  }
}

__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) TRACE(0);

  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, 1);
      mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    for (int b = 0; b < 2; b++) {
      mbar_init(bars_s + (3 * NSLOT + b) * 8, NCW);
      mbar_init(bars_s + (3 * NSLOT + 2 + b) * 8, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < NEXP) S.cnt[tid] = 0;
  for (int i = tid; i < NEXP * 64 / 4; i += NTHREADS) reinterpret_cast<int*>(&S.vflag[0][0])[i] = 0;
  __syncthreads();
  const int npairs = p.M * TOPK;
  for (int i = tid; i < npairs; i += NTHREADS) {
    const int e = p.ids[i] - p.local_start;
    if ((unsigned)e < (unsigned)NEXP) atomicAdd(&S.cnt[e], 1);
  }
  __syncthreads();
  if (warp == 0) build_order(S, lane);
  __syncthreads();
  if (tid == 0) TRACE(1);
  if (warp == NCW) {
    if (lane == 0) producer(p, S, descs, ring_s, bars_s);
    __syncwarp();
  } else if (warp == NCW + 1) {
#ifndef NO_HELPER
    helper(p, S, lane);
#endif
  } else {
    // epilogue constants (consumer warps only; the named barriers in build_pairs order them)
    if (tid < NEXP) { S.gs1[tid] = p.gs1[tid]; S.gs2[tid] = p.gs2[tid]; }
    for (int i = tid; i < HD / 4; i += NCW * 32)
      reinterpret_cast<float4*>(S.postw)[i] = __ldg(reinterpret_cast<const float4*>(p.postw) + i);
    build_pairs(S, p, warp, lane);
    consumer(p, S, descs, ring, part, bars_s, warp, lane);
    if (lane == 0) TRACE(40 + warp);
    combine(p, S, warp, lane);
  }
  __syncthreads();
  if (tid == 0) {
    TRACE(50);
    __threadfence();
    if (atomicAdd(p.ctrl + C_EXIT, 1) == (int)gridDim.x - 1) {
      // every CTA is past its last use of the counters: clear them for the next call
      p.ctrl[C_QUEUE] = 0;
      for (int e = 0; e < NEXP; e++) { p.ctrl[C_CNT1 + e] = 0; p.ctrl[C_CNT2 + e] = 0; }
      p.ctrl[C_EXIT] = 0;
    }
    TRACE(52);
  }
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor ss, torch::Tensor out, torch::Tensor ctrl, int64_t grid) {
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = (int)local_start;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.zbuf = reinterpret_cast<__nv_bfloat16*>(zbuf.data_ptr());
  p.ss = ss.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ctrl = ctrl.data_ptr<int>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    init = true;
  }
  moe_kernel<<<(int)grid, NTHREADS, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
}
"""

CPP_SRC = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor ss, torch::Tensor out, torch::Tensor ctrl, int64_t grid);
"""

_ext = None


TRACE = False
EXTRA_FLAGS = []
BASE_FLAGS = ["-DRELAXED_ARRIVE", "-DNO_PTRACE"]


def _module():
    global _ext
    if _ext is None:
        flags = ["-O3", "-arch=sm_90a", "--use_fast_math", "-lineinfo"] + (["-DMOE_TRACE"] if TRACE else []) + BASE_FLAGS + EXTRA_FLAGS
        _ext = load_inline("muse_moe_v13" + ("_trace" if TRACE else "") + "".join(f.replace("-D", "_") for f in EXTRA_FLAGS), cpp_sources=CPP_SRC + (TRACE_CPP if TRACE else ""),
                           cuda_sources=CUDA_SRC + (TRACE_CU if TRACE else ""),
                           functions=["moe_forward"] + (["get_trace"] if TRACE else []),
                           extra_cuda_cflags=flags, verbose=False)
    return _ext


TRACE_CPP = """
torch::Tensor get_trace();
"""
TRACE_CU = r"""
torch::Tensor get_trace() {
  auto t = torch::empty({132 * 128}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_trace, sizeof(unsigned long long) * 132 * 128, 0, cudaMemcpyDeviceToDevice);
  return t;
}
"""


LOCAL = 32
MAX_M = 1024


def _e5m3(sf_abs):
    """|E4M3| scales -> E5M3 bytes of sf * 2^7 (bias 15), exact; 0 -> 0."""
    v = sf_abs * 128.0
    exp = torch.floor(torch.log2(v.clamp(min=1e-30)))
    mant = torch.round((v / torch.exp2(exp) - 1.0) * 8.0)
    carry = mant >= 8
    exp = torch.where(carry, exp + 1, exp)
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    byte = ((exp + 15).clamp(0, 31).to(torch.int32) << 3) | mant.to(torch.int32)
    byte = torch.where(v > 0, byte, torch.zeros_like(byte))
    dec = torch.exp2(((byte >> 3) - 15).float()) * (1 + (byte & 7).float() / 8) / 128.0
    ok = torch.where(v > 0, dec == sf_abs, torch.ones_like(v, dtype=torch.bool))
    assert bool(ok.all()), "scale re-encoding is not exact"
    return byte


def _place(cv, m, e0, e1, s):
    return ((cv & 1) << m) | (((cv >> 1) & 1) << e0) | (((cv >> 2) & 1) << e1) | (((cv >> 3) & 1) << s)


def _repack(w, sf, rows):
    """One expert's matrix: w uint8 [R, K/2], sf e4m3 [R, K/16], rows [n_mt, 16] (row of each m-tile row)
    -> uint8 [n_mt, 16 granules, 2304]: per 256-wide K granule, 2 KB of codes [chunk 4][lane 32][16 B] and
    256 B of scales [lane 32][chunk 4][rows g, g + 8]."""
    dev = w.device
    R = w.shape[0]
    K = w.shape[1] * 2
    assert K == 4096
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, K).to(torch.int64)
    sfv = sf.float()
    codes = torch.where((sfv < 0).repeat_interleave(16, dim=1), codes ^ 8, codes)
    codes = torch.where((sfv == 0).repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
    sbytes = _e5m3(sfv.abs()).to(torch.int64)
    n_mt = rows.shape[0]
    lane = torch.arange(32, device=dev)
    g, c = lane // 4, lane % 4
    q = torch.arange(16, device=dev).view(16, 1, 1, 1)
    j = torch.arange(4, device=dev).view(1, 4, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 1, 4)
    k0 = (256 * q + 64 * j + 16 * c.view(1, 1, 32, 1) + 4 * s).view(1, 16, 4, 32, 4)
    rg = rows[:, g].view(n_mt, 1, 1, 32, 1)
    rh = rows[:, g + 8].view(n_mt, 1, 1, 32, 1)
    word = (_place(codes[rg, k0], 6, 7, 8, 15) | _place(codes[rg, k0 + 1], 22, 23, 24, 31)
            | _place(codes[rh, k0], 3, 4, 5, 12) | _place(codes[rh, k0 + 1], 19, 20, 21, 28)
            | _place(codes[rg, k0 + 2], 0, 1, 2, 9) | _place(codes[rg, k0 + 3], 16, 17, 18, 25)
            | _place(codes[rh, k0 + 2], 13, 10, 11, 14) | _place(codes[rh, k0 + 3], 29, 26, 27, 30))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)  # [n_mt, 16q, 4j, 32, 4]
    code_bytes = word.contiguous().view(torch.uint8).view(n_mt, 16, 2048)
    h = torch.arange(2, device=dev)
    srow = rows[:, (g.view(32, 1) + 8 * h.view(1, 2))].view(n_mt, 1, 32, 1, 2)
    blk = (16 * torch.arange(16, device=dev).view(16, 1, 1, 1) + 4 * torch.arange(4, device=dev).view(1, 1, 4, 1)
           + c.view(1, 32, 1, 1)).view(1, 16, 32, 4, 1)
    scale_bytes = sbytes[srow, blk].to(torch.uint8).view(n_mt, 16, 256)
    return torch.cat([code_bytes, scale_bytes], dim=-1).contiguous()


def prepare(weights: Weights):
    device = weights["w13"].device
    I = weights["w13"].shape[1] // 2
    assert I == 4096 and weights["w2"].shape[1] == 4096
    ar8 = torch.arange(8, device=device)
    mt1 = torch.arange(512, device=device).view(512, 1)
    rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)            # [512, 16]: 8 gate + 8 up rows
    rows2 = 16 * torch.arange(256, device=device).view(256, 1) + torch.arange(16, device=device)  # [256, 16]
    w1 = torch.empty((LOCAL, 512, 16, 2304), dtype=torch.uint8, device=device)
    w2 = torch.empty((LOCAL, 256, 16, 2304), dtype=torch.uint8, device=device)
    for e in range(LOCAL):
        w1[e] = _repack(weights["w13"][e], weights["w13_sf"][e], rows13)
        w2[e] = _repack(weights["w2"][e], weights["w2_sf"][e], rows2)
    state = {
        "w1": w1,
        "w2": w2,
        "gs1": (weights["w13_gs"][:LOCAL].float() * 128.0).contiguous(),
        "gs2": (weights["w2_gs"][:LOCAL].float() * 128.0).contiguous(),
        "postw": (1.0 + weights["post_norm_w"].float()).contiguous(),
        # 0xFFFF everywhere: rows not yet written in a call (the kernel restores this after each call)
        "inter": torch.full((MAX_M * 8, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "zbuf": torch.full((MAX_M * 8, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "ss": torch.zeros((1,), dtype=torch.float32, device=device),
        "ctrl": torch.zeros((128,), dtype=torch.int32, device=device),
        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
    }
    _module()
    torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    assert cfg["local_count"] == LOCAL
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert M <= MAX_M
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    _module().moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                          state["w1"], state["w2"], state["gs1"], state["gs2"], state["postw"], state["inter"],
                          state["zbuf"], state["ss"], out, state["ctrl"], state["grid"])
    return out
