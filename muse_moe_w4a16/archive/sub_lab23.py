# okc: problem=muse_moe_w4a16
"""Routed experts (NVFP4 weights, BF16 activations) in one persistent CUDA kernel (v15: + wgmma path).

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
#include <cuda.h>
#include <cudaTypedefs.h>

namespace {

constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
constexpr int NCW = 8;                       // consumer warps (two warpgroups)
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_HELP = NCW + 3;
constexpr int NTHREADS = (NCW + 4) * 32;     // + producer, reducer, loader and helper warps
constexpr int NPART = 4;                     // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;                   // 16 rows x 128 K: 1024 B codes + 128 B scales
constexpr int STAGE = 32 * GRAN;             // A unit: one m-tile x full K (36 KB)
constexpr int WMT = 16;                      // m-tiles per W unit (two per consumer warp)
// setmaxnreg split of the launch allocation (384 threads x 168): support warpgroup 56, consumer warpgroups 224
constexpr int REG_LAUNCH = 168, REG_SUPPORT = 56, REG_CONSUMER = 224;
static_assert(NCW * 32 * REG_CONSUMER + 4 * 32 * REG_SUPPORT <= ((NCW + 4) * 32) * REG_LAUNCH, "register pool");
// W stage: 16 m-tiles x one granule (128 K) of weights (one 3-D tensor-map copy), then the token tile (NV x 128 bf16)
__host__ __device__ constexpr int wkg(int nv) { return 1; }
__host__ __device__ constexpr int wstages(int nv) { return 32 / wkg(nv); }
__host__ __device__ constexpr int wst(int nv) { return WMT * wkg(nv) * GRAN; }
constexpr int WMAXN = 64;                    // tokens per W pass
#ifdef DBG_NOW
constexpr int WMIN = 100000;
#else
constexpr int WMIN = 9;                      // experts with at least this many tokens take the W path
#endif
constexpr int NSLOT = 4;
constexpr int MAXM = 1024;
constexpr int MAXPAIRS = MAXM * TOPK;
constexpr int NMT1 = 512, NMT2 = 256;        // m-tiles per expert: W13 (8 gate + 8 up rows each), W2
constexpr int CA = 8;                        // schedule cost of an A unit
#ifndef DQ_PER_CTA
#define DQ_PER_CTA 4                         // dynamic pool: A units per CTA (at most a quarter of the phase's)
#endif
#ifndef DQ_GRAB
#define DQ_GRAB 2                            // pool units claimed per atomic
#endif
constexpr unsigned FULL = 0xffffffffu;

// control words in global memory (zero between calls)
constexpr int C_EXIT = 1, C_XPREP = 2, C_DQ = 4, C_CNT1 = 64, C_CNT2 = 96;  // C_DQ + ph: pool claims  // cnt1/cnt2: finished m-tiles per expert

#ifndef SS_NS
#define SS_NS 700
#endif
#ifndef DF_MAXE
#define DF_MAXE 4
#endif
#ifndef WC16
#define WC16 156
#define WC32 172
#define WC48 195
#define WC64 218
#endif
__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (16 m-tiles x full K) by token variant
  return nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64;
}

struct Desc {
  int kind;   // 0 stop, 1 A-W13, 2 A-W2, 3 W-W13, 4 W-W2 (in partial buffers: 3/4 = W unit done markers)
  int e, mt, col0, ncols, stage, nv;
  int boff;   // W: byte offset of the pass's packed token tiles (xp / ip)
};

struct Sched {
  int cnt[NEXP];
  int off[NEXP + 1];
  int order[NEXP];
  int nche[NEXP];            // passes per expert (by expert id): completion targets are NMT * nche
  int n_active, nwe;         // active experts; the W experts are order[0, nwe)
  int wp[NEXP], wnv[NEXP], wc[NEXP];  // per W expert (order index): passes, token variant, unit cost
  int wb[2][NEXP + 1];       // W unit prefix per phase
  int wqoff[NEXP];           // per W expert: byte offset of its first pass in xp / ip
  int xpre[NEXP + 1];        // per W expert: prefix of (token, 64-K chunk) packing items
  int nW[2], nA[2];          // W / A units per phase
  int dp[2];                 // per phase: the last dp A units are a dynamic pool (claimed at the phase's end)
  int nwb[2], a0[2], a1[2];  // this CTA: W items per phase, A unit range per phase
  int a2[2], a3[2];          // ... second A range (phases without W units: the second expert group)
  int w13_ack;               // W13 completion markers processed by the reducer
  int rready[2];             // the A range of phase ph is set (cta_range by the reducer warp)
  int early, early_e, early_mt;  // slot 0's weights already requested inside build_order (A-only phase 0)
  int rr;                    // Params::rr
  int wtr;                   // trace: first W unit traced
  int first;                 // phase 0's first A unit was issued by thread 0 right after the routing
  int cdiff[136];            // cta_range scratch: W cost difference array over CTAs
  int wcnt[NCW][NEXP];
  int wpos[NCW][NEXP];
  float cred[2][NCW][TOPK];  // combine: per-warp partial sums of squares, per local slot
  float ctopw[8 * TOPK];     // combine: routing weights of this CTA's first 8 tokens (t = b, b + G, ...)
  Desc pdesc[NPART];         // descriptor of the item in each partial-sum buffer (consumers -> reducer)
  float gs1[NEXP], gs2[NEXP];  // global scales (x 2^7)
  alignas(16) float postw[HD];  // 1 + post_norm_w
  int ready1[NEXP];          // cnt1 / cnt2 of the expert reached its total (set by the first warp that saw it)
  int ready2[NEXP];
  unsigned short pairs[MAXPAIRS];
  unsigned char eid[MAXPAIRS];  // local expert of every (token, slot), NEXP if not local
};

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;             // partial sums [NPART][NCW][32 lanes] float4
constexpr int BAR_OFF = PART_OFF + NPART * NCW * 32 * 16;
constexpr int NBARS = 4 * NSLOT + 2 * NPART;                   // full, empty, desc, bfull per slot; part full/empty
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);
static_assert(SMEM_BYTES <= 232448, "shared memory");
static_assert(wst(32) + 32 * 256 * wkg(32) <= STAGE && wst(64) + 64 * 256 * wkg(64) <= STAGE, "W stage");

struct Params {
  const __nv_bfloat16* x;
  uint8_t* xp;               // packed token tiles of the W passes (W13 B operand), written at kernel start
  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues
  const int* ids;
  const float* topw;
  int M, local_start;
  int rr;                    // round-robin A units when a phase has no W units
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;
  __nv_bfloat16* zbuf;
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
#define TRACEV(slot, v) do { g_trace[blockIdx.x * 128 + (slot)] = (unsigned long long)(v); } while (0)
#else
#define TRACE(slot) do {} while (0)
#define TRACEV(slot, v) do {} while (0)
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
// relaxed arrive without a fence: every handoff through these barriers is shared-memory data (or a release of
// shared-memory reads); global-memory handoffs use their own release/acquire or sentinel checks
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
// arrive from lane 0 only, as a predicated instruction (no divergent branch inside wgmma pipelines)
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(lane)
      : "memory");
}
// arrive from lane 0 when pred holds (no branch: safe inside wgmma pipelines)
__device__ __forceinline__ void mbar_arrive_pred(uint32_t bar, int lane, bool pred) {
  asm volatile(
      "{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
      "@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(lane), "r"((int)pred)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive_release(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
#ifdef DBG_WATCHDOG
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity);
__device__ __noinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  long long t0 = clock64();
  while (!mbar_try(bar, parity)) {
    if (clock64() - t0 > 4000000000ll) {
      printf("WATCHDOG cta %d warp %d lane %d bar %u parity %u\n", blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, bar, parity);
      asm volatile("trap;");
    }
  }
}
#else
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
#endif
// support warps (producer, loader, reducer): wait with a suspend-time hint so a waiting thread sleeps until the phase
// completes instead of re-polling and taking issue slots from the consumer warps on its SM sub-partition
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
#ifdef MOE_SUSP
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAITS_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "@!p bra WAITS_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity), "n"(1000000)
      : "memory");
#else
  mbar_wait(bar, parity);
#endif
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
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// wait until a completion counter (a hint: data is verified separately) reaches target
__device__ __forceinline__ void wait_count(const int* p, int target) {
  int ns = 128;
#ifdef DBG_WATCHDOG
  long long t0 = clock64();
#endif
  while (ld_relaxed(p) < target) {
    __nanosleep(ns);
    ns = min(ns * 2, 1024);
#ifdef DBG_WATCHDOG
    if (clock64() - t0 > 4000000000ll) {
      printf("WATCHDOG count cta %d warp %d ctr %d have %d target %d\n", blockIdx.x, threadIdx.x >> 5, (int)(p - (const int*)0), ld_relaxed(p), target);
      asm volatile("trap;");
    }
#endif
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
// weights are read once per call: stream them through L2 with evict-first so activations, packed token tiles and
// intermediates stay resident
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
__device__ __forceinline__ void tma_load3_ef(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar,
                                             uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], "
      "[%5], %6;" ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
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
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory");
}
// wgmma m64nNk16, f32 += bf16 (A: 4 registers per thread, rows 16 * (warp % 4) + ...) x bf16 (B: shared memory)
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc);
}
// B tile descriptor: K-major, no swizzle, core matrices of 8 tokens x 16 B; LBO (K halves) 128 B, SBO (8-token groups) 256 B
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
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

// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled. 8 integer ops: the codes of a1 /
// a2 sit at the bf16 positions rotated by 10 / 13, and a3's (bits 0-4, 16-20 minus 2, 18) reach theirs by one
// multiply: (q & 0x001B001B) * (2^2 + 2^7 + 2^12) adds three disjoint shifted copies (no carries), masked to place.
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}

// largest o < n with wb[o] <= i
__device__ __forceinline__ int wfind(const int* wb, int n, int i) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (wb[mid] <= i) lo = mid; else hi = mid - 1;
  }
  return lo;
}

// This CTA's work in phase ph: W units i = r G + (r even ? b : G - 1 - b) (snake over CTAs, counted in
// build_order), then a contiguous range of A units sized so that every CTA's cost is about the same. The W cost of
// every CTA comes from a difference array: in each snake row, each W expert's units cover one range of CTAs.
// Run by the reducer warp at kernel start (off the critical path); published through S.rready[ph].
__device__ __forceinline__ void cta_range_body(Sched& S, int ph, int lane) {
  // compact code (no unrolled loops, two divisions): it runs cold at kernel start, ahead of the first weights
  const int G = gridDim.x, b = blockIdx.x;
  const int nA = S.nA[ph] - S.dp[ph], nwe = S.nwe;
  const int* wb = S.wb[ph];
#pragma unroll 1
  for (int i = lane; i <= G; i += 32) S.cdiff[i] = 0;
  __syncwarp();
  int tw = 0;
  if (lane < nwe) {  // one W expert per lane (nwe <= NEXP = 32)
    const int u0 = wb[lane], u1 = wb[lane + 1], c = S.wc[lane];
    tw = (u1 - u0) * c;
    int r = 0, rG = 0;
#pragma unroll 1
    while (rG + G <= u0) { rG += G; r++; }
#pragma unroll 1
    for (; rG < u1; rG += G, r++) {
      int lo = max(u0, rG) - rG, hi = min(u1, rG + G) - 1 - rG;
      if (r & 1) { const int t = G - 1 - hi; hi = G - 1 - lo; lo = t; }
      atomicAdd(&S.cdiff[lo], c);
      atomicAdd(&S.cdiff[hi + 1], -c);
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) tw += __shfl_xor_sync(FULL, tw, d);
  __syncwarp();
  const int tau = (nA * CA + tw + G - 1) / G;
  const int K = (G + 31) >> 5;
  const int b0 = lane * K, b1 = min(G, b0 + K);
  int dsum = 0;
#pragma unroll 1
  for (int bb = b0; bb < b1; bb++) dsum += S.cdiff[bb];
  int incl = dsum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  int C = incl - dsum;
  int capsum = 0, pre_b = 0, cap_b = 0;
#pragma unroll 1
  for (int bb = b0; bb < b1; bb++) {
    C += S.cdiff[bb];
    const int cap = max(0, tau - C);
    if (bb == b) { pre_b = capsum; cap_b = cap; }
    capsum += cap;
  }
  incl = capsum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  const int total = __shfl_sync(FULL, incl, 31);
  const int owner = b / K;
  const int pre = __shfl_sync(FULL, incl - capsum + pre_b, owner);
  const int cap = __shfl_sync(FULL, cap_b, owner);
  // same float expression in every CTA: neighbours agree on their shared boundary
  const float f = total > 0 ? (float)nA / (float)total : 0.f;
  const int a0 = min(nA, __float2int_rd((float)pre * f + 0.5f));
  const int a1 = min(nA, __float2int_rd((float)(pre + cap) * f + 0.5f));
  if (lane == 0) {
    S.a0[ph] = a0;
    S.a1[ph] = a1;
    S.a2[ph] = 0;
    S.a3[ph] = 0;
    st_release_cta(&S.rready[ph], 1);
  }
  __syncwarp();
}

__device__ __noinline__ void cta_range(Sched& S, int ph, int lane) { cta_range_body(S, ph, lane); }

// warp 0: expert order (heaviest first), pair-list offsets, W/A classification and this CTA's schedule
__device__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s) {
  const int n = S.cnt[lane];
  const int key = (n << 5) | (31 - lane);
  int rank = 0;
#pragma unroll 8
  for (int k = 0; k < 32; k++) rank += __shfl_sync(FULL, key, k) > key;
  const int n_active = __popc(__ballot_sync(FULL, n > 0));
  if (n > 0) S.order[rank] = lane;
#ifndef MOE_NOEARLY
  // A-only phase 0 (no expert with WMIN+ tokens): this CTA's first A unit is known now (the two-group split below);
  // start its weights before the rest of the schedule (cold code) is built.
  if (!__any_sync(FULL, n >= WMIN) && !S.rr) {
    __syncwarp();
    if (lane == 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int nAll = n_active * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_active + 1) / 2 * NMT1;
      const bool two = n_active >= 2 && P < nA;
      const int a0 = two ? b * P / G : b * nA / G, a1 = two ? (b + 1) * P / G : (b + 1) * nA / G;
      if (a1 > a0) {
        const int e = S.order[a0 / NMT1], mt = a0 % NMT1;
        mbar_expect_tx(bars_s, STAGE);
        tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * STAGE, STAGE, bars_s, l2_evict_first());
        S.early = 1;
        S.early_e = e;
        S.early_mt = mt;
      }
    }
  }
#endif
  int incl = n;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  S.off[lane] = incl - n;
  if (lane == 31) S.off[NEXP] = incl;
  S.ready1[lane] = 0;
  S.ready2[lane] = 0;
  S.nche[lane] = 1;
  __syncwarp();
  const int ne = lane < n_active ? S.cnt[S.order[lane]] : 0;
  const bool isw = ne >= WMIN;
  const int nwe = __popc(__ballot_sync(FULL, isw));  // a prefix of the order
  int P = 0, nv = 0, cw = 0;
  if (isw) {
    P = (ne + WMAXN - 1) / WMAXN;
    nv = ((ne + P - 1) / P + 15) / 16 * 16;  // wgmma variants: N = 16, 32, 48, 64
    cw = wcost(nv);
    S.nche[S.order[lane]] = P;
  }
  S.wp[lane] = P;
  S.wnv[lane] = nv;
  S.wc[lane] = cw;
  {
    const int bytes = P * nv * 8192, items = isw ? ne * 64 : 0;
    int ib = bytes, ii = items;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int tb = __shfl_up_sync(FULL, ib, d), ti = __shfl_up_sync(FULL, ii, d);
      if (lane >= d) { ib += tb; ii += ti; }
    }
    S.wqoff[lane] = ib - bytes;
    S.xpre[lane] = ii - items;
    if (lane == 31) S.xpre[NEXP] = ii;
  }
  const int u0 = (NMT1 / WMT) * P, u1 = (NMT2 / WMT) * P;
  int i0 = u0, i1 = u1, c0 = u0 * cw, c1 = u1 * cw;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t0 = __shfl_up_sync(FULL, i0, d), t1 = __shfl_up_sync(FULL, i1, d);
    if (lane >= d) { i0 += t0; i1 += t1; }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    c0 += __shfl_xor_sync(FULL, c0, d);
    c1 += __shfl_xor_sync(FULL, c1, d);
  }
  S.wb[0][lane] = i0 - u0;
  S.wb[1][lane] = i1 - u1;
  if (lane == 31) {
    S.wb[0][NEXP] = i0;
    S.wb[1][NEXP] = i1;
    S.nW[0] = i0;
    S.nW[1] = i1;
    S.nA[0] = (n_active - nwe) * NMT1;
    S.nA[1] = (n_active - nwe) * NMT2;
    S.n_active = n_active;
#ifdef MOE_DF
    // few experts and no W units: round-robin order, and phase-1 units start as soon as their expert's W13 is done
    if (i0 == 0 && i1 == 0 && n_active <= DF_MAXE) S.rr = 1;
#endif
    S.nwe = nwe;
    S.w13_ack = 0;
  }
  __syncwarp();
  if (lane < 2) {  // per phase: W rows of this CTA; with no W units the A range is a plain contiguous split
    const int ph = lane, G = gridDim.x, b = blockIdx.x;
    const int nW = S.nW[ph], nAll = S.nA[ph];  // totals (written by lane 31 before the syncwarp)
    const int D = min(nAll / 4, DQ_PER_CTA * G);
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;
    int nwb = 0;
    for (int r = 0; r * G < nW; r++)
      if (r * G + ((r & 1) ? G - 1 - b : b) < nW) nwb = r + 1;
    S.nwb[ph] = nwb;
    if (nW == 0) {
      S.a2[ph] = S.a3[ph] = 0;
      const int NMT = ph == 0 ? NMT1 : NMT2;
      const int P = (n_active - nwe + 1) / 2 * NMT;  // the first half of the A experts (they are A experts here)
      if (S.rr) {  // round robin over the A units (expert-major): each CTA takes a share of every expert in turn
        S.a0[ph] = 0;
        S.a1[ph] = (nA - b + G - 1) / G;
      } else if (n_active - nwe >= 2 && P < nA) {
        // two expert groups, each split over all CTAs, the first group's share first: phase 1 starts on experts
        // whose W13 units were all done by mid phase 0 instead of waiting at the phase boundary
        S.a0[ph] = b * P / G;
        S.a1[ph] = (b + 1) * P / G;
        S.a2[ph] = P + b * (nA - P) / G;
        S.a3[ph] = P + (b + 1) * (nA - P) / G;
      } else {
        S.a0[ph] = b * nA / G;
        S.a1[ph] = (b + 1) * nA / G;
      }
      S.rready[ph] = 1;
    } else {
      S.rready[ph] = 0;
    }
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
    const int e = i < end ? S.eid[i] : NEXP;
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
    const int e = i < end ? S.eid[i] : NEXP;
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

__device__ __forceinline__ int ld_acquire_cta_c(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
// A items of phase ph exist? (waits for the range only when this CTA has no W items left to start with)
__device__ __forceinline__ int n_items(const Sched& S, int ph) {
  while (!ld_acquire_cta_c(&S.rready[ph])) __nanosleep(32);
  return S.nwb[ph] + S.a1[ph] - S.a0[ph] + S.a3[ph] - S.a2[ph];
}

// item k of phase ph of this CTA: its A units first (contiguous range, or round robin without W units), then its
// W units (snake rows). A-first keeps W2 units last (their W13 units finish meanwhile) and gives the token packing
// time to finish before any W13 unit needs it.
__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {
  const int G = gridDim.x, b = blockIdx.x;
  d.stage = 0;
  d.boff = 0;
  const int n1 = S.a1[ph] - S.a0[ph], na = n1 + S.a3[ph] - S.a2[ph];  // callers went through n_items (range ready)
  if (k >= na) {
    const int kw = k - na;
    const int i = kw * G + ((kw & 1) ? G - 1 - b : b);
    const int* wb = S.wb[ph];
    const int o = wfind(wb, S.nwe, i);
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o];
    const int U = ph == 0 ? NMT1 / WMT : NMT2 / WMT;
    const int r = i - wb[o], ps = r / U, rb = r - ps * U;
    d.kind = 3 + ph;
    d.e = e;
    d.mt = WMT * rb;
    d.col0 = ps * cnt / P;
    d.ncols = (ps + 1) * cnt / P - d.col0;
    d.nv = S.wnv[o];
    d.boff = S.wqoff[o] + ps * d.nv * 8192;
  } else {
    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
    const int NMT = ph == 0 ? NMT1 : NMT2;
    const int oa = j / NMT;
    const int e = S.order[S.nwe + oa];
    d.kind = 1 + ph;
    d.e = e;
    d.mt = j - oa * NMT;
    d.col0 = 0;
    d.ncols = S.cnt[e];
    d.nv = 0;
  }
}

// A unit j of phase ph (unit order: experts heaviest first, m-tiles within)
__device__ __forceinline__ void a_item(const Sched& S, int ph, int j, Desc& d) {
  const int NMT = ph == 0 ? NMT1 : NMT2;
  const int oa = j / NMT;
  const int e = S.order[S.nwe + oa];
  d.kind = 1 + ph;
  d.e = e;
  d.mt = j - oa * NMT;
  d.col0 = 0;
  d.ncols = S.cnt[e];
  d.nv = 0;
  d.stage = 0;
  d.boff = 0;
}

__device__ void producer(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s, const CUtensorMap* tm1,
                         const CUtensorMap* tm2) {
  int n = 0;
  const uint64_t pol = l2_evict_first();
#ifdef MOE_SS1
  // slot 0's weights (thread 0, right after the routing) go to DRAM ahead of the other slots' (4 x 132 x 36 KB burst)
  if (S.first) __nanosleep(SS_NS);
#endif
  auto emit = [&](Desc d, int ph) {
    const bool w = d.kind >= 3;
#ifdef DBG_L2SRC
    const uint8_t* base = (ph == 0 ? p.w1 : p.w2) + (size_t)(d.mt % 32) * STAGE;
#else
    const uint8_t* base = ph == 0 ? p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE : p.w2 + ((size_t)d.e * NMT2 + d.mt) * STAGE;
#endif
    const int kg = w ? wkg(d.nv) : 1;
    for (int st = 0; st < (w ? wstages(d.nv) : 1); st++, n++) {
      const int slot = n % NSLOT;
      const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
                     descb = bars_s + (2 * NSLOT + slot) * 8;
      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);
      d.stage = st;
      descs[slot] = d;
      mbar_arrive(descb);
      const uint32_t dst = ring_s + slot * STAGE;
      if (!w) {
        mbar_expect_tx(full, STAGE);
        tma_load_ef(dst, base, STAGE, full, pol);
#ifdef MOE_SS
        // every SM's first stage goes to DRAM ahead of the rest of the start-up burst (4 slots x 132 SMs)
        if (n == 0) __nanosleep(SS_NS);
#endif
#ifdef MOE_TRACE
        if (n == 0) TRACE(110);
#endif
      } else {
        mbar_expect_tx(full, WMT * GRAN);  // the token tile: the loader warp's own arrival and bytes
        // 16 m-tiles x granule st: one box of the [m-tile row][granule][1152 B] view of the expert bank
        tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
      }
    }
  };
#ifdef MOE_DF
  if (S.rr && S.nW[0] == 0 && S.nW[1] == 0) {
    const int n0 = n_items(S, 0), n1 = n_items(S, 1);
    int k1 = 0;
    auto emit_ready1 = [&]() {  // this CTA's next phase-1 units, as long as their expert's W13 units are all done
      while (k1 < n1) {
        Desc d;
        get_item(S, 1, k1, d);
        if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) break;
        emit(d, 1);
        k1++;
      }
    };
    for (int k = 0; k < n0; k++) {
      emit_ready1();
      Desc d;
      get_item(S, 0, k, d);
      emit(d, 0);
    }
    {
      const int D = S.dp[0], j0 = S.nA[0] - D;
      while (D > 0) {
        emit_ready1();
        const int u = atomicAdd(p.ctrl + C_DQ, DQ_GRAB);
        if (u >= D) break;
        for (int q = u; q < min(u + DQ_GRAB, D); q++) {
          Desc d;
          a_item(S, 0, j0 + q, d);
          emit(d, 0);
        }
      }
    }
    for (; k1 < n1; k1++) {
      Desc d;
      get_item(S, 1, k1, d);
      emit(d, 1);
    }
    {
      const int D = S.dp[1], j0 = S.nA[1] - D;
      while (D > 0) {
        const int u = atomicAdd(p.ctrl + C_DQ + 1, DQ_GRAB);
        if (u >= D) break;
        for (int q = u; q < min(u + DQ_GRAB, D); q++) {
          Desc d;
          a_item(S, 1, j0 + q, d);
          emit(d, 1);
        }
      }
    }
  } else
#endif
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    const int k0 = ph == 0 ? S.first : 0;
    n += k0;
    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }
    // the phase's dynamic pool: claim DQ_GRAB A units at a time until it is empty
    const int D = S.dp[ph], j0 = S.nA[ph] - D;
    while (D > 0) {
      const int u = atomicAdd(p.ctrl + C_DQ + ph, DQ_GRAB);
      if (u >= D) break;
      for (int q = u; q < min(u + DQ_GRAB, D); q++) {
        Desc d;
        a_item(S, ph, j0 + q, d);
        emit(d, ph);
      }
    }
  }
  const int slot = n % NSLOT;
  mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
  descs[slot].kind = 0;
  mbar_arrive_release(bars_s + (2 * NSLOT + slot) * 8);
  mbar_arrive_release(bars_s + slot * 8);  // consumers read descriptors after the full barrier
}

// Loader warp (lane 0): the token tile of every W stage, one TMA from the packed tiles (xp: written by every CTA
// at kernel start; ip: written by the W13 epilogues), into the stage's slot after its weights, on the same barrier.
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

__device__ void loader(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  bool xready = false;
  int key_prev = -1;
  for (int n = 0;; n++) {
    const int slot = n % NSLOT;
    mbar_wait_s(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // the producer's descriptor (slot is free)
    const Desc d = descs[slot];
    if (d.kind == 0) {
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      break;
    }
    if (d.kind < 3) {  // A stage: the full barrier still takes this warp's arrival (2 per phase)
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows for the consumer warps (8 x 512-wide slices)
        key_prev = key;
        const int t = lane >> 2;
#ifdef MOE_FR
        if (t < d.ncols && d.kind == 1) {  // W2 rows may still be in flight: do not cache stale lines in L1
#else
        if (t < d.ncols && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
          const int pair = S.pairs[S.off[d.e] + d.col0 + t];
          const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                                       : p.inter + (size_t)pair * HD);
#pragma unroll
          for (int q = 0; q < 16; q++) prefetch_l1(row + ((lane & 3) * 16 + q) * 128);
        }
      }
      continue;
    }
    if (d.stage == 0 && lane == 0) {
      // ready: all packing done (W13) or the expert's W13 units complete (W2); acquire, then order for the async proxy
      const bool w13 = d.kind == 3;
      if (!w13 || !xready) {
        const int* ctr = w13 ? p.ctrl + C_XPREP : p.ctrl + C_CNT1 + d.e;
        const int target = w13 ? (int)gridDim.x : NMT1 * S.nche[d.e];
        int ns = 64;
        while (ld_acquire(ctr) < target) {
          __nanosleep(ns);
          ns = min(ns * 2, 512);
        }
        fence_proxy_async_global();
        if (w13) xready = true;
      }
    }
    if (lane == 0) {
      const uint32_t bytes = d.nv * 256 * wkg(d.nv);
#ifdef DBG_NOB  // timing experiment: no token-tile traffic (wrong results)
      mbar_arrive_release(bars_s + slot * 8);
#else
      mbar_expect_tx(bars_s + slot * 8, bytes);
      tma_load(ring_s + slot * STAGE + wst(d.nv), (d.kind == 3 ? p.xp : p.ip) + d.boff + (size_t)d.stage * bytes,
               bytes, bars_s + slot * 8);
#endif
    }
    __syncwarp();
  }
}

// Consumer warps at kernel start: pack the tokens of every W pass into wgmma core-matrix tiles (xp), all CTAs together.
// Item = (token, 64-K chunk): 128 B of x -> 8 rows of 16 B (k-steps 4 jj + s, halves h) of stage tile jj / 2.
// the helper warp's share of the W13 token tiles (one 64-K piece of one token row per lane and step)
__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
    const int i = base + lane;
    if (i >= total) continue;
    const int o = wfind(S.xpre, S.nwe, i);
    const int r = i - S.xpre[o];
    const int t = r >> 6, j = r & 63;
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o], NV = S.wnv[o];
    int ps = 0;
    while ((ps + 1) * cnt / P <= t) ps++;
    const int nn = t - ps * cnt / P;
    const int pair = S.pairs[S.off[e] + t];
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(pair >> 3) * HD + j * 64);
    uint4 L[8];
#pragma unroll
    for (int q = 0; q < 8; q++) L[q] = __ldg(src + q);
    const int kg = wkg(NV), jj = j % (2 * kg);
    uint8_t* dst = p.xp + S.wqoff[o] + (size_t)ps * NV * 8192 + (j / (2 * kg)) * NV * 256 * kg + (nn >> 3) * 256 + (nn & 7) * 16;
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int w = 2 * (s & 1) + h;
        uint4 v;
        v.x = sel4(L[s >> 1], w);
        v.y = sel4(L[2 + (s >> 1)], w);
        v.z = sel4(L[4 + (s >> 1)], w);
        v.w = sel4(L[6 + (s >> 1)], w);
        *reinterpret_cast<uint4*>(dst + (4 * jj + s) * (NV / 8) * 256 + h * 128) = v;
      }
  }
}

// Helper warp: lane e polls expert e's completion counters (hints) and raises the CTA's ready flags.
__device__ void helper(const Params& p, Sched& S, int lane) {
  if (S.nwe > 0) {  // pack this CTA's share of the W13 token tiles off the consumers' path (they start A units)
    asm volatile("bar.sync 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the consumers' pair lists are built
    prepack_x(p, S, lane);
    __syncwarp();
    if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + C_XPREP) : "memory");
  }
  const bool active = S.cnt[lane] > 0;
  const int t1 = NMT1 * S.nche[lane], t2 = NMT2 * S.nche[lane];
  bool done1 = !active, done2 = !active;
  for (;;) {
    if (!done1 && ld_relaxed(p.ctrl + C_CNT1 + lane) >= t1) {
      *reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
      done1 = true;
    }
    if (!done2 && ld_relaxed(p.ctrl + C_CNT2 + lane) >= t2) {
      *reinterpret_cast<volatile int*>(&S.ready2[lane]) = 1;
      done2 = true;
    }
    if (__all_sync(FULL, done1 && done2)) break;
#ifdef MOE_FR
    __nanosleep(64);
#else
    __nanosleep(200);
#endif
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
    // the expert's W13 count, polled in L2 by one lane (the helper's flag adds a poll period and a hop)
    if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) {
      if (lane == 0) {
        const int target = NMT1 * S.nche[d.e];
        int ns = 32;
        while (ld_relaxed(p.ctrl + C_CNT1 + d.e) < target) {
          __nanosleep(ns);
          ns = min(ns * 2, 256);
        }
      }
      __syncwarp();
    }
    int ns = 64;
#ifdef MOE_FR
    int tries = 0;
#endif
    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < 8; j++) {
#ifdef MOE_FR
        if (false) {
#else
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
#endif
          bq[j][0] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        } else {
          bq[j][0] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        }
        stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
      }
      if (!__any_sync(FULL, stale)) break;
#ifdef MOE_FR
      if (++tries > 4) __nanosleep(32);  // re-read from L2 right away a few times before backing off
#else
      __nanosleep(ns);
      ns = min(ns * 2, 512);
#endif
    }
  }
}

// Warm L1 with this warp's B rows of an upcoming A unit (W2 rows only once the expert's W13 count is complete).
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
  src += warp * 512 + c * 128;
  prefetch_l1(src);
  prefetch_l1(src + 64);
}

// A unit: this warp's K slice (granules 4 warp .. 4 warp + 3) of one m-tile
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                          float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * 4 * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < 4; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}

__device__ __forceinline__ void epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const int ca = 2 * c, cb = ca + 1;
  // branch-free (this code runs cold from DRAM the first time): columns past the unit's tokens write a scratch row
  const int pa = ca < d.ncols ? (int)S.pairs[base + min(ca, d.ncols - 1)] : MAXPAIRS;
  const int pb = cb < d.ncols ? (int)S.pairs[base + min(cb, d.ncols - 1)] : MAXPAIRS;
  if (d.kind == 1) {
    const float gsc = S.gs1[d.e];
    const int f = 8 * d.mt + g;
    const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;
    p.inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
    p.inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
  } else {
    const float gsc = S.gs2[d.e];
    const int f0 = 16 * d.mt + g, f1 = f0 + 8;
    const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;
    p.zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
    p.zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
    p.zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
    p.zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
  }
  __syncwarp();
  if (lane == 0 && d.ncols > 0) atomicAdd(p.ctrl + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);  // ncols 0: dry pass
}

// W unit epilogue: this warp's m-tile (mt + 4 wg + wi) for every token of the pass
template <int NV>
__device__ __forceinline__ void epilogue_w(const Params& p, const Sched& S, const Desc& d, const float* acc, int mt,
                                           int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  if (d.kind == 3) {
    // inter feature f = 8 mt + g of token col -> its place in the packed W2 token tile of stage f / 128
    const float gsc = S.gs1[d.e];
    constexpr int KST = 128 * wkg(NV);
    const int f = 8 * mt + g, k = f % KST;
    uint8_t* tile = p.ip + d.boff + (size_t)(f / KST) * NV * 2 * KST + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2;
    const int ks = 4 * (k >> 6) + (k >> 2 & 3);
    // branch-free: the pass's padding columns hold zero tokens (gate = up = 0 -> 0), and W2 never reads them
#pragma unroll
    for (int j = 0; j < NV / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * c + h;
        const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
        *reinterpret_cast<__nv_bfloat16*>(tile + (ks * (NV / 8) + (col >> 3)) * 256 + (col & 7) * 16) =
            __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
      }
    }
  } else {
    const float gsc = S.gs2[d.e];
    const int f = 16 * mt + g;
    const float w0 = S.postw[f] * gsc, w1 = S.postw[f + 8] * gsc;
    // branch-free: padding columns write a scratch row (the last of zbuf, never read)
#pragma unroll
    for (int j = 0; j < NV / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * c + h;
        const size_t row = (size_t)(col < d.ncols ? (int)S.pairs[base + min(col, d.ncols - 1)] : MAXPAIRS) * HD;
        p.zbuf[row + f] = to_bf16(acc[4 * j + h] * w0);
        p.zbuf[row + f + 8] = to_bf16(acc[4 * j + 2 + h] * w1);
      }
    }
  }
}

// W unit: 16 m-tiles, full K in 32 stages of one granule (128 K). Warp w = 4 wg + wi takes m-tiles 8 wg + wi and
// 8 wg + 4 + wi (rows 16 wi of each of its warpgroup's two m64 tiles); every token of the pass at once with wgmma
// (decoded weights from registers, the token tile from the stage's slot). A stage's slot is released once the next
// stage's first commit group is in flight (no drain at stage boundaries).
#ifndef STAG_A_NS
#define STAG_A_NS 450
#endif
#ifndef STAG_W_NS
#define STAG_W_NS 350
#endif
template <int NV>
__device__ __forceinline__ void run_w(const Params& p, const Sched& S, const Desc& d, const unsigned char* ring,
                                      uint32_t ring_s, uint32_t bars_s, int n0, int warp, int lane) {
#ifdef MOE_STAG
  // offset warpgroup 1 by about half a stage: stage boundaries (drain, release, wait) of the two warpgroups interleave
  if (warp >= 4) __nanosleep(STAG_W_NS);
#endif
  float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
  constexpr int NST = wstages(NV);
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
#ifdef MOE_PD
  auto stage = [&](int st) {
    const int n = n0 + st, slot = n % NSLOT;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(70 + 2 * st);  // stage: start waiting
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(71 + 2 * st);  // stage: data ready
#endif
    const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
    const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
    const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
    const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
    uint4 qa[2], qb[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
      qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
    }
    constexpr int GS = NV >= 48 ? 2 : 4;  // k-steps per commit group: register budget with two m-tiles
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
      const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][8];
#pragma unroll
        for (int u = 0; u < GS; u++) {
          dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
          dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
        }
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = d0 + (uint64_t)((((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
  };
#pragma unroll 1
  for (int st = 0; st < NST; st += 2) {
    stage(st);
    stage(st + 1);
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + (n0 + st) % NSLOT) * 8, lane);
    mbar_arrive_lane0(bars_s + (NSLOT + (n0 + st + 1) % NSLOT) * 8, lane);
  }
#elif defined(MOE_ROT)
  // rotated stage loop: the next stage's barrier wait and code/scale loads are issued before this stage's last commit
  // group drains, so their latency overlaps the tensor work instead of adding to every stage boundary
  int slot = n0 % NSLOT;
  mbar_wait(bars_s + slot * 8, (n0 / NSLOT) & 1);
  uint32_t sa = *reinterpret_cast<const uint32_t*>(ring + slot * STAGE + m0 * GRAN + 1024 + lane * 4);
  uint32_t sb = *reinterpret_cast<const uint32_t*>(ring + slot * STAGE + m1 * GRAN + 1024 + lane * 4);
  uint4 qa[2], qb[2];
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    qa[jj] = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m0 * GRAN + jj * 512 + lane * 16);
    qb[jj] = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m1 * GRAN + jj * 512 + lane * 16);
  }
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st;
    const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
#ifdef MOE_GS2
    constexpr int GS = 2;
#else
    constexpr int GS = NV >= 48 ? 2 : 4;  // k-steps per commit group: register budget with two m-tiles
#endif
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
      const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][8];
#pragma unroll
        for (int u = 0; u < GS; u++) {
          dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
          dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
        }
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = d0 + (uint64_t)((((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
    // next stage of this unit: wait and load while the last commit group is still in flight (never past the unit's
    // last stage: the next ring item may depend on this unit's completion)
    const int slot_n = (n + 1) % NSLOT;
    if (st + 1 < NST) {
      mbar_wait(bars_s + slot_n * 8, ((n + 1) / NSLOT) & 1);
      sa = *reinterpret_cast<const uint32_t*>(ring + slot_n * STAGE + m0 * GRAN + 1024 + lane * 4);
      sb = *reinterpret_cast<const uint32_t*>(ring + slot_n * STAGE + m1 * GRAN + 1024 + lane * 4);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m0 * GRAN + jj * 512 + lane * 16);
        qb[jj] = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m1 * GRAN + jj * 512 + lane * 16);
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    slot = slot_n;
  }
#else
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st, slot = n % NSLOT;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(70 + 2 * st);  // stage: start waiting
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(71 + 2 * st);  // stage: data ready
#endif
    const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
    const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
    const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
    const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
    uint4 qa[2], qb[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
      qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
    }
    constexpr int GS = NV >= 48 ? 2 : 4;  // k-steps per commit group: register budget with two m-tiles
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
      const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][8];
#pragma unroll
        for (int u = 0; u < GS; u++) {
          dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
          dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
        }
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = d0 + (uint64_t)((((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
  }
#endif
#ifdef MOE_TRACE
  if (warp == 0 && lane == 0 && !S.wtr) { TRACE(118); const_cast<Sched&>(S).wtr = 1; }
#endif
  epilogue_w<NV>(p, S, d, acc0, d.mt + m0, lane);
  epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);
}

// post an item to the reducer: partial sums (A unit) or a W completion marker
__device__ __forceinline__ void post(Sched& S, float4* part, uint32_t bars_s, int na, const Desc& d, const float* acc,
                                     int warp, int lane) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
  if (acc != nullptr) part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  // every lane's partial must be visible to the reducer when it sees the barrier: warp barrier, then a release
  // arrival (a relaxed one by lane 0 alone let the reducer read other lanes' stale partials, rarely)
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}

__device__ void consumer(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring, uint32_t ring_s,
                         float4* part, uint32_t bars_s, int warp, int lane) {
  int n = 0, na = 0, nw13 = 0;
#ifdef MOE_STAG
  // the two warpgroups run the same units; offset warpgroup 1 by about half a unit so that one warp of each SM
  // sub-partition is decoding while the other crosses a unit boundary (waits, partial handoff)
  if (warp >= 4) __nanosleep(STAG_A_NS);
#endif
#ifdef MOE_TRACE
  int item = 0;
  bool seen1 = false, seenw = false;
#endif
  for (;;) {
    int slot = n % NSLOT;
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
    Desc d = descs[slot];
    if (d.kind == 0) break;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
    if (d.kind <= 2) {
      // a run of A units: the B fragments (this warp's 512-K slice of up to 8 tokens) stay in registers
      uint4 bq[8][2];
      int key_prev = -1;
      for (;;) {
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
        if (key != key_prev) {
          load_b(p, S, d, warp, lane, bq);
          key_prev = key;
        }
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        post(S, part, bars_s, na++, d, acc, warp, lane);
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
        item++;
#endif
        n++;
        slot = n % NSLOT;
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        d = descs[slot];
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
        if (d.kind == 0 || d.kind > 2) break;
      }
      if (d.kind == 0) break;
    }
    // a W unit (32 stages)
#ifdef MOE_TRACE
    const bool trw = !seenw;

#endif
#ifndef DBG_NOW
    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
    }
#endif
    n += wstages(d.nv);
#ifdef MOE_TRACE
    if (trw && warp == 0 && lane == 0) TRACEV(117, d.nv);
    seenw = true;
#endif
    if (d.kind == 3) {
      // the inter rows of this unit are published by the reducer (named barrier 2, then a GPU fence)
      while (*reinterpret_cast<volatile int*>(&S.w13_ack) < nw13) __nanosleep(32);
      nw13++;
      asm volatile("bar.arrive 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    post(S, part, bars_s, na++, d, nullptr, warp, lane);
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
    item++;
#endif
  }
  // stop marker for the reducer
  Desc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
}

// Reducer warp: for every A unit, in order, sum the consumer warps' partials and run the epilogue (global stores
// stay off the consumer warps); for every W unit, count it (W13: after the consumers' stores are made visible).
__device__ void reducer(const Params& p, Sched& S, float4* part, uint32_t bars_s, int lane) {
  if (S.nW[1] > 0) cta_range(S, 1, lane);  // phase 0's: warp 0 at kernel start
  // n = -2, -1: dry passes through this same loop body (an A unit of each kind with no columns: scratch-row stores,
  // no count, no barriers) while the warp waits for the first unit anyway. Its code is cold, and fetched later
  // under the weight stream the first epilogue took ~4.6 us, which left this warp units behind the consumers and
  // delayed every expert's W13 completion (the W2 handoff).
  for (int n = -2;; n++) {
    const int b = (n + NPART) % NPART;
    const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
    if (n >= 0) mbar_wait_s(pfull, (n / NPART) & 1);
    Desc d;
    if (n >= 0) {
      d = S.pdesc[b];
    } else {
      d.kind = n == -2 ? 2 : 1; d.e = 0; d.mt = 0; d.col0 = 0; d.ncols = 0; d.nv = 0; d.stage = 0; d.boff = 0;
    }
    if (d.kind == 0) {
      if (lane == 0) TRACE(4);  // trace: reducer done
      break;
    }
    if (d.kind <= 2) {
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < NCW; w++) {
        const float4 t = part[(b * NCW + w) * 32 + lane];
        v[0] += t.x; v[1] += t.y; v[2] += t.z; v[3] += t.w;
      }
      __syncwarp();
      if (lane == 0 && n >= 0) mbar_arrive(pempty);
      epilogue(p, S, d, lane, v);
    } else {
      if (d.kind == 3) {
        asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
        if (lane == 0) {
          __threadfence();
          atomicAdd(p.ctrl + C_CNT1 + d.e, WMT);
          *reinterpret_cast<volatile int*>(&S.w13_ack) = S.w13_ack + 1;
        }
      } else if (lane == 0) {
        atomicAdd(p.ctrl + C_CNT2 + d.e, WMT);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(pempty);
    }
  }
}

// out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid; consumer warp w takes
// features [512 w, 512 w + 512), 16 per lane. Compact on purpose: this code first runs at the very end of the
// kernel, from a cold L2 (the judge flushes it), so every instruction line costs a DRAM fetch: rolled slot loops,
// z staged in the (now idle) weight ring, per-token routing weights preloaded at kernel start.
__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  // Compact on purpose: this runs once per call, at the very end, from a cold L2 (code fetched from DRAM): rolled
  // loops over the token's local routes keep the instruction footprint small.
  constexpr int FPW = HD / NCW;  // features per warp
  const int f = warp * FPW + lane * 16;
  uint4* stage = reinterpret_cast<uint4*>(ring) + (size_t)warp * TOPK * 64;  // [route][32 lanes][2]
  // the ring is shared: no warp stages z into it before every consumer warp of the CTA is done with its last unit
  if ((int)blockIdx.x < p.M) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int it = 0;
  for (int t = blockIdx.x; t < p.M; t += gridDim.x, it++) {
    const int e = lane < TOPK ? (int)S.eid[t * TOPK + lane] : NEXP;
    const unsigned okm = __ballot_sync(FULL, e < NEXP);
    if (it == 0 && warp == 0 && lane == 0) TRACE(126);
    const uint4* zb = reinterpret_cast<const uint4*>(p.zbuf + (size_t)t * TOPK * HD + f);
    // every route's z slice in flight at once (one round trip), straight into shared memory
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      cp_async16(smem_u32(stage + (r * 32 + lane) * 2), zb + (size_t)r * (HD / 8));
      cp_async16(smem_u32(stage + (r * 32 + lane) * 2 + 1), zb + (size_t)r * (HD / 8) + 1);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    float* cred = S.cred[it & 1][warp];
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      uint4 z0 = stage[(r * 32 + lane) * 2], z1 = stage[(r * 32 + lane) * 2 + 1];
      for (int ns = 32; __any_sync(FULL, has_sent4(z0) | has_sent4(z1)); ns = min(ns * 2, 128)) {  // not written yet
        __nanosleep(ns);
        z0 = __ldcg(zb + (size_t)r * (HD / 8));
        z1 = __ldcg(zb + (size_t)r * (HD / 8) + 1);
        stage[(r * 32 + lane) * 2] = z0;
        stage[(r * 32 + lane) * 2 + 1] = z1;
      }
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }
      zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
      for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) cred[r] = s;
    }
    if (it == 0 && warp == 0 && lane == 0) TRACE(127);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    float coef = 0.f;
    if (okm >> lane & 1) {
      float tot = 0.f;
#pragma unroll
      for (int ww = 0; ww < NCW; ww++) tot += S.cred[it & 1][ww][lane];
      coef = (it < 8 ? S.ctopw[it * TOPK + lane] : __ldg(p.topw + t * TOPK + lane)) * rsqrtf(tot * (1.f / HD) + 1e-8f);
    }
    float o[16];
#pragma unroll
    for (int q = 0; q < 16; q++) o[q] = 0.f;
    const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      const float cf = __shfl_sync(FULL, coef, r);
      const uint4 z[2] = {stage[(r * 32 + lane) * 2], stage[(r * 32 + lane) * 2 + 1]};
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(z);
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        o[2 * q] += cf * a.x;
        o[2 * q + 1] += cf * a.y;
      }
      // every W2 unit of this pair is done (its z is complete): clear z and inter for the next call
      uint4* zp = reinterpret_cast<uint4*>(p.zbuf + (size_t)(t * TOPK + r) * HD + f);
      uint4* ip = reinterpret_cast<uint4*>(p.inter + (size_t)(t * TOPK + r) * HD + f);
      zp[0] = sv; zp[1] = sv; ip[0] = sv; ip[1] = sv;
    }
    uint4 ov[2];
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int q = 0; q < 8; q++) oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
    op[0] = ov[0];
    op[1] = ov[1];
  }
}

__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
                                                          const __grid_constant__ CUtensorMap tm2) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) { TRACE(0); TRACEV(124, clock64()); }
  // routing ids first: their DRAM round trip overlaps the barrier set-up
  const int npairs = p.M * TOPK;
  int idv[4];
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int i = tid + u * NTHREADS;
    idv[u] = i < npairs ? __ldg(p.ids + i) : 0;
  }

  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, 2);  // producer (weights) + loader (token tile, or a plain arrival)
      mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    for (int b = 0; b < NPART; b++) {
      mbar_init(bars_s + (4 * NSLOT + b) * 8, NCW);
      mbar_init(bars_s + (4 * NSLOT + NPART + b) * 8, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < NEXP) S.cnt[tid] = 0;
  if (tid == 0) { S.rr = p.rr; S.wtr = 0; S.early = 0; }
  __syncthreads();
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int i = tid + u * NTHREADS;
    const int le = idv[u] - p.local_start;
    if (i < npairs) S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
  }
#pragma unroll 1
  for (int i = tid + 4 * NTHREADS; i < npairs; i += NTHREADS) {
    const int le = __ldg(p.ids + i) - p.local_start;
    S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
  }
  __syncthreads();
  for (int b = warp * 32; b < npairs; b += NTHREADS) {
    const int i = b + lane;
    const int e = i < npairs ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  if (warp != 0) {
    // While warp 0 builds the schedule (cold L2): epilogue / combine constants straight to shared memory (cp.async by
    // consumer warps 1-7, waited for before the consumer loop) and the hidden states of all tokens to L2 (this CTA's
    // share): the token packing and the A units' token rows read them, and they must not queue behind the weights.
    if (warp < NCW) {
      for (int i = tid - 32; i < HD / 4; i += NCW * 32 - 32) cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
      if (tid - 32 < NEXP) {
        cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + tid - 32);
        cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + tid - 32);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
  }
  if (warp == 0) {
    build_order(S, lane, p, ring_s, bars_s);
    __syncwarp();
    // phase 0's A range of a CTA with W units (cost-balanced) here too: on the reducer warp its cold code held the
    // first weights back by 3-5 us
    if (S.nW[0] > 0) cta_range_body(S, 0, lane);
    // The first weights: thread 0 claims slot 0 for phase 0's first A unit and starts its TMA here, before the
    // support warps begin: the producer's code is still cold.
    if (lane == 0) {
      S.first = 0;
      if (S.a1[0] > S.a0[0]) {
        Desc d;
        get_item(S, 0, 0, d);
        descs[0] = d;
        mbar_arrive(bars_s + (2 * NSLOT) * 8);
        if (!S.early) {
          mbar_expect_tx(bars_s, STAGE);
          tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE, STAGE, bars_s, l2_evict_first());
        }
#ifdef MOE_DEBUG_EARLY
        else if (d.e != S.early_e || d.mt != S.early_mt || d.kind != 1) asm volatile("trap;");
#endif
        S.first = 1;
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    TRACE(1);
  }
  if (warp >= NCW) {
    // the support warpgroup (producer, reducer, loader, helper) hands registers to the consumer warpgroups
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      __syncwarp();
    } else if (warp == W_HELP) {
      helper(p, S, lane);
    } else if (warp == W_RED) {
      reducer(p, S, part, bars_s, lane);
    } else {
      loader(p, S, descs, ring_s, bars_s, lane);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
    build_pairs(S, p, warp, lane);
    if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
    for (int i = threadIdx.x; i < 8 * TOPK; i += NCW * 32) {  // preload: the combine runs from a cold L2
      const int t = blockIdx.x + (i / TOPK) * gridDim.x;
      if (t < p.M) S.ctopw[i] = __ldg(p.topw + t * TOPK + i % TOPK);
    }
    // epilogue constants: copied since kernel start (every thread's cp.async group, then the barrier)
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    if (warp == 0 && lane == 0) TRACE(5);
#ifndef DBG_NOCOMBINE
    combine(p, S, ring, warp, lane);
#endif
    if (warp == 0 && lane == 0) TRACE(6);
  }
  __syncthreads();
  if (tid == 0) {
    TRACE(7);
    TRACEV(125, clock64());
    TRACEV(120, n_items(S, 0));
    TRACEV(121, n_items(S, 1));
    TRACEV(122, S.nwb[0]);
    TRACEV(123, S.nwb[1]);
    __threadfence();
    if (atomicAdd(p.ctrl + C_EXIT, 1) == (int)gridDim.x - 1) {
      // every CTA is past its last use of the counters: clear them for the next call
      for (int e = 0; e < NEXP; e++) { p.ctrl[C_CNT1 + e] = 0; p.ctrl[C_CNT2 + e] = 0; }
      p.ctrl[C_XPREP] = 0;
      p.ctrl[C_DQ] = 0;
      p.ctrl[C_DQ + 1] = 0;
      p.ctrl[C_EXIT] = 0;
    }
  }
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr) {
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.xp = xp.data_ptr<uint8_t>();
  p.ip = ip.data_ptr<uint8_t>();
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = (int)local_start;
  p.rr = (int)rr;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.zbuf = reinterpret_cast<__nv_bfloat16*>(zbuf.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ctrl = ctrl.data_ptr<int>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    init = true;
  }
  // [m-tile row][granule][1152 B] views of the two expert banks (8-byte elements), boxes of 16 rows x 1 granule
  static CUtensorMap tm1, tm2;
  static const void* tm_src[2] = {nullptr, nullptr};
  if (tm_src[0] != p.w1 || tm_src[1] != p.w2) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
    for (int b = 0; b < 2; b++) {
      const torch::Tensor& w = b == 0 ? w1 : w2;
      const cuuint64_t rows = (cuuint64_t)(w.numel() / (32 * GRAN));
      cuuint64_t dims[3] = {GRAN / 8, 32, rows};
      cuuint64_t strides[2] = {GRAN, 32 * GRAN};
      cuuint32_t box[3] = {GRAN / 8, 1, WMT};
      cuuint32_t es[3] = {1, 1, 1};
      CUresult r = enc(b == 0 ? &tm1 : &tm2, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
    }
    tm_src[0] = p.w1;
    tm_src[1] = p.w2;
  }
  moe_kernel<<<(int)grid, NTHREADS, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p, tm1, tm2);
}
"""

CPP_SRC = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr);
"""

_ext = None


TRACE = False
RR = 0  # round-robin A-unit order in phases without W units
EXTRA_FLAGS = []
BASE_FLAGS = ["-DMOE_CW"]


def _module():
    global _ext
    if _ext is None:
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + (["-DMOE_TRACE"] if TRACE else []) + BASE_FLAGS + EXTRA_FLAGS
        _ext = load_inline("muse_moe_v71" + ("_trace" if TRACE else "") + "".join(f.replace("-D", "_") for f in EXTRA_FLAGS), cpp_sources=CPP_SRC + (TRACE_CPP if TRACE else ""),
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
    -> uint8 [n_mt, 32 granules, 1152]: granule G covers K [128 G, 128 G + 128): codes [chunk 2][lane 32][16 B]
    (a lane's word holds its 8 codes of one mma k-step), then scales [lane 32][chunk 2][rows g, g + 8]."""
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
    p = torch.arange(8, device=dev).view(8, 1, 1, 1)
    j = torch.arange(8, device=dev).view(1, 8, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 1, 4)
    k0 = (512 * p + 64 * j + 16 * c.view(1, 1, 32, 1) + 4 * s).view(1, 8, 8, 32, 4)
    rg = rows[:, g].view(n_mt, 1, 1, 32, 1)
    rh = rows[:, g + 8].view(n_mt, 1, 1, 32, 1)
    # bit positions (m, e0, e1, s) per code: a0 in place, a1 / a2 rotated left by 10 / 13, a3 via the multiply spread
    word = (_place(codes[rg, k0], 6, 7, 8, 15) | _place(codes[rg, k0 + 1], 22, 23, 24, 31)
            | _place(codes[rh, k0], 28, 29, 30, 5) | _place(codes[rh, k0 + 1], 12, 13, 14, 21)
            | _place(codes[rg, k0 + 2], 25, 26, 27, 2) | _place(codes[rg, k0 + 3], 9, 10, 11, 18)
            | _place(codes[rh, k0 + 2], 4, 0, 1, 3) | _place(codes[rh, k0 + 3], 20, 16, 17, 19))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)  # [n_mt, 8p, 8j, 32, 4]
    code_bytes = word.contiguous().view(torch.uint8).view(n_mt, 32, 1024)    # j = 2 G' + jj: granule 4p + G'
    # scales: [n_mt, 8p, 32 lanes, 8j, 2 (rows g, g+8)] of block 32p + 4j + c
    h = torch.arange(2, device=dev)
    srow = rows[:, (g.view(32, 1) + 8 * h.view(1, 2))].view(n_mt, 1, 32, 1, 2)
    blk = (32 * torch.arange(8, device=dev).view(8, 1, 1, 1) + 4 * torch.arange(8, device=dev).view(1, 1, 8, 1)
           + c.view(1, 32, 1, 1)).view(1, 8, 32, 8, 1)
    sc = sbytes[srow, blk].to(torch.uint8).view(n_mt, 8, 32, 4, 2, 2).permute(0, 1, 3, 2, 4, 5)
    scale_bytes = sc.contiguous().view(n_mt, 32, 128)
    return torch.cat([code_bytes, scale_bytes], dim=-1).contiguous()


def prepare(weights: Weights):
    device = weights["w13"].device
    I = weights["w13"].shape[1] // 2
    assert I == 4096 and weights["w2"].shape[1] == 4096
    ar8 = torch.arange(8, device=device)
    mt1 = torch.arange(512, device=device).view(512, 1)
    rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)            # [512, 16]: 8 gate + 8 up rows
    rows2 = 16 * torch.arange(256, device=device).view(256, 1) + torch.arange(16, device=device)  # [256, 16]
    w1 = torch.empty((LOCAL, 512, 32, 1152), dtype=torch.uint8, device=device)
    w2 = torch.empty((LOCAL, 256, 32, 1152), dtype=torch.uint8, device=device)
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
        "inter": torch.full((MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        # + one scratch row (the W2 epilogue's padding columns)
        "zbuf": torch.full((MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "ctrl": torch.zeros((128,), dtype=torch.int32, device=device),
        # packed token tiles of the wgmma passes: at most MAX_M * 8 pairs plus padding to 64 per pass
        "xp": torch.zeros(((MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=device),
        "ip": torch.zeros(((MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=device),
        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
    }
    lab_th = _lab_start()
    _module()
    torch.cuda.synchronize()
    try:
        _lab(state, lab_th)
    except Exception as ex:  # diagnostics only
        print("lab failed:", repr(ex)[:400], flush=True)
    try:
        _flab(state, weights)
    except Exception as ex:  # diagnostics only
        import traceback
        print("flab failed:", repr(ex)[:400], traceback.format_exc()[-1500:], flush=True)
    return state


# ---------------- lab: H200 A/B timing of compile-time variants + base timeline (diagnostics only, inside prepare) ------
LAB_VARIANTS = [('df2', ['SRC:DF2', '-DMOE_DF2']), ('w16', ['SRC:W16', '-DMOE_WMMA16']), ('trdf', ['SRC:TRDF', '-DMOE_DF2', '-DMOE_TRACE'])]
_LAB_MODS = {}
_DIAG_COUNTS = {
    "d1": (1, [1, 1, 1]),
    "d16": (16, [16, 4, 3, 2, 2, 1, 1, 1, 1, 1]),
    "d16n": (16, [4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1]),
    "d32": (32, [18, 9, 5, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1]),
    "d32n": (32, [8, 7, 6, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]),
    "v1": (8, [3, 2, 2, 1, 1, 1, 1, 1, 1]),
    "v16": (128, [49, 38, 31, 25, 16, 12, 7, 5, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1]),
    "v32": (256, [36, 34, 32, 31, 27, 25, 19, 12, 11, 11, 10, 10, 9, 9, 8, 6, 6, 5, 4, 3, 2, 2, 2, 1, 1]),
}


def _diag_inputs(bs, counts, device):
    ids = torch.full((bs, 8), -1, dtype=torch.int64)
    fill = [0] * bs
    start = 0
    for e, c in enumerate(counts):
        for i in range(c):
            t = (start + i) % bs
            ids[t, fill[t]] = e
            fill[t] += 1
        start += c
    for t in range(bs):
        nxt = 32 + (t * 7) % 200
        while fill[t] < 8:
            ids[t, fill[t]] = nxt
            fill[t] += 1
            nxt += 1
    g = torch.Generator().manual_seed(1)
    x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
    w = torch.rand((bs, 8), generator=g)
    w = w / w.sum(-1, keepdim=True)
    return {"hidden_states": x.to(device), "topk_ids": ids.to(torch.int32).to(device),
            "topk_weights": w.float().to(device),
            "config": {"local_start": 0, "local_count": 32}}


WLOOP_SRC = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int NSLOT = 4, GRAN = 1152, STAGE = 32 * GRAN, WMT = 16, WST = WMT * GRAN;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ bool mbar_try1(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok; }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  const long long t0 = clock64();
  while (!mbar_try1(bar, parity)) if (clock64() - t0 > 4000000000ll) asm volatile("trap;"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
template <int N> __device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc); }
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32); }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
template <int NV, int MODE>
__global__ void __launch_bounds__(384, 1) wloop(const uint8_t* src, int units, long long* cyc, float* out) {
  extern __shared__ __align__(1024) unsigned char ring[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t ring_s = smem_u32(ring), bars_s = ring_s + NSLOT * STAGE;
  constexpr int NST = 32;
  constexpr uint32_t BYTES = WST + NV * 256;
  const bool stat = MODE == 1 || MODE == 3 || MODE == 6;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, MODE == 7 ? 2 : 1); mbar_init(bars_s + (NSLOT + s) * 8, 8);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    mbar_init(bars_s + 3 * NSLOT * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = units * NST;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n");
    if (MODE == 7) {
      if (warp == 8 && lane == 0) {
        for (int n = 0; n < total; n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bars_s + (2 * NSLOT + slot) * 8) : "memory");
          mbar_expect_tx(bars_s + slot * 8, WST);
          tma_load(ring_s + slot * STAGE, src + (size_t)(n % 16) * STAGE, WST, bars_s + slot * 8);
        }
      } else if (warp == 10 && lane == 0) {
        for (int n = 0; n < total; n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);
          mbar_expect_tx(bars_s + slot * 8, NV * 256);
          tma_load(ring_s + slot * STAGE + WST, src + (size_t)(n % 16) * STAGE + WST, NV * 256, bars_s + slot * 8);
        }
      } else if (warp == 9) {
        // reducer-like: waits on a barrier phase that completes only at the end
        mbar_wait(bars_s + 3 * NSLOT * 8, 0);
      } else if (warp == 11) {
        volatile int* flag = reinterpret_cast<volatile int*>(cyc + 132 * 8 + blockIdx.x);  // never set
        while (!__all_sync(0xffffffffu, *flag != 0)) { __nanosleep(200); if (*reinterpret_cast<volatile int*>(ring + NSLOT * STAGE + 3 * NSLOT * 8 + 8)) break; }
      }
      return;
    }
    if (warp == 8 && lane == 0) {
      const int nload = stat ? NSLOT : total;
      for (int n = 0; n < nload; n++) {
        const int slot = n % NSLOT;
        if (MODE != 4) mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
        mbar_expect_tx(bars_s + slot * 8, BYTES);
        const uint8_t* s = src + (size_t)(n % 16) * STAGE;
        tma_load(ring_s + slot * STAGE, s, WST, bars_s + slot * 8);
        tma_load(ring_s + slot * STAGE + WST, s + WST, NV * 256, bars_s + slot * 8);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n");
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
  if (stat) {
    for (int s = 0; s < NSLOT; s++) mbar_wait(bars_s + s * 8, 0);
  }
  float tot = 0.f;
  const long long t0 = clock64();
  for (int u = 0; u < units; u++) {
    float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
    for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
    if constexpr (MODE >= 5) {
#pragma unroll 1
      for (int st = 0; st < NST; st++) {
        const int n = u * NST + st, slot = n % NSLOT;
        if (MODE == 5) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
        const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
        const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
        const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
        uint4 qa[2], qb[2];
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
          qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
        }
        const uint32_t bb = ring_s + slot * STAGE + WST + (lane >> 3) * 128 + (lane & 7) * 16;
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s4 = 0; s4 < 4; s4++) {
            const int ks = 4 * jj + s4;
            uint32_t b[NV / 4];
#pragma unroll
            for (int h = 0; h < NV / 16; h++) ldsm4(bb + ks * (NV / 8) * 256 + h * 512, b[4 * h], b[4 * h + 1], b[4 * h + 2], b[4 * h + 3]);
            uint32_t a[8];
            dequant(sel4(qa[jj], s4), Sga, Sha, a[0], a[1], a[2], a[3]);
            dequant(sel4(qb[jj], s4), Sgb, Shb, a[4], a[5], a[6], a[7]);
#pragma unroll
            for (int t = 0; t < NV / 8; t++) {
              mma16816(acc0 + 4 * t, a[0], a[1], a[2], a[3], b[2 * t], b[2 * t + 1]);
              mma16816(acc1 + 4 * t, a[4], a[5], a[6], a[7], b[2 * t], b[2 * t + 1]);
            }
          }
        }
        if (MODE == 5) mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      }
    } else
#pragma unroll 1
    for (int st = 0; st < NST; st++) {
      const int n = u * NST + st, slot = n % NSLOT;
      if (!stat) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
      const uint64_t d0 = bdesc(ring_s + slot * STAGE + WST);
      const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
      const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
      uint4 qa[2], qb[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
        qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      }
      constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
        const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
        for (int s0 = 0; s0 < 4; s0 += GS) {
          uint32_t A[GS][8];
#pragma unroll
          for (int uu = 0; uu < GS; uu++) {
            dequant(sel4(qa[jj], s0 + uu), Sga, Sha, A[uu][0], A[uu][1], A[uu][2], A[uu][3]);
            dequant(sel4(qb[jj], s0 + uu), Sgb, Shb, A[uu][4], A[uu][5], A[uu][6], A[uu][7]);
          }
          wg_fence();
#pragma unroll
          for (int uu = 0; uu < GS; uu++) {
            const uint64_t desc = d0 + (uint64_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4));
            wgmma<NV>(acc0, A[uu][0], A[uu][1], A[uu][2], A[uu][3], desc);
            wgmma<NV>(acc1, A[uu][4], A[uu][5], A[uu][6], A[uu][7], desc);
          }
          wg_commit();
          wg_wait<1>();
          if (MODE == 2 && jj == 0 && s0 == 0 && st > 0)  // the previous stage's last group is complete
            mbar_arrive_lane0(bars_s + (NSLOT + (n - 1) % NSLOT) * 8, lane);
        }
      }
      if (MODE != 2 && MODE != 3) wg_wait<0>();
      if (MODE == 0 || MODE == 7) mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    }
    if (MODE == 2 || MODE == 3) wg_wait<0>();
    if (MODE == 2) mbar_arrive_lane0(bars_s + (NSLOT + (u * NST + NST - 1) % NSLOT) * 8, lane);
#pragma unroll
    for (int i = 0; i < NV / 2; i++) tot += acc0[i] + acc1[i];
  }
  const long long t1 = clock64();
  if (MODE == 7 && warp == 0) {
    if (lane == 0) { *reinterpret_cast<volatile int*>(ring + NSLOT * STAGE + 3 * NSLOT * 8 + 8) = 1; }
    mbar_arrive_lane0(bars_s + 3 * NSLOT * 8, lane);
  }
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  out[blockIdx.x * 256 + threadIdx.x] = tot;
}
template <int NV, int MODE> void L(const uint8_t* s, int units, long long* c, float* o, int grid) {
  const int smem = NSLOT * STAGE + 3 * NSLOT * 8 + 16;
  cudaFuncSetAttribute(wloop<NV, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  wloop<NV, MODE><<<grid, 384, smem>>>(s, units, c, o);
}
template <int NV> void LN(int mode, const uint8_t* s, int units, long long* c, float* o, int grid) {
  if (mode == 0) L<NV, 0>(s, units, c, o, grid);
  if (mode == 1) L<NV, 1>(s, units, c, o, grid);
  if (mode == 2) L<NV, 2>(s, units, c, o, grid);
  if (mode == 3) L<NV, 3>(s, units, c, o, grid);
  if (mode == 4) L<NV, 4>(s, units, c, o, grid);
  if (mode == 5) L<NV, 5>(s, units, c, o, grid);
  if (mode == 6) L<NV, 6>(s, units, c, o, grid);
  if (mode == 7) L<NV, 7>(s, units, c, o, grid);
}
void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid) {
  const uint8_t* s = src.data_ptr<uint8_t>(); long long* c = (long long*)cyc.data_ptr(); float* o = out.data_ptr<float>();
  if (nv == 16) LN<16>(mode, s, units, c, o, grid);
  if (nv == 32) LN<32>(mode, s, units, c, o, grid);
  if (nv == 48) LN<48>(mode, s, units, c, o, grid);
  if (nv == 64) LN<64>(mode, s, units, c, o, grid);
}
'''


def _lab_build(tag, flags):
    try:
        if tag == "wloop":
            _LAB_MODS[tag] = load_inline("sub_lab23a_wloop", cpp_sources="void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid);",
                                         cuda_sources=WLOOP_SRC, functions=["run"], verbose=False,
                                         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        src = CUDA_SRC
        for f in flags:
            if f.startswith("SRC:"):
                lines = src.splitlines(keepends=True)
                for i1, i2, txt in sorted(_ALT_PATCH[f[4:]], key=lambda x: -x[0]):
                    lines[i1:i2] = [txt]
                src = "".join(lines)
        fl = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + BASE_FLAGS + \
             [f for f in flags if f.startswith("-")]
        tr = "-DMOE_TRACE" in fl
        wd = "-DMOE_WD" in fl
        ab = "-DMOE_AB" in fl
        _LAB_MODS[tag] = load_inline("sub_lab23a_" + tag, cpp_sources=CPP_SRC + (TRACE_CPP if tr else "") +
                                     ("\ntorch::Tensor get_wd();\ntorch::Tensor get_wd2();\nvoid clear_wd();\n" if wd else "") +
                                     ("\ntorch::Tensor get_ab();\n" if ab else ""),
                                     cuda_sources=src + (TRACE_CU if tr else "") + (_AB_CU if ab else ""),
                                     functions=["moe_forward"] + (["get_trace"] if tr else []) +
                                     (["get_wd", "get_wd2", "clear_wd"] if wd else []) + (["get_ab"] if ab else []),
                                     extra_cuda_cflags=fl, verbose=False)
    except Exception as ex:  # diagnostics only
        _LAB_MODS[tag] = ex


_AB_CU = r"""
torch::Tensor get_ab() {
  auto t = torch::zeros({132 * 8 * 6}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_ab, sizeof(long long) * 132 * 8 * 6, 0, cudaMemcpyDeviceToDevice);
  return t;
}
"""


def _lab_ab(mod, state, flush, tag):
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        flush.sum()
        torch.cuda.synchronize()
        _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = mod.get_ab().view(132, 8, 6).cpu().double()
        units = g[:, :, 4].sum().item()
        if units <= 0:
            continue
        per = [g[:, :, i].sum().item() / units for i in range(4)]
        upw = g[:, :, 4].median().item()
        print(f"{tag} {name:4s} A unit cycles: wait {per[0]:5.0f} load_b {per[1]:5.0f} mma {per[2]:5.0f} post {per[3]:5.0f} | "
              f"sum {sum(per):5.0f} | A units/warp {upw:.0f}", flush=True)


def _lab_start():
    import threading
    ths = [threading.Thread(target=_lab_build, args=(t, f)) for t, f in LAB_VARIANTS]
    for th in ths:
        th.start()
    return ths


def _lab_rr(tag):
    for t, f in LAB_VARIANTS:
        if t == tag:
            return 1 if "RR1" in f else 0
    return 0


def _lab_call(mod, data, state, rr=0):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=x.device)
    mod.moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                    state["w1"], state["w2"], state["gs1"], state["gs2"], state["postw"], state["inter"],
                    state["zbuf"], out, state["ctrl"], state["xp"], state["ip"], state["grid"], rr)
    return out


def _lab_timeline(mod, state, flush, tag):
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _lab_call(mod, d, state)
        ev = []
        for rep in range(3):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record()
            torch.cuda.synchronize()
            ev.append(a.elapsed_time(b) * 1e3)
        tr = mod.get_trace().view(132, 128).cpu().long()
        t0 = int(tr[:, 0][tr[:, 0] > 0].min())

        def col(i):
            v = tr[:, i]
            v = v[v > 0]
            return (v - t0).double() / 1000.0 if v.numel() else None

        def mm(i, full=False):
            c = col(i)
            if c is None:
                return "-"
            return f"{c.min():.1f}/{c.median():.1f}/{c.max():.1f}" if full else f"{c.median():.1f}"
        def cmax(i):
            c = col(i)
            return f"{c.max():.1f}" if c is not None and c.numel() and c.max() > 0 else "-"
        print(f"{tag} {name:4s} ev {min(ev):6.1f} | routed {mm(1)} TMA0 {mm(110)} data0 {mm(2)} U0 {mm(10)} | W2data {mm(3, True)} | "
              f"done {mm(5, True)} | red {cmax(4)} | c126 {cmax(126)} c127 {cmax(127)} | comb {mm(6, True)} | end {mm(7, True)}", flush=True)
        st = " ".join(f"{nm} {mm(i)}" for i, nm in [(66, "init"), (68, "bo0"), (69, "bo1"), (61, "rng0"), (60, "red0"), (62, "rng1"),
                                                      (63, "pairs"), (64, "pack"), (65, "cons")] if col(i) is not None)
        if st:
            print(f"{tag} {name:4s} startup {st}", flush=True)
        ho = " ".join(f"{nm} {mm(i, True)}" for i, nm in [(3, "w2desc"), (50, "w2lb0"), (51, "w2rdy"), (52, "w2rows"), (56, "rdy_o0"),
                                                         (57, "rdy_o1"), (58, "rdy_o2")] if col(i) is not None)
        if col(50) is not None:
            print(f"{tag} {name:4s} handoff {ho}", flush=True)
        done = tr[:, 5]
        ok = done > 0
        if ok.any():
            dv = (done - t0).double() / 1000.0
            hasw = (tr[:, 122] + tr[:, 123]) > 0
            late = sorted([(float(dv[b]), b) for b in range(132) if ok[b]], reverse=True)[:4]
            lw = " ".join(f"c{b}:{t:.1f}(i{int(tr[b, 120])}/{int(tr[b, 121])} w{int(tr[b, 122])}/{int(tr[b, 123])})" for t, b in late)
            mw = dv[ok & hasw].median().item() if (ok & hasw).any() else float("nan")
            mn = dv[ok & ~hasw].median().item() if (ok & ~hasw).any() else float("nan")
            gaps = []
            for b in range(132):
                ts = [int(tr[b, 10 + k]) for k in range(60) if tr[b, 10 + k] > 0]
                if len(ts) > 2:
                    dd = [(ts[k + 1] - ts[k]) / 1000 for k in range(len(ts) - 1)]
                    gaps.append(max(dd))
            gaps.sort()
            gm = f"{gaps[len(gaps) // 2]:.1f}/{gaps[-1]:.1f}" if gaps else "-"
            print(f"{tag} {name:4s} late {lw} | done med W-CTAs {mw:.1f} others {mn:.1f} | max item gap med/max {gm}", flush=True)


def _lab_wd(mod, state, flush, tag):
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        mod.clear_wd()
        flush.sum()
        torch.cuda.synchronize()
        _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = mod.get_wd().view(132, 8, 8).cpu().double()
        stg = g[:, :, 4]
        ok = stg > 0
        if not ok.any():
            continue
        per = [(g[:, :, i][ok] / stg[ok]).median().item() for i in range(4)]
        un = g[:, :, 5]
        post = (g[:, :, 7][ok] / un[ok]).median().item()
        byw = [((g[:, k, 1] / g[:, k, 4].clamp(min=1))[g[:, k, 4] > 0]).median().item() for k in range(8)]
        g2 = mod.get_wd2().view(132, 8, 4).cpu().double()
        u2 = g2[:, :, 3]
        ok2 = u2 > 0
        pr = [(g2[:, :, i][ok2] / u2[ok2]).median().item() for i in range(3)]
        print(f"{tag} {name:4s} W stage: wait {per[0]:4.0f} comp {per[1]:5.0f} drain {per[2]:4.0f} arrive {per[3]:3.0f} | unit: loop/32 "
              f"{pr[1] / 32:5.0f} epi {pr[2]:5.0f} post {post:5.0f} | units/warp {un[ok].median().item():.0f} | comp by warp "
              + " ".join(f"{v:.0f}" for v in byw), flush=True)


def _lab(state, ths):
    import time, statistics
    t0 = time.time()
    for th in ths:
        th.join()
    print(f"lab: builds joined after {time.time() - t0:.0f}s: " + ", ".join(f"{k}={'ERR ' + repr(v)[:300] if isinstance(v, Exception) else 'ok'}" for k, v in _LAB_MODS.items()), flush=True)
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    _summary = []
    mods = [("base", _module())] + [(t, _LAB_MODS[t]) for t, f in LAB_VARIANTS
                                    if not isinstance(_LAB_MODS.get(t), Exception) and "-DMOE_TRACE" not in f
                                    and "-DMOE_WD" not in f and "-DMOE_AB" not in f and t != "wloop"]
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        graphs, ref = {}, None
        for tag, mod in mods:
            rr = _lab_rr(tag)
            for _ in range(2):
                o = _lab_call(mod, d, state, rr)
            torch.cuda.synchronize()
            if ref is None:
                ref = o.float()
            err = float((o.float() - ref).norm() / ref.norm().clamp(min=1e-12))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _lab_call(mod, d, state, rr)
            graphs[tag] = (g, err)
        times = {t: [] for t in graphs}
        tags = list(graphs)
        for rep in range(30):
            for t in (tags if rep % 2 == 0 else tags[::-1]):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[t][0].replay(); b.record()
                times[t].append((a, b))
        torch.cuda.synchronize()
        med = {t: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for t, v in times.items()}
        _line = f"lab {name:4s}: " + " | ".join(f"{t} {med[t]:7.1f}" + (f" (err {graphs[t][1]:.1e})" if graphs[t][1] > 1e-6 else "") for t in tags)
        _summary.append(_line)
        print(_line, flush=True)
        del graphs
    for t, f in LAB_VARIANTS:
        m = _LAB_MODS.get(t)
        if "-DMOE_TRACE" in f and m is not None and not isinstance(m, Exception):
            _lab_timeline(m, state, flush, t)
        if "-DMOE_WD" in f and m is not None and not isinstance(m, Exception):
            _lab_wd(m, state, flush, t)
        if "-DMOE_AB" in f and m is not None and not isinstance(m, Exception):
            _lab_ab(m, state, flush, t)
        if t == "wloop" and m is not None and not isinstance(m, Exception):
            src = torch.randint(0, 256, (16 * 36864,), dtype=torch.uint8, device="cuda")
            v = src.view(16, 32, 1152)
            v[:, :, 1024:] &= 0x7F
            cyc = torch.zeros(132 * 8 + 200, dtype=torch.int64, device="cuda")
            out = torch.zeros(132 * 256, device="cuda")
            for nv in (16, 32):
                res = []
                for mode in (0, 1, 5, 7):
                    vals = []
                    for rep in range(3):
                        m.run(src, nv, mode, 8, cyc, out, 132)
                        torch.cuda.synchronize()
                        vals.append(cyc[:132 * 8].double().median().item() / 256)
                    res.append(sorted(vals)[1])
                print(f"wloop N{nv}: wgmma full {res[0]:6.0f} | static+drain {res[1]:6.0f} | mma.sync full {res[2]:6.0f} | "
                      f"with support warps {res[3]:6.0f} cycles/stage", flush=True)
    # the run's log keeps only its last 16,000 characters: the timing table again, at the end
    for _line in _summary:
        print(_line.replace("lab ", "sum ", 1), flush=True)

_ALT_PATCH = {'DF2': [(755, 756, "#if defined(MOE_DF) || defined(MOE_DF2)\n  // dataflow order without W units: before each phase-0 item, this CTA's next phase-1 units whose expert's W13 units\n  // are all done (phase-1 items are in expert-group order, so group 0's W2 units fill in while group 1's W13 streams)\n#ifdef MOE_DF2\n  if (S.nW[0] == 0 && S.nW[1] == 0) {\n#else\n"), (757, 757, '#endif\n'), (768, 769, "    const int kf = S.first;  // phase 0's first item: already issued by thread 0 during the routing\n    n += kf;\n    for (int k = kf; k < n0; k++) {\n")], 'W16': [(323, 323, '}\n__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)\n               : "r"(addr));\n'), (1335, 1335, "#ifdef MOE_WMMA16\n// W units with N = 16: per-warp mma.sync (ldmatrix B from the token tile). Not inlined: its code stays out of the\n// layout of the A path and of the other W variants (an inlined copy cost ~1% on shapes that never run it).\n__device__ __noinline__ void run_w16_mma(const Params& p, const Sched& S, const Desc& d, const unsigned char* ring,\n                                         uint32_t ring_s, uint32_t bars_s, int n0, int warp, int lane) {\n  constexpr int NV = 16;\n  constexpr int NST = wstages(NV);\n  float acc0[NV / 2], acc1[NV / 2];\n#pragma unroll\n  for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }\n  const int wg = warp >> 2, wi = warp & 3;\n  const int m0 = 8 * wg + wi, m1 = m0 + 4;\n    // per-warp mma.sync: the token tile's core matrices (8 tokens x 8 K, 16 B rows) are ldmatrix-ready\n#pragma unroll 1\n    for (int st = 0; st < NST; st++) {\n      const int n = n0 + st, slot = n % NSLOT;\n      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);\n      const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;\n      const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;\n      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);\n      const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);\n      uint4 qa[2], qb[2];\n#pragma unroll\n      for (int jj = 0; jj < 2; jj++) {\n        qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);\n        qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);\n      }\n      const uint32_t bb = ring_s + slot * STAGE + wst(16) + (lane >> 3) * 128 + (lane & 7) * 16;\n#pragma unroll\n      for (int jj = 0; jj < 2; jj++) {\n        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);\n        const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);\n#pragma unroll\n        for (int s4 = 0; s4 < 4; s4++) {\n          uint32_t b0, b1, b2, b3;\n          ldsm4(bb + (4 * jj + s4) * 512, b0, b1, b2, b3);\n          uint32_t a[8];\n          dequant(sel4(qa[jj], s4), Sga, Sha, a[0], a[1], a[2], a[3]);\n          dequant(sel4(qb[jj], s4), Sgb, Shb, a[4], a[5], a[6], a[7]);\n          mma16816(acc0, a[0], a[1], a[2], a[3], b0, b1);\n          mma16816(acc0 + 4, a[0], a[1], a[2], a[3], b2, b3);\n          mma16816(acc1, a[4], a[5], a[6], a[7], b0, b1);\n          mma16816(acc1 + 4, a[4], a[5], a[6], a[7], b2, b3);\n        }\n      }\n      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);  // every smem read of the stage fed an issued MMA\n    }\n  epilogue_w<NV>(p, S, d, acc0, d.mt + m0, lane);\n  epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);\n}\n#endif\n\n"), (1408, 1408, '#ifdef MOE_WMMA16\n      case 16: run_w16_mma(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;\n#else\n'), (1409, 1409, '#endif\n')], 'TRDF': [(755, 756, "#if defined(MOE_DF) || defined(MOE_DF2)\n  // dataflow order without W units: before each phase-0 item, this CTA's next phase-1 units whose expert's W13 units\n  // are all done (phase-1 items are in expert-group order, so group 0's W2 units fill in while group 1's W13 streams)\n#ifdef MOE_DF2\n  if (S.nW[0] == 0 && S.nW[1] == 0) {\n#else\n"), (757, 757, '#endif\n'), (768, 769, "    const int kf = S.first;  // phase 0's first item: already issued by thread 0 during the routing\n    n += kf;\n    for (int k = kf; k < n0; k++) {\n")]}




# ---------------- fused small-batch kernel lab (diagnostics only, inside prepare) ----------------
FUSED_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
constexpr int NCW = 8;                        // consumer warps
constexpr int W_PROD = NCW, W_RED = NCW + 1;  // + producer, reducer (and two idle warps: setmaxnreg works per warpgroup)
constexpr int NTHREADS = (NCW + 4) * 32;
constexpr int NPART = 4;                      // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;                    // W13 unit granule: 16 rows x 128 K (1024 B codes + 128 B scales)
constexpr int STAGE = 32 * GRAN;              // ring slot / W13 unit (one m-tile x full K): 36 KB
constexpr int NSLOT = 4;
constexpr int NMT1 = 512;                     // W13 m-tiles per expert (8 gate + 8 up rows each)
constexpr int MAXB = 8;                       // tokens per call on this path
constexpr int BLK2 = 144;                     // W2f block: 16 rows x 16 K (128 B codes + 16 B scales)
constexpr int RB2 = 8 * BLK2;                 // one 16-K chunk of a 128-row block
constexpr int MAXF = 1024;                    // inter columns per CTA (features of its slices)
constexpr int MAXFP = MAXF + 8;               // row pitch (bank offset per token row)
constexpr int REG_SUPPORT = 56, REG_CONSUMER = 224;
constexpr unsigned FULL = 0xffffffffu;

struct FDesc {
  int kind;    // 0 stop, 1 W13 unit, 2 W2 slot
  int e;       // local expert
  int mt;      // W13: m-tile; W2: first 128-row block
  int nrb;     // W2: 128-row blocks in the slot
  int c0, nc;  // W2: first 16-K chunk (of the expert), chunks
  int sl;      // slice of this CTA
  int last;    // W13: last unit of its slice
};

struct FSched {
  int E;                      // active local experts
  int le[NEXP];               // active local experts, increasing
  int cnt[NEXP];              // tokens per local expert
  int tok[NEXP][MAXB];        // token of (expert, slot)
  float tw[NEXP][MAXB];       // routing weight of (expert, slot)
  int nsl;                    // slices of this CTA (0, 1 or 2)
  int sl_e[2], sl_q0[2], sl_q1[2], sl_f0[2];  // expert, pair range [q0, q1), first inter column
  int target[MAXB];           // contributions per token over all CTAs
  int ncta[NEXP];             // CTAs per active expert (index into le)
  int rt_e[64], rt_j[64];     // route r = 8 t + k: local expert (NEXP if not local) and its slot
  float rt_w[64];
  int ncomb, comb[2 * MAXB];  // tokens this CTA combines
  int early;                  // slot 0's W13 unit was requested during the routing
  int cr_n, cr_k1, cr_e[TOPK], cr_j[TOPK], cr_t[TOPK];  // combine pass: routes (expert, slot, token index)
  float cr_w[TOPK];
  float gs1[NEXP], gs2[NEXP];
  float cred[NCW][TOPK];      // combine: per-warp sums of squares per route
  FDesc pdesc[NPART];
  alignas(16) __nv_bfloat16 inter[MAXB][MAXFP];  // SwiGLU features of this CTA's slices [token][column]
};

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;
constexpr int STG_OFF = PART_OFF + NPART * NCW * 32 * 16;         // per warp 2 x [4 blocks][8 columns][16 rows] fp32
constexpr int BAR_OFF = STG_OFF + NCW * 2 * 512 * 4;
constexpr int NBARS = 2 * NSLOT + 2 * NPART + 2;  // full, empty per slot; part full / empty; slice ready
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(FDesc) + 15) / 16 * 16;
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(FSched);
static_assert(SMEM_BYTES <= 232448, "shared memory");

struct FParams {
  const __nv_bfloat16* x;
  const int* ids;
  const float* topw;
  int M, local_start;
  const uint8_t* w1;     // [32][512][36864] W13 units
  const uint8_t* w2f;    // [32][32 rb][256 c][8 m][144] W2 blocks
  const float* gs1;      // global scales x 2^7
  const float* gs2;
  const float* postw;    // 1 + post_norm_w
  float* y;              // [32][8][4096] partial expert outputs (zero between calls)
  int* tcnt;             // [8] contributions per token (zero between calls)
  const int* split;      // per %smid: cumulative share of the work (2^20 fixed point) by measured SM bandwidth
  int nsm;
  __nv_bfloat16* out;
};

#ifdef FTRACE
__device__ unsigned long long g_ftrace[132 * 32];
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define FTR(slot) do { g_ftrace[blockIdx.x * 32 + (slot)] = gtime(); } while (0)
#define g_ftrace_n(v) (g_ftrace[blockIdx.x * 32 + 8] = (unsigned long long)(v))
#else
#define FTR(slot) do {} while (0)
#define g_ftrace_n(v) do {} while (0)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(lane)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive_release(uint32_t bar) {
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
__device__ __forceinline__ void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bulk_red_add(float* gdst, uint32_t ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(gdst), "r"(ssrc), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void red_add(float* p, float v) {
#ifndef FDBG_NORED
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#endif
}
// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (with the 2^126 code bias, code * scale = value * 2^-7)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// one lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}

// W13 unit: this warp's K slice (granules 4 warp .. 4 warp + 3) of one m-tile, B (x rows) in registers
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                          float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * 4 * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < 4; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}

// this warp's 512-K slice of the x rows of expert e's tokens (zero columns past its count)
__device__ __forceinline__ void load_bx(const FParams& p, const FSched& S, int e, int warp, int lane, uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const bool valid = g < S.cnt[e];
  const int t = valid ? S.tok[e][g] : 0;
  const __nv_bfloat16* src = p.x + (size_t)t * HD + warp * 512 + 16 * c;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
    bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
  }
}

// W2 slot MMAs, K 128-row blocks: two chunks per iteration, every shared-memory load of the iteration issued before
// the decodes (no branches between blocks, so the blocks' chains overlap); K == 1 alternates two accumulators
template <int K>
__device__ __forceinline__ void w2_mma(const unsigned char* wp, const __nv_bfloat16* irow, int fb, int nc, int lane,
                                       float (&acc)[4][4]) {
  const int g = lane >> 2;
#pragma unroll 1
  for (int c = 0; c < nc; c += 2) {
    const bool two = c + 1 < nc;
    uint32_t b0[2], b1[2], q[2][K], sv[2][K];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int cc = two ? c + h : c;  // odd count: the last chunk is loaded twice, its second MMA skipped
      b0[h] = *reinterpret_cast<const uint32_t*>(irow + fb + 16 * cc);
      b1[h] = *reinterpret_cast<const uint32_t*>(irow + fb + 16 * cc + 8);
#pragma unroll
      for (int r = 0; r < K; r++) {
        const unsigned char* blk = wp + (r * nc + cc) * RB2;
        q[h][r] = *reinterpret_cast<const uint32_t*>(blk + lane * 4);
        sv[h][r] = *reinterpret_cast<const uint16_t*>(blk + 128 + 2 * g);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int r = 0; r < K; r++) {
        uint32_t a0, a1, a2, a3;
        dequant(q[h][r], scale2(sv[h][r], 0), scale2(sv[h][r], 1), a0, a1, a2, a3);
        if (h == 0 || two) mma16816(acc[K == 1 ? h : r], a0, a1, a2, a3, b0[h], b1[h]);
      }
    }
  }
}

// W2 slot: this warp's m-tile of each 128-row block in the slot, all of the slot's 16-K chunks, B = this CTA's inter
// features; the partial output rows are added into y
__device__ __forceinline__ void w2_slot(const FParams& p, const FSched& S, const FDesc& d, const unsigned char* sp,
                                        float* stg_base, int& wfl, int warp, int lane) {
  const int g = lane >> 2, cq = lane & 3;
  const int fb = S.sl_f0[d.sl] + 16 * (d.c0 - S.sl_q0[d.sl]) + 2 * cq;
  const __nv_bfloat16* irow = &S.inter[g][0];
  float acc[4][4];
#pragma unroll
  for (int r = 0; r < 4; r++)
#pragma unroll
    for (int k = 0; k < 4; k++) acc[r][k] = 0.f;
  const unsigned char* wp = sp + warp * BLK2;
  if (d.nrb == 4) w2_mma<4>(wp, irow, fb, d.nc, lane, acc);
  else if (d.nrb == 2) w2_mma<2>(wp, irow, fb, d.nc, lane, acc);
  else {
    w2_mma<1>(wp, irow, fb, d.nc, lane, acc);
#pragma unroll
    for (int k = 0; k < 4; k++) acc[0][k] += acc[1][k];
  }
  // y[e][block][column][128 rows]: this warp's 16 rows of each block, per token column, staged and added with one
  // bulk reduction each (the TMA unit does the fp32 adds in L2)
  const int N = S.cnt[d.e];
  const int j0 = 2 * cq, j1 = j0 + 1;
  float* stg = stg_base + (warp * 2 + (wfl & 1)) * 512;
#ifndef FDBG_NOWAITR
  if (lane == 0) bulk_wait_read1();  // the bulk adds that read this buffer two flushes ago are done reading
#endif
  __syncwarp();
#pragma unroll
  for (int r = 0; r < 4; r++) {
    if (r < d.nrb) {
      stg[(r * 8 + j0) * 16 + g] = acc[r][0];
      stg[(r * 8 + j0) * 16 + g + 8] = acc[r][2];
      stg[(r * 8 + j1) * 16 + g] = acc[r][1];
      stg[(r * 8 + j1) * 16 + g + 8] = acc[r][3];
    }
  }
  fence_proxy_async_smem();
  __syncwarp();
#ifdef FDBG_NOFLUSH
  if (lane == 0 && stg[0] == 12345.f) {
#else
  if (lane == 0) {
#endif
    for (int r = 0; r < d.nrb; r++) {
      const int rb = (d.mt + r) & 31;
      for (int j = 0; j < N; j++)
        bulk_red_add(p.y + (size_t)((d.e * 32 + rb) * MAXB + j) * 128 + warp * 16, smem_u32(stg + (r * 8 + j) * 16), 64);
    }
    bulk_commit();
  }
  wfl++;
}

// consumers -> reducer: partial sums of a W13 unit (or the stop marker)
__device__ __forceinline__ void post(FSched& S, float4* part, uint32_t bars_s, int na, const FDesc& d, const float* acc,
                                     int warp, int lane) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (2 * NSLOT + b) * 8, pempty = bars_s + (2 * NSLOT + NPART + b) * 8;
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
  if (acc != nullptr) part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  // every lane's partial must be visible to the reducer: warp barrier, then a release arrival
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}

// the CTA's work items in order: W13 units of every slice, then the W2 slots of every slice
__device__ void producer(const FParams& p, FSched& S, FDesc* descs, uint32_t ring_s, uint32_t bars_s) {
  const uint64_t pol = l2_evict_first();
  int n = 0;
  const int skip = S.early;  // item 0 was issued by thread 0 during the routing
  auto slot_for = [&](int n_) {
    const int slot = n_ % NSLOT;
    mbar_wait(bars_s + (NSLOT + slot) * 8, ((n_ / NSLOT) & 1) ^ 1);
    return slot;
  };
  for (int s = 0; s < S.nsl; s++) {
    const int e = S.sl_e[s], m1 = 2 * S.sl_q1[s];
#pragma unroll 1
    for (int mt = 2 * S.sl_q0[s]; mt < m1; mt++, n++) {
      if (n < skip) continue;
      const int slot = slot_for(n);
      FDesc d;
      d.kind = 1; d.e = e; d.mt = mt; d.nrb = 0; d.c0 = 0; d.nc = 0; d.sl = s; d.last = mt == m1 - 1;
      descs[slot] = d;
      const uint32_t full = bars_s + slot * 8;
      mbar_expect_tx(full, STAGE);
      tma_load_ef(ring_s + slot * STAGE, p.w1 + ((size_t)e * NMT1 + mt) * STAGE, STAGE, full, pol);
    }
  }
  for (int s = 0; s < S.nsl; s++) {
    const int e = S.sl_e[s], q0 = S.sl_q0[s], q1 = S.sl_q1[s];
#pragma unroll 1
    for (int c0 = q0; c0 < q1; c0 += 32) {
      const int nc = min(32, q1 - c0);
      const int k = nc <= 8 ? 4 : nc <= 16 ? 2 : 1;  // 128-row blocks per slot (k nc chunks <= 32 blocks of 1152 B)
      const int rot = (blockIdx.x * k) & 31;         // CTAs start at different rows: spread the atomics
#pragma unroll 1
      for (int i = 0; i < 32; i += k, n++) {
        const int slot = slot_for(n);
        const int rb = (i + rot) & 31;
        FDesc d;
        d.kind = 2; d.e = e; d.mt = rb; d.nrb = k; d.c0 = c0; d.nc = nc; d.sl = s; d.last = 0;
        descs[slot] = d;
        const uint32_t full = bars_s + slot * 8;
        mbar_expect_tx(full, (uint32_t)(k * nc * RB2));
        for (int r = 0; r < k; r++)
          tma_load_ef(ring_s + slot * STAGE + r * nc * RB2, p.w2f + (((size_t)e * 32 + ((rb + r) & 31)) * 256 + c0) * RB2,
                      nc * RB2, full, pol);
      }
    }
  }
  const int slot = slot_for(n);
  descs[slot].kind = 0;
  mbar_arrive(bars_s + slot * 8);
}

__device__ void consumer(const FParams& p, FSched& S, const FDesc* descs, const unsigned char* ring, float4* part,
                         float* stg, uint32_t bars_s, int warp, int lane) {
  int n = 0, na = 0, cur_e = -1, rdy = 0, wfl = 0;
  uint4 bq[8][2];
  if (S.nsl > 0) {  // the first expert's x rows, ahead of the first weights
    cur_e = S.sl_e[0];
    load_bx(p, S, cur_e, warp, lane, bq);
  }
  for (;;) {
    const int slot = n % NSLOT;
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
    const FDesc d = descs[slot];
    if (n == 0 && warp == 0 && lane == 0) FTR(2);
    if (d.kind == 0) break;
    if (d.kind == 1) {
      if (d.e != cur_e) {
        load_bx(p, S, d.e, warp, lane, bq);
        cur_e = d.e;
      }
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      post(S, part, bars_s, na++, d, acc, warp, lane);
    } else {
      if (!((rdy >> d.sl) & 1)) {
        if (warp == 0 && lane == 0 && rdy == 0) FTR(3);
        mbar_wait(bars_s + (2 * NSLOT + 2 * NPART + d.sl) * 8, 0);
        if (warp == 0 && lane == 0 && rdy == 0) FTR(4);
        rdy |= 1 << d.sl;
      }
#ifndef FDBG_NOW2
      w2_slot(p, S, d, ring + slot * STAGE, stg, wfl, warp, lane);
#endif
      __syncwarp();
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    }
    n++;
  }
  if (lane == 0) bulk_wait_all();  // this warp's partial outputs are in y
  if (warp == 0 && lane == 0) FTR(5);
  FDesc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
}

// reducer warp: per W13 unit, sum the 8 warps' partials and write its 8 SwiGLU features (x 8 token columns)
__device__ void reducer(FSched& S, float4* part, uint32_t bars_s, int lane) {
  const int g = lane >> 2, c = lane & 3;
  for (int n = 0;; n++) {
    const int b = n % NPART;
    const uint32_t pfull = bars_s + (2 * NSLOT + b) * 8, pempty = bars_s + (2 * NSLOT + NPART + b) * 8;
    mbar_wait(pfull, (n / NPART) & 1);
    const FDesc d = S.pdesc[b];
    if (d.kind == 0) break;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < NCW; w++) {
      const float4 t = part[(b * NCW + w) * 32 + lane];
      v[0] += t.x; v[1] += t.y; v[2] += t.z; v[3] += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(pempty);
    const float gsc = S.gs1[d.e];
    const int col = S.sl_f0[d.sl] + 8 * (d.mt - 2 * S.sl_q0[d.sl]) + g;
    const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;
    S.inter[2 * c][col] = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
    S.inter[2 * c + 1][col] = __float2bfloat16(gb / (1.f + __expf(-gb)) * ub);
    if (d.last) {
      __syncwarp();
      if (lane == 0) mbar_arrive_release(bars_s + (2 * NSLOT + 2 * NPART + d.sl) * 8);
      if (lane == 0 && d.sl == 0) FTR(9);
    }
  }
}

// The CTA's tokens (S.comb): out = sum over a token's local routes of topw * q / rms(q), q = gs2 * y * (1 + w).
// Compact on purpose (it runs once, at the very end, with its code fetched cold): rolled loops; every route's y slice
// goes to shared memory with cp.async in one round trip, then one barrier for all sums of squares. The y rows read
// are cleared for the next call. 256 threads (the consumer warps), 16 features each.
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ void combine_all(const FParams& p, FSched& S, int tid, float* qs) {
  const int warp = tid >> 5, lane = tid & 31;
  const int f = tid * 16, rb = f >> 7, fo = f & 127;
  float pw[16];
#pragma unroll
  for (int k = 0; k < 16; k += 4) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(p.postw + f + k));
    pw[k] = v.x; pw[k + 1] = v.y; pw[k + 2] = v.z; pw[k + 3] = v.w;
  }
  // passes of whole tokens with <= 8 routes (the staging ring holds 8 rows of q)
#pragma unroll 1
  for (int k0 = 0; k0 < S.ncomb;) {
  if (tid == 0) {  // routes of tokens k0 .. k1 - 1: (expert, slot, token index)
    int nr = 0, k1 = k0;
    for (; k1 < S.ncomb; k1++) {
      const int t = S.comb[k1];
      int c = 0;
      for (int k = 0; k < TOPK; k++) c += S.rt_e[t * TOPK + k] < NEXP;
      if (nr + c > TOPK) break;
      for (int k = 0; k < TOPK; k++) {
        const int r = t * TOPK + k;
        if (S.rt_e[r] < NEXP) { S.cr_e[nr] = S.rt_e[r]; S.cr_j[nr] = S.rt_j[r]; S.cr_w[nr] = S.rt_w[r]; S.cr_t[nr] = k1; nr++; }
      }
      p.tcnt[t] = 0;
    }
    S.cr_n = nr;
    S.cr_k1 = k1;
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  if (tid == 0) FTR(12);
  const int nr = S.cr_n, k1 = S.cr_k1;
#pragma unroll 1
  for (int i = 0; i < nr; i++) {
    const float* yr = p.y + (size_t)((S.cr_e[i] * 32 + rb) * MAXB + S.cr_j[i]) * 128 + fo;
#pragma unroll 1
    for (int k = 0; k < 4; k++) cp_async16(smem_u32(qs + i * HD + f + 4 * k), yr + 4 * k);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll 1
  for (int i = 0; i < nr; i++) {
    float* yr = p.y + (size_t)((S.cr_e[i] * 32 + rb) * MAXB + S.cr_j[i]) * 128 + fo;
    float* q = qs + i * HD + f;
    const float gsc = S.gs2[S.cr_e[i]];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const float v = q[k] * gsc * pw[k];
      q[k] = v;
      ss += v * v;
    }
#pragma unroll 1
    for (int k = 0; k < 4; k++) __stcg(reinterpret_cast<float4*>(yr) + k, make_float4(0.f, 0.f, 0.f, 0.f));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) S.cred[warp][i] = ss;
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  if (tid == 0) FTR(13);
#pragma unroll 1
  for (int k = k0; k < k1; k++) {
    float acc[16];
#pragma unroll
    for (int u = 0; u < 16; u++) acc[u] = 0.f;
#pragma unroll 1
    for (int i = 0; i < nr; i++) {
      if (S.cr_t[i] != k) continue;
      float tot = 0.f;
#pragma unroll 1
      for (int w = 0; w < NCW; w++) tot += S.cred[w][i];
      const float sc = S.cr_w[i] * rsqrtf(tot * (1.f / HD) + 1e-8f);
      const float* q = qs + i * HD + f;
#pragma unroll
      for (int u = 0; u < 16; u++) acc[u] += sc * q[u];
    }
    uint32_t pk[8];
#pragma unroll
    for (int u = 0; u < 8; u++)
      pk[u] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16(acc[2 * u])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(acc[2 * u + 1])) << 16);
    uint4* o = reinterpret_cast<uint4*>(p.out + (size_t)S.comb[k] * HD + f);
    o[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    o[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
  }
  k0 = k1;
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // S.cr_*, S.cred and the staged rows are reused
  }
}

__global__ void __launch_bounds__(NTHREADS, 1) fused_kernel(const FParams p) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  float* stg = reinterpret_cast<float*>(smem + STG_OFF);
  FDesc* descs = reinterpret_cast<FDesc*>(smem + DESC_OFF);
  FSched& S = *reinterpret_cast<FSched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  const int np = p.M * TOPK;  // <= 64
  if (tid == 0) FTR(0);
  if (warp == 0) {
    // routing ids first (their DRAM round trip overlaps the barrier set-up)
    const int r0 = lane, r1 = lane + 32;
    int e0 = NEXP, e1 = NEXP;
    float w0 = 0.f, w1 = 0.f;
    if (r0 < np) { const int v = __ldg(p.ids + r0) - p.local_start; if ((unsigned)v < (unsigned)NEXP) e0 = v; w0 = __ldg(p.topw + r0); }
    if (r1 < np) { const int v = __ldg(p.ids + r1) - p.local_start; if ((unsigned)v < (unsigned)NEXP) e1 = v; w1 = __ldg(p.topw + r1); }
    const float gs1v = __ldg(p.gs1 + lane), gs2v = __ldg(p.gs2 + lane);
    if (lane == 0) {
      for (int s = 0; s < NSLOT; s++) {
        mbar_init(bars_s + s * 8, 1);
        mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      }
      for (int i = 0; i < NPART; i++) {
        mbar_init(bars_s + (2 * NSLOT + i) * 8, NCW);
        mbar_init(bars_s + (2 * NSLOT + NPART + i) * 8, 1);
      }
      mbar_init(bars_s + (2 * NSLOT + 2 * NPART) * 8, 1);
      mbar_init(bars_s + (2 * NSLOT + 2 * NPART + 1) * 8, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    S.cnt[lane] = 0;
    S.ncta[lane] = 0;
    if (lane < MAXB) S.target[lane] = 0;
    S.gs1[lane] = gs1v;
    S.gs2[lane] = gs2v;
    __syncwarp();
    // per local expert, its routes in token order: routes 0..31, then 32..63 (rank among equal experts by lane)
    {
      const unsigned m = __match_any_sync(FULL, e0);
      const int rank = __popc(m & ((1u << lane) - 1));
      if (e0 < NEXP) { S.tok[e0][rank] = r0 / TOPK; S.tw[e0][rank] = w0; }
      if (e0 < NEXP && rank == 0) S.cnt[e0] = __popc(m);
      S.rt_e[r0] = e0; S.rt_j[r0] = rank; S.rt_w[r0] = w0;
    }
    __syncwarp();
    {
      const unsigned m = __match_any_sync(FULL, e1);
      const int rank = __popc(m & ((1u << lane) - 1));
      const int base = e1 < NEXP ? S.cnt[e1] : 0;
      __syncwarp();
      if (e1 < NEXP) { S.tok[e1][base + rank] = r1 / TOPK; S.tw[e1][base + rank] = w1; }
      if (e1 < NEXP && rank == 0) S.cnt[e1] = base + __popc(m);
      S.rt_e[r1] = e1; S.rt_j[r1] = base + rank; S.rt_w[r1] = w1;
    }
    __syncwarp();
    const int c = S.cnt[lane];
    const unsigned act = __ballot_sync(FULL, c > 0);
    const int E = __popc(act);
    if (c > 0) S.le[__popc(act & ((1u << lane) - 1))] = lane;
    __syncwarp();
    // this CTA's pairs [p0, p1) of the 256 E (expert, 16-feature) pairs
    const int P = 256 * E;
    if (lane == 0) {
      S.E = E;
      S.early = 0;
      S.ncomb = 0;
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      // this SM's share of the work in proportion to its measured streaming bandwidth (SMs differ systematically)
      const int p0 = (int)(((long long)P * __ldg(p.split + smid)) >> 20), p1 = (int)(((long long)P * __ldg(p.split + smid + 1)) >> 20);
      int nsl = 0;
      if (p1 > p0) {
        const int i0 = p0 / 256, i1 = (p1 - 1) / 256;
        S.sl_e[0] = S.le[i0]; S.sl_q0[0] = p0 - 256 * i0; S.sl_q1[0] = min(p1, 256 * (i0 + 1)) - 256 * i0;
        S.sl_f0[0] = 0;
        nsl = 1;
        if (i1 > i0) {
          S.sl_e[1] = S.le[i1]; S.sl_q0[1] = 0; S.sl_q1[1] = p1 - 256 * i1;
          S.sl_f0[1] = 16 * (S.sl_q1[0] - S.sl_q0[0]);
          nsl = 2;
        }
        // the first weights now, ahead of the rest of the set-up (the producer's code is still cold)
        FDesc d;
        d.kind = 1; d.e = S.sl_e[0]; d.mt = 2 * S.sl_q0[0]; d.nrb = 0; d.c0 = 0; d.nc = 0; d.sl = 0;
        d.last = d.mt == 2 * S.sl_q1[0] - 1;
        descs[0] = d;
        mbar_expect_tx(bars_s, STAGE);
        tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE, STAGE, bars_s, l2_evict_first());
        S.early = 1;
      }
      S.nsl = nsl;
    }
    // contributions per token: the CTAs (SMs) whose range overlaps each of its experts
    for (int sm = lane; sm < p.nsm; sm += 32) {
      const int q0 = (int)(((long long)P * __ldg(p.split + sm)) >> 20), q1 = (int)(((long long)P * __ldg(p.split + sm + 1)) >> 20);
      if (q1 > q0)
        for (int i = q0 / 256; i <= (q1 - 1) / 256; i++) atomicAdd(&S.ncta[i], 1);
    }
    __syncwarp();
    if (lane < E) {
      const int e = S.le[lane], ncta = S.ncta[lane];
      for (int j = 0; j < S.cnt[e]; j++) atomicAdd(&S.target[S.tok[e][j]], ncta);
    }
    // a token with no local route: its output row is zero (written by CTA t)
    if (b < p.M) {
      const unsigned loc = __ballot_sync(FULL, (r0 >> 3) == b ? e0 < NEXP : (r1 >> 3) == b ? e1 < NEXP : false);
      if (loc == 0) {
        uint4* o = reinterpret_cast<uint4*>(p.out + (size_t)b * HD);
        for (int i = lane; i < HD / 8; i += 32) o[i] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  __syncthreads();
  if (tid == 0) FTR(1);
#ifdef FTRACE
  if (tid == 0) {
    g_ftrace[blockIdx.x * 32 + 16] = S.nsl;
    g_ftrace[blockIdx.x * 32 + 17] = S.nsl > 0 ? S.sl_q1[0] - S.sl_q0[0] + (S.nsl > 1 ? S.sl_q1[1] - S.sl_q0[1] : 0) : 0;
    g_ftrace[blockIdx.x * 32 + 18] = S.nsl > 0 ? S.cnt[S.sl_e[0]] : 0;
    g_ftrace[blockIdx.x * 32 + 19] = S.nsl > 1 ? S.cnt[S.sl_e[1]] : 0;
    g_ftrace[blockIdx.x * 32 + 20] = S.nsl > 0 ? S.sl_e[0] : 0;
  }
#endif
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s);
      __syncwarp();
    } else if (warp == W_RED) {
      reducer(S, part, bars_s, lane);
    } else if (warp == W_RED + 1) {
      for (int i = lane; i < HD * 4 / 128; i += 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char*>(p.postw) + i * 128));
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
    consumer(p, S, descs, ring, part, stg, bars_s, warp, lane);
    // this warp's bulk additions to y are complete (consumer end); make them visible GPU-wide before counting
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __threadfence();
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (tid == 0) FTR(6);
    if (warp == 0) {
      // one (slice, token) contribution per lane, all counted at once; the last contributor of a token combines it
      int k = lane, t = -1;
      for (int s = 0; s < S.nsl; s++) {
        const int e = S.sl_e[s];
        if (t < 0 && k < S.cnt[e]) t = S.tok[e][k];
        if (t < 0) k -= S.cnt[e];
      }
      bool last = false;
      if (t >= 0) last = atomicAdd(p.tcnt + t, 1) + 1 == S.target[t];
      const unsigned lm = __ballot_sync(FULL, last);
      if (last) S.comb[__popc(lm & ((1u << lane) - 1))] = t;
      if (lane == 0) S.ncomb = __popc(lm);
      __threadfence();
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
#ifndef FDBG_NOCOMB
    if (tid == 0 && S.ncomb > 0) FTR(10);
    combine_all(p, S, tid, reinterpret_cast<float*>(ring));
    if (tid == 0 && S.ncomb > 0) FTR(11);
#else
    if (tid == 0) for (int i = 0; i < S.ncomb; i++) p.tcnt[S.comb[i]] = 0;
#endif
    if (tid == 0) { FTR(7); g_ftrace_n(S.ncomb); }
  }
}

}  // namespace

void fused_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                   torch::Tensor w2f, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor y,
                   torch::Tensor tcnt, torch::Tensor split, torch::Tensor out, int64_t grid) {
  FParams p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = (int)local_start;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2f = w2f.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.y = y.data_ptr<float>();
  p.tcnt = tcnt.data_ptr<int>();
  p.split = split.data_ptr<int>();
  p.nsm = (int)split.numel() - 1;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    init = true;
  }
  fused_kernel<<<(int)grid, NTHREADS, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
}

// prepare(): every SM streams the same bytes through a 4 x 36 KB TMA ring at once; per SM: %smid and elapsed ns
__global__ void __launch_bounds__(64, 1) calib_kernel(const uint8_t* buf, long long per_cta, long long* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = smem_u32(sm), bars = base + NSLOT * STAGE;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (NSLOT + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int n = (int)(per_cta / STAGE);
  const uint8_t* my = buf + (long long)blockIdx.x * per_cta;
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  if (warp == 1 && lane == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < n; i++) {
      if (i >= NSLOT) mbar_wait(bars + (NSLOT + s) * 8, ph ^ 1);
      mbar_expect_tx(bars + s * 8, STAGE);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(base + s * STAGE), "l"(my + (long long)i * STAGE), "r"(STAGE), "r"(bars + s * 8) : "memory");
      if (++s == NSLOT) { s = 0; ph ^= 1; }
    }
  } else if (warp == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < n; i++) {
      mbar_wait(bars + s * 8, ph);
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + (NSLOT + s) * 8);
      if (++s == NSLOT) { s = 0; ph ^= 1; }
    }
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (lane == 0) {
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      out[blockIdx.x * 2] = smid;
      out[blockIdx.x * 2 + 1] = (long long)(t1 - t0);
    }
  }
}
void sm_calib(torch::Tensor buf, int64_t per_cta, torch::Tensor out, int64_t grid) {
  const int smem = NSLOT * STAGE + 2 * NSLOT * 8;
  cudaFuncSetAttribute(calib_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  calib_kernel<<<(int)grid, 64, smem, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<uint8_t>(), per_cta,
                                                                          reinterpret_cast<long long*>(out.data_ptr()));
}
"""

FTRACE_CU = r"""
torch::Tensor get_ftrace() {
  auto t = torch::empty({132 * 32}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_ftrace, sizeof(unsigned long long) * 132 * 32, 0, cudaMemcpyDeviceToDevice);
  return t;
}
"""

FUSED_CPP = """
void fused_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                   torch::Tensor w2f, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor y,
                   torch::Tensor tcnt, torch::Tensor split, torch::Tensor out, int64_t grid);
void sm_calib(torch::Tensor buf, int64_t per_cta, torch::Tensor out, int64_t grid);
"""

_fext = None
FEXTRA = []


def fmodule():
    global _fext
    if _fext is None:
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + FEXTRA
        tr = "-DFTRACE" in FEXTRA
        _fext = load_inline("sub_lab23_fused" + "".join(f.replace("-D", "_").replace("=", "") for f in FEXTRA),
                            cpp_sources=FUSED_CPP + ("torch::Tensor get_ftrace();" if tr else ""),
                            cuda_sources=FUSED_SRC + (FTRACE_CU if tr else ""),
                            functions=["fused_forward", "sm_calib"] + (["get_ftrace"] if tr else []),
                            extra_cuda_cflags=flags, verbose=False)
    return _fext


def repack_w2f(w, sf, e5m3, place):
    """W2 of one expert: w uint8 [4096, 2048], sf e4m3 [4096, 256] -> uint8 [32 rb, 256 c, 8 m, 144]: block
    (rb, c, m) = rows 128 rb + 16 m + [0, 16), K [16 c, 16 c + 16): 128 B codes (lane l = 4 g + q: its 8 codes of
    the mma k-step, rows g and g + 8, K 16 c + 2 q + {0, 1, 8, 9}, bit positions as the W13 units') + 16 B scales
    (E5M3 of sf * 2^7) [g][rows g, g + 8]."""
    dev = w.device
    R, K = 4096, 4096
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, K).to(torch.int64)
    sfv = sf.float()
    codes = torch.where((sfv < 0).repeat_interleave(16, dim=1), codes ^ 8, codes)
    codes = torch.where((sfv == 0).repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
    sbytes = e5m3(sfv.abs()).to(torch.int64)
    lane = torch.arange(32, device=dev)
    g, q = lane // 4, lane % 4
    rb = torch.arange(32, device=dev).view(32, 1, 1, 1)
    c = torch.arange(256, device=dev).view(1, 256, 1, 1)
    m = torch.arange(8, device=dev).view(1, 1, 8, 1)
    rg = 128 * rb + 16 * m + g.view(1, 1, 1, 32)
    rh = rg + 8
    kb = 16 * c + 2 * q.view(1, 1, 1, 32)
    word = (place(codes[rg, kb], 6, 7, 8, 15) | place(codes[rg, kb + 1], 22, 23, 24, 31)
            | place(codes[rh, kb], 28, 29, 30, 5) | place(codes[rh, kb + 1], 12, 13, 14, 21)
            | place(codes[rg, kb + 8], 25, 26, 27, 2) | place(codes[rg, kb + 9], 9, 10, 11, 18)
            | place(codes[rh, kb + 8], 4, 0, 1, 3) | place(codes[rh, kb + 9], 20, 16, 17, 19))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)  # [32, 256, 8, 32]
    code_bytes = word.contiguous().view(torch.uint8).view(32, 256, 8, 128)
    gg = torch.arange(8, device=dev).view(1, 1, 1, 8, 1)
    hh = torch.arange(2, device=dev).view(1, 1, 1, 1, 2)
    srow = (128 * torch.arange(32, device=dev).view(32, 1, 1, 1, 1) + 16 * torch.arange(8, device=dev).view(1, 1, 8, 1, 1)
            + gg + 8 * hh)
    sc = sbytes[srow, torch.arange(256, device=dev).view(1, 256, 1, 1, 1)].to(torch.uint8)  # [32, 256, 8, 8, 2]
    scale_bytes = sc.contiguous().view(32, 256, 8, 16)
    return torch.cat([code_bytes, scale_bytes], dim=-1).contiguous()


def sm_split(device, reps=6, per_kb=1152):
    """Per-%smid share of the work by measured streaming bandwidth (all SMs streaming at once): a hardware property
    of this GPU (SMs in less populated GPCs get ~25% more DRAM bandwidth), measured once in prepare().
    Returns int32 [nsm + 1]: cumulative shares in 2^20 fixed point, indexed by %smid."""
    m = fmodule()
    grid = torch.cuda.get_device_properties(device).multi_processor_count
    per = per_kb * 1024
    buf = torch.randint(0, 256, (grid * per,), dtype=torch.uint8, device=device)
    flush = torch.empty(64 << 20, dtype=torch.float32, device=device)
    out = torch.zeros(grid * 2, dtype=torch.int64, device=device)
    bw = {}
    for _ in range(reps):
        flush.fill_(1.0)
        m.sm_calib(buf, per, out, grid)
        torch.cuda.synchronize()
        o = out.view(grid, 2).cpu().tolist()
        for smid, ns in o:
            bw.setdefault(int(smid), []).append(per / max(ns, 1))
    del buf, flush
    nsm = max(bw) + 1
    w = [sorted(bw[s])[len(bw[s]) // 2] if s in bw else 0.0 for s in range(nsm)]
    tot = sum(w)
    cum, acc = [], 0.0
    for s in range(nsm):
        cum.append(int(round(acc / tot * (1 << 20))))
        acc += w[s]
    cum.append(1 << 20)
    return torch.tensor(cum, dtype=torch.int32, device=device), w


_FDIAG = {
    "d1x2": (1, [1, 1]),
    "d1x3": (1, [1, 1, 1]),
    "d1x4": (1, [1, 1, 1, 1]),
    "bs4": (4, [2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
    "v1a": (8, [3, 2, 2, 1, 1, 1, 1, 1, 1]),
    "v1b": (8, [5, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1]),
}


def _fdiag_inputs(bs, counts):
    ids = torch.full((bs, 8), -1, dtype=torch.int64)
    fill = [0] * bs
    start = 0
    for e, c in enumerate(counts):
        for i in range(c):
            t = (start + i) % bs
            ids[t, fill[t]] = 3 * e % 32 if len(counts) < 11 else e
            fill[t] += 1
        start += c
    for t in range(bs):
        nxt = 32 + (t * 7) % 200
        while fill[t] < 8:
            ids[t, fill[t]] = nxt
            fill[t] += 1
            nxt += 1
    g = torch.Generator().manual_seed(1)
    x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
    w = torch.rand((bs, 8), generator=g)
    w = w / w.sum(-1, keepdim=True)
    return {"hidden_states": x.cuda(), "topk_ids": ids.to(torch.int32).cuda(), "topk_weights": w.float().cuda(),
            "config": {"local_start": 0, "local_count": 32}}


def _flab(state, weights):
    import time, statistics, threading
    global FEXTRA, _fext
    t0 = time.time()
    # traced build in a thread while the plain one compiles here
    tr_box = {}
    def build_tr():
        try:
            tr_box["m"] = load_inline("sub_lab23_fusedtr", cpp_sources=FUSED_CPP + "torch::Tensor get_ftrace();",
                                      cuda_sources=FUSED_SRC + FTRACE_CU, functions=["fused_forward", "sm_calib", "get_ftrace"],
                                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DFTRACE"],
                                      verbose=False)
        except Exception as ex:
            tr_box["m"] = ex
    th = threading.Thread(target=build_tr)
    th.start()
    m = fmodule()
    dev = "cuda"
    w2f = torch.empty((32, 32, 256, 8, 144), dtype=torch.uint8, device=dev)
    for e in range(32):
        w2f[e] = repack_w2f(weights["w2"][e], weights["w2_sf"][e], _e5m3, _place)
    y = torch.zeros((32 * 8 * 4096,), dtype=torch.float32, device=dev)
    tcnt = torch.zeros((8,), dtype=torch.int32, device=dev)
    th.join()
    print(f"flab: builds + repack {time.time() - t0:.0f}s (traced build: {'ok' if not isinstance(tr_box.get('m'), Exception) else repr(tr_box.get('m'))[:300]})", flush=True)
    # per-SM bandwidth (H200)
    for per_kb in (1152, 4608):
        split_w, wsm = sm_split(dev, reps=6, per_kb=per_kb)
        ws = sorted(x for x in wsm if x > 0)
        nfast = sum(1 for x in ws if x > 1.1 * ws[len(ws) // 2])
        print(f"flab: per-SM GB/s ({per_kb} KB each): min {ws[0]:.1f} med {ws[len(ws)//2]:.1f} max {ws[-1]:.1f} | fast SMs (>1.1x median) {nfast}: "
              + " ".join(f"{i}:{x:.1f}" for i, x in enumerate(wsm) if x > 1.1 * ws[len(ws) // 2]), flush=True)
    nsm = len(wsm)
    split_u = torch.tensor([int(round(i / nsm * (1 << 20))) for i in range(nsm)] + [1 << 20], dtype=torch.int32, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def fcall(mod, data, split):
        x = data["hidden_states"]
        o = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=dev)
        mod.fused_forward(x, data["topk_ids"], data["topk_weights"], 0, state["w1"], w2f, state["gs1"], state["gs2"],
                          state["postw"], y, tcnt, split, o, state["grid"])
        return o

    def bcall(data):
        return kernel_fn(data, state)

    summary = []
    for nm, (bs, counts) in _FDIAG.items():
        d = _fdiag_inputs(bs, counts)
        variants = [("v71", lambda: bcall(d)), ("fu", lambda: fcall(m, d, split_u)), ("fw", lambda: fcall(m, d, split_w))]
        graphs, ref = {}, None
        for tag, fn in variants:
            for _ in range(2):
                o = fn()
            torch.cuda.synchronize()
            if ref is None:
                ref = o.float()
            err = float((o.float() - ref).norm() / ref.norm().clamp(min=1e-12))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            graphs[tag] = (g, err)
        times = {t: [] for t in graphs}
        tags = list(graphs)
        for rep in range(40):
            for t in (tags if rep % 2 == 0 else tags[::-1]):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[t][0].replay(); b.record()
                times[t].append((a, b))
        torch.cuda.synchronize()
        med = {t: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for t, v in times.items()}
        line = f"flab {nm:5s}: " + " | ".join(f"{t} {med[t]:7.1f}" + f" (err {graphs[t][1]:.1e})" for t in tags)
        summary.append(line)
        print(line, flush=True)
        del graphs
        # y and the token counters must be clean after every call
        if not bool((y == 0).all()) or not bool((tcnt == 0).all()):
            print(f"flab {nm}: y/tcnt NOT CLEAN", flush=True)
    mt = tr_box.get("m")
    if mt is not None and not isinstance(mt, Exception):
        names = {1: "setup", 2: "data0", 3: "w2start", 5: "consdone", 6: "fenced", 7: "end", 10: "cmb0", 13: "cmbloads", 11: "cmb1"}
        for nm in ("d1x3", "v1a"):
            bs, counts = _FDIAG[nm]
            d = _fdiag_inputs(bs, counts)
            for split, stag in ((split_u, "u"), (split_w, "w")):
                for _ in range(2):
                    fcall(mt, d, split)
                torch.cuda.synchronize()
                flush.sum()
                torch.cuda.synchronize()
                fcall(mt, d, split)
                torch.cuda.synchronize()
                tr = mt.get_ftrace().view(132, 32).double()
                rel = (tr - tr[:, 0].min()) / 1000.0
                line = f"ftl {nm:5s} {stag}:"
                for k, kn in names.items():
                    col = rel[:, k]
                    col = col[(col > 0) & (col < 1000)]
                    line += f" {kn} {col.min():.1f}/{col.median():.1f}/{col.max():.1f}" if len(col) else f" {kn} -"
                print(line, flush=True)
    for line in summary:
        print(line.replace("flab ", "fsum ", 1), flush=True)


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    assert cfg["local_count"] == LOCAL
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert M <= MAX_M
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    _module().moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                          state["w1"], state["w2"], state["gs1"], state["gs2"], state["postw"], state["inter"],
                          state["zbuf"], out, state["ctrl"], state["xp"], state["ip"], state["grid"], RR)
    return out
