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

import re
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
#ifndef NPART_N
#define NPART_N 4
#endif
constexpr int NPART = NPART_N;               // partial-sum buffers (consumers -> reducer)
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
#ifdef A16S
constexpr int WMIN = 17;                     // experts with at least this many tokens take the W path (9-16: A16 units)
#else
constexpr int WMIN = 9;                      // experts with at least this many tokens take the W path
#endif
#endif
#ifndef NSLOT_N
#define NSLOT_N 4
#endif
constexpr int NSLOT = NSLOT_N;
#ifndef MAXM_N
#define MAXM_N 512                           // tokens per launch (larger batches: consecutive launches; smem for the B16 tile)
#endif
constexpr int MAXM = MAXM_N;
constexpr int MAXPAIRS = MAXM * TOPK;
constexpr int NMT1 = 512, NMT2 = 256;        // m-tiles per expert: W13 (8 gate + 8 up rows each), W2
constexpr int CA = 8;                        // schedule cost of an A unit
#ifndef CA16
#define CA16 10                              // ... of an A16 unit (9-16 tokens: two MMAs per decoded word)
#endif
// A unit order: the A16 experts' units come first (higher counts); cumulative cost of the first u of them, and its
// inverse (the unit at cumulative cost c)
__device__ __forceinline__ int acost(int u, int n16u) {
#ifdef A16C
  return u <= n16u ? u * CA16 : n16u * CA16 + (u - n16u) * CA;
#else
  return u * CA;
#endif
}
__device__ __forceinline__ int aunit(int c, int n16u) {
#ifdef A16C
  const int c16 = n16u * CA16;
  return c <= c16 ? c / CA16 : n16u + (c - c16) / CA;
#else
  return c / CA;
#endif
}
#ifndef DQ_PER_CTA
#define DQ_PER_CTA 4                         // dynamic pool: A units per CTA (at most a quarter of the phase's)
#endif
#ifndef DQ_GRAB
#define DQ_GRAB p.dqgrab                     // pool units claimed per atomic (1 for bs 1: finer tail balance)
#endif
constexpr unsigned FULL = 0xffffffffu;

// control words in global memory (zero between calls)
constexpr int C_EXIT = 1, C_XPREP = 2, C_DQ = 4, C_CNT1 = 64, C_CNT2 = 96;
#ifdef PACK7
constexpr int XPREP_PER_CTA = NCW - 1;  // C_XPREP: one release per packing warp (consumer warps 1-7)
#else
constexpr int XPREP_PER_CTA = 1;
#endif
constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;  // ctrl: [unused 0, 256) [set 0] [set 1] [generation]  // C_DQ + ph: pool claims  // cnt1/cnt2: finished m-tiles per expert
constexpr int C_PREVN = 16;  // ctrl[C_PREVN + copy]: pairs (M * TOPK) of the last call that used that copy
constexpr size_t CROWS = (size_t)(MAXPAIRS + 1) * HD;  // elements per copy of inter / zbuf

#ifndef CLR_DELAY_NS
#define CLR_DELAY_NS 8000  // the helper's sentinel restore starts this long after its warp starts (off the startup burst)
#endif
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
  int fa;                        // FIRSTA: this CTA's phase-0 item 0 is A unit blockIdx.x (phases with W units)
  int rr;                    // Params::rr
  int wtr;                   // trace: first W unit traced
  int first;                 // phase 0's first A unit was issued by thread 0 right after the routing
  int cbase;                 // this call's control counters: ctrl[cbase + C_*] (two sets, alternating by call)
  int n16;                   // A16 experts (9-16 tokens): the first n16 experts of the A order
  int cpar;                  // this call's copy of inter / zbuf (the same parity as the counter set)
  size_t coff;               // its element offset
  int cdiff[136];            // cta_range scratch: W cost difference array over CTAs
  uint4 tscr[32];            // L1 touches (HTOUCH, LTOUCH): cp.async destination, never read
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
#ifdef ALLT
  unsigned short tp[NEXP][8];   // M <= 8: pair (8 t + slot) of token t with expert e, MAXPAIRS if t is not routed to e
#endif
};

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;             // partial sums [NPART][NCW][32 lanes] float4
constexpr int B16_OFF = PART_OFF + NPART * NCW * 32 * 16;
#ifdef A16S
// columns 8-15 of an A16 run: per consumer warp its 512-K slice of 8 tokens (1 KB per token), 16-B chunks XOR-swizzled
// by token (ldmatrix rows of 8 tokens hit 8 different bank groups)
constexpr int B16_BYTES = NCW * 8 * 1024;
#else
constexpr int B16_BYTES = 0;
#endif
#ifdef ALLT
// M <= XS_M: the x rows of all tokens, staged at kernel start (before any weights are requested); phase-0 B fragments
// come from here instead of global memory (no wait behind this SM's in-flight weight stages)
constexpr int XS_M = 2;
constexpr int XS_OFF = B16_OFF + B16_BYTES;
constexpr int XS_BYTES = XS_M * 4096 * 2;
#else
constexpr int XS_OFF = B16_OFF + B16_BYTES;
constexpr int XS_BYTES = 0;
#endif
constexpr int BAR_OFF = XS_OFF + XS_BYTES;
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
  int dqgrab;                // dynamic pool: A units claimed per atomic
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;      // two copies (by call parity) of [MAXPAIRS + 1][HD]
  __nv_bfloat16* zbuf;       // two copies, as inter
  __nv_bfloat16* out;
  int* ctrl;
  uint8_t* prevr;            // per copy: the local expert of every (token, slot) of the last call that used it
};

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#ifdef MOE_TRACE
__device__ unsigned long long g_trace[132 * 128];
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
// through L1 (.ca): another warp's later loads of these sectors hit L1 (bench/l1pf3.py: ~430 vs ~2900 cycles under the
// weight stream); .cg (above) bypasses L1
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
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
__device__ __forceinline__ void ldsm_x4w(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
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
  const int n16u = S.n16 * (ph == 0 ? NMT1 : NMT2), Atot = acost(nA, n16u);
  const int tau = (Atot + tw + G - 1) / G;
#ifdef FIRSTA
  const int Gp = ph == 0 ? min(G, nA) : 0;  // units [0, Gp): one first unit for each CTA b < Gp
#else
  const int Gp = 0;
#endif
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
    const int cap = max(0, tau - C - (bb < Gp ? CA : 0));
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
#ifdef A16C
  // capacities are A cost: scale them to the phase's A cost, then to units (A16 units cost CA16, the rest CA)
  const float f = total > 0 ? (float)Atot / (float)total : 0.f;
  const int a0 = min(nA, aunit(__float2int_rd((float)pre * f + 0.5f), n16u));
  const int a1 = (int)blockIdx.x == G - 1 ? nA : min(nA, aunit(__float2int_rd((float)(pre + cap) * f + 0.5f), n16u));
#else
  const float f = total > 0 ? (float)(nA - Gp) / (float)total : 0.f;
  const int a0 = Gp + min(nA - Gp, __float2int_rd((float)pre * f + 0.5f));
  const int a1 = (int)blockIdx.x == G - 1 ? nA : Gp + min(nA - Gp, __float2int_rd((float)(pre + cap) * f + 0.5f));
#endif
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
#ifdef A16S
  const int n16 = __popc(__ballot_sync(FULL, n > 8 && n < WMIN));
#else
  const int n16 = 0;
#endif
  if (lane == 0) S.n16 = n16;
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
      const int n16u = n16 * NMT1, cP = acost(P, n16u), cA = acost(nA, n16u);
      const int a0 = two ? aunit(b * cP / G, n16u) : aunit(b * cA / G, n16u);
      const int a1 = two ? aunit((b + 1) * cP / G, n16u) : aunit((b + 1) * cA / G, n16u);
      if (a1 > a0) {
        const int e = S.order[a0 / NMT1], mt = a0 % NMT1;
        mbar_expect_tx(bars_s, STAGE);
        tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * STAGE, STAGE, bars_s, l2_evict_first());
        TRACE(111);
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
#ifdef A16S
  S.nche[lane] = n > 8 && n < WMIN ? 2 : 1;  // an A16 unit posts (and counts) two 8-column halves
#else
  S.nche[lane] = 1;
#endif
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
    // no dynamic pool in a phase whose W units cover the grid (v16 / v32: the static cost-balanced ranges did better;
    // H200 lab39 and a peer's layer probe); phases with few or no W units keep it
#ifdef NOPOOLW
    const int D = nW > 0 ? 0 : min(nAll / 4, DQ_PER_CTA * G);
#else
    const int D = nW >= G ? 0 : min(nAll / 4, DQ_PER_CTA * G);
#endif
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;
#ifdef FIRSTA
    if (ph == 0) S.fa = nW > 0 && b < nA;
#endif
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
        const int n16u = n16 * NMT, cP = acost(P, n16u), cA = acost(nA, n16u);
        S.a0[ph] = aunit(b * cP / G, n16u);
        S.a1[ph] = aunit((b + 1) * cP / G, n16u);
        S.a2[ph] = aunit(cP + b * (cA - cP) / G, n16u);
        S.a3[ph] = aunit(cP + (b + 1) * (cA - cP) / G, n16u);
      } else {
        const int n16u = n16 * NMT, cA = acost(nA, n16u);
        S.a0[ph] = aunit(b * cA / G, n16u);
        S.a1[ph] = aunit((b + 1) * cA / G, n16u);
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

// Consumer warps 1-7 build the per-expert pair lists while warp 0 builds the schedule (it was on the consumers' start-up
// path, ~1.3 us of cold code). Same order as one list per expert in pair order; offsets from the counts directly.
__device__ void build_pairs7(Sched& S, const Params& p, int warp, int lane) {
  const int npairs = p.M * TOPK, wi = warp - 1;
  const int seg = ((npairs + NCW - 2) / (NCW - 1) + 31) / 32 * 32;
  const int beg = wi * seg, end = min(npairs, beg + seg);
  int off = S.cnt[lane];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, off, d);
    if (lane >= d) off += t;
  }
  off -= S.cnt[lane];  // exclusive prefix: this expert's first pair slot
  S.wcnt[wi][lane] = 0;
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[wi][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 5, %0;" ::"n"((NCW - 1) * 32) : "memory");
  {
    int base = off;
    for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];
    S.wpos[wi][lane] = base;
  }
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP) {
      const int rank = __popc(m & ((1u << lane) - 1));
      S.pairs[S.wpos[wi][e] + rank] = (unsigned short)i;
    }
    __syncwarp();
    if (e < NEXP && lane == __ffs(m) - 1) S.wpos[wi][e] += __popc(m);
    __syncwarp();
  }
}

__device__ __forceinline__ int ld_acquire_cta_c(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
// A items of phase ph exist? (waits for the range only when this CTA has no W items left to start with)
__device__ __forceinline__ int n_items(const Sched& S, int ph) {
  while (!ld_acquire_cta_c(&S.rready[ph])) __nanosleep(32);
#ifdef FIRSTA
  return (ph == 0 ? S.fa : 0) + S.nwb[ph] + S.a1[ph] - S.a0[ph] + S.a3[ph] - S.a2[ph];
#else
  return S.nwb[ph] + S.a1[ph] - S.a0[ph] + S.a3[ph] - S.a2[ph];
#endif
}

// item k of phase ph of this CTA: its A units first (contiguous range, or round robin without W units), then its
// W units (snake rows). A-first keeps W2 units last (their W13 units finish meanwhile) and gives the token packing
// time to finish before any W13 unit needs it.
__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {
  const int G = gridDim.x, b = blockIdx.x;
  d.stage = 0;
  d.boff = 0;
#ifdef FIRSTA
  if (ph == 0 && S.fa) {
    if (k == 0) {  // the fixed first unit: A unit b
      const int e = S.order[S.nwe + b / NMT1];
      d.kind = 1;
      d.e = e;
      d.mt = b % NMT1;
      d.col0 = 0;
      d.ncols = S.cnt[e];
      d.nv = 0;
      return;
    }
    k -= 1;
  }
#endif
  const int n1 = S.a1[ph] - S.a0[ph], na = n1 + S.a3[ph] - S.a2[ph];  // callers went through n_items (range ready)
#ifdef WFIRST
  // W units first: they are long (~23 A units each) and phase 1's W units wait for their expert's W13 units, so
  // starting them early keeps the CTAs that hold them from finishing last
  const int nwk = S.nwb[ph];
  const bool isw = k < nwk;
  if (!isw) k -= nwk;
  if (isw) {
    const int kw = k;
#else
  if (k >= na) {
    const int kw = k - na;
#endif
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
#ifdef DEPTHF
      // descriptor first (the slot is free): the loader sees the unit before the in-flight cap releases its weights,
      // so its L1 touches of the unit's token rows get that much more lead
      d.stage = st;
      descs[slot] = d;
      mbar_arrive(descb);
#endif
#ifdef DEPTH3A
      // phases without W units: at most 3 stages in flight (stage n-3 consumed first): the SM's response queue behind
      // the weights stays shorter for the B rows, counters and code fetched under it; W phases keep the full depth
      if (!w && S.nW[ph] == 0 && n >= 3) {
        const int m = n - 3;
        mbar_wait_s(bars_s + (NSLOT + m % NSLOT) * 8, (m / NSLOT) & 1);
      }
#endif
#ifdef DEPTHF
      // at most DEPTHF stages in flight (issued, not landed) in A stages; the ring keeps NSLOT slots of landed data.
      // Every other fetch of this SM (B rows, counters, code) waits behind the in-flight weight bytes: fewer of them,
      // shorter waits, as long as DEPTHF x 36 KB still covers the DRAM latency (bandwidth)
#ifdef DEPTHF_ALL
      if (!w && n >= DEPTHF) {
#else
      if (!w && S.nW[ph] == 0 && n >= DEPTHF) {
#endif
        const int m = n - DEPTHF;
        mbar_wait_s(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
      }
#endif
#ifndef DEPTHF
      d.stage = st;
      descs[slot] = d;
      mbar_arrive(descb);
#endif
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
        const int u = atomicAdd(p.ctrl + S.cbase + C_DQ, DQ_GRAB);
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
        const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + 1, DQ_GRAB);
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
#ifdef PIPECLAIM
    // the next claim is in flight while this one's units are emitted: the atomic's reply waits behind this SM's
    // in-flight weight stages (1.5-4 us), and every claimed batch is processed (claims are never dropped)
    if (D > 0) {
      int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
      while (u < D) {
        const int un = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
        for (int q = u; q < min(u + DQ_GRAB, D); q++) {
          Desc d;
          a_item(S, ph, j0 + q, d);
          emit(d, ph);
        }
        u = un;
      }
    }
#else
    while (D > 0) {
      const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
      if (u >= D) break;
      for (int q = u; q < min(u + DQ_GRAB, D); q++) {
        Desc d;
        a_item(S, ph, j0 + q, d);
        emit(d, ph);
      }
    }
#endif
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
#ifdef LTOUCH
        }
        // the unit's token rows into L1 (one 16-B .ca chunk per 32-B sector, up to 3 rows: L1 next to the ring),
        // 4 slots ahead of the consumers' B load; W2 rows only once their expert's W13 units are all done
        if (d.ncols <= 3 && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
          for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {
            const int r = i / (HD * 2 / 32), sct = i % (HD * 2 / 32);
            const int pair = S.pairs[S.off[d.e] + d.col0 + r];
            const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                                         : p.inter + S.coff + (size_t)pair * HD);
            cp_async16_ca(smem_u32(S.tscr + lane), row + sct * 32);
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
#else
          const int pair = S.pairs[S.off[d.e] + d.col0 + t];
          const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                                       : p.inter + S.coff + (size_t)pair * HD);
#pragma unroll
          for (int q = 0; q < 16; q++) prefetch_l1(row + ((lane & 3) * 16 + q) * 128);
#endif
        }
      }
      continue;
    }
    if (d.stage == 0 && lane == 0) {
      // ready: all packing done (W13) or the expert's W13 units complete (W2); acquire, then order for the async proxy
      const bool w13 = d.kind == 3;
      if (!w13 || !xready) {
        const int* ctr = w13 ? p.ctrl + S.cbase + C_XPREP : p.ctrl + S.cbase + C_CNT1 + d.e;
        const int target = w13 ? (int)gridDim.x * XPREP_PER_CTA : NMT1 * S.nche[d.e];
        int ns = 64;
        while (ld_acquire(ctr) < target) {
          __nanosleep(ns);
          ns = min(ns * 2, 512);
        }
        fence_proxy_async_global();
        if (w13 && !xready) TRACE(119);  // all CTAs' packing seen (first W13 token tile can go)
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

#ifdef PACK7
// prepack_x on consumer warps 1-7 (224 threads) at kernel start, right after their pair lists: they would otherwise
// wait for warp 0's schedule at the CTA barrier, and one helper warp packing after that barrier finished at ~8 us
__device__ void prepack_x7(const Params& p, const Sched& S, int t7) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x, NT = (NCW - 1) * 32;
#pragma unroll 1
  for (int base = blockIdx.x * NT; base < total; base += nw * NT) {
    const int i = base + t7;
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
#endif

// Helper warp: lane e polls expert e's completion counters (hints) and raises the CTA's ready flags.
__device__ void helper(const Params& p, Sched& S, int lane) {
#ifdef PACK7
  if (false) {
#else
  if (S.nwe > 0) {  // pack this CTA's share of the W13 token tiles off the consumers' path (they start A units)
#endif
    asm volatile("bar.sync 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the consumers' pair lists are built
    prepack_x(p, S, lane);
    __syncwarp();
    if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
    if (lane == 0) TRACE(116);  // this CTA's token packing published
  }
  const bool active = S.cnt[lane] > 0;
  const int t1 = NMT1 * S.nche[lane];
  bool done1 = !active;
  // Sentinel restore, off the critical path: this call's routing is recorded for the next call (its copy), and the
  // rows the previous call wrote in the other copy (which the next call uses) go back to 0xFFFF here, mid-call,
  // by every CTA's helper warp (pairs b, b + G, ...), instead of in the combine at the very end.
  const int npairs = p.M * TOPK, c = S.cpar, c2 = c ^ 1;
  // record: local expert, + 64 for a W expert (its W13 output goes to packed tiles: only its z rows are written)
  for (int i = blockIdx.x * 32 + lane; i < npairs; i += gridDim.x * 32) {
    const int e = S.eid[i];
    p.prevr[c * MAXPAIRS + i] = (uint8_t)(e < NEXP && S.cnt[e] >= WMIN ? e + 64 : e);
  }
  if (blockIdx.x == 0 && lane == 0) p.ctrl[C_PREVN + c] = npairs;
  const int np2 = ld_relaxed(p.ctrl + C_PREVN + c2);
  int pc = blockIdx.x;                          // next candidate pair of the previous call (this CTA's share)
  unsigned todo = 0, wmask = 0;                 // local pairs found in the current batch of 32 candidates (W experts)
  const unsigned long long t_clear = gtime() + CLR_DELAY_NS;
  bool clr_done = np2 <= (int)blockIdx.x;
#ifdef HTOUCH
  // Phase handoff: this CTA's first W2 units (the first expert of each phase-1 A range) load their inter rows behind
  // the SM's in-flight weights (~2-3 us). As soon as that expert's W13 count completes, pull the rows into L1 with
  // cp.async.ca (fire and forget, a scratch target) so the consumers' first B load hits L1.
  int te0 = -1, te1 = -1;
  if (S.nW[1] == 0 && ld_acquire_cta_c(&S.rready[1])) {
    if (S.a1[1] > S.a0[1]) te0 = S.order[S.nwe + S.a0[1] / NMT2];
    if (S.a3[1] > S.a2[1]) te1 = S.order[S.nwe + S.a2[1] / NMT2];
  }
  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds about 3 rows next to the weight ring)
    for (int t = 0; t < nc; t++) {
      const char* row = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)S.pairs[base + t] * HD);
#pragma unroll 4
      for (int k = lane; k < HD * 2 / 32; k += 32) cp_async16_ca(smem_u32(S.tscr + lane), row + k * 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#endif
  for (;;) {
    if (!clr_done && gtime() >= t_clear) {
      if (todo == 0) {  // next batch: one candidate per lane
        const int q = pc + lane * (int)gridDim.x;
        const int v = q < np2 ? p.prevr[c2 * MAXPAIRS + q] : NEXP;
        todo = __ballot_sync(FULL, (v & 63) < NEXP);
        wmask = __ballot_sync(FULL, v >= 64);
        if (todo == 0) {
          pc += 32 * gridDim.x;
          clr_done = pc >= np2;
        }
      }
      if (todo != 0) {  // one pair per poll period: its inter and z rows (8 KB each), 512 B per store
        const int l = __ffs(todo) - 1;
        todo &= todo - 1;
        const size_t row = (size_t)c2 * CROWS + (size_t)(pc + l * (int)gridDim.x) * HD;
        uint4* zr = reinterpret_cast<uint4*>(p.zbuf + row);
        uint4* ir = reinterpret_cast<uint4*>(p.inter + row);
        const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
        const bool aexp = !(wmask >> l & 1);
#pragma unroll 4
        for (int k = lane; k < HD / 8; k += 32) {
          zr[k] = sv;
          if (aexp) ir[k] = sv;
        }
        if (todo == 0) {
          pc += 32 * gridDim.x;
          clr_done = pc >= np2;
        }
      }
    }
    if (!done1 && ld_relaxed(p.ctrl + S.cbase + C_CNT1 + lane) >= t1) {
      *reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
      done1 = true;
    }
#ifdef HTOUCH
    if (te0 >= 0 && __shfl_sync(FULL, done1, te0)) { touch(te0); te0 = -1; }
    if (te1 >= 0 && __shfl_sync(FULL, done1, te1)) { touch(te1); te1 = -1; }
#endif
    if (__all_sync(FULL, done1) && clr_done) break;
#ifdef MOE_FR
    __nanosleep(64);
#else
    __nanosleep(200);
#endif
  }
}

__device__ __forceinline__ unsigned char* smem_dyn() {
  extern __shared__ __align__(128) unsigned char smem_d[];
  return smem_d;
}
__device__ __forceinline__ void load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
                                       uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const int kbase = warp * 512 + 16 * c;
#ifdef ALLT
  if (d.kind == 1 && p.M <= 8) {  // columns = tokens 0..M-1
    const bool v = g < p.M;
    if (p.M <= XS_M) {
      const uint4* xs = reinterpret_cast<const uint4*>(smem_dyn() + XS_OFF) + ((size_t)(v ? g : 0) * HD + kbase) / 8;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        bq[j][0] = v ? xs[j * 8] : make_uint4(0, 0, 0, 0);
        bq[j][1] = v ? xs[j * 8 + 1] : make_uint4(0, 0, 0, 0);
      }
    } else {
      const __nv_bfloat16* src = p.x + (size_t)(v ? g : 0) * HD + kbase;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        bq[j][0] = v ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
        bq[j][1] = v ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }
#endif
  const bool valid = g < d.ncols;
  const int pair = valid ? (int)S.pairs[S.off[d.e] + d.col0 + g] : 0;
  if (d.kind == 1) {
    const __nv_bfloat16* src = p.x + (size_t)(pair >> 3) * HD + kbase;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
  } else {
    const __nv_bfloat16* src = p.inter + S.coff + (size_t)pair * HD + kbase;
    // the expert's W13 count, polled in L2 by one lane (the helper's flag adds a poll period and a hop)
    if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) {
      if (lane == 0) {
        const int target = NMT1 * S.nche[d.e];
        int ns = 32;
        while (ld_relaxed(p.ctrl + S.cbase + C_CNT1 + d.e) < target) {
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
    src = p.inter + S.coff + (size_t)pair * HD;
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
#ifdef ALLT
  // M <= 8: a W13 A unit's 8 columns are the tokens 0-7, for every expert (B never reloads in phase 0); ncols 0 is
  // the reducer's dry pass (scratch row only)
  const bool allt = d.kind == 1 && p.M <= 8 && d.ncols > 0;
  const int pa = allt ? (int)S.tp[d.e][ca] : ca < d.ncols ? (int)S.pairs[base + min(ca, d.ncols - 1)] : MAXPAIRS;
  const int pb = allt ? (int)S.tp[d.e][cb] : cb < d.ncols ? (int)S.pairs[base + min(cb, d.ncols - 1)] : MAXPAIRS;
#else
  const int pa = ca < d.ncols ? (int)S.pairs[base + min(ca, d.ncols - 1)] : MAXPAIRS;
  const int pb = cb < d.ncols ? (int)S.pairs[base + min(cb, d.ncols - 1)] : MAXPAIRS;
#endif
  if (d.kind == 1) {
    const float gsc = S.gs1[d.e];
    const int f = 8 * d.mt + g;
    const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;
    __nv_bfloat16* inter = p.inter + S.coff;
    inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
    inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
  } else {
    const float gsc = S.gs2[d.e];
    const int f0 = 16 * d.mt + g, f1 = f0 + 8;
    const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;
    __nv_bfloat16* zbuf = p.zbuf + S.coff;
    zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
    zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
    zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
    zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
  }
  __syncwarp();
  if (lane == 0 && d.ncols > 0) atomicAdd(p.ctrl + S.cbase + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);  // ncols 0: dry pass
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
        p.zbuf[S.coff + row + f] = to_bf16(acc[4 * j + h] * w0);
        p.zbuf[S.coff + row + f + 8] = to_bf16(acc[4 * j + 2 + h] * w1);
      }
    }
  }
}

// W13 epilogue, staged: a W unit's 16 m-tiles are 128 inter features, i.e. exactly one W2 token-tile stage (NV x 256 B);
// each lane writes its values into a shared-memory copy of that tile (same layout), which is then copied out with
// coalesced 16-byte stores (the per-lane 2-byte global stores were scattered over the tile, and this code runs cold)
template <int NV>
__device__ __forceinline__ void epilogue_w13s(const Sched& S, const Desc& d, const float* acc, int mtl, unsigned char* T,
                                              int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = S.gs1[d.e];
  const int k = 8 * mtl + g;  // feature within the stage (mtl: m-tile within the unit)
  unsigned char* tile = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2;
  const int ks = 4 * (k >> 6) + (k >> 2 & 3);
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
                                      uint32_t ring_s, uint32_t bars_s, int n0, int warp, int lane, float4* part, int na) {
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
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(70 + 2 * st);  // stage: start waiting
#endif
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(71 + 2 * st);  // stage: data ready
#endif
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
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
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
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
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
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(70 + 2 * st);  // stage: start waiting
#ifdef MOE_WT
    const long long wt0 = clock64();
#endif
#endif
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(71 + 2 * st);  // stage: data ready
#ifdef MOE_WT
    const long long wt1 = clock64();
#endif
#endif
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
#ifdef WMMA16
    if constexpr (NV == 16) {
      // 16 tokens: mma.sync (m16n8k16, two n-tiles) instead of RS wgmma, whose ~20 issue cycles per instruction do not
      // overlap the decode; B from the stage's token tile by ldmatrix (K-major core matrices: per k-step two 8-token
      // groups 256 B apart, the two K halves 128 B apart: matrices (group, half) = (0,0) (0,1) (1,0) (1,1))
      const uint32_t tb = ring_s + slot * STAGE + wst(NV) + (lane >> 4) * 256 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
        const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
        for (int s = 0; s < 4; s++) {
          uint32_t A[8], b0, b1, b2, b3;
          ldsm_x4w(tb + (4 * jj + s) * (NV / 8) * 256, b0, b1, b2, b3);
          dequant(sel4(qa[jj], s), Sga, Sha, A[0], A[1], A[2], A[3]);
          dequant(sel4(qb[jj], s), Sgb, Shb, A[4], A[5], A[6], A[7]);
          mma16816(acc0, A[0], A[1], A[2], A[3], b0, b1);
          mma16816(acc0 + 4, A[0], A[1], A[2], A[3], b2, b3);
          mma16816(acc1, A[4], A[5], A[6], A[7], b0, b1);
          mma16816(acc1 + 4, A[4], A[5], A[6], A[7], b2, b3);
        }
      }
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      continue;
    }
#endif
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
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef MOE_WT
    if (warp == 0 && lane == 0 && st < 32 && !S.wtr) {
      const long long wt2 = clock64();
      TRACEV(60 + st, ((unsigned long long)min(wt1 - wt0, 0xFFFFFll) << 20) | (unsigned long long)min(wt2 - wt1, 0xFFFFFll));
    }
#endif
  }
#endif
#ifdef MOE_TRACE
  if (warp == 0 && lane == 0 && !S.wtr) { TRACE(118); const_cast<Sched&>(S).wtr = 1; }
#endif
  if (d.kind == 3) {
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13s<NV>(S, d, acc0, m0, T, lane);
    epilogue_w13s<NV>(S, d, acc1, m1, T, lane);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    const uint4* src = reinterpret_cast<const uint4*>(T);
    uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT) * NV * 256);
#pragma unroll
    for (int i = 0; i < NV / 16; i++) dst[i * NCW * 32 + warp * 32 + lane] = src[i * NCW * 32 + warp * 32 + lane];
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // the tile is read before the next partials land
  } else {
    epilogue_w<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);
  }
}

#ifdef A16S
// post one 8-column half of an A16 unit (columns col0 .. col0 + ncols - 1)
__device__ __forceinline__ void post_half(Sched& S, float4* part, uint32_t bars_s, int na, const Desc& d, int col0,
                                          int ncols, const float* acc, int warp, int lane) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
  part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) {
    S.pdesc[b] = d;
    S.pdesc[b].col0 = col0;
    S.pdesc[b].ncols = ncols;
  }
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}

// columns 8 .. ncols-1 of an A16 run into this warp's B16 tile (zeros past ncols), in the A path's k order: the tile chunk
// c = 8 j + 2 s + h (64-K block j, k-step s, B half h) of token row r sits at r * 1024 + ((c ^ r) << 4) and its word t
// holds the bf16 pair at K = 64 j + 16 t + 4 s + 2 h of the warp's 512-K slice (what lane t's B register holds for
// columns 0-7). Rows land in natural order by 16-B cp.async (one round trip), then each row is permuted in place
// through registers (word P = 8 t + 2 s + h of block j -> chunk 8 j + (P & 7), word P >> 3). W2 rows are checked
// for sentinels and re-read from L2 if stale.
__device__ __forceinline__ void fill_b16(const Params& p, Sched& S, const Desc& d, int warp, int lane, uint32_t tile) {
  const int base = S.off[d.e] + d.col0 + 8, nr = d.ncols - 8;
  for (int ns = 64;; ns = min(ns * 2, 512)) {
#pragma unroll 1
    for (int r = 0; r < 8; r++) {
      const uint32_t trow = tile + r * 1024;
      if (r >= nr) {
#pragma unroll
        for (int k = 0; k < 2; k++)
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(trow + (lane + 32 * k) * 16), "r"(0) : "memory");
        continue;
      }
      const int pair = S.pairs[base + r];
      const __nv_bfloat16* src = (d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + S.coff + (size_t)pair * HD) +
                                 warp * 512;
#pragma unroll
      for (int k = 0; k < 2; k++) cp_async16(trow + (lane + 32 * k) * 16, src + (lane + 32 * k) * 8);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    __syncwarp();
    bool stale = false;
#pragma unroll 1
    for (int r = 0; r < nr; r++) {
      const uint32_t trow = tile + r * 1024;
      uint32_t v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v[j]) : "r"(trow + 128 * j + 4 * lane));
        stale |= has_sent(v[j]);
      }
      __syncwarp();
#pragma unroll
      for (int j = 0; j < 8; j++)
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(trow + (((8 * j + (lane & 7)) ^ r) << 4) + 4 * (lane >> 3)), "r"(v[j])
                     : "memory");
    }
    __syncwarp();
    if (d.kind == 1 || !__any_sync(FULL, stale)) break;
    __nanosleep(ns);  // W2 rows still being written: read them again (cp.async.cg bypasses L1)
  }
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// one A16 unit: columns 0-7 from the B registers (acc0), columns 8-15 from the B16 tile by ldmatrix (acc1); one decode
// per word feeds both MMAs
__device__ __forceinline__ void stage_mma16s(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                             uint32_t tile, float (&acc0)[4], float (&acc1)[4]) {
  const unsigned char* piece = st_smem + warp * 4 * GRAN;
  const int lr = lane & 7, lj = lane >> 3;  // ldmatrix row (token 8 + lr) and matrix (k-step 2 * (lj >> 1), half lj & 1)
  const uint32_t trow = tile + lr * 1024;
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
      for (int s2 = 0; s2 < 4; s2 += 2) {
        const int q = 8 * G + 4 * jj + s2;  // k16 step within the warp's slice
        uint32_t c0, c1, c2, c3;
#ifdef DBG_NOLDSM  // timing bisect (wrong results): no B16 tile reads
        c0 = c1 = c2 = c3 = q;
#else
        ldsm_x4(trow + (((2 * q + lj) ^ lr) << 4), c0, c1, c2, c3);
#endif
#pragma unroll
        for (int u = 0; u < 2; u++) {
          const int s = s2 + u;
          uint32_t a0, a1, a2, a3;
          dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
          const uint4& b = bq[j][s >> 1];
          mma16816(acc0, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
          mma16816(acc1, a0, a1, a2, a3, u ? c2 : c0, u ? c3 : c1);
        }
      }
    }
  }
}
#endif

// post an item to the reducer: partial sums (A unit) or a W completion marker
#ifdef MOE_WS
__device__ unsigned long long g_wsp[132 * 8];
#endif
__device__ __forceinline__ void post(Sched& S, float4* part, uint32_t bars_s, int na, const Desc& d, const float* acc,
                                     int warp, int lane) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
#ifdef MOE_WS
  const unsigned long long pw0 = gtime();
#endif
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
#ifdef MOE_WS
  if (lane == 0) g_wsp[blockIdx.x * 8 + warp] += gtime() - pw0;
#endif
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
#ifdef MOE_IT2
  unsigned long long it2_w0 = 0, it2_dw = 0, it2_bl = 0;
#endif
#ifdef MOE_WS
  unsigned long long ws_dw = 0, ws_bl = 0, ws_mm = 0, ws_po = 0, ws_t = 0;
#endif
#ifdef A16T
  long long a16c[4] = {0, 0, 0, 0}, a16dw = 0, a16fill = 0, a16nf = 0;
  bool a16w = false;
#endif
  for (;;) {
    int slot = n % NSLOT;
#ifdef MOE_IT2
    it2_w0 = gtime();
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
#ifdef MOE_IT2
    it2_dw = gtime() - it2_w0;
#endif
    Desc d = descs[slot];
    if (d.kind == 0) break;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
    if (d.kind <= 2) {
      // a run of A units: the B fragments (this warp's 512-K slice of up to 8 tokens) stay in registers
      uint4 bq[8][2];
      int key_prev = -1, tok_prev = -2;
      for (;;) {
#ifdef DBG_ONEB  // timing bound (wrong results): B reloaded only when the phase changes, never at an expert switch
        const int key = d.kind << 24;
#else
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
#endif
        if (key != key_prev) {
          // W13 B fragments are the x rows of the unit's tokens: an expert with the same token columns (every expert
          // at bs 1) reuses them as they are; W2 rows (inter) belong to the (token, expert) pair and always reload
#ifdef A16S
          // (A16 units: columns 8-15 differ between experts: no reuse)
          const int tok = d.kind == 1 && d.ncols <= 8 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -2 - (d.ncols > 8);
#elif defined(ALLT)
          const int tok = d.kind == 1 && p.M <= 8 ? ((lane >> 2) < p.M ? (lane >> 2) : -1)
                        : d.kind == 1 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -1;
#else
          const int tok = d.kind == 1 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -1;
#endif
#ifdef MOE_IT2
          const unsigned long long it2_b0 = gtime();
#endif
#ifdef MOE_WS
          const unsigned long long wsb = gtime();
#endif
#ifdef A16S
          // (an A16 unit's columns 0-7 always reload: tok is -3 for every A16 expert)
          if (!(d.kind == 1 && d.ncols <= 8 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#else
          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#ifdef A16S
#ifndef DBG_NOFILL
#ifdef A16T
          const long long a16f0 = clock64();
#endif
          if (d.ncols > 8) fill_b16(p, S, d, warp, lane, ring_s - RING_OFF + B16_OFF + warp * 8192);
#ifdef A16T
          if (d.ncols > 8) { a16fill += clock64() - a16f0; a16nf++; }
#endif
#endif
#endif
#ifdef MOE_WS
          ws_bl += gtime() - wsb;
#endif
#ifdef MOE_IT2
          it2_bl = gtime() - it2_b0;
#endif
          key_prev = key;
          tok_prev = tok;
        }
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef MOE_WS
        const unsigned long long ws0 = gtime();
#endif
#ifdef A16S
        if (d.ncols > 8) {  // an A16 unit: two 8-column halves, two posts
          float acc1[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef A16T
          const long long a16t0 = clock64();
#endif
          stage_mma16s(ring + slot * STAGE, warp, lane, bq, ring_s - RING_OFF + B16_OFF + warp * 8192, acc, acc1);
          mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef A16T
          const long long a16t1 = clock64();
#endif
          post_half(S, part, bars_s, na++, d, d.col0, 8, acc, warp, lane);
#ifdef A16T
          const long long a16t2 = clock64();
#endif
          post_half(S, part, bars_s, na++, d, d.col0 + 8, d.ncols - 8, acc1, warp, lane);
#ifdef A16T
          const long long a16t3 = clock64();
          a16c[0] += a16t1 - a16t0; a16c[1] += a16t2 - a16t1; a16c[2] += a16t3 - a16t2; a16c[3] += 1;
          a16w = true;
#endif
          goto unit_done;
        }
#endif
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef MOE_WS
        const unsigned long long ws1 = gtime();
#endif
#ifdef MOE_IT2
        const unsigned long long it2_p0 = gtime();
#endif
        post(S, part, bars_s, na++, d, acc, warp, lane);
#ifdef MOE_WS
        ws_mm += ws1 - ws0;
        ws_po += gtime() - ws1;
#endif
#ifdef MOE_IT2
        {
          const unsigned long long t_ = gtime(), pw = t_ - it2_p0;
          auto q10 = [](unsigned long long v) { return (unsigned long long)min(v >> 5, 1023ull); };
          if (warp == 0 && lane == 0 && item < 100)
            TRACEV(10 + item, ((t_ & 0x3FFFFFFFFull) << 30) | (q10(it2_dw) << 20) | (q10(it2_bl) << 10) | q10(pw));
          it2_bl = 0;
        }
#endif
#ifdef A16S
      unit_done:;  // (A16 units join here; A16S builds do not support MOE_WS / MOE_IT2)
#endif
#ifdef MOE_TRACE
#if defined(MOE_IT2)
#elif defined(MOE_IT)
        if (warp == 0 && lane == 0 && item < 100) TRACEV(10 + item, (gtime() & ~7ull) | (unsigned)d.kind);
#elif !defined(MOE_RT)
        if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
#endif
        item++;
#endif
        n++;
        slot = n % NSLOT;
#ifdef MOE_IT2
        it2_w0 = gtime();
#endif
#ifdef MOE_WS
        const unsigned long long wsw = gtime();
#endif
#ifdef A16T
        const long long a16w0 = clock64();
#endif
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#ifdef A16T
        if (a16w) a16dw += clock64() - a16w0;
        a16w = false;
#endif
#ifdef MOE_WS
        ws_dw += gtime() - wsw;
        ws_t++;
#endif
#ifdef MOE_IT2
        it2_dw = gtime() - it2_w0;
#endif
        d = descs[slot];
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
        if (d.kind == 0 || d.kind > 2) break;  // (A16S: A8 and A16 units share this run loop)
      }
      if (d.kind == 0) break;
    }
    // a W unit (32 stages)
#ifdef MOE_TRACE
    const bool trw = !seenw;

#endif
#ifndef DBG_NOW
    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
    }
#endif
    n += wstages(d.nv);
#ifdef MOE_TRACE
#ifndef MOE_IT
    if (trw && warp == 0 && lane == 0) TRACEV(117, d.nv);
#endif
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
#ifdef MOE_IT
    if (warp == 0 && lane == 0 && item < 100) TRACEV(10 + item, (gtime() & ~7ull) | (unsigned)d.kind);
#elif !defined(MOE_RT)
    if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
#endif
    item++;
#endif
  }
#ifdef MOE_WS
  if (lane == 0) {
    TRACEV(10 + 4 * warp, ws_dw);
    TRACEV(11 + 4 * warp, ws_bl);
    TRACEV(12 + 4 * warp, ws_mm);
    TRACEV(13 + 4 * warp, ws_po);
    TRACEV(50 + warp, g_wsp[blockIdx.x * 8 + warp]);
    g_wsp[blockIdx.x * 8 + warp] = 0;
  }
#endif
#ifdef A16T
  if (lane == 0) {
    TRACEV(10 + 4 * warp, a16c[0]);
    TRACEV(11 + 4 * warp, a16c[1]);
    TRACEV(12 + 4 * warp, a16c[2]);
    TRACEV(13 + 4 * warp, a16c[3]);
    TRACEV(50 + warp, a16dw);
    TRACEV(60 + warp, a16fill);
    TRACEV(70 + warp, a16nf);
  }
#endif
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
#ifdef MOE_RT
    const unsigned long long rt0 = gtime();
#endif
    if (n >= 0) mbar_wait_s(pfull, (n / NPART) & 1);
#ifdef MOE_RT
    const unsigned long long rt1 = gtime();
    unsigned long long rt2 = rt1;
#endif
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
#ifdef MOE_RT
      rt2 = gtime();
#endif
      epilogue(p, S, d, lane, v);
#ifdef MOE_RT
      {
        const unsigned long long rt3 = gtime();
        auto q10 = [](unsigned long long v_) { return (unsigned long long)min(v_ >> 5, 1023ull); };
        if (lane == 0 && n >= 0 && n < 100)
          TRACEV(10 + n, ((rt3 & 0x3FFFFFFFFull) << 30) | (q10(rt1 - rt0) << 20) | (q10(rt2 - rt1) << 10) | q10(rt3 - rt2));
      }
#endif
    } else {
      if (d.kind == 3) {
        asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
        if (lane == 0) {
          __threadfence();
          atomicAdd(p.ctrl + S.cbase + C_CNT1 + d.e, WMT);
          *reinterpret_cast<volatile int*>(&S.w13_ack) = S.w13_ack + 1;
        }
      } else if (lane == 0) {
        atomicAdd(p.ctrl + S.cbase + C_CNT2 + d.e, WMT);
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
    const uint4* zb = reinterpret_cast<const uint4*>(p.zbuf + S.coff + (size_t)t * TOPK * HD + f);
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
#ifdef CLR_AT_END
    const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
#endif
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
#ifdef CLR_AT_END  // the old tail (A/B): clear this call's z / inter slices here as well
      uint4* zp = reinterpret_cast<uint4*>(p.zbuf + S.coff + (size_t)(t * TOPK + r) * HD + f);
      uint4* ip = reinterpret_cast<uint4*>(p.inter + S.coff + (size_t)(t * TOPK + r) * HD + f);
      zp[0] = sv; zp[1] = sv; ip[0] = sv; ip[1] = sv;
#endif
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
  // control counters: two sets alternating by call (generation = exits so far / CTAs); the previous call (stream
  // order: complete) used the other set, which this call clears for the next one -- no fence or last-CTA clean-up
  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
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
#ifdef ALLT
  for (int i = tid; i < NEXP * 8; i += NTHREADS) (&S.tp[0][0])[i] = (unsigned short)MAXPAIRS;
  // M <= XS_M: every token's x row into shared memory now, ahead of every weight stage of this SM
  // (consumer warps only: their cp.async.wait_all + named barrier before the consumer loop cover these copies)
  if (p.M <= XS_M && tid < NCW * 32) {
    for (int i = tid; i < p.M * (HD / 8); i += NCW * 32)
      cp_async16(smem_u32(smem + XS_OFF) + i * 16, reinterpret_cast<const uint4*>(p.x) + i);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
#endif
  if (tid == 0) { S.rr = p.rr; S.wtr = 0; S.early = 0; }
  __syncthreads();
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int i = tid + u * NTHREADS;
    const int le = idv[u] - p.local_start;
    if (i < npairs) S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
#ifdef ALLT
    if (p.M <= 8 && i < npairs && (unsigned)le < (unsigned)NEXP) S.tp[le][i >> 3] = (unsigned short)i;
#endif
  }
#pragma unroll 1
  for (int i = tid + 4 * NTHREADS; i < npairs; i += NTHREADS) {
    const int le = __ldg(p.ids + i) - p.local_start;
    S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
  }
  if (tid == 0) {
    S.cpar = (int)(gen / gridDim.x & 1u);
    S.cbase = CSET0 + CSET * S.cpar;
    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;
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
      // the combine's routing weights of this CTA's first 8 tokens (t = b, b + G, ...), async as well
      for (int i = tid - 32; i < 8 * TOPK; i += NCW * 32 - 32) {
        const int t = blockIdx.x + (i / TOPK) * gridDim.x;
        if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
    if (warp < NCW) {
      build_pairs7(S, p, warp, lane);
      if (warp == 1 && lane == 0) TRACE(112);
#ifdef PACK7
      asm volatile("bar.sync 4, %0;" ::"n"(NCW * 32) : "memory");  // warp 0's W layout (build_order) is published
      if (S.nwe > 0) {
        prepack_x7(p, S, tid - 32);
        __syncwarp();
        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
        if (warp == 1 && lane == 0) TRACE(116);
      }
#endif
    }
  }
  if (warp == 0) {
    build_order(S, lane, p, ring_s, bars_s);
    __syncwarp();
#ifdef PACK7
    asm volatile("bar.arrive 4, %0;" ::"n"(NCW * 32) : "memory");  // consumer warps 1-7 pack the W13 token tiles now
#endif
#ifdef FIRSTA
    // phase 0 with W units: every CTA's first item is A unit b (fixed before the cost-balanced ranges, which cover
    // the rest), so its weights go out now instead of after cta_range (~3 us later)
    if (lane == 0 && S.fa) {
      const int e = S.order[S.nwe + (int)blockIdx.x / NMT1], mt = (int)blockIdx.x % NMT1;
      mbar_expect_tx(bars_s, STAGE);
      tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * STAGE, STAGE, bars_s, l2_evict_first());
      S.early = 1;
      S.early_e = e;
      S.early_mt = mt;
    }
    __syncwarp();
#endif
    // phase 0's A range of a CTA with W units (cost-balanced) here too: on the reducer warp its cold code held the
    // first weights back by 3-5 us
    if (S.nW[0] > 0) cta_range_body(S, 0, lane);
    // The first weights: thread 0 claims slot 0 for phase 0's first A unit and starts its TMA here, before the
    // support warps begin: the producer's code is still cold.
    if (lane == 0) {
      S.first = 0;
#ifdef WFIRST
      if (S.a1[0] > S.a0[0] && S.nwb[0] == 0) {
#elif defined(FIRSTA)
      if (S.fa || S.a1[0] > S.a0[0]) {
#else
      if (S.a1[0] > S.a0[0]) {
#endif
        Desc d;
        get_item(S, 0, 0, d);
        descs[0] = d;
        mbar_arrive(bars_s + (2 * NSLOT) * 8);
        if (!S.early) {
          TRACE(115);  // thread 0's first weights (after build_order / cta_range)
          mbar_expect_tx(bars_s, STAGE);
          tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE, STAGE, bars_s, l2_evict_first());
        }
#ifdef MOE_DEBUG_EARLY
        else if (d.e != S.early_e || d.mt != S.early_mt || d.kind != 1) asm volatile("trap;");
#endif
        S.first = 1;
#ifdef EARLY2
        // the second slot too: the producer's own first stage comes ~2 us later (its code is cold)
        if (S.nW[0] == 0 && n_items(S, 0) > 1) {
          Desc d1;
          get_item(S, 0, 1, d1);
          descs[1] = d1;
          mbar_arrive(bars_s + (2 * NSLOT + 1) * 8);
          mbar_expect_tx(bars_s + 8, STAGE);
          tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)d1.e * NMT1 + d1.mt) * STAGE, STAGE, bars_s + 8, l2_evict_first());
          S.first = 2;
        }
#endif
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
#ifndef PACK7
    if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
#endif
    // epilogue constants: copied since kernel start (every thread's cp.async group, then the barrier)
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (warp == 0 && lane == 0) TRACE(113);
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
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");
  }
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
                 int64_t grid, int64_t rr) {
  Params p;
  p.prevr = prevr.data_ptr<uint8_t>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.xp = xp.data_ptr<uint8_t>();
  p.ip = ip.data_ptr<uint8_t>();
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = (int)local_start;
  p.rr = (int)rr;
  p.dqgrab = p.M == 1 ? 1 : 2;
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
  // at most MAXM tokens per launch (the pair lists live in shared memory): larger batches run as consecutive launches
  const int Mtot = (int)x.size(0);
  for (int t0 = 0; t0 < Mtot; t0 += MAXM) {
    p.M = min(MAXM, Mtot - t0);
    p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()) + (size_t)t0 * HD;
    p.ids = ids.data_ptr<int>() + (size_t)t0 * TOPK;
    p.topw = topw.data_ptr<float>() + (size_t)t0 * TOPK;
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + (size_t)t0 * HD;
    p.dqgrab = p.M == 1 ? 1 : 2;
    moe_kernel<<<(int)grid, NTHREADS, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p, tm1, tm2);
  }
}
"""

CPP_SRC = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
                 int64_t grid, int64_t rr);
"""

_ext = None


TRACE = False
RR = 0  # round-robin A-unit order in phases without W units
EXTRA_FLAGS = []
BASE_FLAGS = ["-DMOE_CW", "-DEARLY2", "-DDEPTHF=2", "-DLTOUCH", "-DHTOUCH", "-DDQ_GRAB=1", "-DDQ_PER_CTA=6", "-DWMMA16"]


def _module():
    global _ext
    if _ext is None:
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + (["-DMOE_TRACE"] if TRACE else []) + BASE_FLAGS + EXTRA_FLAGS
        _ext = load_inline("muse_moe_v118" + ("_trace" if TRACE else "") + "".join(re.sub(r"\W", "_", f.replace("-D", "_")) for f in EXTRA_FLAGS), cpp_sources=CPP_SRC + (TRACE_CPP if TRACE else ""),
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
        # 0xFFFF everywhere: rows not yet written in a call. Two copies, used by alternate calls; a call restores the
        # rows the previous call wrote in the other copy (its helper warps, mid-call)
        "inter": torch.full((2 * (MAX_M * 8 + 1), 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        # + one scratch row per copy (the W2 epilogue's padding columns)
        "zbuf": torch.full((2 * (MAX_M * 8 + 1), 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        # per copy: local expert (32 = not local) of every (token, slot) of the last call that used it
        "prevr": torch.full((2 * MAX_M * 8,), LOCAL, dtype=torch.uint8, device=device),
        "ctrl": torch.zeros((1024,), dtype=torch.int32, device=device),
        # packed token tiles of the wgmma passes: at most MAX_M * 8 pairs plus padding to 64 per pass
        "xp": torch.zeros(((MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=device),
        "ip": torch.zeros(((MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=device),
        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
    }
    lab_th = _lab_start()
    _m8_start()
    _module()
    torch.cuda.synchronize()
    try:
        _lab(state, lab_th)
    except Exception as ex:  # diagnostics only
        print("lab failed:", repr(ex)[:400], flush=True)
    return state


# ---------------- lab: H200 A/B timing of compile-time variants + base timeline (diagnostics only, inside prepare) ------
LAB_VARIANTS = [('itn', ['SRC:ITN', '-DWPROBE', '-DMOE_TRACE', '-DMOE_IT', '-DMOE_ITN'])]
_LAB_KEY = []  # key lines reprinted at the end of the run
_LAB_MODS = {}
_DIAG_COUNTS = {
    "d1x2": (1, [1, 1]),
    "d1": (1, [1, 1, 1]),
    "d1x4": (1, [1, 1, 1, 1]),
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


DEPTH_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ volatile int g_stop;
__global__ void stream(const uint8_t* buf, long long per_sm, int stage, int slots, const int4* hot, const int4* cold,
                       unsigned long long* tr, unsigned* lat, int nprobe, int pfd) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bars = base + slots * stage;
  __shared__ int done;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    done = 0;
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long n = per_sm / stage;
  const uint8_t* my = buf + (long long)blockIdx.x * per_sm;
  if (warp == 0 && lane == 0) {
    tr[blockIdx.x * 2 + 0] = gtime();
    if (pfd > 0)
      for (long long j = 0; j < pfd && j < n; j++)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(my + j * stage), "r"(stage) : "memory");
    for (long long i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = ((i / slots) & 1) ^ 1;
      mbar_wait(bars + (slots + s) * 8, par);
      if (pfd > 0 && i + pfd < n)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(my + (i + pfd) * stage), "r"(stage) : "memory");
      mbar_expect_tx(bars + s * 8, stage);
      for (int off = 0; off < stage; off += 18432) tma_load(base + s * stage + off, my + i * stage + off, min(18432, stage - off), bars + s * 8);
    }
  } else if (warp == 1 && lane == 0) {
    for (long long i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = (i / slots) & 1;
      mbar_wait(bars + s * 8, par);
      mbar_arrive(bars + (slots + s) * 8);
    }
    tr[blockIdx.x * 2 + 1] = gtime();
    *(volatile int*)&done = 1;
  } else if (warp == 2 && lane == 0) {
    const unsigned long long t0 = gtime();
    int k = 0;
    while (k < nprobe && !*(volatile int*)&done) {
      unsigned long long ts = gtime();
      if (ts - t0 < 3000 + 1500ull * k) continue;
      const int4* hp = hot + (blockIdx.x * 64 + k) * 8;
      const int4* cp = cold + (blockIdx.x * 64 + k) * 8;
      int4 v;
      unsigned long long a = gtime();
      asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(hp) : "memory");
      if (v.x == 12345) lat[0] = 1;
      unsigned long long b = gtime();
      asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(cp) : "memory");
      if (v.x == 12345) lat[0] = 1;
      unsigned long long c = gtime();
      lat[(blockIdx.x * 64 + k) * 2 + 0] = (unsigned)(b - a);
      lat[(blockIdx.x * 64 + k) * 2 + 1] = (unsigned)(c - b);
      k++;
    }
  }
}
void run(torch::Tensor buf, long long per_sm, int stage, int slots, torch::Tensor hot, torch::Tensor cold, torch::Tensor tr, torch::Tensor lat, int nprobe, int pfd) {
  const int smem = slots * stage + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<132, 96, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)buf.data_ptr(), per_sm, stage, slots,
     (const int4*)hot.data_ptr(), (const int4*)cold.data_ptr(), (unsigned long long*)tr.data_ptr(), (unsigned*)lat.data_ptr(), nprobe, pfd);
}
"""


def _lab_build(tag, flags):
    try:
        if tag == "depth":
            _LAB_MODS[tag] = load_inline("sub_lab53_depth", cpp_sources="void run(torch::Tensor buf, long long per_sm, int stage, int slots, torch::Tensor hot, torch::Tensor cold, torch::Tensor tr, torch::Tensor lat, int nprobe, int pfd);",
                                         cuda_sources=DEPTH_SRC, functions=["run"], verbose=False,
                                         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "wloop":
            _LAB_MODS[tag] = load_inline("sub_lab53_wloop", cpp_sources="void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid);",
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
        lb = "-DMOE_LB" in fl
        _bf16pw = "__nv_bfloat16 pw[HD]" in src
        _LAB_MODS[tag] = load_inline("sub_lab53_" + tag, cpp_sources=CPP_SRC + (TRACE_CPP if tr else "") +
                                     ("\ntorch::Tensor get_wd();\ntorch::Tensor get_wd2();\nvoid clear_wd();\n" if wd else "") +
                                     ("\ntorch::Tensor get_ab();\n" if ab else "") +
                                     ("\ntorch::Tensor get_lb();\nvoid clear_lb();\n" if lb else ""),
                                     cuda_sources=src + (TRACE_CU if tr else "") + (_AB_CU if ab else "") + (_LB_CU if lb else ""),
                                     functions=["moe_forward"] + (["get_trace"] if tr else []) +
                                     (["get_wd", "get_wd2", "clear_wd"] if wd else []) + (["get_ab"] if ab else []) +
                                     (["get_lb", "clear_lb"] if lb else []),
                                     extra_cuda_cflags=fl, verbose=False)
        if _bf16pw:
            _BF16PW.add(id(_LAB_MODS[tag]))
    except Exception as ex:  # diagnostics only
        _LAB_MODS[tag] = ex


_AB_CU = r"""
torch::Tensor get_ab() {
  auto t = torch::zeros({132 * 8 * 6}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_ab, sizeof(long long) * 132 * 8 * 6, 0, cudaMemcpyDeviceToDevice);
  return t;
}
"""


_LB_CU = r"""
torch::Tensor get_lb() {
  auto t = torch::zeros({132 * 8 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_lb, sizeof(long long) * 132 * 8 * 8, 0, cudaMemcpyDeviceToDevice);
  return t;
}
void clear_lb() {
  static long long z[132 * 8 * 8];
  cudaMemcpyToSymbol(g_lb, z, sizeof(z));
}
"""


def _lab_lb(mod, state, flush, tag):
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        mod.clear_lb()
        flush.sum()
        torch.cuda.synchronize()
        _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = mod.get_lb().view(132, 8, 8).cpu().double()
        n1, c1, n2, w2, r2, tr2, fh = (g[:, :, i].sum().item() for i in range(7))
        nw = 132 * 8
        print(f"{tag} {name:4s} load_b per warp: x {n1 / nw:4.1f} calls x {c1 / max(n1, 1):5.0f} cyc | inter {n2 / nw:4.1f} calls x "
              f"(ready-wait {w2 / max(n2, 1):5.0f} + rows {r2 / max(n2, 1):5.0f}) cyc, retries/call {tr2 / max(n2, 1):.2f}, "
              f"flag set at entry {fh / max(n2, 1):.2f} | total {(c1 + w2 + r2) / nw / 1780:.2f} us/warp", flush=True)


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


_BF16PW = set()  # modules built from sources that take post_norm_w as bf16 (v82+)


def _lab_call(mod, data, state, rr=0):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=x.device)
    pw = state["postw"]
    if id(mod) in _BF16PW and pw.dtype != torch.bfloat16:
        if "postw_b" not in state:
            state["postw_b"] = (pw.float() - 1.0).to(torch.bfloat16).contiguous()
        pw = state["postw_b"]
    elif id(mod) not in _BF16PW and pw.dtype == torch.bfloat16:
        if "postw_f" not in state:
            state["postw_f"] = (1.0 + pw.float()).contiguous()
        pw = state["postw_f"]
    extra = (state["prevr"],) if "prevr" in state else ()  # v107+: route record per inter / zbuf copy
    mod.moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                    state["w1"], state["w2"], state["gs1"], state["gs2"], pw, state["inter"],
                    state["zbuf"], out, state["ctrl"], state["xp"], state["ip"], *extra, state["grid"], rr)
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
        okc = (tr[:, 124] > 0) & (tr[:, 125] > tr[:, 124]) & (tr[:, 7] > tr[:, 0]) & (tr[:, 0] >= t0)
        ghz = ((tr[:, 125] - tr[:, 124]).double() / (tr[:, 7] - tr[:, 0]).double())[okc]
        gs = f"{ghz.median().item():.3f}" if ghz.numel() else "-"
        print(f"{tag} {name:4s} ev {min(ev):6.1f} | routed {mm(1)} TMA0 {mm(110)} data0 {mm(2)} U0 {mm(10)} | W2data {mm(3, True)} | "
              f"done {mm(5, True)} | red {cmax(4)} | c126 {cmax(126)} c127 {cmax(127)} | comb {mm(6, True)} | end {mm(7, True)} | GHz {gs}", flush=True)
        st = " ".join(f"{nm} {mm(i, True)}" for i, nm in [(111, "eTMA"), (112, "pairs"), (113, "cloop"), (114, "ld0")] if col(i) is not None)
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
            # per-CTA phase split at the first phase-1 descriptor (slot 3): unit rate per phase and the handoff item
            p0r, hof, p1r, n1s, ends = [], [], [], [], []
            for b in range(132):
                ts = [(int(tr[b, 10 + k]) - t0) / 1000 for k in range(100) if tr[b, 10 + k] >= t0]
                w2 = (int(tr[b, 3]) - t0) / 1000 if tr[b, 3] >= t0 else None
                d0 = (int(tr[b, 2]) - t0) / 1000 if tr[b, 2] >= t0 else None
                if not ts or w2 is None or d0 is None:
                    continue
                i0 = [t for t in ts if t <= w2]
                i1 = [t for t in ts if t > w2]
                if len(i0) >= 2:
                    p0r.append((i0[-1] - d0) / len(i0))
                if i0 and i1:
                    hof.append(i1[0] - i0[-1])
                if len(i1) >= 2:
                    p1r.append((i1[-1] - i1[0]) / (len(i1) - 1))
                n1s.append(len(i1))
                ends.append(ts[-1])
            def q(v):
                v = sorted(v)
                return f"{v[len(v) // 2]:.2f}/{v[-1]:.2f}" if v else "-"
            print(f"{tag} {name:4s} phases: unit us ph0 {q(p0r)} | handoff item {q(hof)} | ph1 {q(p1r)} | ph1 items {q(n1s)} | "
                  f"last item {q(ends)}", flush=True)
            if "ws" in tag and name in ("d1", "v1", "d16n", "d32n", "d16", "d32"):
                # per consumer warp totals over A units (MOE_WS): data wait, B load, stage_mma, post (us, mean over CTAs)
                import statistics as _st
                cols = []
                for w_ in range(8):
                    vals = [[int(tr[b, 10 + 4 * w_ + q]) / 1000.0 for b in range(132)] for q in range(4)]
                    cols.append([_st.median(v) for v in vals])
                pe = [_st.median([int(tr[b, 50 + w_]) / 1000.0 for b in range(132)]) for w_ in range(8)]
                print(f"{tag} {name:4s} per-warp pempty wait inside post (us): " + " ".join(f"w{w_}:{v:.1f}" for w_, v in enumerate(pe)), flush=True)
                print(f"{tag} {name:4s} per-warp (data wait/B/mma/post us): " + " | ".join(
                    f"w{w_}:{c[0]:.1f}/{c[1]:.1f}/{c[2]:.1f}/{c[3]:.1f}" for w_, c in enumerate(cols)), flush=True)
            if "rt" in tag and name in ("d1", "v1", "d16n", "d32n", "d16", "d32", "v16", "v32"):
                # reducer per unit (MOE_RT builds): end | pfull wait | sum + release | epilogue (32 ns units)
                T34 = (1 << 34) - 1
                agg = {"n": 0, "dur": 0.0, "pf": 0.0, "sm": 0.0, "ep": 0.0}
                eps = []
                for b in range(132):
                    prev = None
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v == 0:
                            break
                        te = (v >> 30) & T34
                        pf, sm, ep = ((v >> 20) & 1023) * 0.032, ((v >> 10) & 1023) * 0.032, (v & 1023) * 0.032
                        if prev is not None:
                            du = ((te - prev) & T34) / 1000.0
                            if du > 50:
                                break
                            agg["n"] += 1; agg["dur"] += du; agg["pf"] += pf; agg["sm"] += sm; agg["ep"] += ep
                            eps.append(ep)
                        prev = te
                if agg["n"]:
                    n_ = agg["n"]
                    eps.sort()
                    print(f"{tag} {name:4s} reducer units {n_}: mean period {agg['dur']/n_:.2f} us = pfull wait {agg['pf']/n_:.2f} + sum "
                          f"{agg['sm']/n_:.2f} + epilogue {agg['ep']/n_:.2f} (epilogue p50 {eps[len(eps)//2]:.2f} p90 {eps[int(len(eps)*0.9)]:.2f} max {eps[-1]:.2f})", flush=True)
            if "i2" in tag and name in ("d1", "v1", "d16n", "d32n"):
                # per-A-item breakdown (MOE_IT2 builds): end time | data wait | B load | partial-buffer wait (32 ns units)
                T34 = (1 << 34) - 1
                tot = {"n": 0, "slow": 0, "dur": 0.0, "dw": 0.0, "bl": 0.0, "pw": 0.0, "sdur": 0.0, "sdw": 0.0, "sbl": 0.0, "spw": 0.0}
                worst = []
                for b in range(132):
                    prev = None
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v == 0:
                            break
                        te = (v >> 30) & T34
                        dw, bl, pw = ((v >> 20) & 1023) * 0.032, ((v >> 10) & 1023) * 0.032, (v & 1023) * 0.032
                        if prev is not None:
                            du = ((te - prev) & T34) / 1000.0
                            if du > 50:
                                break
                            tot["n"] += 1; tot["dur"] += du; tot["dw"] += dw; tot["bl"] += bl; tot["pw"] += pw
                            if du > 1.5:
                                tot["slow"] += 1; tot["sdur"] += du; tot["sdw"] += dw; tot["sbl"] += bl; tot["spw"] += pw
                                worst.append((du, b, k, dw, bl, pw))
                        prev = te
                if tot["n"]:
                    n_ = tot["n"]
                    print(f"{tag} {name:4s} items {n_} mean {tot['dur']/n_:.2f} us (data wait {tot['dw']/n_:.2f}, B {tot['bl']/n_:.2f}, "
                          f"post wait {tot['pw']/n_:.2f}) | slow (>1.5 us) {tot['slow']} = {tot['slow']/n_*100:.1f}%: sum/CTA "
                          f"{tot['sdur']/132:.1f} us (data wait {tot['sdw']/132:.1f}, B {tot['sbl']/132:.1f}, post wait {tot['spw']/132:.1f})", flush=True)
                    worst.sort(reverse=True)
                    print(f"{tag} {name:4s} worst items: " + " ".join(f"c{b}#{k}:{du:.1f}(dw {dw:.1f} B {bl:.1f} pw {pw:.1f})" for du, b, k, dw, bl, pw in worst[:6]), flush=True)
            if "it" in tag and "MOE_IT2" not in str(LAB_VARIANTS):
                # GPU-wide throughput over time: units (A item = 36 KB, W item = 16 units) binned by completion time
                # (each item's units spread evenly over its span: previous item end -> its end; the first from data0)
                _B = 2.0 if name.startswith("d1") else 4.0
                _segs = []
                for b in range(132):
                    _prev = (int(tr[b, 2]) - t0) / 1000.0 if tr[b, 2] >= t0 else None
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v < t0 or v - t0 > 5000000:
                            break
                        _te = ((v & ~7) - t0) / 1000.0
                        _u = 1 if (v & 7) <= 2 else 16
                        _ts = _prev if (_prev is not None and _prev < _te) else _te - 1e-3
                        _segs.append((_ts, _te, _u))
                        _prev = _te
                if _segs:
                    _nb = int(max(e for _, e, _ in _segs) / _B) + 1
                    _bins = [0.0] * _nb
                    for _ts, _te, _u in _segs:
                        _span = _te - _ts
                        _i0, _i1 = int(_ts / _B), min(int(_te / _B), _nb - 1)
                        for _i in range(_i0, _i1 + 1):
                            _lo, _hi = max(_ts, _i * _B), min(_te, (_i + 1) * _B)
                            if _hi > _lo:
                                _bins[_i] += _u * (_hi - _lo) / _span
                    _ln = f"{tag} {name:4s} aggbw TB/s per {_B:.0f} us: " + " ".join(f"{u_ * 36864 / (_B * 1e6):.2f}" for u_ in _bins)
                    print(_ln, flush=True)
                    _LAB_KEY.append(_ln)
            if "it" in tag and name in ("d16", "d32", "v16", "v32"):
                # kind-tagged item completions (MOE_IT builds): durations per kind, the latest / earliest CTAs' sequences
                KN = {1: "a", 2: "A", 3: "w", 4: "W"}
                _itn = any("-DMOE_ITN" in f for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2)
                rows_ = []
                for b in range(132):
                    d0_ = (int(tr[b, 2]) - t0) / 1000 if tr[b, 2] >= t0 else None
                    its_ = []
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v < t0 or v - t0 > 5000000:
                            break
                        _k = v & 7
                        if _itn and _k >= 3:
                            _k = 100 * _k + 16 * (((v >> 3) & 3) + 1)  # 316 = w N16 ... 464 = W N64
                        its_.append((((v & ~(31 if _itn else 7)) - t0) / 1000, _k))
                    rows_.append((b, d0_, its_, (int(tr[b, 5]) - t0) / 1000))
                durs = {}
                for b, d0_, its_, dn in rows_:
                    prev = d0_
                    for t_, k in its_:
                        if prev is not None:
                            durs.setdefault(k, []).append(t_ - prev)
                        prev = t_
                def _kn(k):
                    return KN[k] if k in KN else (("w" if k < 400 else "W") + f"N{k % 100}" if k >= 300 else str(k))
                _ln = f"{tag} {name:4s} itemkinds: " + " | ".join(
                    f"{_kn(k)} n{len(v)} med {sorted(v)[len(v) // 2]:.2f} p90 {sorted(v)[int(len(v) * 0.9)]:.2f} max {max(v):.1f} sum/CTA {sum(v) / 132:.1f}"
                    for k, v in sorted(durs.items()))
                print(_ln, flush=True)
                _LAB_KEY.append(_ln)
                for b, d0_, its_, dn in sorted(rows_, key=lambda r: -r[3])[:3] + sorted(rows_, key=lambda r: r[3])[:2]:
                    seq, prev, run = [], d0_, None
                    for t_, k in its_:
                        du = t_ - prev if prev is not None else 0.0
                        prev = t_
                        if k in (1, 2):
                            if run and run[0] == k:
                                run[1] += 1; run[2] += du; run[3] = max(run[3], du)
                            else:
                                if run:
                                    seq.append(f"{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})")
                                run = [k, 1, du, du]
                        else:
                            if run:
                                seq.append(f"{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})")
                                run = None
                            seq.append(f"{_kn(k)}:{du:.1f}@{t_:.0f}")
                    if run:
                        seq.append(f"{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})")
                    print(f"{tag} {name:4s} itl cta {b} d0 {d0_} done {dn:.1f} | " + " ".join(seq), flush=True)
            if "dt" in tag and name in ("d1", "v1", "d16n", "d32"):
                # deep startup trace (MOE_DT builds): per ring item n < 8, medians over CTAs
                def dmed(k):
                    c = tr[:, k]
                    c = c[(c >= t0) & ((c - t0) < 5000000)]
                    return f"{((c - t0).double() / 1000.0).median():5.2f}" if c.numel() else "   - "
                print(f"{tag} {name:4s} deep: n TMA/loader/data/post/rrecv/rdone " + " | ".join(
                    f"{n}:" + "/".join(dmed(b + n) for b in (60, 68, 76, 84, 92, 100)) for n in range(8)), flush=True)
            if name in ("d1", "v1", "d16n"):
                # item-by-item gaps of the first, median and last CTA to finish (W2 = first phase-1 descriptor)
                order = sorted([(float(dv[b]), b) for b in range(132) if ok[b]])
                for lab_, (_, b) in (("first", order[0]), ("median", order[len(order) // 2]), ("last", order[-1])):
                    ts = [(int(tr[b, 10 + k]) - t0) / 1000 for k in range(100) if tr[b, 10 + k] >= t0]
                    d0 = (int(tr[b, 2]) - t0) / 1000 if tr[b, 2] >= t0 else 0.0
                    w2 = (int(tr[b, 3]) - t0) / 1000 if tr[b, 3] >= t0 else 1e9
                    gs_ = []
                    prev = d0
                    for t_ in ts:
                        gs_.append(("|" if prev <= w2 < t_ else "") + f"{t_ - prev:.1f}")
                        prev = t_
                    print(f"{tag} {name:4s} cta {b} {lab_}: d0 {d0:.1f} items " + " ".join(gs_) + f" | end {(int(tr[b, 7]) - t0) / 1000:.1f}", flush=True)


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


def _lab_depth(m):
    # bandwidth vs in-flight bytes per SM, and the latency of a concurrent probe load (L2 hit / DRAM miss)
    import statistics
    per_sm = 1440 * 1024
    buf = torch.randint(0, 255, (132 * per_sm + 4096,), dtype=torch.uint8, device="cuda")
    fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    hot = torch.ones(132 * 64 * 8 * 4, dtype=torch.int32, device="cuda")
    cold = torch.ones(132 * 64 * 8 * 4, dtype=torch.int32, device="cuda")
    tr = torch.zeros(132 * 2, dtype=torch.int64, device="cuda")
    lat = torch.zeros(132 * 64 * 2, dtype=torch.int32, device="cuda")
    for stage, slots in [(36864, 6), (73728, 3), (36864, 5), (36864, 4), (73728, 2), (36864, 3), (36864, 2), (18432, 3), (36864, 1)]:
        bws, lh, lc = [], [], []
        for rep in range(5):
            fl.sum(); hot.sum()
            lat.zero_()
            m.run(buf, per_sm, stage, slots, hot, cold, tr, lat, 64, 0)
            torch.cuda.synchronize()
            t = tr.view(132, 2).double()
            bws.append(132 * per_sm / (t[:, 1].max() - t[:, 0].min()).item())
            l = lat.view(132, 64, 2).double()
            h = l[:, :, 0][l[:, :, 0] > 0]; c = l[:, :, 1][l[:, :, 1] > 0]
            if h.numel(): lh.append(h.median().item())
            if c.numel(): lc.append(c.median().item())
        _ln = (f"depth {stage // 1024:3d}KB x {slots} in-flight {stage * slots // 1024:4d}KB/SM: BW {statistics.median(bws) / 1e3:5.3f} TB/s "
               f"probe L2-hit {statistics.median(lh) if lh else 0:6.0f} ns DRAM-miss {statistics.median(lc) if lc else 0:6.0f} ns")
        print(_ln, flush=True)
        _LAB_KEY.append(_ln)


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
                                    and "-DMOE_WD" not in f and "-DMOE_AB" not in f and "-DMOE_LB" not in f and t not in ("wloop", "depth")]
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        graphs, ref = {}, None
        for tag, mod in mods:
            if bs > 8 and any("-DDBG_NOW" in f for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2):
                continue  # A-only builds are valid for bs <= 8 only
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
        if "-DMOE_LB" in f and m is not None and not isinstance(m, Exception):
            _lab_lb(m, state, flush, t)
        if t == "depth" and m is not None and not isinstance(m, Exception):
            _lab_depth(m)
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
    try:
        _lab_m8(state, flush)
    except Exception as ex:  # diagnostics only
        print('m8 lab failed:', repr(ex)[:400], flush=True)
    for _line in _LAB_KEY:
        print("key " + _line, flush=True)
    for _line in _summary:
        print(_line.replace("lab ", "sum ", 1), flush=True)
    for _line in _M8_SUMMARY:
        print(_line.replace("m8 ", "sm8 ", 1), flush=True)

_ALT_PATCH = {'ITN': [(946, 946, "#elif defined(DEPTHF_W)\n      // only in phases with W units (H200: the cap costs A-only shapes bandwidth, helps W-shape A stages' latency)\n      if (!w && S.nW[ph] > 0 && n >= DEPTHF) {\n"), (1703, 1703, "#ifdef WPROBE\n  // the next stage's full barrier is probed (non-blocking test_wait, acquire) half way through each stage; a stage\n  // whose probe succeeded skips its blocking wait (a completed try_wait still costs ~50-100 cycles per warp)\n  bool probe_ok = false;\n#endif\n"), (1714, 1714, '#ifdef WPROBE\n    if (!probe_ok) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)\n    probe_ok = false;\n#else\n'), (1715, 1715, '#endif\n'), (1747, 1747, '#ifdef WPROBE\n          if (jj == 1 && s == 0 && st + 1 < NST) probe_ok = mbar_try(bars_s + ((n + 1) % NSLOT) * 8, ((n + 1) / NSLOT) & 1);\n#endif\n'), (1783, 1783, '#ifdef WPROBE\n        if (jj == 1 && s0 == 0 && st + 1 < NST) probe_ok = mbar_try(bars_s + ((n + 1) % NSLOT) * 8, ((n + 1) / NSLOT) & 1);\n#endif\n'), (2168, 2168, "#ifdef MOE_ITN\n    // kind in bits 0-2, W units' token variant (nv / 16 - 1) in bits 3-4\n    if (warp == 0 && lane == 0 && item < 100)\n      TRACEV(10 + item, (gtime() & ~31ull) | (unsigned)d.kind | (unsigned)(d.kind >= 3 ? ((d.nv / 16 - 1) & 3) << 3 : 0));\n#else\n"), (2169, 2169, '#endif\n')]}


# ---------------- lab: fused small-batch kernels (moe8 + moe8c, F1 with the combine inside), T <= 32 ----------------
_M8_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace m8 {
constexpr int HD = 4096, NEXP = 32, TOPK = 8, MAXT = 8;   // MAXT: tokens per unit (one n8 tile)
constexpr int MAXTT = 32;   // tokens per call: an expert with more than 8 tokens runs as ceil(n / 8) chunks
constexpr int MAXTH = 256;  // hybrid mode (amax > 0): tokens per call; only experts with at most amax <= 8 tokens
constexpr int MAXU = 64;    // units per CTA (at most 64 chunks x 64 quads over 66 clusters)
constexpr int UL_PEND = -1, UL_END = 0x7FFFFFFF;   // unit list entries: not claimed yet / no more units
#ifndef M8_NCW
#define M8_NCW 8
#endif
constexpr int NCW = M8_NCW, W_PROD = NCW, NTHREADS = (NCW + 1) * 32;   // consumer warps (8 or 16) + the producer
constexpr int GPW = 32 / NCW, JPW = 2 * GPW, KPW = 4096 / NCW;   // W13: granules / 64-K groups / K per warp and m-tile
constexpr int RPW = 64 / NCW, NBAT = RPW / 4;                     // W2: records per warp and stage, batches of 4
constexpr int WPM = NCW / 4, PPW = NCW / WPM;                     // reduce: warps per m-tile, partials per warp
constexpr int GRAN = 1152, STAGE = 32 * GRAN;   // 36864 B: one W13 m-tile, or 64 W2 m-tile quads
constexpr int QB = 576;                          // W2 bytes per (m-tile, quad)
#ifndef M8_NSLOT
#define M8_NSLOT 4
#endif
constexpr int NSLOT = M8_NSLOT;
#ifndef M8_MINB
#define M8_MINB 1
#endif
constexpr unsigned FULL = 0xffffffffu;
constexpr int NXB = 3;                                    // swap buffers (unit k uses k % 3)
constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;        // [2 parity][4 m-tiles][NCW][32 lanes] float4
constexpr int INTER_OFF = PART_OFF + 2 * 4 * NCW * 32 * 16;  // [NXB][MAXT cols][64 features] bf16
constexpr int BAR_OFF = INTER_OFF + NXB * MAXT * 64 * 2;  // full[NSLOT], empty[NSLOT], xch[NXB], fre[NXB]
constexpr int NBARS = 2 * NSLOT + 2 * NXB;
#ifdef M8_NOFUSED
constexpr int XS_BYTES = 0;                               // fused mode compiled out (shared memory for 16 warps)
#else
constexpr int XS_BYTES = HD * 2;                          // fused mode: the normalized activation row (bf16)
#endif
constexpr int XCH = 2 * NSLOT, FRE = 2 * NSLOT + NXB;     // barrier indices
constexpr int XS_OFF = (BAR_OFF + NBARS * 8 + 15) / 16 * 16;
constexpr int ZST_LD = 68;                                // staging column stride (floats): conflict-free stores
constexpr int PX_OFF = XS_OFF + XS_BYTES;                 // [4 m-tiles][WPM - 1][32 lanes] float4: reduce exchange
constexpr int ZST_OFF = PX_OFF + 4 * (WPM - 1) * 32 * 16;                // [NCW][MAXT cols][ZST_LD] fp32: W2 partials -> v4 reductions
constexpr int TAB_OFF = ZST_OFF + NCW * MAXT * ZST_LD * 4;
struct Tab {
  int E;
  int U;                    // units: 64 quads x chunks, summed over the active experts
  int ul[MAXU];             // this CTA's units in order: e | q << 8 | chunk << 16 | (last chunk) << 24
  int gids[TOPK];           // fused mode: token 0's experts (global ids) and routing weights
  float gwt[TOPK];
  float ssp[NCW];           // fused mode: partial sums of squares of the pooler row
  int ex[NEXP];
  int ntok[NEXP];
  int fill[NEXP];           // hybrid mode: table fill positions
  int ubase[NEXP];          // per expert: its first unit (global unit order) ...
  int unch[NEXP];           // ... and its chunks (0: not active): decodes a dynamically claimed unit
  int ns;                   // this cluster's static units (S.ul[0 .. ns)); later entries are claimed (dynamic tail)
  unsigned char tok[NEXP][MAXTT];      // the expert's tokens in pair order
  unsigned short route[NEXP][MAXTT];   // and their route indices t * 8 + s
  float gs1[NEXP], gs2[NEXP];
};
constexpr int SMEM_BYTES = TAB_OFF + (int)sizeof(Tab);

struct Params {
  const __nv_bfloat16* x;   // [T, 4096]
  const int* ids;           // [T, 8] global expert ids
  const int* ls_ptr;        // first local expert (device)
  int T;
  const uint8_t* w1;
  const uint8_t* w2q;
  const float* gs1;         // [32] w13 global scale * 128
  const float* gs2;         // [32] w2 global scale * 128
  float* z;                 // [T * 8][4096] fp32, zero at rest
  int* cnt;                 // CTAs done (zero at rest; the last one resets it)
  const float* topw;        // [T, 8] routing weights
  const float* postw;       // [4096] 1 + post-expert norm weight
  __nv_bfloat16* out;       // [T, 4096]
  // fused mode (T = 1, pp != nullptr): routing + normalization of the pooler output here (no moeprep kernel)
  const float* pp;          // pooler output [4096] fp32
  const float* lg;          // router logits [256] fp32
  const float* rbias;       // [256] router bias
  const float* gain;        // [4096] 1 + pre-expert norm weight
  int cap;                  // > 0: at most cap stages issued but not landed (loads queue behind in-flight TMA bytes)
  int* ids_out;             // [8] global expert ids (for the layer's output and the combine)
  float* wts_out;           // [8] routing weights
  // hybrid mode (amax > 0, T <= 256): only the local experts with 1..amax tokens (one chunk each); the moe session's
  // kernel takes the others. Their mask goes to amask_out for the combine (and for the other kernel's own split).
  int amax;
  unsigned* amask_out;
  // dynamic tail (dynpct > 0): the last dynpct % of the units are not split statically; clusters claim them one at a
  // time from pool[0] (rank 0's producer, two units ahead; the partner gets the code through DSMEM). Per-SM DRAM
  // bandwidth is unequal under load, so equal static ranges leave a tail. pool[0..1] zero at rest (the last CTA resets).
  int dynpct;
  int* pool;
};
// dynamic tail in whole quads (an (expert, quad) with all its chunks, so a quad's chunk re-reads stay L2 hits): only
// with at least 3 units per cluster on average (fewer: the claims cost more than they balance, e.g. d1 with one expert)
__device__ __forceinline__ int dyn_groups(int E, int U, int ncl, int pct) { return U >= 3 * ncl ? 64 * E * pct / 100 : 0; }
// first unit of quad group gi (groups in expert-major order: active expert gi / 64, quad gi % 64)
__device__ __forceinline__ int group_unit(const Tab& S, int E, int U, int gi) {
  if (gi >= 64 * E) return U;
  const int e = S.ex[gi >> 6];
  return S.ubase[e] + (gi & 63) * S.unch[e];
}
__device__ __forceinline__ uint32_t f2ord(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
#define MP_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}
// cluster-scope acquire: the partner's st.async data (complete_tx on our barrier) is visible after this
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
#ifndef M8_ACQ_CL
  // the partner's data arrives by st.async with complete_tx on this (local) barrier, as TMA data does: the default
  // CTA-scope wait makes it visible (an acquire.cluster wait costs a fence per call)
  mbar_wait(bar, parity);
  return;
#endif
  asm volatile(
      "{\n.reg .pred p;\nWAITC_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra WAITC_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_normal() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ uint32_t map_rank(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_b32(uint32_t addr, uint32_t v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(addr), "r"(v), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t bar_cluster_addr) {
#ifdef M8_REL_FRE
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster_addr) : "memory");
#else
  // relaxed: the only accesses to order are this CTA's shared-memory reads of the buffer, whose values were consumed by
  // MMAs an iteration ago; a release would also wait for this thread's outstanding global reductions (~1 us)
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster_addr) : "memory");
#endif
}
__device__ __forceinline__ void st_cluster_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
#ifdef M8_TRACE
__device__ unsigned long long g_m8tr[264 * 64];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)
#else
#define M8T(slot) do {} while (0)
#endif
#ifdef M8_L2SRC   // debug: every weight read lands in a small window (L2-resident after the first touch): compute ceiling
#define L2W(off) ((off) & ((size_t)(M8_L2SRC) - 1) & ~(size_t)15)
#else
#define L2W(off) (off)
#endif
__device__ __forceinline__ void red_add_v4(float* a, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void red_add_if(float* a, float v, bool pr) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\n@q red.global.add.f32 [%0], %1;\n}" :: "l"(a), "f"(v), "r"((unsigned)pr));
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 (with the 2^-126 code bias: code * scale = value * 2^-7)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// one lane's 8 codes of a k-step -> the 4 A registers (rows g, g + 8, g, g + 8), scaled (the moe session's decode)
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// W13 m-tile: this warp's K piece (granules 4 warp .. 4 warp + 3) times the token tile (bq)
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2], float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < GPW; G++) {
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
__device__ __forceinline__ uint32_t bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NTHREADS, M8_MINB) moe8_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  unsigned char* ring = smem + RING_OFF;
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(smem + INTER_OFF);
  Tab& S = *reinterpret_cast<Tab*>(smem + TAB_OFF);
  const uint32_t rank = cluster_rank(), other = rank ^ 1u;
  const int cl = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the unpooler GEMV may launch (it waits)
  if (tid == 0) {
    for (int i = 0; i < NSLOT; i++) { mbar_init(bars_s + i * 8, 1); mbar_init(bars_s + (NSLOT + i) * 8, NCW); }
    for (int i = 0; i < NXB; i++) { mbar_init(bars_s + (XCH + i) * 8, 1); mbar_init(bars_s + (FRE + i) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  M8T(0);
  if (warp == 0)
    for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;
  // inputs / weights that no predecessor writes: before the PDL wait
  const int ls = *p.ls_ptr;
  const float g1pre = warp == 0 ? __ldg(p.gs1 + lane) : 0.f, g2pre = warp == 0 ? __ldg(p.gs2 + lane) : 0.f;
  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel
  M8T(1);
  const bool fused = p.pp != nullptr;
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + XS_OFF);
  if (fused) {   // T = 1: token 0's top-8 (moeprep's warp code) and its RMS-normalized row, in every CTA
    float pv[16];
    if (warp == 0) {
      float bi[8], sc[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        bi[k] = __ldg(p.rbias + k * 32 + lane);
        sc[k] = __fdividef(1.f, 1.f + __expf(-__ldcg(p.lg + k * 32 + lane) * 0.1767766952966369f));
      }
      uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
      k0 = (f2ord(sc[0] + bi[0]) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
      k1 = (f2ord(sc[1] + bi[1]) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
      k2 = (f2ord(sc[2] + bi[2]) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
      k3 = (f2ord(sc[3] + bi[3]) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
      k4 = (f2ord(sc[4] + bi[4]) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
      k5 = (f2ord(sc[5] + bi[5]) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
      k6 = (f2ord(sc[6] + bi[6]) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
      k7 = (f2ord(sc[7] + bi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
      MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
      MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
      MP_CAS(k1, k2) MP_CAS(k5, k6)
      MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
      MP_CAS(k2, k4) MP_CAS(k3, k5)
      MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
#pragma unroll
      for (int s2 = 1; s2 < 32; s2 <<= 1) {
        const uint32_t o0 = __shfl_xor_sync(FULL, k7, s2), o1 = __shfl_xor_sync(FULL, k6, s2);
        const uint32_t o2 = __shfl_xor_sync(FULL, k5, s2), o3 = __shfl_xor_sync(FULL, k4, s2);
        const uint32_t o4 = __shfl_xor_sync(FULL, k3, s2), o5 = __shfl_xor_sync(FULL, k2, s2);
        const uint32_t o6 = __shfl_xor_sync(FULL, k1, s2), o7 = __shfl_xor_sync(FULL, k0, s2);
        k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
        k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
        MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
        MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
        MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
      }
      uint32_t mine = k0;
      mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
      mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
      mine = lane == 7 ? k7 : mine;
      const int eg = 255 - (int)(mine & 0xFFu), owner = eg & 31, slot = eg >> 5;
      float sv = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float x = __shfl_sync(FULL, sc[k], owner);
        sv = slot == k ? x : sv;
      }
      float tot = lane < 8 ? sv : 0.f;
      tot += __shfl_xor_sync(FULL, tot, 1);
      tot += __shfl_xor_sync(FULL, tot, 2);
      tot += __shfl_xor_sync(FULL, tot, 4);
      if (lane < 8) {
        const float wv = __fdividef(sv, tot + 1e-15f);
        S.gids[lane] = eg;
        S.gwt[lane] = wv;
        if (blockIdx.x == 0) { p.ids_out[lane] = eg; p.wts_out[lane] = wv; }
      }
    } else if (warp <= 8) {   // warps 1..8: the pooler row, 16 values per thread
      const int i0 = (tid - 32) * 16;
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.pp + i0) + q4);
        pv[4 * q4] = v.x; pv[4 * q4 + 1] = v.y; pv[4 * q4 + 2] = v.z; pv[4 * q4 + 3] = v.w;
      }
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 16; k++) ss += pv[k] * pv[k];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
      if (lane == 0) S.ssp[warp - 1] = ss;
    }
    // fused v2: the token row enters the W13 MMAs as bf16(p * gain); the RMS factor r = rsqrt(mean p^2 + 1e-5)
    // (a scalar per token) is applied to the W13 sums before the SwiGLU, so nothing waits for this reduction
    __syncwarp();   // warp 0's routing (S.gids) before its table build
  }
  if (p.amax > 0) {   // hybrid (T <= 256): all threads; every id in flight at once, counts by match_any + shared
    // atomics, then the tables of the small experts only (fill order within an expert is arbitrary: each route has its
    // own z row and token column, so the result does not depend on it)
    constexpr int PPT = (MAXTH * TOPK + NTHREADS - 1) / NTHREADS;
    const int npairs = p.T * TOPK;
    int vv[PPT];
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      const int pr = tid + u * NTHREADS;
      const int v = pr < npairs ? __ldg(p.ids + pr) - ls : -1;
      vv[u] = (unsigned)v < (unsigned)NEXP ? v : -1;
    }
    if (tid < NEXP) { S.ntok[tid] = 0; S.fill[tid] = 0; }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      if (u * NTHREADS < npairs) {   // block-uniform
        const unsigned m = __match_any_sync(FULL, vv[u]);
        if (vv[u] >= 0 && lane == __ffs(m) - 1) atomicAdd(&S.ntok[vv[u]], __popc(m));
      }
    }
    __syncthreads();
    const int cnt = S.ntok[lane];
    const unsigned am = __ballot_sync(FULL, cnt > 0 && cnt <= p.amax);
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      const int v = vv[u];
      if (v >= 0 && (am >> v & 1)) {
        const int pr = tid + u * NTHREADS, pos = atomicAdd(&S.fill[v], 1);
        S.tok[v][pos] = (unsigned char)(pr / TOPK);
        S.route[v][pos] = (unsigned short)pr;
      }
    }
    __syncthreads();
    if (warp == 0) {
      // both CTAs of a cluster must list an expert's tokens in the same order (they swap W13 halves by token column):
      // sort the (at most 8) atomically placed entries by route
      if (am >> lane & 1) {
        const int n = cnt;
        for (int a = 1; a < n; a++) {
          const unsigned short r = S.route[lane][a];
          const unsigned char tk = S.tok[lane][a];
          int b = a - 1;
          for (; b >= 0 && S.route[lane][b] > r; b--) { S.route[lane][b + 1] = S.route[lane][b]; S.tok[lane][b + 1] = S.tok[lane][b]; }
          S.route[lane][b + 1] = r;
          S.tok[lane][b + 1] = tk;
        }
      }
      const unsigned lt = (1u << lane) - 1;
      if (am >> lane & 1) S.ex[__popc(am & lt)] = lane;
      S.gs1[lane] = g1pre;
      S.gs2[lane] = g2pre;
      __syncwarp();
      const int E = __popc(am), U = 64 * E, Us = U - dyn_groups(E, U, ncl, p.dynpct);   // one chunk per expert
      const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
      for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
      S.unch[lane] = (am >> lane) & 1;
      S.ubase[lane] = 64 * __popc(am & lt);
      if (lane == 0) {
        S.E = E; S.U = U; S.ns = u1 - u0;
        if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
        if (blockIdx.x == 0) *p.amask_out = am;
      }
    }
  } else if (warp == 0 && p.T <= MAXT) {   // T <= 8: no expert exceeds one chunk; tables from the two halves of the pairs
    const int npairs = p.T * TOPK;
    int v0 = lane < npairs ? (fused ? S.gids[lane] : __ldg(p.ids + lane)) - ls : -1;
    int v1 = lane + 32 < npairs ? __ldg(p.ids + lane + 32) - ls : -1;
    v0 = (v0 >= 0 && v0 < NEXP) ? v0 : -1;
    v1 = (v1 >= 0 && v1 < NEXP) ? v1 : -1;
    const unsigned lt = (1u << lane) - 1;
    S.ntok[lane] = 0;
    __syncwarp();
    const unsigned m0 = __match_any_sync(FULL, v0), m1 = __match_any_sync(FULL, v1);
    const int r0 = __popc(m0 & lt), r1 = __popc(m1 & lt);
    if (v0 >= 0) {   // pairs 0..31 (tokens 0..3)
      S.tok[v0][r0] = (unsigned char)(lane / TOPK); S.route[v0][r0] = (unsigned short)lane;
      if (r0 == 0) S.ntok[v0] = __popc(m0);
    }
    __syncwarp();
    const int b1 = v1 >= 0 ? S.ntok[v1] : 0;
    __syncwarp();
    if (v1 >= 0) {   // pairs 32..63 (tokens 4..7) after them
      S.tok[v1][b1 + r1] = (unsigned char)((lane + 32) / TOPK); S.route[v1][b1 + r1] = (unsigned short)(lane + 32);
      if (r1 == 0) S.ntok[v1] = b1 + __popc(m1);
    }
    __syncwarp();
    const int cnt = S.ntok[lane];
    const unsigned act = __ballot_sync(FULL, cnt > 0);
    if (cnt > 0) S.ex[__popc(act & lt)] = lane;
    S.gs1[lane] = g1pre;
    S.gs2[lane] = g2pre;
    __syncwarp();
    const int E = __popc(act), U = 64 * E, cl = blockIdx.x >> 1, ncl = gridDim.x >> 1, Us = U - dyn_groups(E, U, ncl, p.dynpct);
    const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
    for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
    S.unch[lane] = cnt > 0 ? 1 : 0;
    S.ubase[lane] = 64 * __popc(act & lt);
    if (lane == 0) {
      S.E = E; S.U = U; S.ns = u1 - u0;
      if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
    }
  } else if (warp == 0) {   // up to 32 tokens: experts with more than 8 tokens run as chunks of 8
    const int npairs = p.T * TOPK;
    const unsigned lt = (1u << lane) - 1;
    int vv[MAXTT * TOPK / 32];
#pragma unroll
    for (int i = 0; i < MAXTT * TOPK / 32; i++) {   // all loads first (one round trip)
      const int pr = 32 * i + lane;
      int v = pr < npairs ? __ldg(p.ids + pr) - ls : -1;
      vv[i] = (v >= 0 && v < NEXP) ? v : -1;
    }
    S.ntok[lane] = 0;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < MAXTT * TOPK / 32; i++) {
      if (32 * i < npairs) {
        const int v = vv[i], pr = 32 * i + lane;
        const unsigned m = __match_any_sync(FULL, v);
        const int r = __popc(m & lt);
        const int b = v >= 0 ? S.ntok[v] : 0;
        __syncwarp();
        if (v >= 0) {
          S.tok[v][b + r] = (unsigned char)(pr / TOPK); S.route[v][b + r] = (unsigned short)pr;
          if (r == 0) S.ntok[v] = b + __popc(m);
        }
        __syncwarp();
      }
    }
    const int cnt = S.ntok[lane];
    const unsigned act = __ballot_sync(FULL, cnt > 0);
    if (cnt > 0) S.ex[__popc(act & lt)] = lane;
    const int nch = (cnt + MAXT - 1) / MAXT;
    int sc = nch;   // inclusive scan of chunks over local experts (ascending)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += y; }
    S.gs1[lane] = g1pre;
    S.gs2[lane] = g2pre;
    // this cluster's units: (expert, quad, chunk), chunks innermost (the same CTA re-reads a quad's weights for each
    // chunk right away: L2 hits)
    const int U = __shfl_sync(FULL, 64 * sc, 31), cl = blockIdx.x >> 1, ncl = gridDim.x >> 1;
    const int mb = 64 * (sc - nch);
    S.unch[lane] = nch;
    S.ubase[lane] = mb;
    __syncwarp();
    const int Ea = __popc(act), Gs = 64 * Ea - dyn_groups(Ea, U, ncl, p.dynpct);
    const int Us = group_unit(S, Ea, U, Gs);   // the static units end where the tail's first quad group starts
    const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
    for (int u = u0 + lane; u - lane < u1; u += 32) {   // owner = last active expert whose first unit is <= u
      int e = 0, nc = 1, bb = 0;
#pragma unroll
      for (int x = 0; x < NEXP; x++) {
        const int bx = __shfl_sync(FULL, mb, x), nx = __shfl_sync(FULL, nch, x);
        if (nx > 0 && bx <= u) { e = x; nc = nx; bb = bx; }
      }
      const int r = u - bb, q = r / nc, c = r - q * nc;
      if (u < u1) S.ul[u - u0] = e | (q << 8) | (c << 16) | ((c == nc - 1 ? 1 : 0) << 24);
    }
    if (lane == 0) {
      S.E = __popc(act); S.U = U; S.ns = u1 - u0;
      if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
    }
  }
  __syncthreads();
  M8T(2);
  // barrier inits visible cluster-wide before any remote access: everyone arrives now; consumers wait before their
  // first swap, the producer (no remote accesses) at the end
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  const int U = S.U, E = S.E, Dg = dyn_groups(E, U, ncl, p.dynpct), Gs = 64 * E - Dg, ns = S.ns;
  const int Dn = Dg;   // nonzero: dynamic tail active
  // unit k of this cluster: static, or (dynamic tail) spin until rank 0's claim has filled it (UL_END: none)
  auto getu = [&](int k) -> int {
    if (k >= MAXU) return UL_END;
    int v = *reinterpret_cast<volatile int*>(&S.ul[k]);
    while (v == UL_PEND) { __nanosleep(32); v = *reinterpret_cast<volatile int*>(&S.ul[k]); }
    return v;
  };
  if (warp == W_PROD) {
    // dynamic tail: the producer writes into the partner's shared memory, so it waits for the cluster first
    if (Dn > 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    // rank 0 claims tail quad groups (pool[0]: next tail group) and writes their units' codes (all chunks, in order)
    // here and into the partner's list; slots [ns, nslot) are filled, nslot is the next free one
    const int maxch = p.amax > 0 ? 1 : (p.T + MAXT - 1) / MAXT;   // chunks of the largest quad group
    int nslot = ns, pend = 0, pend_r = 0;
    bool claims_done = false;
    auto put = [&](int j, int code) {
      *reinterpret_cast<volatile int*>(&S.ul[j]) = code;
      st_cluster_u32(map_rank(smem_u32(&S.ul[j]), 1), (uint32_t)code);
    };
    auto claim_finish = [&]() {
      if (!pend) return;
      pend = 0;
      if (pend_r >= Dg) { put(nslot, UL_END); claims_done = true; return; }
      const int gi = Gs + pend_r, e = S.ex[gi >> 6], q = gi & 63, nc = S.unch[e];
      for (int c = 0; c < nc; c++) put(nslot + c, e | (q << 8) | (c << 16) | ((c == nc - 1 ? 1 : 0) << 24));
      nslot += nc;
    };
    auto claim_issue = [&](int k) {   // keep the slots filled two units ahead of iteration k
      if (rank != 0 || Dg == 0 || claims_done || pend || nslot > k + 2) return;
      if (nslot + maxch >= MAXU) { put(nslot, UL_END); claims_done = true; return; }   // no room for another group
      pend = 1;
      pend_r = atomicAdd(p.pool, 1);
    };
    if (lane == 0)
      while (rank == 0 && Dg > 0 && !claims_done && nslot < 2) { claim_issue(0); claim_finish(); }   // the first slots
    // the consumers' first token-row loads go out before any weight TMA (a load queues behind the SM's in-flight TMA
    // bytes: ~3 us behind 108-144 KB)
    asm volatile("bar.sync 6, %0;" ::"n"(NTHREADS) : "memory");
    if (lane == 0) {   // stage order: W13 (k), then W2 (k - 1): one unit of lag hides the swap
#ifdef M8_POLFIRST
      const uint64_t pol_first = l2_evict_first(), pol_keep = pol_first;
#else
      const uint64_t pol_first = l2_evict_first(), pol_keep = l2_evict_normal();
#endif
      uint64_t pol = pol_first;
      int n = 0;
      auto issue = [&](const uint8_t* src) {
        const int slot = n % NSLOT;
        if (p.cap > 0 && n >= p.cap) {   // stage n - cap has landed: cap the bytes in flight (not the ring size)
          const int m = n - p.cap;
          mbar_wait(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
        }
        mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
#ifdef M8_NOLOAD   // debug: no weight traffic at all (consumers compute on whatever the ring holds): pure compute rate
        mbar_arrive(bars_s + slot * 8);
#else
        mbar_expect_tx(bars_s + slot * 8, STAGE);
        tma_load_ef(ring_s + slot * STAGE, src, STAGE, bars_s + slot * 8, pol);
#endif
        n++;
      };
      for (int k = 0;; k++) {
        claim_issue(k);   // two units ahead (the consumers prefetch unit k + 1's rows at [A] k)
        const int ui = getu(k);
        if (ui != UL_END) {
          const int e = ui & 255, q = (ui >> 8) & 255;
          pol = (ui >> 24) ? pol_first : pol_keep;
          const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
          for (int i = 0; i < 4; i++) issue(b13 + (size_t)i * STAGE);
        }
        if (k >= 1) {
          const int up = getu(k - 1), e = up & 255, q = (up >> 8) & 255;
          pol = (up >> 24) ? pol_first : pol_keep;
          const uint8_t* b2 = p.w2q + L2W((((size_t)e * 64 + q) * 256 + 128 * rank) * QB);
          for (int h = 0; h < 2; h++) issue(b2 + (size_t)h * 64 * QB);
        }
        claim_finish();
        if (ui == UL_END) break;
      }
    }
    __syncwarp();
    if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    const int g = lane >> 2, c = lane & 3;
    int n = 0;
    uint4 bq[JPW][2];
    // B of the W13 m-tiles for unit ui: this warp's K piece of the chunk's token rows (token column g); global loads
    // are issued in place (asm volatile) so the next unit's rows load during this unit's reduce / W2 phase
    auto load_bq = [&](int ui) {
      const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
      const bool valid = idx < S.ntok[e];
      if (fused) {   // bf16(p * gain) straight from the pooler output (lanes of token column 0)
        const float* pr = p.pp + warp * KPW + 16 * c;
        const float* gr = p.gain + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++) {
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            uint32_t w4[4] = {0u, 0u, 0u, 0u};
            if (valid) {
              const float4 a = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh));
              const float4 b = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh + 4));
              const float4 ga = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh));
              const float4 gb = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4));
              w4[0] = bf2(a.x * ga.x, a.y * ga.y); w4[1] = bf2(a.z * ga.z, a.w * ga.w);
              w4[2] = bf2(b.x * gb.x, b.y * gb.y); w4[3] = bf2(b.z * gb.z, b.w * gb.w);
            }
            bq[jj][hh] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
          }
        }
      } else {
        const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++)
#pragma unroll
          for (int hh = 0; hh < 2; hh++)
            asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
                         "@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
                         : "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)   // early clobber: written before the address is read
                         : "l"(src + jj * 64 + 8 * hh), "r"((unsigned)valid));
      }
    };
    {
      const int u_first = getu(0);
      if (u_first != UL_END) load_bq(u_first);
    }
    asm volatile("bar.arrive 6, %0;" ::"n"(NTHREADS) : "memory");   // first loads issued: the producer may start
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int k = 0;; k++) {
      const int ui = getu(k);
      const bool has = ui != UL_END;
      if (has) {   // ---- W13 of unit k: 4 m-tiles, reduce, SwiGLU, swap halves with the partner
        const int e = ui & 255;
        const int j = k % NXB;
#ifdef M8_NOPF
        if (k > 0 && p.T > 1 && (getu(k - 1) & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(ui);
#endif
        if (tid == 0) mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2);   // the partner's half of unit k
        float4* pk = part + (k & 1) * (4 * NCW * 32);
#pragma unroll 1
        for (int i = 0; i < 4; i++, n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
          stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
          __syncwarp();
          if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
          pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
        asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");   // [A]: unit k's partials complete
        const int un = getu(k + 1);
        const bool nxt = un != UL_END;
#ifndef M8_NOPF
        // the next unit's token rows, if its (expert, chunk) differs (T = 1: never). Only after [A]: this warp's MMAs
        // (stored to the partial buffer above) have certainly read bq; loads issued while they were in flight
        // corrupted it (seen as ~1% errors on chunked experts)
        if (nxt && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(un);
#endif
        M8T(3 + 2 * k);
        // every warp passed W2(k - 2) (iteration k - 1): its buffer is free for the partner's unit k + 1 half
        if (tid == 0 && k >= 2 && nxt) mbar_arrive_remote(map_rank(bars_s + (FRE + (k - 2) % NXB) * 8, other));
        {   // reduce m-tile i = warp / WPM over the warps (each of its WPM warps sums PPW partials), SwiGLU by the first
          const int i = warp / WPM, hf = warp % WPM;
          float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
          for (int w = 0; w < PPW; w++) {
            const float4 v = pk[(i * NCW + PPW * hf + w) * 32 + lane];
            s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
          }
          float4* px = reinterpret_cast<float4*>(smem + PX_OFF) + i * (WPM - 1) * 32 + lane;
          if (hf) px[(hf - 1) * 32] = s4;
          asm volatile("bar.sync %0, %1;" ::"r"(2 + i), "r"(WPM * 32) : "memory");
          if (!hf) {
#pragma unroll
            for (int o_ = 0; o_ < WPM - 1; o_++) {
              const float4 o = px[o_ * 32];
              s4.x += o.x; s4.y += o.y; s4.z += o.z; s4.w += o.w;
            }
            float gsc = S.gs1[e];
            if (fused) {   // r = rsqrt(mean p^2 + 1e-5) of the token row (bq held p * gain)
              float tot = 0.f;
#pragma unroll
              for (int w = 0; w < 8; w++) tot += S.ssp[w];
              gsc *= rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
            }
            const float ga = s4.x * gsc, gb = s4.y * gsc, ua = s4.z * gsc, ub = s4.w * gsc;
            const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua, vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
            const float na = __shfl_down_sync(FULL, va, 4), nb = __shfl_down_sync(FULL, vb, 4);
            // the partner must have consumed unit k - 3 from its buffer j before we overwrite our half there
            if (k >= NXB) mbar_wait_cl(bars_s + (FRE + j) * 8, ((k / NXB) - 1) & 1);
            if ((g & 1) == 0) {
              __nv_bfloat16* ib = inter + j * (MAXT * 64);
              const int f = 8 * (4 * (int)rank + i) + g;
              const uint32_t wa = bf2(va, na), wb = bf2(vb, nb);
              uint32_t* la = reinterpret_cast<uint32_t*>(ib + (2 * c) * 64 + f);
              uint32_t* lb = reinterpret_cast<uint32_t*>(ib + (2 * c + 1) * 64 + f);
              *la = wa;
              *lb = wb;
              const uint32_t rbar = map_rank(bars_s + (XCH + j) * 8, other);
              st_async_b32(map_rank(smem_u32(la), other), wa, rbar);
              st_async_b32(map_rank(smem_u32(lb), other), wb, rbar);
            }
          }
        }
      }
      if (k >= 1) {   // ---- W2 of unit k - 1: rows [2048 rank, +2048) of its quad slice x all 64 features
        const int kk = k - 1, ui = getu(kk), e = ui & 255, ch = (ui >> 16) & 255;
        const int nt = min(MAXT, S.ntok[e] - MAXT * ch);   // this chunk's tokens
        const int j = kk % NXB;
        // our half of unit k - 1 was stored before [A] of this iteration; the last unit has no later [A]
        if (!has) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
        mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);   // the partner's half
        M8T(4 + 2 * kk);
        const __nv_bfloat16* ib = inter + j * (MAXT * 64);
        const uint4 b0 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c);
        const uint4 b1 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c + 8);
        float* zst = reinterpret_cast<float*>(smem + ZST_OFF) + warp * (MAXT * ZST_LD);
        float* zt[MAXT / 2];   // this lane's reduction targets: token col (lane + 32 i) >> 4, rows 4 x ((lane + 32 i) & 15)
#pragma unroll
        for (int i = 0; i < MAXT / 2; i++) {
          const int t = (lane + 32 * i) >> 4;
          zt[i] = p.z + (size_t)S.route[e][MAXT * ch + (t < nt ? t : 0)] * HD + 4 * ((lane + 32 * i) & 15);
        }
#pragma unroll 1
        for (int h = 0; h < 2; h++, n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#pragma unroll
          for (int hb = 0; hb < NBAT; hb++) {   // 4 records (64 rows) at a time: compute, stage, vector-reduce
            float acc[4][4];
#pragma unroll
            for (int ii = 0; ii < 4; ii++) {
              const unsigned char* rec = ring + slot * STAGE + (RPW * warp + 4 * hb + ii) * QB;
              const uint4 q4 = *reinterpret_cast<const uint4*>(rec + lane * 16);
              const uint32_t sw = *reinterpret_cast<const unsigned short*>(rec + 512 + lane * 2);
              const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);
              acc[ii][0] = acc[ii][1] = acc[ii][2] = acc[ii][3] = 0.f;
#pragma unroll
              for (int s = 0; s < 4; s++) {
                uint32_t a0, a1, a2, a3;
                dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
                const uint4& b = (s < 2) ? b0 : b1;
                mma16816(acc[ii], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
              }
            }
            if (hb == NBAT - 1) {
              __syncwarp();
              if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
            }
#ifndef M8_NORED
            __syncwarp();   // the previous batch's staged values are consumed
#pragma unroll
            for (int ii = 0; ii < 4; ii++) {
              zst[(2 * c) * ZST_LD + 16 * ii + g] = acc[ii][0];
              zst[(2 * c + 1) * ZST_LD + 16 * ii + g] = acc[ii][1];
              zst[(2 * c) * ZST_LD + 16 * ii + g + 8] = acc[ii][2];
              zst[(2 * c + 1) * ZST_LD + 16 * ii + g + 8] = acc[ii][3];
            }
            __syncwarp();
            const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
            for (int i = 0; i < MAXT / 2; i++) {   // 16 float4 groups per token column: up to 128 per batch
              const int idx = lane + 32 * i;
              if (idx < 16 * nt) {
                const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
                red_add_v4(zt[i] + rb, v);
              }
            }
#else
            if (acc[0][0] == 12345.f) p.z[g] = acc[1][1] + acc[2][2] + acc[3][3];
#endif
          }
        }
      }
      if (!has) break;
    }
    M8T(59);
  }
  __syncwarp();
  cluster_sync();   // neither CTA leaves while its partner may still access its shared memory
  if (Dg > 0 && tid == 0) {   // the last CTA out resets the claim counter for the next call
    __threadfence();
    if (atomicAdd(p.pool + 1, 1) == (int)gridDim.x - 1) { p.pool[0] = 0; p.pool[1] = 0; }
  }
}
// post-expert norm per route ((1 + w) z, RMS over 4096, eps 1e-8), routing weights, sum over the token's local routes
// -> out [T, 4096] bf16; re-zeroes the routes' z rows. One CTA per token, 512 threads x 8 features.
__global__ void __launch_bounds__(512) moe8c_kernel(float* z, const int* ids, const int* ls_ptr, const float* topw,
                                                    const float* postw, __nv_bfloat16* out, float* pz, float* lz,
                                                    const float* gs2, const unsigned* amask) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ float red[TOPK][16];
  __shared__ float coef[TOPK];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int f0 = tid * 8;
  float pw[8];
  {
    const float4 a = __ldg(reinterpret_cast<const float4*>(postw + f0));
    const float4 b = __ldg(reinterpret_cast<const float4*>(postw + f0 + 4));
    pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pz) {   // fused mode: the pooler output row and the logits are zero at rest (moeprep cleared them before)
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tid < 64) reinterpret_cast<float4*>(lz + (size_t)t * 256)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int ls = *ls_ptr;
  const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;   // hybrid mode: moe8's experts only
  unsigned local = 0;
  float g2s[TOPK];   // the route's expert's W2 global scale (moe8 accumulates unscaled partials)
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = __ldg(ids + t * TOPK + s) - ls;
    const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
    if (lo) local |= 1u << s;
    g2s[s] = lo ? __ldg(gs2 + e) : 0.f;
  }
  float zz[TOPK][8];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    float ss = 0.f;
    if (local >> s & 1) {
      float* zr = z + (size_t)(t * TOPK + s) * HD + f0;
      const float4 a = __ldcg(reinterpret_cast<const float4*>(zr));
      const float4 b = __ldcg(reinterpret_cast<const float4*>(zr + 4));
      const float gg = g2s[s];
      zz[s][0] = a.x * gg * pw[0]; zz[s][1] = a.y * gg * pw[1]; zz[s][2] = a.z * gg * pw[2]; zz[s][3] = a.w * gg * pw[3];
      zz[s][4] = b.x * gg * pw[4]; zz[s][5] = b.y * gg * pw[5]; zz[s][6] = b.z * gg * pw[6]; zz[s][7] = b.w * gg * pw[7];
      reinterpret_cast<float4*>(zr)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(zr)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; k++) ss += zz[s][k] * zz[s][k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) zz[s][k] = 0.f;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  __syncthreads();
  if (tid < TOPK) {
    float ss = 0.f;
    for (int w = 0; w < 16; w++) ss += red[tid][w];
    coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; k++) o[k] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float cf = coef[s];
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] += cf * zz[s][k];
  }
  uint4 v;
  v.x = bf2(o[0], o[1]); v.y = bf2(o[2], o[3]); v.z = bf2(o[4], o[5]); v.w = bf2(o[6], o[7]);
  *reinterpret_cast<uint4*>(out + (size_t)t * HD + f0) = v;
}
// The same combine split over a cluster of SL CTAs per token (feature slices of HD / SL): every route's z slice loads
// in one round trip, partial sums of squares go to the cluster through distributed shared memory. Small T: the one-CTA
// combine ran on a single SM (d1: ~4 us between the moe kernel's end and the combine's end).
template <int SL>
__global__ void __launch_bounds__(HD / SL / 4) moe8c2_kernel(float* z, const int* ids, const int* ls_ptr, const float* topw,
                                                            const float* postw, __nv_bfloat16* out, const float* gs2,
                                                            const unsigned* amask) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NT = HD / SL / 4, NW = NT / 32;
  __shared__ float red[TOPK][NW];
  __shared__ float part[TOPK];
  __shared__ float coef[TOPK];
  const int t = blockIdx.x / SL, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t r = cluster_rank();
  const int f0 = (int)r * (HD / SL) + tid * 4;
  const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + f0));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int ls = *ls_ptr;
  const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;
  unsigned local = 0;
  float g2s[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = __ldg(ids + t * TOPK + s) - ls;
    const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
    if (lo) local |= 1u << s;
    g2s[s] = lo ? __ldg(gs2 + e) : 0.f;
  }
  float4 zv[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++)   // all routes' slices in flight at once
    zv[s] = (local >> s & 1) ? __ldcg(reinterpret_cast<const float4*>(z + (size_t)(t * TOPK + s) * HD + f0))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float gg = g2s[s];
    zv[s].x *= gg * pw.x; zv[s].y *= gg * pw.y; zv[s].z *= gg * pw.z; zv[s].w *= gg * pw.w;
    if (local >> s & 1) *reinterpret_cast<float4*>(z + (size_t)(t * TOPK + s) * HD + f0) = make_float4(0.f, 0.f, 0.f, 0.f);
    float ss = zv[s].x * zv[s].x + zv[s].y * zv[s].y + zv[s].z * zv[s].z + zv[s].w * zv[s].w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  __syncthreads();
  if (tid < TOPK) {
    float ss = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) ss += red[tid][w];
    part[tid] = ss;
  }
  cluster_sync();   // every CTA's partial sums visible cluster-wide
  if (tid < TOPK) {
    float tot = 0.f;
#pragma unroll
    for (int q = 0; q < SL; q++) {
      float v;
      asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(map_rank(smem_u32(&part[tid]), (uint32_t)q)) : "memory");
      tot += v;
    }
    coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(tot * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float cf = coef[s];
    o0 += cf * zv[s].x; o1 += cf * zv[s].y; o2 += cf * zv[s].z; o3 += cf * zv[s].w;
  }
  uint2 v;
  v.x = bf2(o0, o1); v.y = bf2(o2, o3);
  *reinterpret_cast<uint2*>(out + (size_t)t * HD + f0) = v;
  cluster_sync();   // no CTA leaves while a partner may still read its partial sums
}
}  // namespace m8
static int g_m8c_slices = 1;   // -1: by T (8 slices for T <= 16, 4 for T <= 32, else one CTA per token); 0 / 1: one CTA (default: the sliced combine measured neutral)
void moe8c_slices(int64_t s) { g_m8c_slices = (int)s; }

void moe8_trace(torch::Tensor out) {
#ifdef M8_TRACE
  cudaMemcpyFromSymbol(out.data_ptr(), m8::g_m8tr, sizeof(unsigned long long) * 264 * 64);
#endif
}

void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
  m8::Params p = {};
  p.cap = (int)((grid >> 16) & 0xFF);   // grid bits 16..23: in-flight stage cap (0: off)
  p.amax = (int)((grid >> 24) & 0xF);   // grid bits 24..27: hybrid mode, experts with at most amax tokens (0: off)
  p.dynpct = (int)((grid >> 32) & 0xFF);   // grid bits 32..39: dynamic tail, percent of the units (0: off)
  grid &= 0xFFFF;
  if (p.dynpct > 0) {
    TORCH_CHECK(p.dynpct <= 100 && amask.numel() >= 4, "moe8 dynamic tail: pool counters (amask[1..2])");
    p.pool = amask.data_ptr<int>() + 1;
  }
  TORCH_CHECK(p.amax <= m8::MAXT, "moe8: amax <= 8");
  if (p.amax > 0) {
    TORCH_CHECK(amask.numel() >= 1, "moe8 hybrid: amask");
    p.amask_out = reinterpret_cast<unsigned*>(amask.data_ptr<int>());
  }
  if (pp.numel() > 0) {   // fused T = 1: routing + normalization in the kernel; ids / wts are outputs
    TORCH_CHECK(x.size(0) == 1, "moe8 fused mode: T = 1");
    p.pp = pp.data_ptr<float>(); p.lg = lg.data_ptr<float>(); p.rbias = rbias.data_ptr<float>(); p.gain = gain.data_ptr<float>();
    p.ids_out = ids.data_ptr<int>(); p.wts_out = wts.data_ptr<float>();
  }
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.ls_ptr = ls.data_ptr<int>();
  p.T = (int)x.size(0);
  TORCH_CHECK(p.T <= (p.amax > 0 ? m8::MAXTH : m8::MAXTT), "moe8: at most 32 tokens (256 in hybrid mode)");
  TORCH_CHECK(z.numel() >= (int64_t)p.T * 8 * 4096, "moe8: z rows");
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2q = w2q.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.z = z.data_ptr<float>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(m8::moe8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, m8::SMEM_BYTES);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(grid & ~1LL));
  cfg.blockDim = dim3(m8::NTHREADS);
  cfg.dynamicSmemBytes = m8::SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8_kernel, p) == cudaSuccess, "moe8 launch");
}

void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask) {
  const int T = (int)out.size(0);
  const int sl = g_m8c_slices >= 0 ? g_m8c_slices : (T <= 16 ? 8 : T <= 32 ? 4 : 1);
  if (sl > 1 && pz.numel() == 0) {   // sliced combine (fused mode's pz / lz clears stay on the one-CTA kernel)
    cudaLaunchConfig_t cf2 = {};
    cf2.gridDim = dim3((unsigned)(T * sl));
    cf2.blockDim = dim3((unsigned)(m8::HD / sl / 4));
    cf2.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute a2[2];
    a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a2[0].val.programmaticStreamSerializationAllowed = 1;
    a2[1].id = cudaLaunchAttributeClusterDimension;
    a2[1].val.clusterDim.x = (unsigned)sl; a2[1].val.clusterDim.y = 1; a2[1].val.clusterDim.z = 1;
    cf2.attrs = a2;
    cf2.numAttrs = 2;
    const unsigned* amp = amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr;
    cudaError_t er;
    if (sl == 8)
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<8>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    else if (sl == 4)
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<4>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    else
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<2>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    TORCH_CHECK(er == cudaSuccess, "moe8c2 launch: ", cudaGetErrorString(er));
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(512);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8c_kernel, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                                 topw.data_ptr<float>(), postw.data_ptr<float>(),
                                 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                 pz.numel() ? pz.data_ptr<float>() : (float*)nullptr,
                                 lz.numel() ? lz.data_ptr<float>() : (float*)nullptr, gs2.data_ptr<float>(),
                                 amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr) == cudaSuccess,
              "moe8c launch");
}
"""
_M8_CPP = r"""
void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask);
void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask);
void moe8_trace(torch::Tensor out);
void moe8c_slices(int64_t s);
"""
_F1_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace m8 {
constexpr int HD = 4096, NEXP = 32, TOPK = 8, MAXT = 8;   // MAXT: tokens per unit (one n8 tile)
constexpr int MAXTT = 32;   // tokens per call: an expert with more than 8 tokens runs as ceil(n / 8) chunks
constexpr int MAXTH = 256;  // hybrid mode (amax > 0): tokens per call; only experts with at most amax <= 8 tokens
constexpr int MAXU = 64;    // units per CTA (at most 64 chunks x 64 quads over 66 clusters)
constexpr int UL_PEND = -1, UL_END = 0x7FFFFFFF;   // unit list entries: not claimed yet / no more units
#ifndef M8_NCW
#define M8_NCW 8
#endif
constexpr int NCW = M8_NCW, W_PROD = NCW, NTHREADS = (NCW + 1) * 32;   // consumer warps (8 or 16) + the producer
constexpr int GPW = 32 / NCW, JPW = 2 * GPW, KPW = 4096 / NCW;   // W13: granules / 64-K groups / K per warp and m-tile
constexpr int RPW = 64 / NCW, NBAT = RPW / 4;                     // W2: records per warp and stage, batches of 4
constexpr int WPM = NCW / 4, PPW = NCW / WPM;                     // reduce: warps per m-tile, partials per warp
constexpr int GRAN = 1152, STAGE = 32 * GRAN;   // 36864 B: one W13 m-tile, or 64 W2 m-tile quads
constexpr int QB = 576;                          // W2 bytes per (m-tile, quad)
#ifndef M8_NSLOT
#define M8_NSLOT 4
#endif
constexpr int NSLOT = M8_NSLOT;
#ifndef M8_MINB
#define M8_MINB 1
#endif
constexpr unsigned FULL = 0xffffffffu;
constexpr int NXB = 3;                                    // swap buffers (unit k uses k % 3)
constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;        // [2 parity][4 m-tiles][NCW][32 lanes] float4
constexpr int INTER_OFF = PART_OFF + 2 * 4 * NCW * 32 * 16;  // [NXB][MAXT cols][64 features] bf16
constexpr int BAR_OFF = INTER_OFF + NXB * MAXT * 64 * 2;  // full[NSLOT], empty[NSLOT], xch[NXB], fre[NXB]
constexpr int NBARS = 2 * NSLOT + 2 * NXB;
#ifdef M8_NOFUSED
constexpr int XS_BYTES = 0;                               // fused mode compiled out (shared memory for 16 warps)
#else
constexpr int XS_BYTES = HD * 2;                          // fused mode: the normalized activation row (bf16)
#endif
constexpr int XCH = 2 * NSLOT, FRE = 2 * NSLOT + NXB;     // barrier indices
constexpr int XS_OFF = (BAR_OFF + NBARS * 8 + 15) / 16 * 16;
constexpr int ZST_LD = 68;                                // staging column stride (floats): conflict-free stores
constexpr int PX_OFF = XS_OFF + XS_BYTES;                 // [4 m-tiles][WPM - 1][32 lanes] float4: reduce exchange
constexpr int ZST_OFF = PX_OFF + 4 * (WPM - 1) * 32 * 16;                // [NCW][MAXT cols][ZST_LD] fp32: W2 partials -> v4 reductions
constexpr int TAB_OFF = ZST_OFF + NCW * MAXT * ZST_LD * 4;
struct Tab {
  int E;
  int U;                    // units: 64 quads x chunks, summed over the active experts
  int ul[MAXU];             // this CTA's units in order: e | q << 8 | chunk << 16 | (last chunk) << 24
  int gids[TOPK];           // fused mode: token 0's experts (global ids) and routing weights
  float gwt[TOPK];
  float ssp[NCW];           // fused mode: partial sums of squares of the pooler row
  int ex[NEXP];
  int ntok[NEXP];
  int fill[NEXP];           // hybrid mode: table fill positions
  int ubase[NEXP];          // per expert: its first unit (global unit order) ...
  int unch[NEXP];           // ... and its chunks (0: not active): decodes a dynamically claimed unit
  int ns;                   // this cluster's static units (S.ul[0 .. ns)); later entries are claimed (dynamic tail)
  unsigned char tok[NEXP][MAXTT];      // the expert's tokens in pair order
  unsigned short route[NEXP][MAXTT];   // and their route indices t * 8 + s
  float gs1[NEXP], gs2[NEXP];
};
constexpr int SMEM_BYTES = TAB_OFF + (int)sizeof(Tab);

struct Params {
  const __nv_bfloat16* x;   // [T, 4096]
  const int* ids;           // [T, 8] global expert ids
  const int* ls_ptr;        // first local expert (device)
  int T;
  const uint8_t* w1;
  const uint8_t* w2q;
  const float* gs1;         // [32] w13 global scale * 128
  const float* gs2;         // [32] w2 global scale * 128
  float* z;                 // [T * 8][4096] fp32, zero at rest
  int* cnt;                 // CTAs done (zero at rest; the last one resets it)
  const float* topw;        // [T, 8] routing weights
  const float* postw;       // [4096] 1 + post-expert norm weight
  __nv_bfloat16* out;       // [T, 4096]
  // fused mode (T = 1, pp != nullptr): routing + normalization of the pooler output here (no moeprep kernel)
  const float* pp;          // pooler output [4096] fp32
  const float* lg;          // router logits [256] fp32
  const float* rbias;       // [256] router bias
  const float* gain;        // [4096] 1 + pre-expert norm weight
  int cap;                  // > 0: at most cap stages issued but not landed (loads queue behind in-flight TMA bytes)
  int* ids_out;             // [8] global expert ids (for the layer's output and the combine)
  float* wts_out;           // [8] routing weights
  // hybrid mode (amax > 0, T <= 256): only the local experts with 1..amax tokens (one chunk each); the moe session's
  // kernel takes the others. Their mask goes to amask_out for the combine (and for the other kernel's own split).
  int amax;
  unsigned* amask_out;
  // dynamic tail (dynpct > 0): the last dynpct % of the units are not split statically; clusters claim them one at a
  // time from pool[0] (rank 0's producer, two units ahead; the partner gets the code through DSMEM). Per-SM DRAM
  // bandwidth is unequal under load, so equal static ranges leave a tail. pool[0..1] zero at rest (the last CTA resets).
  int dynpct;
  int* pool;
  // F1: in-kernel combine (no moe8c): done[0] counts CTAs whose z reductions are visible, done[1] the finished
  // combiners (the last one resets both); out / postw / topw / gs2 as in moe8c
  int* done;
};
// dynamic tail in whole quads (an (expert, quad) with all its chunks, so a quad's chunk re-reads stay L2 hits): only
// with at least 3 units per cluster on average (fewer: the claims cost more than they balance, e.g. d1 with one expert)
__device__ __forceinline__ int dyn_groups(int E, int U, int ncl, int pct) { return U >= 3 * ncl ? 64 * E * pct / 100 : 0; }
// first unit of quad group gi (groups in expert-major order: active expert gi / 64, quad gi % 64)
__device__ __forceinline__ int group_unit(const Tab& S, int E, int U, int gi) {
  if (gi >= 64 * E) return U;
  const int e = S.ex[gi >> 6];
  return S.ubase[e] + (gi & 63) * S.unch[e];
}
__device__ __forceinline__ uint32_t f2ord(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
#define MP_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}
// cluster-scope acquire: the partner's st.async data (complete_tx on our barrier) is visible after this
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
#ifndef M8_ACQ_CL
  // the partner's data arrives by st.async with complete_tx on this (local) barrier, as TMA data does: the default
  // CTA-scope wait makes it visible (an acquire.cluster wait costs a fence per call)
  mbar_wait(bar, parity);
  return;
#endif
  asm volatile(
      "{\n.reg .pred p;\nWAITC_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra WAITC_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_normal() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ uint32_t map_rank(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_b32(uint32_t addr, uint32_t v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(addr), "r"(v), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t bar_cluster_addr) {
#ifdef M8_REL_FRE
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster_addr) : "memory");
#else
  // relaxed: the only accesses to order are this CTA's shared-memory reads of the buffer, whose values were consumed by
  // MMAs an iteration ago; a release would also wait for this thread's outstanding global reductions (~1 us)
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster_addr) : "memory");
#endif
}
__device__ __forceinline__ void st_cluster_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
#ifdef M8_TRACE
__device__ unsigned long long g_m8tr[264 * 64];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)
#else
#define M8T(slot) do {} while (0)
#endif
#ifdef M8_L2SRC   // debug: every weight read lands in a small window (L2-resident after the first touch): compute ceiling
#define L2W(off) ((off) & ((size_t)(M8_L2SRC) - 1) & ~(size_t)15)
#else
#define L2W(off) (off)
#endif
__device__ __forceinline__ void red_add_v4(float* a, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void red_add_if(float* a, float v, bool pr) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\n@q red.global.add.f32 [%0], %1;\n}" :: "l"(a), "f"(v), "r"((unsigned)pr));
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 (with the 2^-126 code bias: code * scale = value * 2^-7)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// one lane's 8 codes of a k-step -> the 4 A registers (rows g, g + 8, g, g + 8), scaled (the moe session's decode)
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// W13 m-tile: this warp's K piece (granules 4 warp .. 4 warp + 3) times the token tile (bq)
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2], float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < GPW; G++) {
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
__device__ __forceinline__ uint32_t bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

// F1 in-kernel combine of token t by the CTA's consumer threads (tid < 512): moe8c's body
__device__ __forceinline__ void combine_token(const Params& p, int t, int tid, int ls, float (&red)[TOPK][16], float (&coef)[TOPK]) {
  const int warp = tid >> 5, lane = tid & 31, f0 = tid * 8;
  float pw[8];
  {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p.postw + f0));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p.postw + f0 + 4));
    pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
  }
  unsigned local = 0;
  float g2s[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = __ldg(p.ids + t * TOPK + s) - ls;
    const bool lo = e >= 0 && e < NEXP;
    if (lo) local |= 1u << s;
    g2s[s] = lo ? __ldg(p.gs2 + e) : 0.f;
  }
  float zz[TOPK][8];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    float ss = 0.f;
    if (local >> s & 1) {
      float* zr = p.z + (size_t)(t * TOPK + s) * HD + f0;
      const float4 a = __ldcg(reinterpret_cast<const float4*>(zr));
      const float4 b = __ldcg(reinterpret_cast<const float4*>(zr + 4));
      const float gg = g2s[s];
      zz[s][0] = a.x * gg * pw[0]; zz[s][1] = a.y * gg * pw[1]; zz[s][2] = a.z * gg * pw[2]; zz[s][3] = a.w * gg * pw[3];
      zz[s][4] = b.x * gg * pw[4]; zz[s][5] = b.y * gg * pw[5]; zz[s][6] = b.z * gg * pw[6]; zz[s][7] = b.w * gg * pw[7];
      reinterpret_cast<float4*>(zr)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(zr)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; k++) ss += zz[s][k] * zz[s][k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) zz[s][k] = 0.f;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  if (tid < TOPK) {
    float ss = 0.f;
    for (int w = 0; w < 16; w++) ss += red[tid][w];
    coef[tid] = (local >> tid & 1) ? __ldg(p.topw + t * TOPK + tid) * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; k++) o[k] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float cf = coef[s];
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] += cf * zz[s][k];
  }
  uint4 v;
  v.x = bf2(o[0], o[1]); v.y = bf2(o[2], o[3]); v.z = bf2(o[4], o[5]); v.w = bf2(o[6], o[7]);
  *reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f0) = v;
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NTHREADS, M8_MINB) moe8_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  unsigned char* ring = smem + RING_OFF;
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(smem + INTER_OFF);
  Tab& S = *reinterpret_cast<Tab*>(smem + TAB_OFF);
  const uint32_t rank = cluster_rank(), other = rank ^ 1u;
  const int cl = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the unpooler GEMV may launch (it waits)
  if (tid == 0) {
    for (int i = 0; i < NSLOT; i++) { mbar_init(bars_s + i * 8, 1); mbar_init(bars_s + (NSLOT + i) * 8, NCW); }
    for (int i = 0; i < NXB; i++) { mbar_init(bars_s + (XCH + i) * 8, 1); mbar_init(bars_s + (FRE + i) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  M8T(0);
  if (warp == 0)
    for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;
  // inputs / weights that no predecessor writes: before the PDL wait
  const int ls = *p.ls_ptr;
  const float g1pre = warp == 0 ? __ldg(p.gs1 + lane) : 0.f, g2pre = warp == 0 ? __ldg(p.gs2 + lane) : 0.f;
  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel
  M8T(1);
  const bool fused = p.pp != nullptr;
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + XS_OFF);
  if (fused) {   // T = 1: token 0's top-8 (moeprep's warp code) and its RMS-normalized row, in every CTA
    float pv[16];
    if (warp == 0) {
      float bi[8], sc[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        bi[k] = __ldg(p.rbias + k * 32 + lane);
        sc[k] = __fdividef(1.f, 1.f + __expf(-__ldcg(p.lg + k * 32 + lane) * 0.1767766952966369f));
      }
      uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
      k0 = (f2ord(sc[0] + bi[0]) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
      k1 = (f2ord(sc[1] + bi[1]) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
      k2 = (f2ord(sc[2] + bi[2]) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
      k3 = (f2ord(sc[3] + bi[3]) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
      k4 = (f2ord(sc[4] + bi[4]) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
      k5 = (f2ord(sc[5] + bi[5]) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
      k6 = (f2ord(sc[6] + bi[6]) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
      k7 = (f2ord(sc[7] + bi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
      MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
      MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
      MP_CAS(k1, k2) MP_CAS(k5, k6)
      MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
      MP_CAS(k2, k4) MP_CAS(k3, k5)
      MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
#pragma unroll
      for (int s2 = 1; s2 < 32; s2 <<= 1) {
        const uint32_t o0 = __shfl_xor_sync(FULL, k7, s2), o1 = __shfl_xor_sync(FULL, k6, s2);
        const uint32_t o2 = __shfl_xor_sync(FULL, k5, s2), o3 = __shfl_xor_sync(FULL, k4, s2);
        const uint32_t o4 = __shfl_xor_sync(FULL, k3, s2), o5 = __shfl_xor_sync(FULL, k2, s2);
        const uint32_t o6 = __shfl_xor_sync(FULL, k1, s2), o7 = __shfl_xor_sync(FULL, k0, s2);
        k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
        k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
        MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
        MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
        MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
      }
      uint32_t mine = k0;
      mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
      mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
      mine = lane == 7 ? k7 : mine;
      const int eg = 255 - (int)(mine & 0xFFu), owner = eg & 31, slot = eg >> 5;
      float sv = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float x = __shfl_sync(FULL, sc[k], owner);
        sv = slot == k ? x : sv;
      }
      float tot = lane < 8 ? sv : 0.f;
      tot += __shfl_xor_sync(FULL, tot, 1);
      tot += __shfl_xor_sync(FULL, tot, 2);
      tot += __shfl_xor_sync(FULL, tot, 4);
      if (lane < 8) {
        const float wv = __fdividef(sv, tot + 1e-15f);
        S.gids[lane] = eg;
        S.gwt[lane] = wv;
        if (blockIdx.x == 0) { p.ids_out[lane] = eg; p.wts_out[lane] = wv; }
      }
    } else if (warp <= 8) {   // warps 1..8: the pooler row, 16 values per thread
      const int i0 = (tid - 32) * 16;
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.pp + i0) + q4);
        pv[4 * q4] = v.x; pv[4 * q4 + 1] = v.y; pv[4 * q4 + 2] = v.z; pv[4 * q4 + 3] = v.w;
      }
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 16; k++) ss += pv[k] * pv[k];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
      if (lane == 0) S.ssp[warp - 1] = ss;
    }
    // fused v2: the token row enters the W13 MMAs as bf16(p * gain); the RMS factor r = rsqrt(mean p^2 + 1e-5)
    // (a scalar per token) is applied to the W13 sums before the SwiGLU, so nothing waits for this reduction
    __syncwarp();   // warp 0's routing (S.gids) before its table build
  }
  if (p.amax > 0) {   // hybrid (T <= 256): all threads; every id in flight at once, counts by match_any + shared
    // atomics, then the tables of the small experts only (fill order within an expert is arbitrary: each route has its
    // own z row and token column, so the result does not depend on it)
    constexpr int PPT = (MAXTH * TOPK + NTHREADS - 1) / NTHREADS;
    const int npairs = p.T * TOPK;
    int vv[PPT];
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      const int pr = tid + u * NTHREADS;
      const int v = pr < npairs ? __ldg(p.ids + pr) - ls : -1;
      vv[u] = (unsigned)v < (unsigned)NEXP ? v : -1;
    }
    if (tid < NEXP) { S.ntok[tid] = 0; S.fill[tid] = 0; }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      if (u * NTHREADS < npairs) {   // block-uniform
        const unsigned m = __match_any_sync(FULL, vv[u]);
        if (vv[u] >= 0 && lane == __ffs(m) - 1) atomicAdd(&S.ntok[vv[u]], __popc(m));
      }
    }
    __syncthreads();
    const int cnt = S.ntok[lane];
    const unsigned am = __ballot_sync(FULL, cnt > 0 && cnt <= p.amax);
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      const int v = vv[u];
      if (v >= 0 && (am >> v & 1)) {
        const int pr = tid + u * NTHREADS, pos = atomicAdd(&S.fill[v], 1);
        S.tok[v][pos] = (unsigned char)(pr / TOPK);
        S.route[v][pos] = (unsigned short)pr;
      }
    }
    __syncthreads();
    if (warp == 0) {
      // both CTAs of a cluster must list an expert's tokens in the same order (they swap W13 halves by token column):
      // sort the (at most 8) atomically placed entries by route
      if (am >> lane & 1) {
        const int n = cnt;
        for (int a = 1; a < n; a++) {
          const unsigned short r = S.route[lane][a];
          const unsigned char tk = S.tok[lane][a];
          int b = a - 1;
          for (; b >= 0 && S.route[lane][b] > r; b--) { S.route[lane][b + 1] = S.route[lane][b]; S.tok[lane][b + 1] = S.tok[lane][b]; }
          S.route[lane][b + 1] = r;
          S.tok[lane][b + 1] = tk;
        }
      }
      const unsigned lt = (1u << lane) - 1;
      if (am >> lane & 1) S.ex[__popc(am & lt)] = lane;
      S.gs1[lane] = g1pre;
      S.gs2[lane] = g2pre;
      __syncwarp();
      const int E = __popc(am), U = 64 * E, Us = U - dyn_groups(E, U, ncl, p.dynpct);   // one chunk per expert
      const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
      for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
      S.unch[lane] = (am >> lane) & 1;
      S.ubase[lane] = 64 * __popc(am & lt);
      if (lane == 0) {
        S.E = E; S.U = U; S.ns = u1 - u0;
        if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
        if (blockIdx.x == 0) *p.amask_out = am;
      }
    }
  } else if (warp == 0 && p.T <= MAXT) {   // T <= 8: no expert exceeds one chunk; tables from the two halves of the pairs
    const int npairs = p.T * TOPK;
    int v0 = lane < npairs ? (fused ? S.gids[lane] : __ldg(p.ids + lane)) - ls : -1;
    int v1 = lane + 32 < npairs ? __ldg(p.ids + lane + 32) - ls : -1;
    v0 = (v0 >= 0 && v0 < NEXP) ? v0 : -1;
    v1 = (v1 >= 0 && v1 < NEXP) ? v1 : -1;
    const unsigned lt = (1u << lane) - 1;
    S.ntok[lane] = 0;
    __syncwarp();
    const unsigned m0 = __match_any_sync(FULL, v0), m1 = __match_any_sync(FULL, v1);
    const int r0 = __popc(m0 & lt), r1 = __popc(m1 & lt);
    if (v0 >= 0) {   // pairs 0..31 (tokens 0..3)
      S.tok[v0][r0] = (unsigned char)(lane / TOPK); S.route[v0][r0] = (unsigned short)lane;
      if (r0 == 0) S.ntok[v0] = __popc(m0);
    }
    __syncwarp();
    const int b1 = v1 >= 0 ? S.ntok[v1] : 0;
    __syncwarp();
    if (v1 >= 0) {   // pairs 32..63 (tokens 4..7) after them
      S.tok[v1][b1 + r1] = (unsigned char)((lane + 32) / TOPK); S.route[v1][b1 + r1] = (unsigned short)(lane + 32);
      if (r1 == 0) S.ntok[v1] = b1 + __popc(m1);
    }
    __syncwarp();
    const int cnt = S.ntok[lane];
    const unsigned act = __ballot_sync(FULL, cnt > 0);
    if (cnt > 0) S.ex[__popc(act & lt)] = lane;
    S.gs1[lane] = g1pre;
    S.gs2[lane] = g2pre;
    __syncwarp();
    const int E = __popc(act), U = 64 * E, cl = blockIdx.x >> 1, ncl = gridDim.x >> 1, Us = U - dyn_groups(E, U, ncl, p.dynpct);
    const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
    for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
    S.unch[lane] = cnt > 0 ? 1 : 0;
    S.ubase[lane] = 64 * __popc(act & lt);
    if (lane == 0) {
      S.E = E; S.U = U; S.ns = u1 - u0;
      if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
    }
  } else if (warp == 0) {   // up to 32 tokens: experts with more than 8 tokens run as chunks of 8
    const int npairs = p.T * TOPK;
    const unsigned lt = (1u << lane) - 1;
    int vv[MAXTT * TOPK / 32];
#pragma unroll
    for (int i = 0; i < MAXTT * TOPK / 32; i++) {   // all loads first (one round trip)
      const int pr = 32 * i + lane;
      int v = pr < npairs ? __ldg(p.ids + pr) - ls : -1;
      vv[i] = (v >= 0 && v < NEXP) ? v : -1;
    }
    S.ntok[lane] = 0;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < MAXTT * TOPK / 32; i++) {
      if (32 * i < npairs) {
        const int v = vv[i], pr = 32 * i + lane;
        const unsigned m = __match_any_sync(FULL, v);
        const int r = __popc(m & lt);
        const int b = v >= 0 ? S.ntok[v] : 0;
        __syncwarp();
        if (v >= 0) {
          S.tok[v][b + r] = (unsigned char)(pr / TOPK); S.route[v][b + r] = (unsigned short)pr;
          if (r == 0) S.ntok[v] = b + __popc(m);
        }
        __syncwarp();
      }
    }
    const int cnt = S.ntok[lane];
    const unsigned act = __ballot_sync(FULL, cnt > 0);
    if (cnt > 0) S.ex[__popc(act & lt)] = lane;
    const int nch = (cnt + MAXT - 1) / MAXT;
    int sc = nch;   // inclusive scan of chunks over local experts (ascending)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += y; }
    S.gs1[lane] = g1pre;
    S.gs2[lane] = g2pre;
    // this cluster's units: (expert, quad, chunk), chunks innermost (the same CTA re-reads a quad's weights for each
    // chunk right away: L2 hits)
    const int U = __shfl_sync(FULL, 64 * sc, 31), cl = blockIdx.x >> 1, ncl = gridDim.x >> 1;
    const int mb = 64 * (sc - nch);
    S.unch[lane] = nch;
    S.ubase[lane] = mb;
    __syncwarp();
    const int Ea = __popc(act), Gs = 64 * Ea - dyn_groups(Ea, U, ncl, p.dynpct);
    const int Us = group_unit(S, Ea, U, Gs);   // the static units end where the tail's first quad group starts
    const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
    for (int u = u0 + lane; u - lane < u1; u += 32) {   // owner = last active expert whose first unit is <= u
      int e = 0, nc = 1, bb = 0;
#pragma unroll
      for (int x = 0; x < NEXP; x++) {
        const int bx = __shfl_sync(FULL, mb, x), nx = __shfl_sync(FULL, nch, x);
        if (nx > 0 && bx <= u) { e = x; nc = nx; bb = bx; }
      }
      const int r = u - bb, q = r / nc, c = r - q * nc;
      if (u < u1) S.ul[u - u0] = e | (q << 8) | (c << 16) | ((c == nc - 1 ? 1 : 0) << 24);
    }
    if (lane == 0) {
      S.E = __popc(act); S.U = U; S.ns = u1 - u0;
      if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
    }
  }
  __syncthreads();
  M8T(2);
  // barrier inits visible cluster-wide before any remote access: everyone arrives now; consumers wait before their
  // first swap, the producer (no remote accesses) at the end
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  const int U = S.U, E = S.E, Dg = dyn_groups(E, U, ncl, p.dynpct), Gs = 64 * E - Dg, ns = S.ns;
  const int Dn = Dg;   // nonzero: dynamic tail active
  // unit k of this cluster: static, or (dynamic tail) spin until rank 0's claim has filled it (UL_END: none)
  auto getu = [&](int k) -> int {
    if (k >= MAXU) return UL_END;
    int v = *reinterpret_cast<volatile int*>(&S.ul[k]);
    while (v == UL_PEND) { __nanosleep(32); v = *reinterpret_cast<volatile int*>(&S.ul[k]); }
    return v;
  };
  if (warp == W_PROD) {
    // dynamic tail: the producer writes into the partner's shared memory, so it waits for the cluster first
    if (Dn > 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    // rank 0 claims tail quad groups (pool[0]: next tail group) and writes their units' codes (all chunks, in order)
    // here and into the partner's list; slots [ns, nslot) are filled, nslot is the next free one
    const int maxch = p.amax > 0 ? 1 : (p.T + MAXT - 1) / MAXT;   // chunks of the largest quad group
    int nslot = ns, pend = 0, pend_r = 0;
    bool claims_done = false;
    auto put = [&](int j, int code) {
      *reinterpret_cast<volatile int*>(&S.ul[j]) = code;
      st_cluster_u32(map_rank(smem_u32(&S.ul[j]), 1), (uint32_t)code);
    };
    auto claim_finish = [&]() {
      if (!pend) return;
      pend = 0;
      if (pend_r >= Dg) { put(nslot, UL_END); claims_done = true; return; }
      const int gi = Gs + pend_r, e = S.ex[gi >> 6], q = gi & 63, nc = S.unch[e];
      for (int c = 0; c < nc; c++) put(nslot + c, e | (q << 8) | (c << 16) | ((c == nc - 1 ? 1 : 0) << 24));
      nslot += nc;
    };
    auto claim_issue = [&](int k) {   // keep the slots filled two units ahead of iteration k
      if (rank != 0 || Dg == 0 || claims_done || pend || nslot > k + 2) return;
      if (nslot + maxch >= MAXU) { put(nslot, UL_END); claims_done = true; return; }   // no room for another group
      pend = 1;
      pend_r = atomicAdd(p.pool, 1);
    };
    if (lane == 0)
      while (rank == 0 && Dg > 0 && !claims_done && nslot < 2) { claim_issue(0); claim_finish(); }   // the first slots
    // the consumers' first token-row loads go out before any weight TMA (a load queues behind the SM's in-flight TMA
    // bytes: ~3 us behind 108-144 KB)
    asm volatile("bar.sync 6, %0;" ::"n"(NTHREADS) : "memory");
    if (lane == 0) {   // stage order: W13 (k), then W2 (k - 1): one unit of lag hides the swap
#ifdef M8_POLFIRST
      const uint64_t pol_first = l2_evict_first(), pol_keep = pol_first;
#else
      const uint64_t pol_first = l2_evict_first(), pol_keep = l2_evict_normal();
#endif
      uint64_t pol = pol_first;
      int n = 0;
      auto issue = [&](const uint8_t* src) {
        const int slot = n % NSLOT;
        if (p.cap > 0 && n >= p.cap) {   // stage n - cap has landed: cap the bytes in flight (not the ring size)
          const int m = n - p.cap;
          mbar_wait(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
        }
        mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
#ifdef M8_NOLOAD   // debug: no weight traffic at all (consumers compute on whatever the ring holds): pure compute rate
        mbar_arrive(bars_s + slot * 8);
#else
        mbar_expect_tx(bars_s + slot * 8, STAGE);
        tma_load_ef(ring_s + slot * STAGE, src, STAGE, bars_s + slot * 8, pol);
#endif
        n++;
      };
      for (int k = 0;; k++) {
        claim_issue(k);   // two units ahead (the consumers prefetch unit k + 1's rows at [A] k)
        const int ui = getu(k);
        if (ui != UL_END) {
          const int e = ui & 255, q = (ui >> 8) & 255;
          pol = (ui >> 24) ? pol_first : pol_keep;
          const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
          for (int i = 0; i < 4; i++) issue(b13 + (size_t)i * STAGE);
        }
        if (k >= 1) {
          const int up = getu(k - 1), e = up & 255, q = (up >> 8) & 255;
          pol = (up >> 24) ? pol_first : pol_keep;
          const uint8_t* b2 = p.w2q + L2W((((size_t)e * 64 + q) * 256 + 128 * rank) * QB);
          for (int h = 0; h < 2; h++) issue(b2 + (size_t)h * 64 * QB);
        }
        claim_finish();
        if (ui == UL_END) break;
      }
    }
    __syncwarp();
    if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    const int g = lane >> 2, c = lane & 3;
    int n = 0;
    uint4 bq[JPW][2];
    // B of the W13 m-tiles for unit ui: this warp's K piece of the chunk's token rows (token column g); global loads
    // are issued in place (asm volatile) so the next unit's rows load during this unit's reduce / W2 phase
    auto load_bq = [&](int ui) {
      const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
      const bool valid = idx < S.ntok[e];
      if (fused) {   // bf16(p * gain) straight from the pooler output (lanes of token column 0)
        const float* pr = p.pp + warp * KPW + 16 * c;
        const float* gr = p.gain + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++) {
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            uint32_t w4[4] = {0u, 0u, 0u, 0u};
            if (valid) {
              const float4 a = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh));
              const float4 b = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh + 4));
              const float4 ga = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh));
              const float4 gb = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4));
              w4[0] = bf2(a.x * ga.x, a.y * ga.y); w4[1] = bf2(a.z * ga.z, a.w * ga.w);
              w4[2] = bf2(b.x * gb.x, b.y * gb.y); w4[3] = bf2(b.z * gb.z, b.w * gb.w);
            }
            bq[jj][hh] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
          }
        }
      } else {
        const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++)
#pragma unroll
          for (int hh = 0; hh < 2; hh++)
            asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
                         "@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
                         : "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)   // early clobber: written before the address is read
                         : "l"(src + jj * 64 + 8 * hh), "r"((unsigned)valid));
      }
    };
    {
      const int u_first = getu(0);
      if (u_first != UL_END) load_bq(u_first);
    }
    asm volatile("bar.arrive 6, %0;" ::"n"(NTHREADS) : "memory");   // first loads issued: the producer may start
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#ifdef F1_ZACC
    static_assert(NBAT == 1, "F1_ZACC: 16 consumer warps");
    // W2 partial sums stay in registers across consecutive units of the same (expert, chunk) (same z rows); flushed by
    // the vector reductions only when the next W2 unit's (expert, chunk) differs, or at the end
    float zacc[2][4][4];
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int ii = 0; ii < 4; ii++) zacc[h][ii][0] = zacc[h][ii][1] = zacc[h][ii][2] = zacc[h][ii][3] = 0.f;
#endif
    for (int k = 0;; k++) {
      const int ui = getu(k);
      const bool has = ui != UL_END;
      if (has) {   // ---- W13 of unit k: 4 m-tiles, reduce, SwiGLU, swap halves with the partner
        const int e = ui & 255;
        const int j = k % NXB;
#ifdef M8_NOPF
        if (k > 0 && p.T > 1 && (getu(k - 1) & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(ui);
#endif
        if (tid == 0) mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2);   // the partner's half of unit k
        float4* pk = part + (k & 1) * (4 * NCW * 32);
#pragma unroll 1
        for (int i = 0; i < 4; i++, n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
          stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
          __syncwarp();
          if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
          pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
        asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");   // [A]: unit k's partials complete
        const int un = getu(k + 1);
        const bool nxt = un != UL_END;
#ifndef M8_NOPF
        // the next unit's token rows, if its (expert, chunk) differs (T = 1: never). Only after [A]: this warp's MMAs
        // (stored to the partial buffer above) have certainly read bq; loads issued while they were in flight
        // corrupted it (seen as ~1% errors on chunked experts)
        if (nxt && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(un);
#endif
        M8T(3 + 2 * k);
        // every warp passed W2(k - 2) (iteration k - 1): its buffer is free for the partner's unit k + 1 half
        if (tid == 0 && k >= 2 && nxt) mbar_arrive_remote(map_rank(bars_s + (FRE + (k - 2) % NXB) * 8, other));
        {   // reduce m-tile i = warp / WPM over the warps (each of its WPM warps sums PPW partials), SwiGLU by the first
          const int i = warp / WPM, hf = warp % WPM;
          float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
          for (int w = 0; w < PPW; w++) {
            const float4 v = pk[(i * NCW + PPW * hf + w) * 32 + lane];
            s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
          }
          float4* px = reinterpret_cast<float4*>(smem + PX_OFF) + i * (WPM - 1) * 32 + lane;
          if (hf) px[(hf - 1) * 32] = s4;
          asm volatile("bar.sync %0, %1;" ::"r"(2 + i), "r"(WPM * 32) : "memory");
          if (!hf) {
#pragma unroll
            for (int o_ = 0; o_ < WPM - 1; o_++) {
              const float4 o = px[o_ * 32];
              s4.x += o.x; s4.y += o.y; s4.z += o.z; s4.w += o.w;
            }
            float gsc = S.gs1[e];
            if (fused) {   // r = rsqrt(mean p^2 + 1e-5) of the token row (bq held p * gain)
              float tot = 0.f;
#pragma unroll
              for (int w = 0; w < 8; w++) tot += S.ssp[w];
              gsc *= rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
            }
            const float ga = s4.x * gsc, gb = s4.y * gsc, ua = s4.z * gsc, ub = s4.w * gsc;
            const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua, vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
            const float na = __shfl_down_sync(FULL, va, 4), nb = __shfl_down_sync(FULL, vb, 4);
            // the partner must have consumed unit k - 3 from its buffer j before we overwrite our half there
            if (k >= NXB) mbar_wait_cl(bars_s + (FRE + j) * 8, ((k / NXB) - 1) & 1);
            if ((g & 1) == 0) {
              __nv_bfloat16* ib = inter + j * (MAXT * 64);
              const int f = 8 * (4 * (int)rank + i) + g;
              const uint32_t wa = bf2(va, na), wb = bf2(vb, nb);
              uint32_t* la = reinterpret_cast<uint32_t*>(ib + (2 * c) * 64 + f);
              uint32_t* lb = reinterpret_cast<uint32_t*>(ib + (2 * c + 1) * 64 + f);
              *la = wa;
              *lb = wb;
              const uint32_t rbar = map_rank(bars_s + (XCH + j) * 8, other);
              st_async_b32(map_rank(smem_u32(la), other), wa, rbar);
              st_async_b32(map_rank(smem_u32(lb), other), wb, rbar);
            }
          }
        }
      }
      if (k >= 1) {   // ---- W2 of unit k - 1: rows [2048 rank, +2048) of its quad slice x all 64 features
        const int kk = k - 1, ui = getu(kk), e = ui & 255, ch = (ui >> 16) & 255;
        const int nt = min(MAXT, S.ntok[e] - MAXT * ch);   // this chunk's tokens
        const int j = kk % NXB;
        // our half of unit k - 1 was stored before [A] of this iteration; the last unit has no later [A]
        if (!has) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
        mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);   // the partner's half
        M8T(4 + 2 * kk);
        const __nv_bfloat16* ib = inter + j * (MAXT * 64);
        const uint4 b0 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c);
        const uint4 b1 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c + 8);
        float* zst = reinterpret_cast<float*>(smem + ZST_OFF) + warp * (MAXT * ZST_LD);
        float* zt[MAXT / 2];   // this lane's reduction targets: token col (lane + 32 i) >> 4, rows 4 x ((lane + 32 i) & 15)
#pragma unroll
        for (int i = 0; i < MAXT / 2; i++) {
          const int t = (lane + 32 * i) >> 4;
          zt[i] = p.z + (size_t)S.route[e][MAXT * ch + (t < nt ? t : 0)] * HD + 4 * ((lane + 32 * i) & 15);
        }
#ifdef F1_ZACC
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int h = 0; h < 2; h++, n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#pragma unroll
          for (int hb = 0; hb < NBAT; hb++) {   // 4 records (64 rows) at a time: compute, stage, vector-reduce
#ifdef F1_ZACC
            float (&acc)[4][4] = zacc[h];
            const bool flush = !has || ((getu(k) ^ ui) & 0xFF00FF) != 0;   // ui = unit k - 1 here; the next W2 unit is unit k
#else
            float acc[4][4];
            const bool flush = true;
#endif
#pragma unroll
            for (int ii = 0; ii < 4; ii++) {
              const unsigned char* rec = ring + slot * STAGE + (RPW * warp + 4 * hb + ii) * QB;
              const uint4 q4 = *reinterpret_cast<const uint4*>(rec + lane * 16);
              const uint32_t sw = *reinterpret_cast<const unsigned short*>(rec + 512 + lane * 2);
              const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);
#ifndef F1_ZACC
              acc[ii][0] = acc[ii][1] = acc[ii][2] = acc[ii][3] = 0.f;
#endif
#pragma unroll
              for (int s = 0; s < 4; s++) {
                uint32_t a0, a1, a2, a3;
                dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
                const uint4& b = (s < 2) ? b0 : b1;
                mma16816(acc[ii], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
              }
            }
            if (hb == NBAT - 1) {
              __syncwarp();
              if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
            }
#ifndef M8_NORED
            if (flush) {
            __syncwarp();   // the previous batch's staged values are consumed
#pragma unroll
            for (int ii = 0; ii < 4; ii++) {
              zst[(2 * c) * ZST_LD + 16 * ii + g] = acc[ii][0];
              zst[(2 * c + 1) * ZST_LD + 16 * ii + g] = acc[ii][1];
              zst[(2 * c) * ZST_LD + 16 * ii + g + 8] = acc[ii][2];
              zst[(2 * c + 1) * ZST_LD + 16 * ii + g + 8] = acc[ii][3];
            }
            __syncwarp();
            const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
            for (int i = 0; i < MAXT / 2; i++) {   // 16 float4 groups per token column: up to 128 per batch
              const int idx = lane + 32 * i;
              if (idx < 16 * nt) {
                const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
                red_add_v4(zt[i] + rb, v);
              }
            }
#ifdef F1_ZACC
#pragma unroll
            for (int ii = 0; ii < 4; ii++) acc[ii][0] = acc[ii][1] = acc[ii][2] = acc[ii][3] = 0.f;
#endif
            }
#else
            if (acc[0][0] == 12345.f) p.z[g] = acc[1][1] + acc[2][2] + acc[3][3];
#endif
          }
        }
      }
      if (!has) break;
    }
    M8T(59);
  }
  __syncwarp();
  cluster_sync();   // neither CTA leaves while its partner may still access its shared memory
  if (Dg > 0 && tid == 0) {   // the last CTA out resets the claim counter for the next call
    __threadfence();
    if (atomicAdd(p.pool + 1, 1) == (int)gridDim.x - 1) { p.pool[0] = 0; p.pool[1] = 0; }
  }
#ifdef F1_COMBINE
  // every thread's z reductions performed (GPU scope), then this CTA counts as done
  __threadfence();
  __syncthreads();
  if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.done) : "memory");
  if ((int)blockIdx.x < p.T && tid < NCW * 32) {
    if (tid == 0) {
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p.done) : "memory");
        if (v < (int)gridDim.x) __nanosleep(64);
      } while (v < (int)gridDim.x);
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    __shared__ float cred[TOPK][16];
    __shared__ float ccoef[TOPK];
    combine_token(p, (int)blockIdx.x, tid, ls, cred, ccoef);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (tid == 0) {
      __threadfence();
      if (atomicAdd(p.done + 1, 1) == p.T - 1) { p.done[0] = 0; p.done[1] = 0; }
    }
  }
#endif
}
// post-expert norm per route ((1 + w) z, RMS over 4096, eps 1e-8), routing weights, sum over the token's local routes
// -> out [T, 4096] bf16; re-zeroes the routes' z rows. One CTA per token, 512 threads x 8 features.
__global__ void __launch_bounds__(512) moe8c_kernel(float* z, const int* ids, const int* ls_ptr, const float* topw,
                                                    const float* postw, __nv_bfloat16* out, float* pz, float* lz,
                                                    const float* gs2, const unsigned* amask) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ float red[TOPK][16];
  __shared__ float coef[TOPK];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int f0 = tid * 8;
  float pw[8];
  {
    const float4 a = __ldg(reinterpret_cast<const float4*>(postw + f0));
    const float4 b = __ldg(reinterpret_cast<const float4*>(postw + f0 + 4));
    pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pz) {   // fused mode: the pooler output row and the logits are zero at rest (moeprep cleared them before)
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tid < 64) reinterpret_cast<float4*>(lz + (size_t)t * 256)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int ls = *ls_ptr;
  const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;   // hybrid mode: moe8's experts only
  unsigned local = 0;
  float g2s[TOPK];   // the route's expert's W2 global scale (moe8 accumulates unscaled partials)
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = __ldg(ids + t * TOPK + s) - ls;
    const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
    if (lo) local |= 1u << s;
    g2s[s] = lo ? __ldg(gs2 + e) : 0.f;
  }
  float zz[TOPK][8];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    float ss = 0.f;
    if (local >> s & 1) {
      float* zr = z + (size_t)(t * TOPK + s) * HD + f0;
      const float4 a = __ldcg(reinterpret_cast<const float4*>(zr));
      const float4 b = __ldcg(reinterpret_cast<const float4*>(zr + 4));
      const float gg = g2s[s];
      zz[s][0] = a.x * gg * pw[0]; zz[s][1] = a.y * gg * pw[1]; zz[s][2] = a.z * gg * pw[2]; zz[s][3] = a.w * gg * pw[3];
      zz[s][4] = b.x * gg * pw[4]; zz[s][5] = b.y * gg * pw[5]; zz[s][6] = b.z * gg * pw[6]; zz[s][7] = b.w * gg * pw[7];
      reinterpret_cast<float4*>(zr)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(zr)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; k++) ss += zz[s][k] * zz[s][k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) zz[s][k] = 0.f;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  __syncthreads();
  if (tid < TOPK) {
    float ss = 0.f;
    for (int w = 0; w < 16; w++) ss += red[tid][w];
    coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; k++) o[k] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float cf = coef[s];
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] += cf * zz[s][k];
  }
  uint4 v;
  v.x = bf2(o[0], o[1]); v.y = bf2(o[2], o[3]); v.z = bf2(o[4], o[5]); v.w = bf2(o[6], o[7]);
  *reinterpret_cast<uint4*>(out + (size_t)t * HD + f0) = v;
}
// The same combine split over a cluster of SL CTAs per token (feature slices of HD / SL): every route's z slice loads
// in one round trip, partial sums of squares go to the cluster through distributed shared memory. Small T: the one-CTA
// combine ran on a single SM (d1: ~4 us between the moe kernel's end and the combine's end).
template <int SL>
__global__ void __launch_bounds__(HD / SL / 4) moe8c2_kernel(float* z, const int* ids, const int* ls_ptr, const float* topw,
                                                            const float* postw, __nv_bfloat16* out, const float* gs2,
                                                            const unsigned* amask) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NT = HD / SL / 4, NW = NT / 32;
  __shared__ float red[TOPK][NW];
  __shared__ float part[TOPK];
  __shared__ float coef[TOPK];
  const int t = blockIdx.x / SL, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t r = cluster_rank();
  const int f0 = (int)r * (HD / SL) + tid * 4;
  const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + f0));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int ls = *ls_ptr;
  const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;
  unsigned local = 0;
  float g2s[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = __ldg(ids + t * TOPK + s) - ls;
    const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
    if (lo) local |= 1u << s;
    g2s[s] = lo ? __ldg(gs2 + e) : 0.f;
  }
  float4 zv[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++)   // all routes' slices in flight at once
    zv[s] = (local >> s & 1) ? __ldcg(reinterpret_cast<const float4*>(z + (size_t)(t * TOPK + s) * HD + f0))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float gg = g2s[s];
    zv[s].x *= gg * pw.x; zv[s].y *= gg * pw.y; zv[s].z *= gg * pw.z; zv[s].w *= gg * pw.w;
    if (local >> s & 1) *reinterpret_cast<float4*>(z + (size_t)(t * TOPK + s) * HD + f0) = make_float4(0.f, 0.f, 0.f, 0.f);
    float ss = zv[s].x * zv[s].x + zv[s].y * zv[s].y + zv[s].z * zv[s].z + zv[s].w * zv[s].w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  __syncthreads();
  if (tid < TOPK) {
    float ss = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) ss += red[tid][w];
    part[tid] = ss;
  }
  cluster_sync();   // every CTA's partial sums visible cluster-wide
  if (tid < TOPK) {
    float tot = 0.f;
#pragma unroll
    for (int q = 0; q < SL; q++) {
      float v;
      asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(map_rank(smem_u32(&part[tid]), (uint32_t)q)) : "memory");
      tot += v;
    }
    coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(tot * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float cf = coef[s];
    o0 += cf * zv[s].x; o1 += cf * zv[s].y; o2 += cf * zv[s].z; o3 += cf * zv[s].w;
  }
  uint2 v;
  v.x = bf2(o0, o1); v.y = bf2(o2, o3);
  *reinterpret_cast<uint2*>(out + (size_t)t * HD + f0) = v;
  cluster_sync();   // no CTA leaves while a partner may still read its partial sums
}
}  // namespace m8
static int g_m8c_slices = 1;   // -1: by T (8 slices for T <= 16, 4 for T <= 32, else one CTA per token); 0 / 1: one CTA (default: the sliced combine measured neutral)
void moe8c_slices(int64_t s) { g_m8c_slices = (int)s; }

void moe8_trace(torch::Tensor out) {
#ifdef M8_TRACE
  cudaMemcpyFromSymbol(out.data_ptr(), m8::g_m8tr, sizeof(unsigned long long) * 264 * 64);
#endif
}

void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
  m8::Params p = {};
  p.cap = (int)((grid >> 16) & 0xFF);   // grid bits 16..23: in-flight stage cap (0: off)
  p.amax = (int)((grid >> 24) & 0xF);   // grid bits 24..27: hybrid mode, experts with at most amax tokens (0: off)
  p.dynpct = (int)((grid >> 32) & 0xFF);   // grid bits 32..39: dynamic tail, percent of the units (0: off)
  grid &= 0xFFFF;
  if (p.dynpct > 0) {
    TORCH_CHECK(p.dynpct <= 100 && amask.numel() >= 4, "moe8 dynamic tail: pool counters (amask[1..2])");
    p.pool = amask.data_ptr<int>() + 1;
  }
  TORCH_CHECK(p.amax <= m8::MAXT, "moe8: amax <= 8");
  if (p.amax > 0) {
    TORCH_CHECK(amask.numel() >= 1, "moe8 hybrid: amask");
    p.amask_out = reinterpret_cast<unsigned*>(amask.data_ptr<int>());
  }
  if (pp.numel() > 0) {   // fused T = 1: routing + normalization in the kernel; ids / wts are outputs
    TORCH_CHECK(x.size(0) == 1, "moe8 fused mode: T = 1");
    p.pp = pp.data_ptr<float>(); p.lg = lg.data_ptr<float>(); p.rbias = rbias.data_ptr<float>(); p.gain = gain.data_ptr<float>();
    p.ids_out = ids.data_ptr<int>(); p.wts_out = wts.data_ptr<float>();
  }
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.ls_ptr = ls.data_ptr<int>();
  p.T = (int)x.size(0);
  TORCH_CHECK(p.T <= (p.amax > 0 ? m8::MAXTH : m8::MAXTT), "moe8: at most 32 tokens (256 in hybrid mode)");
  TORCH_CHECK(z.numel() >= (int64_t)p.T * 8 * 4096, "moe8: z rows");
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2q = w2q.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.z = z.data_ptr<float>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(m8::moe8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, m8::SMEM_BYTES);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(grid & ~1LL));
  cfg.blockDim = dim3(m8::NTHREADS);
  cfg.dynamicSmemBytes = m8::SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8_kernel, p) == cudaSuccess, "moe8 launch");
}

// F1: moe8 kernel with the combine inside (build with -DF1_COMBINE); dyn = dynamic tail percent (pool = 4 ints, zero
// at rest), done = 2 ints (zero at rest)
void f1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
            torch::Tensor gs2, torch::Tensor z, int64_t grid, int64_t dyn, torch::Tensor wts, torch::Tensor postw,
            torch::Tensor out, torch::Tensor pool, torch::Tensor done) {
  m8::Params p = {};
  p.dynpct = (int)dyn;
  if (p.dynpct > 0) p.pool = pool.data_ptr<int>() + 1;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.ls_ptr = ls.data_ptr<int>();
  p.T = (int)x.size(0);
  TORCH_CHECK(p.T <= m8::MAXTT, "f1: at most 32 tokens");
  TORCH_CHECK(z.numel() >= (int64_t)p.T * 8 * 4096, "f1: z rows");
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2q = w2q.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.z = z.data_ptr<float>();
  p.topw = wts.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.done = done.data_ptr<int>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(m8::moe8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, m8::SMEM_BYTES);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(grid & ~1LL));
  cfg.blockDim = dim3(m8::NTHREADS);
  cfg.dynamicSmemBytes = m8::SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.numAttrs = 0;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8_kernel, p) == cudaSuccess, "f1 launch");
}

void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask) {
  const int T = (int)out.size(0);
  const int sl = g_m8c_slices >= 0 ? g_m8c_slices : (T <= 16 ? 8 : T <= 32 ? 4 : 1);
  if (sl > 1 && pz.numel() == 0) {   // sliced combine (fused mode's pz / lz clears stay on the one-CTA kernel)
    cudaLaunchConfig_t cf2 = {};
    cf2.gridDim = dim3((unsigned)(T * sl));
    cf2.blockDim = dim3((unsigned)(m8::HD / sl / 4));
    cf2.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute a2[2];
    a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a2[0].val.programmaticStreamSerializationAllowed = 1;
    a2[1].id = cudaLaunchAttributeClusterDimension;
    a2[1].val.clusterDim.x = (unsigned)sl; a2[1].val.clusterDim.y = 1; a2[1].val.clusterDim.z = 1;
    cf2.attrs = a2;
    cf2.numAttrs = 2;
    const unsigned* amp = amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr;
    cudaError_t er;
    if (sl == 8)
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<8>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    else if (sl == 4)
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<4>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    else
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<2>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    TORCH_CHECK(er == cudaSuccess, "moe8c2 launch: ", cudaGetErrorString(er));
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(512);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8c_kernel, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                                 topw.data_ptr<float>(), postw.data_ptr<float>(),
                                 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                 pz.numel() ? pz.data_ptr<float>() : (float*)nullptr,
                                 lz.numel() ? lz.data_ptr<float>() : (float*)nullptr, gs2.data_ptr<float>(),
                                 amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr) == cudaSuccess,
              "moe8c launch");
}
"""
_F1_CPP = r"""
void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask);
void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask);
void moe8_trace(torch::Tensor out);
void moe8c_slices(int64_t s);
void f1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
            torch::Tensor gs2, torch::Tensor z, int64_t grid, int64_t dyn, torch::Tensor wts, torch::Tensor postw,
            torch::Tensor out, torch::Tensor pool, torch::Tensor done);
"""
def _m8_w2q(mw2):
    """moe session W2 m-tiles [E, 256, 32 granules, 1152] -> per quad [E, 64, 256, 576]: quad q = granule q >> 1,
    half jj = q & 1: its 512 code bytes, then the 64 scale bytes [lane][rows g, g + 8] of that half."""
    E = mw2.shape[0]
    codes = mw2[..., :1024].reshape(E, 256, 32, 2, 512)                      # [E, mt, G, jj, 512]
    sc = mw2[..., 1024:].reshape(E, 256, 32, 32, 2, 2)                       # [E, mt, G, lane, jj, row]
    sc = sc.permute(0, 1, 2, 4, 3, 5).reshape(E, 256, 32, 2, 64)             # [E, mt, G, jj, lane * 2 + row]
    rec = torch.cat([codes, sc], dim=-1)                       # [E, mt, G, jj, 576]
    return rec.reshape(E, 256, 64, 576).permute(0, 2, 1, 3).contiguous()   # [E, q = 2 G + jj, mt, 576]

M8_VARIANTS = [('m8w16d25', 'm8', ('-DM8_NCW=16', '-DM8_NSLOT=3', '-DM8_NOFUSED'), 25), ('f1c', 'f1', ('-DM8_NCW=16', '-DM8_NSLOT=3', '-DM8_NOFUSED', '-DF1_COMBINE'), 25)]
_M8_BUILDS = {}
_M8_THREADS = []
_M8_SUMMARY = []


def _m8_build(tag, kind, flags):
    try:
        if kind == "f1":
            _M8_BUILDS[tag] = load_inline("sub_lab53_" + tag, cpp_sources=_F1_CPP, cuda_sources=_F1_SRC,
                                          functions=["f1_run"], verbose=False,
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + list(flags))
        else:
            _M8_BUILDS[tag] = load_inline("sub_lab53_" + tag, cpp_sources=_M8_CPP, cuda_sources=_M8_SRC,
                                          functions=["moe8_run", "moe8c_run", "moe8c_slices"], verbose=False,
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + list(flags))
    except Exception as ex:  # diagnostics only
        _M8_BUILDS[tag] = ex


def _m8_start():
    import threading
    for t, kind, f, _ in M8_VARIANTS:
        th = threading.Thread(target=_m8_build, args=(t, kind, f))
        th.start()
        _M8_THREADS.append(th)


def _lab_m8(state, flush):
    import statistics
    for th in _M8_THREADS:
        th.join()
    print("m8: builds " + ", ".join(f"{k}={'ERR ' + repr(v)[:300] if isinstance(v, Exception) else 'ok'}" for k, v in _M8_BUILDS.items()), flush=True)
    w2q = _m8_w2q(state["w2"].view(32, 256, 32, 1152))
    G = torch.cuda.get_device_properties(0).multi_processor_count
    E0 = torch.empty(0, device="cuda")
    ls = torch.zeros(1, dtype=torch.int32, device="cuda")
    mods = [(t, kind, _M8_BUILDS.get(t), dyn) for t, kind, _, dyn in M8_VARIANTS]
    mods = [(t, kind, m, dyn) for t, kind, m, dyn in mods if m is not None and not isinstance(m, Exception)]
    zs = {t: torch.zeros((32 * 8, 4096), dtype=torch.float32, device="cuda") for t, _, _, _ in mods}
    pools = {t: torch.zeros(4, dtype=torch.int32, device="cuda") for t, _, _, _ in mods}
    dones = {t: torch.zeros(2, dtype=torch.int32, device="cuda") for t, _, _, _ in mods}
    for name, (bs, counts) in _DIAG_COUNTS.items():
        if bs > 32:
            continue
        d = _diag_inputs(bs, counts, "cuda")
        x = d["hidden_states"].contiguous(); ids = d["topk_ids"].contiguous(); wts = d["topk_weights"].contiguous()
        graphs = {}
        for _ in range(2):
            o = _lab_call(_module(), d, state)
        torch.cuda.synchronize()
        ref = o.float()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _lab_call(_module(), d, state)
        graphs["base"] = (g, 0.0)
        for t, kind, m, dyn in mods:
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
            z, pool, done = zs[t], pools[t], dones[t]
            if kind == "f1":
                def run(m=m, out=out, dyn=dyn, z=z, pool=pool, done=done):
                    m.f1_run(x, ids, ls, state["w1"], w2q, state["gs1"], state["gs2"], z, G, dyn, wts, state["postw"], out, pool, done)
            else:
                def run(m=m, out=out, dyn=dyn, z=z, pool=pool):
                    m.moe8_run(x, ids, ls, state["w1"], w2q, state["gs1"], state["gs2"], z, G | (dyn << 32), E0, E0, E0, E0, wts, pool)
                    m.moe8c_run(z, ids, ls, wts, state["postw"], out, E0, E0, state["gs2"], E0)
            try:
                for _ in range(2):
                    run()
                torch.cuda.synchronize()
                err = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-12))
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    run()
                graphs[t] = (g, err)
            except Exception as ex:
                print(f"m8 {t} {name}: failed {repr(ex)[:200]}", flush=True)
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
        line = f"m8 {name:4s}: " + " | ".join(f"{t} {med[t]:7.1f}" + (f" (err {graphs[t][1]:.1e})" if graphs[t][1] > 1e-6 else "") for t in tags)
        print(line, flush=True)
        _M8_SUMMARY.append(line)
        del graphs


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    assert cfg["local_count"] == LOCAL
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert M <= MAX_M
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    _module().moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                          state["w1"], state["w2"], state["gs1"], state["gs2"], state["postw"], state["inter"],
                          state["zbuf"], out, state["ctrl"], state["xp"], state["ip"], state["prevr"], state["grid"], RR)
    return out
