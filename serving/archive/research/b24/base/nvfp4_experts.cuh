// Routed NVFP4 experts of one Muse Spark expert-parallel rank as one persistent kernel.
//
// Replaces align + Marlin gate/up GEMM + SiLU + Marlin down GEMM + post-expert finalize
// for the W4A16 path on Hopper. Weights stay NVFP4 (repacked by pack_muse_spark_nvfp4_experts);
// every BF16 rounding point of that chain is kept, so results differ only by fp32 sum order.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

// Measured on H200; re-tune when the pipeline changes.
#define DEPTHF 2
#define DQ_GRAB 1
#define DQ_PER_CTA 6
#define DQ1_PER_CTA 1
#define STAG2 300
#ifndef LT_MAXR
#define LT_MAXR 3  // runs of at most this many token rows are warmed in L1
#endif

namespace sglang {
// Internal linkage: several builds of this file are loaded into one process.
namespace {

#ifdef MPASS
#ifndef A_PATH_ONLY
#error "MPASS needs the A-only build (A_PATH_ONLY)"
#endif
// MPASS: the schedule's A "experts" are (expert, pass) entries: an expert's tokens in passes of 8 columns
#define AORD(S_, k) ((int)(S_).vord[k])
#else
#define AORD(S_, k) ((S_).order[(S_).nwe + (k)])
#endif

constexpr int NEXP = 32;
#ifndef TOPK_N
#define TOPK_N 8
#endif
constexpr int TOPK = TOPK_N;  // routing slots per input row
static_assert(TOPK == 1 || TOPK == 8, "routing slots per row");
// One slot per row is the route-row build: every input row is one local route of a token, in (token, slot)
// order, a token's rows consecutive. Launch l takes rows [l MAXM, (l + 1) MAXM), which hold exactly the routes of
// tokens [launch_tokens[l], launch_tokens[l + 1]).
constexpr bool ROUTE_ROWS = TOPK == 1;
constexpr int CSLOTS = 8;      // routes of one token the combine sums
constexpr int MAX_CTAS = 135;  // persistent grid size the schedule's per-CTA arrays hold
#ifdef MPASS
constexpr int MAX_CALL_TOKENS = 32;  // the (expert, pass) entries of more tokens overflow vord / vcol
#elif defined(A_PATH_ONLY)
constexpr int MAX_CALL_TOKENS = 8;  // one 8-column pass per expert
#endif
constexpr int HD = 4096;
constexpr int NCW = 8;                                          // consumer warps (two warpgroups)
constexpr int KPW = HD / NCW, GPW = KPW / 128, JPW = KPW / 64;  // per consumer warp: K slice, granules, 64-K B groups
constexpr int NSUP = 4;
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_HELP = NCW + 3;
constexpr int NTHREADS = (NCW + NSUP) * 32;  // + producer, reducer(s), loader and helper warps
#ifndef NPART_N
#define NPART_N 4
#endif
constexpr int NPART = NPART_N;    // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;        // 16 rows x 128 K: 1024 B codes + 128 B scales
constexpr int STAGE = 32 * GRAN;  // A unit: one m-tile x full K (36 KB)
constexpr int ASTG = STAGE;
constexpr int WMT = 16;      // m-tiles per W unit of at most 64 tokens (two per consumer warp)
constexpr int WMT_WIDE = 8;  // ... of a wide W unit, 65-128 tokens (one per consumer warp)
// setmaxnreg split of the launch allocation (384 threads x 168): support warpgroup 56, consumer warpgroups 224
constexpr int REG_LAUNCH = 168, REG_SUPPORT = 56, REG_CONSUMER = 224;
static_assert(NCW * 32 * REG_CONSUMER + NSUP * 32 * REG_SUPPORT <= ((NCW + NSUP) * 32) * REG_LAUNCH, "register pool");
// W stage: a unit's m-tiles x one granule (128 K) of weights (one 3-D tensor-map copy), then the token tile
// (NV x 128 bf16). Up to 64 tokens a consumer warp takes two m-tiles; a wide stage has twice the tokens and half
// the m-tiles, so its wgmmas are twice as large and each decoded weight word serves twice the tokens.
__host__ __device__ constexpr int wmt(int nv) {
  return nv > 64 ? WMT_WIDE : WMT;
}
constexpr int WSTAGES = HD / 128;  // stages of a W unit: one granule (128 K) each
__host__ __device__ constexpr int wst(int nv) {
  return wmt(nv) * GRAN;
}
constexpr int WMAXN = 128;  // tokens per W pass
#ifdef A_PATH_ONLY
// Builds for at most 32 tokens: every expert runs on the A path, there are no W items.
constexpr bool HAS_W_PATH = false;
constexpr int WMIN = 100000;
#else
constexpr bool HAS_W_PATH = true;
constexpr int WMIN = 9;  // experts with at least this many tokens take the W path
#endif
#ifndef NSLOT_N
#define NSLOT_N 4
#endif
constexpr int NSLOT = NSLOT_N;
// Ring slot: an A unit, or one W stage (its weights, then its token tile); the widest W stage is the largest.
constexpr int SLOT = HAS_W_PATH ? wst(WMAXN) + WMAXN * 256 : STAGE;
#ifndef MAXM_N
#define MAXM_N 512  // tokens per launch (larger batches: consecutive launches; smem for the B16 tile)
#endif
constexpr int MAXM = MAXM_N;
constexpr int MAXPAIRS = MAXM * TOPK;
// Padding rows of a launch's packed W-pass tiles: at most 16 P - 1 per expert of P passes (nv rounds ceil(ne / P)
// up to 16), and a launch has at most (MAXPAIRS + NEXP (WMAXN - 1)) / WMAXN passes. Mirrored in the Python op.
constexpr int TILE_PAD_ROWS = 16 * ((MAXPAIRS + NEXP * (WMAXN - 1)) / WMAXN) - NEXP;
constexpr int NMT1 = 512, NMT2 = 256;
static_assert(
    NMT1 == 512 && NMT2 == 256,
    "NMTSH shifts assume 2^9 / 2^8 m-tiles");  // m-tiles per expert: W13 (8 gate + 8 up rows each), W2
constexpr int CA = 8;                          // schedule cost of an A unit
#ifndef CA16
#define CA16 10  // ... of an A16 unit (9-16 tokens: two MMAs per decoded word)
#endif
// A unit order: the A16 experts' units come first (higher counts); cumulative cost of the first u of them, and its
// inverse (the unit at cumulative cost c)
__device__ __forceinline__ int acost(int u, int n16u) {
  return u * CA;
}
__device__ __forceinline__ int aunit(int c, int n16u) {
  return c / CA;
}
constexpr unsigned FULL = 0xffffffffu;

// control words in global memory (zero between calls)
// C_DQS + 2 seg + ph: sub-queue claims
constexpr int C_XPREP = 2, C_DQ = 4, C_DQS = 8, C_CNT1 = 64, C_CNT2 = 96;
constexpr int XPREP_PER_CTA = 1;
constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;
//  // ctrl: [unused 0, 256) [set 0] [set 1] [generation]  // C_DQ + ph: pool claims  // cnt1/cnt2: finished m-tiles per
//  expert
constexpr int C_PREVN = 16;  // ctrl[C_PREVN + copy]: pairs (M * TOPK) of the last call that used that copy
constexpr size_t CROWS = (size_t)(MAXPAIRS + 1) * HD;  // elements per copy of inter / zbuf

#ifndef CLR_DELAY_NS
#define CLR_DELAY_NS \
  8000  // the helper's sentinel restore starts this long after its warp starts (off the startup burst)
#endif
#ifndef SS_NS
#define SS_NS 700
#endif
#ifndef DF_MAXE
#define DF_MAXE 4
#endif
#ifndef WC16
// Schedule cost of a W unit by token variant, in the units of CA. Measured on H200 (unit time medians of ~19.5 /
// 23.5 / 27 / 32 A units, then tuned so CTAs holding W units finish with the others); re-tune with the stage loop.
#define WC16 152
#define WC32 182
#define WC48 208
#define WC64 244
#endif
// Wide units (8 m-tiles): WC64 x stage cycles / 1383, measured on H100 (920 at 96 and 1088 at 128 tokens);
// 80 and 112 are picked by hand between them (linear: 147 and 177). Re-tune on H200 with the stage loop.
#ifndef WC80
#define WC80 145
#define WC96 162
#define WC112 173
#define WC128 192
#endif
// The hidden-state row of a (token, slot) pair of this launch.
__device__ __forceinline__ int pair_token(const int* row_token, int pair) {
  return ROUTE_ROWS ? __ldg(row_token + pair) : pair / TOPK;
}

__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (its m-tiles x full K) by token variant
  return nv <= 16    ? WC16
         : nv <= 32  ? WC32
         : nv <= 48  ? WC48
         : nv <= 64  ? WC64
         : nv <= 80  ? WC80
         : nv <= 96  ? WC96
         : nv <= 112 ? WC112
                     : WC128;
}

struct Desc {
  int kind;  // 0 stop, 1 A-W13, 2 A-W2, 3 W-W13, 4 W-W2 (in partial buffers: 3/4 = W unit done markers)
  int e, mt, col0, ncols, stage, nv;
  int boff;  // W: byte offset of the pass's packed token tiles (xp / ip)
};

struct Sched {
  int cnt[NEXP];
  int off[NEXP + 1];
  int order[NEXP];
#ifdef MPASS
  unsigned char vord[2 * NEXP], vcol[2 * NEXP];  // A entry k: expert, first token column (passes of 8)
#endif
  int nche[NEXP];                     // passes per expert (by expert id): completion targets are NMT * nche
  int n_active, nwe;                  // active experts; the W experts are order[0, nwe)
  int wp[NEXP], wnv[NEXP], wc[NEXP];  // per W expert (order index): passes, token variant, unit cost
  int wb[2][NEXP + 1];                // W unit prefix per phase
  int wqoff[NEXP];                    // per W expert: byte offset of its first pass in xp / ip
  int xpre[NEXP + 1];                 // per W expert: prefix of (token, 64-K chunk) packing items
  int nW[2], nA[2];                   // W / A units per phase
  int dp[2];                          // per phase: the last dp A units are a dynamic pool (claimed at the phase's end)
  int nwb[2], a0[2], a1[2];           // this CTA: W items per phase, A unit range per phase
  int a2[2], a3[2];                   // ... second A range (phases without W units: the second expert group)
  int w13_ack;                        // W13 completion markers processed by the reducer
  int rready[2];                      // the A range of phase ph is set (cta_range by the reducer warp)
  int early, early_e, early_mt;       // slot 0's weights already requested inside build_order (A-only phase 0)
  int early2;                         // slot 1's weights (and its loader arrival) were requested at kernel start too
  int stag2, stag2_e,
      stag2_mt;  // STAG2: slot 1 left to the loader warp (expert, m-tile), requested STAG2 ns after slot 0
  unsigned long long stag2_t;
  int fastc[32];            // MPASS: warp 0's private routing counts at kernel start
  int fa;                   // this CTA's phase-0 item 0 is A unit blockIdx.x (phases with W units)
  int rr;                   // Params::rr
  int first;                // phase 0's first A unit was issued by thread 0 right after the routing
  int pdone;                // warp 0's schedule (build_order, first weights, S.first) is published
  int p0end;                // the producer is past phase 0's static range (the handoff is a few units away)
  int prdone, cdone;        // pair lists built / epilogue constants copied (support warps)
  int lp[2];                // local pool m-tiles per A expert (before its global slice), per phase
  int lg[2];                // global-pool slice m-tiles per A expert (its last lg[ph] m-tiles), per phase
  int cbase;                // this call's control counters: ctrl[cbase + C_*] (two sets, alternating by call)
  int n16;                  // A16 experts (9-16 tokens): the first n16 experts of the A order
  int cpar;                 // this call's copy of inter / zbuf (the same parity as the counter set)
  size_t coff;              // its element offset
  int cdiff[MAX_CTAS + 1];  // cta_range scratch: W cost difference array over CTAs
  uint4 tscr[32];           // L1 touches: cp.async destination, never read
  int wcnt[NCW][NEXP];
  int wpos[NCW][NEXP];
  float cred[2][NCW][CSLOTS];   // combine: per-warp partial sums of squares, per local slot
  float ctopw[8 * TOPK];        // combine: routing weights of this CTA's first 8 tokens (t = b, b + G, ...)
  Desc pdesc[NPART];            // descriptor of the item in each partial-sum buffer (consumers -> reducer)
  float gs1[NEXP], gs2[NEXP];   // global scales (x 2^7)
  alignas(16) float postw[HD];  // 1 + post_norm_w
  int ready1[NEXP];             // cnt1 / cnt2 of the expert reached its total (set by the first warp that saw it)
  int ready2[NEXP];
  unsigned short pairs[MAXPAIRS];
  unsigned char eid[MAXPAIRS];  // local expert of every (token, slot), NEXP if not local
};

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * SLOT;  // partial sums [NPART][NCW][32 lanes] float4
constexpr int BAR_OFF = PART_OFF + NPART * NCW * 32 * 16;
constexpr int NBARS = 4 * NSLOT + 2 * NPART;  // full, empty, desc, bfull per slot; part full/empty
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);
static_assert(SMEM_BYTES <= 232448, "shared memory");
static_assert(
    STAGE <= SLOT && (!HAS_W_PATH || (wst(64) + 64 * 256 <= SLOT && wst(WMAXN) + WMAXN * 256 <= SLOT)), "ring slot");
// A wide W13 unit is 64 inter features: half of a W2 token-tile stage, staged in the partial-sum buffers.
static_assert(
    !HAS_W_PATH || (NPART * NCW * 32 * 16 >= 64 * 256 && NPART * NCW * 32 * 16 >= WMAXN * 128), "W13 staging tile");
static_assert(NSLOT >= 2, "the first two A units are requested into slots 0 and 1 at kernel start");

struct Params {
  const __nv_bfloat16* x;
  uint8_t* xp;  // packed token tiles of the W passes (W13 B operand), written at kernel start
  uint8_t* ip;  // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues
  const int* ids;
  const float* topw;
  // route-row build: this launch's row -> token table, [first row | rows << 24] of every token of the call,
  // the launches' token bounds, and the launch index
  const int* row_token;
  const int* token_rows;
  const int* launch_tokens;
  int launch;
  int M, local_start;
  int rr;      // round-robin A units when a phase has no W units
  int dqgrab;  // dynamic pool: A units claimed per atomic
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;  // two copies (by call parity) of [MAXPAIRS + 1][HD]
  __nv_bfloat16* zbuf;   // two copies, as inter
  __nv_bfloat16* out;
  int* ctrl;
  uint8_t* prevr;  // per copy: the local expert of every (token, slot) of the last call that used it
};

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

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
      "{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(
          bar),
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
// support warps (producer, loader, reducer): wait with a suspend-time hint so a waiting thread sleeps until the phase
// completes instead of re-polling and taking issue slots from the consumer warps on its SM sub-partition
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAITS_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "@!p bra WAITS_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity),
      "n"(1000000)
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
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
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
__device__ __forceinline__ uint64_t l2_evict_normal() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(bar),
      "l"(pol)
      : "memory");
}
__device__ __forceinline__ void
tma_load3_ef(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, "
      "%4}], "
      "[%5], %6;" ::"r"(dst),
      "l"(tm),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(bar),
      "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
// through L1 (.ca): another warp's later loads of these sectors hit L1 (measured: ~430 vs ~2900 cycles under the
// weight stream); .cg (above) bypasses L1
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void ldsm_x4w(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void
mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int K>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory");
}
// wgmma m64nNk16, f32 += bf16 (A: 4 registers per thread, rows 16 * (warp % 4) + ...) x bf16 (B: shared memory);
// N / 2 accumulator registers per thread.
// clang-format off
__device__ __forceinline__ void
wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, "
      "{%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void
wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void
wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
      "{%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void
wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void
wgmma_n80(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, "
      "{%40,%41,%42,%43}, %44, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void
wgmma_n96(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, "
      "{%48,%49,%50,%51}, %52, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void
wgmma_n112(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,"
      "%54,%55}, "
      "{%56,%57,%58,%59}, %60, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void
wgmma_n128(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,"
      "%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
// clang-format on
template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16)
    wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32)
    wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48)
    wgmma_n48(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 64)
    wgmma_n64(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 80)
    wgmma_n80(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 96)
    wgmma_n96(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 112)
    wgmma_n112(d, a0, a1, a2, a3, desc);
  else
    wgmma_n128(d, a0, a1, a2, a3, desc);
}
// B tile descriptor: K-major, no swizzle, core matrices of 8 tokens x 16 B; LBO (K halves) 128 B, SBO (8-token groups)
// 256 B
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
__device__ __forceinline__ bool has_sent(uint32_t w) {
  return (w & 0xFFFFu) == 0xFFFFu || (w >> 16) == 0xFFFFu;
}
__device__ __forceinline__ bool has_sent4(const uint4& v) {
  return has_sent(v.x) | has_sent(v.y) | has_sent(v.z) | has_sent(v.w);
}
__device__ __forceinline__ __nv_bfloat16 to_bf16(float f) {
  __nv_bfloat16 h = __float2bfloat16(f);
  if (__bfloat16_as_ushort(h) == 0xFFFFu) h = __ushort_as_bfloat16(0x7FFFu);
  return h;
}
// fp32 -> BF16 (round to nearest even) -> fp32: the rounding points of the stock GEMM write-out
__device__ __forceinline__ float rb(float f) {
  return __bfloat162float(__float2bfloat16(f));
}

// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled. 8 integer ops: the codes of a1 /
// a2 sit at the bf16 positions rotated by 10 / 13, and a3's (bits 0-4, 16-20 minus 2, 18) reach theirs by one
// multiply: (q & 0x001B001B) * (2^2 + 2^7 + 2^12) adds three disjoint shifted copies (no carries), masked to place.
__device__ __forceinline__ void
dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// Packed scales: one PRMT + one IMAD build both rows' scales of a k-step group in one bf16x2
// (row g low, row g + 8 high);
// the multiplies broadcast a half (HMUL2 .H0_H0 / .H1_H1 operand selectors): two instructions per 4 k-steps fewer.
// k16 = 16 kept opaque so the multiply stays an IMAD (FMA pipe) instead of a shift + add on the ALU pipe.
__device__ __forceinline__ uint32_t scale2p(uint32_t word, int byte, uint32_t k16) {
  return __byte_perm(word, 0, 0x4040u | byte | ((byte + 1) << 8)) * k16 + 0x70007000u;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void
dequant_p(uint32_t q, uint32_t Sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = bmul2l(q & 0x81C081C0u, Sp);
  a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
  a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
  a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);
}

// Unit pools: every A expert's NMT m-tiles = [static: NMT - lp - lg][local pool: lp][global slice: lg].
// Static parts of all
// A experts, expert-major, are split over the CTAs as before; an expert's local pool is claimed first by the CTAs whose
// static range touched it (no expert switch for them); the global pool = every expert's slice, expert-major, for CTAs
// that run out early. Pool budget D (A units) of the phase: 3/4 local, 1/4 global.
__host__ __device__ __forceinline__ int lpool_lp(int D, int nAe, int NMT) {
  if (nAe <= 0) return 0;
  const int lp = D * 3 / 4 / nAe;
  return lp < NMT / 4 ? lp : NMT / 4;
}
__host__ __device__ __forceinline__ int lpool_lg(int D, int nAe, int NMT) {
  if (nAe <= 0) return 0;
  const int lg = (D - lpool_lp(D, nAe, NMT) * nAe) / nAe;
  return lg < NMT / 8 ? lg : NMT / 8;
}

// largest o < n with wb[o] <= i
__device__ __forceinline__ int wfind(const int* wb, int n, int i) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (wb[mid] <= i)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}

#define SNAKE_FLIP(r, ph) (((r) & 1) != 0)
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
  for (int i = lane; i <= G; i += 32)
    S.cdiff[i] = 0;
  __syncwarp();
  int tw = 0;
  if (lane < nwe) {  // one W expert per lane (nwe <= NEXP = 32)
    const int u0 = wb[lane], u1 = wb[lane + 1], c = S.wc[lane];
    tw = (u1 - u0) * c;
    int r = 0, rG = 0;
#pragma unroll 1
    while (rG + G <= u0) {
      rG += G;
      r++;
    }
#pragma unroll 1
    for (; rG < u1; rG += G, r++) {
      int lo = max(u0, rG) - rG, hi = min(u1, rG + G) - 1 - rG;
      if (SNAKE_FLIP(r, ph)) {
        const int t = G - 1 - hi;
        hi = G - 1 - lo;
        lo = t;
      }
      atomicAdd(&S.cdiff[lo], c);
      atomicAdd(&S.cdiff[hi + 1], -c);
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    tw += __shfl_xor_sync(FULL, tw, d);
  __syncwarp();
  const int n16u = S.n16 * (ph == 0 ? NMT1 : NMT2), Atot = acost(nA, n16u);
  const int tau = (Atot + tw + G - 1) / G;
  const int Gp = 0;
  const int K = (G + 31) >> 5;
  const int b0 = lane * K, b1 = min(G, b0 + K);
  int dsum = 0;
#pragma unroll 1
  for (int bb = b0; bb < b1; bb++)
    dsum += S.cdiff[bb];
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
    if (bb == b) {
      pre_b = capsum;
      cap_b = cap;
    }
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
  const float f = total > 0 ? (float)(nA - Gp) / (float)total : 0.f;
  const int a0 = Gp + min(nA - Gp, __float2int_rd((float)pre * f + 0.5f));
  const int a1 = (int)blockIdx.x == G - 1 ? nA : Gp + min(nA - Gp, __float2int_rd((float)(pre + cap) * f + 0.5f));
  if (lane == 0) {
    S.a0[ph] = a0;
    S.a1[ph] = a1;
    S.a2[ph] = 0;
    S.a3[ph] = 0;
    st_release_cta(&S.rready[ph], 1);
  }
  __syncwarp();
}

__device__ __noinline__ void cta_range(Sched& S, int ph, int lane) {
  cta_range_body(S, ph, lane);
}

// warp 0: expert order (heaviest first), pair-list offsets, W/A classification and this CTA's schedule
__device__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s, bool dry = false) {
  const int n = S.cnt[lane];
#if defined(A_PATH_ONLY) && !defined(MPASS)
  // <= 8 token build: active experts in ascending index (a unit's cost does not depend on its <= 8 columns, so
  // the count order buys nothing here), which the first loads derive from the routing mask alone at kernel start
  const int key = ((n > 0) << 5) | (31 - lane);
#else
  const int key = (n << 5) | (31 - lane);
#endif
  int rank = 0;
#pragma unroll 8
  for (int k = 0; k < 32; k++)
    rank += __shfl_sync(FULL, key, k) > key;
  const int n_active = __popc(__ballot_sync(FULL, n > 0));
  if (n > 0) S.order[rank] = lane;
#ifdef MPASS
  __syncwarp();  // the order is complete
  int n_a;
  {
    const int ve = lane < n_active ? S.order[lane] : 0;
    const int vp = lane < n_active ? (S.cnt[ve] + 7) >> 3 : 0;
    int vinc = vp;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(FULL, vinc, d);
      if (lane >= d) vinc += t;
    }
#pragma unroll 1
    for (int q = 0; q < vp; q++) {
      S.vord[vinc - vp + q] = (unsigned char)ve;
      S.vcol[vinc - vp + q] = (unsigned char)(8 * q);
    }
    n_a = __shfl_sync(FULL, vinc, 31);
  }
  __syncwarp();
#else
  const int n_a = n_active;
#endif
  const int n16 = 0;
  if (lane == 0) S.n16 = n16;
  // A-only phase 0 (no expert with WMIN+ tokens): this CTA's first A unit is known now (the two-group split below);
  // start its weights before the rest of the schedule (cold code) is built.
  if (!__any_sync(FULL, n >= WMIN) && !S.rr && !S.early) {  // (it may have been requested at kernel start)
    __syncwarp();
    if (lane == 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int NMm = NMT1;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
      const bool two = n_a >= 2 && P < nA;
      const int n16u = n16 * NMT1, cP = acost(P, n16u), cA = acost(nA, n16u);
      const int a0 = two ? aunit(b * cP / G, n16u) : aunit(b * cA / G, n16u);
      const int a1 = two ? aunit((b + 1) * cP / G, n16u) : aunit((b + 1) * cA / G, n16u);
      if (a1 > a0) {
#ifdef MPASS
        const int e = S.vord[a0 / NMm], mt = a0 % NMm;
#else
        const int e = S.order[a0 / NMm], mt = a0 % NMm;  // (S.nwe is not set yet: no W experts on this path)
#endif
        if (!dry) {
          mbar_expect_tx(bars_s, ASTG);
          tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#ifdef EARLYARR
          mbar_arrive(bars_s);  // the loader's arrival too: its first iteration runs cold, behind the in-flight weights
#endif
          S.early = 1;
          S.early_e = e;
          S.early_mt = mt;
        }
      }
    }
  }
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
#ifdef MPASS
  if (lane < n_active) S.nche[S.order[lane]] = (S.cnt[S.order[lane]] + 7) >> 3;  // completion targets NMT x passes
  __syncwarp();
#endif
#ifdef A_PATH_ONLY
  // A-only build: no expert reaches WMIN tokens (bs <= 8): no W classification, no W layout
  S.wp[lane] = 0;
  S.wnv[lane] = 0;
  S.wc[lane] = 0;
  S.wqoff[lane] = 0;
  S.xpre[lane] = 0;
  S.wb[0][lane] = 0;
  S.wb[1][lane] = 0;
  const int nwe = 0;
  if (lane == 31) {
    S.xpre[NEXP] = 0;
    S.wb[0][NEXP] = 0;
    S.wb[1][NEXP] = 0;
    S.nW[0] = 0;
    S.nW[1] = 0;
    S.nA[0] = n_a * NMT1;
    S.nA[1] = n_a * NMT2;
    S.n_active = n_active;
    S.nwe = 0;
    S.w13_ack = 0;
  }
#else
  const int ne = lane < n_active ? S.cnt[S.order[lane]] : 0;
  const bool isw = ne >= WMIN;
  const int nwe = __popc(__ballot_sync(FULL, isw));  // a prefix of the order
  int P = 0, nv = 0, cw = 0;
  if (isw) {
    P = (ne + WMAXN - 1) / WMAXN;
    nv = ((ne + P - 1) / P + 15) / 16 * 16;  // wgmma variants: N = 16 .. 64, wide 80 .. 128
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
      if (lane >= d) {
        ib += tb;
        ii += ti;
      }
    }
    S.wqoff[lane] = ib - bytes;
    S.xpre[lane] = ii - items;
    if (lane == 31) S.xpre[NEXP] = ii;
  }
  const int u0 = (NMT1 / wmt(nv)) * P, u1 = (NMT2 / wmt(nv)) * P;
  int i0 = u0, i1 = u1, c0 = u0 * cw, c1 = u1 * cw;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t0 = __shfl_up_sync(FULL, i0, d), t1 = __shfl_up_sync(FULL, i1, d);
    if (lane >= d) {
      i0 += t0;
      i1 += t1;
    }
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
    S.nwe = nwe;
    S.w13_ack = 0;
  }
#endif
  __syncwarp();
  if (lane < 2) {  // per phase: W rows of this CTA; with no W units the A range is a plain contiguous split
    const int ph = lane, G = gridDim.x, b = blockIdx.x;
    const int nW = S.nW[ph], nAll = S.nA[ph];  // totals (written by lane 31 before the syncwarp)
    // no dynamic pool in a phase whose W units cover the grid (measured on H200 at 16 and 32 requests: the static
    // cost-balanced ranges did better); phases with few or no W units keep it
    // phase 1 without W units: DQ1_PER_CTA (its pool units are mostly expert switches, ~1 us of W2-row B each); phase 1
    // with W units keeps the default pool (it absorbs the W cost model's imbalance)
    const int D = nW >= G ? 0 : min(nAll / 4, (ph == 0 || nW > 0 ? DQ_PER_CTA : DQ1_PER_CTA) * G);
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;
    int nwb = 0;
    for (int r = 0; r * G < nW; r++)
      if (r * G + (SNAKE_FLIP(r, ph) ? G - 1 - b : b) < nW) nwb = r + 1;
    S.nwb[ph] = nwb;
    if (nW == 0) {
      S.a2[ph] = S.a3[ph] = 0;
      const int NMT = ph == 0 ? NMT1 : NMT2;
      const int P = (n_a - nwe + 1) / 2 * NMT;  // the first half of the A experts (they are A experts here)
      if (S.rr) {  // round robin over the A units (expert-major): each CTA takes a share of every expert in turn
        S.a0[ph] = 0;
        S.a1[ph] = (nA - b + G - 1) / G;
      } else if (n_a - nwe >= 2 && P < nA) {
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
// Consumer warps 1-7 build the per-expert pair lists while warp 0 builds the schedule (it was on the consumers'
// start-up path, ~1.3 us of cold code). Same order as one list per expert in pair order; offsets from the counts
// directly.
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
#pragma unroll 1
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
#pragma unroll 1
    for (int w = 0; w < wi; w++)
      base += S.wcnt[w][lane];
    S.wpos[wi][lane] = base;
  }
  __syncwarp();
#pragma unroll 1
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
  while (!ld_acquire_cta_c(&S.rready[ph]))
    __nanosleep(32);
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
  if (HAS_W_PATH && k >= na) {
    const int kw = k - na;
    const int i = kw * G + (SNAKE_FLIP(kw, ph) ? G - 1 - b : b);
    const int* wb = S.wb[ph];
    const int o = wfind(wb, S.nwe, i);
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o];
    const int wm = wmt(S.wnv[o]);
    const int U = (ph == 0 ? NMT1 : NMT2) / wm;
    const int r = i - wb[o], ps = r / U, rb = r - ps * U;
    d.kind = 3 + ph;
    d.e = e;
    d.mt = wm * rb;
    d.col0 = ps * cnt / P;
    d.ncols = (ps + 1) * cnt / P - d.col0;
    d.nv = S.wnv[o];
    d.boff = S.wqoff[o] + ps * d.nv * 8192;
  } else {
#ifdef A_PATH_ONLY
    const int j = S.rr ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
#else
    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
#endif
    const int NMT = ph == 0 ? NMT1 : NMT2;
    const int oa = j >> (ph == 0 ? 9 : 8);  // NMTSH: NMT1 = 512, NMT2 = 256 (shift, not a run-time division)
    const int e = AORD(S, oa);
    d.kind = 1 + ph;
    d.e = e;
    d.mt = j - oa * NMT;
#ifdef MPASS
    d.col0 = S.vcol[oa];
    d.ncols = min(8, S.cnt[e] - d.col0);
#else
    d.col0 = 0;
    d.ncols = S.cnt[e];
#endif
    d.nv = 0;
  }
}

// A unit j of phase ph (unit order: experts heaviest first, m-tiles within)
__device__ __forceinline__ void a_item(const Sched& S, int ph, int j, Desc& d) {
  const int NMT = ph == 0 ? NMT1 : NMT2;
  const int oa = j >> (ph == 0 ? 9 : 8);  // NMTSH: NMT1 = 512, NMT2 = 256 (shift, not a run-time division)
  const int e = AORD(S, oa);
  d.kind = 1 + ph;
  d.e = e;
  d.mt = j - oa * NMT;
#ifdef MPASS
  d.col0 = S.vcol[oa];
  d.ncols = min(8, S.cnt[e] - d.col0);
#else
  d.col0 = 0;
  d.ncols = S.cnt[e];
#endif
  d.nv = 0;
  d.stage = 0;
  d.boff = 0;
}

__device__ void producer(
    const Params& p,
    Sched& S,
    Desc* descs,
    uint32_t ring_s,
    uint32_t bars_s,
    const CUtensorMap* tm1,
    const CUtensorMap* tm2,
    const CUtensorMap* tm1w,
    const CUtensorMap* tm2w) {
  int n = 0;
  const uint64_t pol = l2_evict_first();
  auto emit = [&](Desc d, int ph) {
#ifdef A_PATH_ONLY
    constexpr bool w = false;  // A-only build: the W-stage path compiles out
#else
    const bool w = d.kind >= 3;
#endif
    const uint8_t* base =
        ph == 0 ? p.w1 + ((size_t)d.e * NMT1 + d.mt) * ASTG : p.w2 + ((size_t)d.e * NMT2 + d.mt) * ASTG;
    for (int st = 0; st < (w ? WSTAGES : 1); st++, n++) {
      const int slot = n % NSLOT;
      const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
                     descb = bars_s + (2 * NSLOT + slot) * 8;
      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);
      // descriptor first (the slot is free): the loader sees the unit before the in-flight cap releases its weights,
      // so its L1 touches of the unit's token rows get that much more lead
      d.stage = st;
      descs[slot] = d;
      mbar_arrive(descb);
      // at most DEPTHF stages in flight (issued, not landed) in A stages; the ring keeps NSLOT slots of landed data.
      // Every other fetch of this SM (B rows, counters, code) waits behind the in-flight weight bytes: fewer of them,
      // shorter waits, as long as DEPTHF x 36 KB still covers the DRAM latency (bandwidth)
      if (!w && S.nW[ph] == 0 && n >= DEPTHF) {
        const int m = n - DEPTHF;
        mbar_wait_s(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
      }
      const uint32_t dst = ring_s + slot * SLOT;
      if (!w) {
        mbar_expect_tx(full, ASTG);
#ifdef MPASS
        // An expert with more than 8 tokens runs as several column passes over the same weights (MPASS); its
        // units keep evict_normal so the other pass's copy of each unit (another CTA, about the same time) hits L2
        tma_load_ef(dst, base, ASTG, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
        tma_load_ef(dst, base, ASTG, full, pol);
#endif
      } else {
        const bool wide = d.nv > 64;
        mbar_expect_tx(full, wmt(d.nv) * GRAN);  // the token tile: the loader warp's own arrival and bytes
        // the unit's m-tiles x granule st: one box of the [m-tile row][granule][1152 B] view of the expert bank
        const CUtensorMap* tm = ph == 0 ? (wide ? tm1w : tm1) : (wide ? tm2w : tm2);
        tma_load3_ef(dst, tm, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
      }
    }
  };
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
      const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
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
__device__ __forceinline__ unsigned char* smem_dyn() {
  extern __shared__ __align__(128) unsigned char smem_d[];
  return smem_d;
}
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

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
#ifdef A_PATH_ONLY
    {  // A-only build: every stage is an A stage (the W token-tile path below compiles out)
#else
    if (d.kind < 3) {  // A stage: the full barrier still takes this warp's arrival (2 per phase)
#endif
#ifdef EARLYARR
      if (n >= S.first)  // thread 0 made both arrivals of the slots it requested right after the routing
#endif
        mbar_arrive_lane0(bars_s + slot * 8, lane);
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows for the consumer warps (8 x 512-wide slices)
        key_prev = key;
        // the unit's token rows into L1 (one 16-B .ca chunk per 32-B sector, up to 3 rows: L1 next to the ring),
        // 4 slots ahead of the consumers' B load; W2 rows only once their expert's W13 units are all done
        if (d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
          for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {
            const int r = i / (HD * 2 / 32), sct = i % (HD * 2 / 32);
            const int pair = S.pairs[S.off[d.e] + d.col0 + r];
            const char* row = reinterpret_cast<const char*>(
                d.kind == 1 ? p.x + (size_t)pair_token(p.row_token, pair) * HD : p.inter + S.coff + (size_t)pair * HD);
            cp_async16_ca(smem_u32(S.tscr + lane), row + sct * 32);
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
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
        if (w13) xready = true;
      }
    }
    if (lane == 0) {
      const uint32_t bytes = d.nv * 256;
      mbar_expect_tx(bars_s + slot * 8, bytes);
      tma_load(
          ring_s + slot * SLOT + wst(d.nv),
          (d.kind == 3 ? p.xp : p.ip) + d.boff + (size_t)d.stage * bytes,
          bytes,
          bars_s + slot * 8);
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
    // the pass holding route t (passes end at (ps + 1) cnt / P, rounded down); one division, not up to P
    const int ps = ((t + 1) * P + cnt - 1) / cnt - 1;
    const int nn = t - ps * cnt / P;
    const int pair = S.pairs[S.off[e] + t];
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)pair_token(p.row_token, pair) * HD + j * 64);
    uint4 L[8];
#pragma unroll
    for (int q = 0; q < 8; q++)
      L[q] = __ldg(src + q);
    const int jj = j % 2;
    uint8_t* dst = p.xp + S.wqoff[o] + (size_t)ps * NV * 8192 + (j / 2) * NV * 256 + (nn >> 3) * 256 + (nn & 7) * 16;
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
  if (HAS_W_PATH && S.nwe > 0) {  // pack this CTA's share of the W13 token tiles off the consumers' path
    asm volatile("bar.sync 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the consumers' pair lists are built
    prepack_x(p, S, lane);
    __syncwarp();
    if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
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
  int pc = blockIdx.x;           // next candidate pair of the previous call (this CTA's share)
  unsigned todo = 0, wmask = 0;  // local pairs found in the current batch of 32 candidates (W experts)
  // (no startup burst to stay clear of in a launch without a local route)
  const unsigned long long t_clear = gtime() + (__ballot_sync(FULL, active) != 0 ? CLR_DELAY_NS : 0);
  bool clr_done = np2 <= (int)blockIdx.x;
  // Phase handoff: this CTA's first W2 units (the first expert of each phase-1 A range) load their inter rows behind
  // the SM's in-flight weights (~2-3 us). As soon as that expert's W13 count completes, pull the rows into L1 with
  // cp.async.ca (fire and forget, a scratch target) so the consumers' first B load hits L1.
  int te0 = -1, te1 = -1;
  if (S.nW[1] == 0 && ld_acquire_cta_c(&S.rready[1])) {
    if (S.a1[1] > S.a0[1]) te0 = AORD(S, S.a0[1] / NMT2);
    if (S.a3[1] > S.a2[1]) te1 = AORD(S, S.a2[1] / NMT2);
  }
  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds about 3 rows next to the weight ring)
    for (int t = 0; t < nc; t++) {
      const char* row = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)S.pairs[base + t] * HD);
#pragma unroll 4
      for (int k = lane; k < HD * 2 / 32; k += 32)
        cp_async16_ca(smem_u32(S.tscr + lane), row + k * 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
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
    if (te0 >= 0 && __shfl_sync(FULL, done1, te0)) {
      touch(te0);
      te0 = -1;
    }
    if (te1 >= 0 && __shfl_sync(FULL, done1, te1)) {
      touch(te1);
      te1 = -1;
    }
    if (__all_sync(FULL, done1) && clr_done) break;
    __nanosleep(200);
  }
}

__device__ __forceinline__ void
load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane, uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const int kbase = warp * KPW + 16 * c;
  const bool valid = g < d.ncols;
  const int pair = valid ? (int)S.pairs[S.off[d.e] + d.col0 + g] : 0;
  if (d.kind == 1) {
    const __nv_bfloat16* src = p.x + (size_t)pair_token(p.row_token, pair) * HD + kbase;
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
  } else {
    const __nv_bfloat16* src = p.inter + S.coff + (size_t)pair * HD + kbase;
    // the expert's W13 count, polled in L2 by one lane (the helper's flag adds a poll period and a hop)
    // (not polled: the rows' sentinels tell complete rows from unwritten ones, and at the handoff the count is
    // almost always complete already, so the poll was one more round trip behind the in-flight weights)
    int ns = 64;
    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < JPW; j++) {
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

// A unit: this warp's K slice (granules 4 warp .. 4 warp + 3) of one m-tile
template <bool PROBE = false>
__device__ __forceinline__ void stage_mma(
    const unsigned char* st_smem,
    int warp,
    int lane,
    const uint4 (&bq)[8][2],
    float (&acc)[4],
    uint32_t pb0 = 0,
    uint32_t pp0 = 0,
    uint32_t pb1 = 0,
    uint32_t pp1 = 0,
    uint32_t* pok = nullptr) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16)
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
  for (int k = 0; k < 4; k++)
    acc[k] += acc2[k];
}

// An L2::evict_last store (the phase-1 B rows / the combine's z rows must survive the weight stream)
__device__ __forceinline__ void st_el_b16(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(a), "h"(__bfloat16_as_ushort(v)), "l"(pol)
               : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ float swiglu_a(float g, float u) {
  return g / (1.f + __expf(-g)) * u;
}
__device__ __forceinline__ void
epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const int ca = 2 * c, cb = ca + 1;
  // branch-free (this code runs cold from DRAM the first time): columns past the unit's tokens write a scratch row
  const int pa = ca < d.ncols ? (int)S.pairs[base + min(ca, d.ncols - 1)] : MAXPAIRS;
  const int pb = cb < d.ncols ? (int)S.pairs[base + min(cb, d.ncols - 1)] : MAXPAIRS;
  if (d.kind == 1) {
    const float gsc = S.gs1[d.e];
    const int f = 8 * d.mt + g;
    const float ga = rb(rb(v[0]) * gsc), gb = rb(rb(v[1]) * gsc), ua = rb(rb(v[2]) * gsc), ub = rb(rb(v[3]) * gsc);
    __nv_bfloat16* inter = p.inter + S.coff;
    {
      const uint64_t pol = pol_evict_last();
      st_el_b16(inter + (size_t)pa * HD + f, to_bf16(swiglu_a(ga, ua)), pol);
      st_el_b16(inter + (size_t)pb * HD + f, to_bf16(swiglu_a(gb, ub)), pol);
    }
  } else {
    const float gsc = S.gs2[d.e];
    const int f0 = 16 * d.mt + g, f1 = f0 + 8;
    const float w0 = gsc, w1 = gsc;
    __nv_bfloat16* zbuf = p.zbuf + S.coff;
    zbuf[(size_t)pa * HD + f0] = to_bf16(rb(v[0]) * w0);
    zbuf[(size_t)pa * HD + f1] = to_bf16(rb(v[2]) * w1);
    zbuf[(size_t)pb * HD + f0] = to_bf16(rb(v[1]) * w0);
    zbuf[(size_t)pb * HD + f1] = to_bf16(rb(v[3]) * w1);
  }
  __syncwarp();
  if (lane == 0 && d.ncols > 0)
    atomicAdd(p.ctrl + S.cbase + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);  // ncols 0: dry pass
}

// W epilogues as rolled loops: two accumulator quads per iteration, then the (register) array shifts down by 8 with
// static indices. Unrolled, each token variant's epilogue is ~9 KB of code that a CTA's first unit of the variant
// fetches cold behind the in-flight weights.
// W13: a W unit's 16 m-tiles are 128 inter features, exactly one W2 token-tile stage (NV x 256 B); each lane writes
// its values into a shared-memory copy of that tile (same layout), copied out afterwards with coalesced 16-byte stores.
template <int NV>
__device__ __forceinline__ void
epilogue_w13c(const Sched& S, const Desc& d, float (&acc)[NV / 2], int mtl, unsigned char* T, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = S.gs1[d.e];
  // feature within the W2 stage (mtl: m-tile within the 16 of that stage). A wide unit is the stage's first or second
  // 8 m-tiles = its first or second four k-steps, and T holds just that half.
  const int k = 8 * mtl + g;
  const int ks = (4 * (k >> 6) + (k >> 2 & 3)) & (NV > 64 ? 3 : 7);
  unsigned char* ptr = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2 + ks * (NV / 8) * 256 + 2 * c * 16;
#pragma unroll 1
  for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float ga = rb(rb(acc[4 * q + h]) * gsc), ua = rb(rb(acc[4 * q + 2 + h]) * gsc);
        *reinterpret_cast<__nv_bfloat16*>(ptr + (j + q) * 256 + h * 16) =
            __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
      }
    }
#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++)
      acc[i] = acc[i + 8];
  }
}
template <int NV>
__device__ __forceinline__ void
epilogue_wc(const Params& p, const Sched& S, const Desc& d, float (&acc)[NV / 2], int mt, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const float gsc = S.gs2[d.e];
  const int f = 16 * mt + g;
  const float w0 = gsc, w1 = gsc;
  __nv_bfloat16* zb = p.zbuf + S.coff + f;
#pragma unroll 1
  for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        // branch-free: padding columns write a scratch row (the last of zbuf, never read)
        const int col = 8 * (j + q) + 2 * c + h;
        const size_t row = (size_t)(col < d.ncols ? (int)S.pairs[base + min(col, d.ncols - 1)] : MAXPAIRS) * HD;
        zb[row] = to_bf16(rb(acc[4 * q + h]) * w0);
        zb[row + 8] = to_bf16(rb(acc[4 * q + 2 + h]) * w1);
      }
    }
#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++)
      acc[i] = acc[i + 8];
  }
}

// W unit: 16 m-tiles, full K in 32 stages of one granule (128 K). Warp w = 4 wg + wi takes m-tiles 8 wg + wi and
// 8 wg + 4 + wi (rows 16 wi of each of its warpgroup's two m64 tiles); every token of the pass at once with wgmma
// (decoded weights from registers, the token tile from the stage's slot). A stage waits for all its wgmma groups
// before it releases its slot.
#ifndef STAG_A_NS
#define STAG_A_NS 450
#endif
#ifndef STAG_W_NS
#define STAG_W_NS 350
#endif
template <int NV>
__device__ __forceinline__ void run_w(
    const Params& p,
    const Sched& S,
    const Desc& d,
    const unsigned char* ring,
    uint32_t ring_s,
    uint32_t bars_s,
    int n0,
    int warp,
    int lane,
    float4* part,
    int na) {
  float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++) {
    acc0[i] = 0.f;
    acc1[i] = 0.f;
  }
  constexpr int NST = WSTAGES;
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
  {
    // Two stages per loop iteration (one loop-top yield / branch per two stages), in the 16-token loop only
    constexpr int WUR = 2;
#pragma unroll WUR
    for (int st = 0; st < NST; st++) {
      // ring index arithmetic on non-negative values (NSLOT a power of two): masks instead of signed div / mod
      static_assert((NSLOT & (NSLOT - 1)) == 0, "WSLOTU");
      const int n = n0 + st, slot = (int)((unsigned)n & (NSLOT - 1));
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
      const uint64_t d0 = bdesc(ring_s + slot * SLOT + wst(NV));
      const unsigned char* ga = ring + slot * SLOT + m0 * GRAN;
      const unsigned char* gb = ring + slot * SLOT + m1 * GRAN;
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
      uint4 qa[2], qb[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
        qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      }
      if constexpr (NV == 16) {
        // 16 tokens: mma.sync (m16n8k16, two n-tiles) instead of RS wgmma, whose ~20 issue cycles per instruction do
        // not overlap the decode; B from the stage's token tile by ldmatrix (K-major core matrices: per k-step two
        // 8-token groups 256 B apart, the two K halves 128 B apart: matrices (group, half) = (0,0) (0,1) (1,0) (1,1)).
        // 32 tokens the same way, one ldmatrix.x4 per 16-token group (512 B apart), 8 mma.sync per k-step
        constexpr int NG = NV / 16;
        const uint32_t tb =
            ring_s + slot * SLOT + wst(NV) + (lane >> 4) * 256 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s = 0; s < 4; s++) {
            uint32_t A[8], b[NG][4];
#pragma unroll
            for (int g = 0; g < NG; g++)
              ldsm_x4w(tb + (4 * jj + s) * (NV / 8) * 256 + g * 512, b[g][0], b[g][1], b[g][2], b[g][3]);
            dequant(sel4(qa[jj], s), Sga, Sha, A[0], A[1], A[2], A[3]);
            dequant(sel4(qb[jj], s), Sgb, Shb, A[4], A[5], A[6], A[7]);
#pragma unroll
            for (int g = 0; g < NG; g++) {
              mma16816(acc0 + 8 * g, A[0], A[1], A[2], A[3], b[g][0], b[g][1]);
              mma16816(acc0 + 8 * g + 4, A[0], A[1], A[2], A[3], b[g][2], b[g][3]);
            }
#pragma unroll
            for (int g = 0; g < NG; g++) {
              mma16816(acc1 + 8 * g, A[4], A[5], A[6], A[7], b[g][0], b[g][1]);
              mma16816(acc1 + 8 * g + 4, A[4], A[5], A[6], A[7], b[g][2], b[g][3]);
            }
          }
        }
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        continue;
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
            const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) |
                                  (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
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
  }
  if (d.kind == 3) {
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc0, m0, T, lane);
    epilogue_w13c<NV>(S, d, acc1, m1, T, lane);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    const uint4* src = reinterpret_cast<const uint4*>(T);
    uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT) * NV * 256);
#pragma unroll
    for (int i = 0; i < NV / 16; i++)
      dst[i * NCW * 32 + warp * 32 + lane] = src[i * NCW * 32 + warp * 32 + lane];
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // the tile is read before the next partials land
  } else {
    epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
  }
}

// Wide W unit: 8 m-tiles, full K in 32 stages of one granule. Warp w takes m-tile w (rows 16 (w % 4) of its
// warpgroup's m64 tile) for all 65-128 tokens of the pass with one wgmma chain. Per (row, token) the k order and the
// arithmetic are those of run_w, so a route gets the same bits whichever of the two runs its expert.
template <int NV>
__device__ __forceinline__ void run_wide(
    const Params& p,
    const Sched& S,
    const Desc& d,
    const unsigned char* ring,
    uint32_t ring_s,
    uint32_t bars_s,
    int n0,
    int warp,
    int lane,
    float4* part,
    int na) {
  float acc[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++)
    acc[i] = 0.f;
#pragma unroll 1
  for (int st = 0; st < WSTAGES; st++) {
    const int n = n0 + st, slot = n % NSLOT;
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
    const uint64_t d0 = bdesc(ring_s + slot * SLOT + wst(NV));
    const unsigned char* ga = ring + slot * SLOT + warp * GRAN;
    const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    uint4 qa[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++)
      qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
    // k-steps per commit group. Measured on H100: groups of 4 change nothing, and releasing the slot only after
    // the next stage's first group (no drain here) is 16% slower.
    constexpr int GS = 2;
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][4];
#pragma unroll
        for (int u = 0; u < GS; u++)
          dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) |
                                (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc, A[u][0], A[u][1], A[u][2], A[u][3], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
  }
  if (d.kind == 3) {
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc, (d.mt & (WMT - 1)) + warp, T, lane);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    // this unit's half (NV x 128 B) of the W2 token-tile stage d.mt / 16
    const uint4* src = reinterpret_cast<const uint4*>(T);
    uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT_WIDE) * NV * 128);
    for (int i = warp * 32 + lane; i < NV * 8; i += NCW * 32)
      dst[i] = src[i];
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // the tile is read before the next partials land
  } else {
    epilogue_wc<NV>(p, S, d, acc, d.mt + warp, lane);
  }
}

// post an item to the reducer: partial sums (A unit) or a W completion marker
__device__ __forceinline__ void post(
    Sched& S,
    float4* part,
    uint32_t bars_s,
    int na,
    const Desc& d,
    const float* acc,
    int warp,
    int lane,
    bool pe_ok = false) {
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

__device__ void consumer(
    const Params& p,
    Sched& S,
    const Desc* descs,
    const unsigned char* ring,
    uint32_t ring_s,
    float4* part,
    uint32_t bars_s,
    int warp,
    int lane) {
  int n = 0, na = 0, nw13 = 0;
  for (;;) {
    int slot = n % NSLOT;
    Desc d;
    {
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
      d = descs[slot];
    }
    if (d.kind == 0) break;
    if (d.kind <= 2) {
      // a run of A units: the B fragments (this warp's 512-K slice of up to 8 tokens) stay in registers
      uint4 bq[8][2];
      int key_prev = -1, tok_prev = -2;
      for (;;) {
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
        if (key != key_prev) {
          // W13 B fragments are the x rows of the unit's tokens: an expert with the same token columns (every expert
          // at bs 1) reuses them as they are; W2 rows (inter) belong to the (token, expert) pair and always reload
          const int tok = d.kind == 1 && (lane >> 2) < d.ncols
                              ? pair_token(p.row_token, (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)])
                              : -1;
          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev)))
            load_b(p, S, d, warp, lane, bq);
          key_prev = key;
          tok_prev = tok;
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        stage_mma(ring + slot * SLOT, warp, lane, bq, acc);
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        post(S, part, bars_s, na++, d, acc, warp, lane);
        n++;
        slot = n % NSLOT;
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        d = descs[slot];
        if (d.kind == 0 || d.kind > 2) break;  // (A8 and A16 units share this run loop)
      }
      if (d.kind == 0) break;
    }
    // a W unit (32 stages)
#ifndef A_PATH_ONLY
    // Builds for small batches compile only the token variants they can meet; every other
    // variant's code stays out of the binary (cold instruction fetch after the L2 flush: a smaller kernel starts
    // faster)
    switch (d.nv) {
      case 16:
        run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 32:
        run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 48:
        run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 64:
        run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 80:
        run_wide<80>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 96:
        run_wide<96>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 112:
        run_wide<112>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      default:
        run_wide<128>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
    }
#endif
    n += WSTAGES;
    if (d.kind == 3) {
      // the inter rows of this unit are published by the reducer (named barrier 2, then a GPU fence)
      while (*reinterpret_cast<volatile int*>(&S.w13_ack) < nw13)
        __nanosleep(32);
      nw13++;
      asm volatile("bar.arrive 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    post(S, part, bars_s, na++, d, nullptr, warp, lane);
  }
  // stop marker for the reducer
  Desc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
}

// Reducer warp: for every A unit, in order, sum the consumer warps' partials and run the epilogue (global stores
// stay off the consumer warps); for every W unit, count it (W13: after the consumers' stores are made visible).
__device__ void reducer(const Params& p, Sched& S, float4* part, uint32_t bars_s, int lane, int rk = 0) {
#ifndef A_PATH_ONLY
  if (S.nW[1] > 0) cta_range(S, 1, lane);  // phase 0's: warp 0 at kernel start
#endif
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
      d.kind = n == -2 ? 2 : 1;
      d.e = 0;
      d.mt = 0;
      d.col0 = 0;
      d.ncols = 0;
      d.nv = 0;
      d.stage = 0;
      d.boff = 0;
    }
    if (d.kind == 0) {
      break;
    }
#ifdef A_PATH_ONLY
    if (true) {  // A-only build
#else
    if (d.kind <= 2) {
#endif
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < NCW; w++) {
        const float4 t = part[(b * NCW + w) * 32 + lane];
        v[0] += t.x;
        v[1] += t.y;
        v[2] += t.z;
        v[3] += t.w;
      }
      __syncwarp();
      if (lane == 0 && n >= 0) mbar_arrive(pempty);
      epilogue(p, S, d, lane, v);
    } else {
      if (d.kind == 3) {
        asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
        if (lane == 0) {
          __threadfence();
          atomicAdd(p.ctrl + S.cbase + C_CNT1 + d.e, wmt(d.nv));
          *reinterpret_cast<volatile int*>(&S.w13_ack) = S.w13_ack + 1;
        }
      } else if (lane == 0) {
        atomicAdd(p.ctrl + S.cbase + C_CNT2 + d.e, wmt(d.nv));
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(pempty);
    }
  }
}

// A token of the combine: row0 is its first z row of this launch, the result which of the CSLOTS rows after it
// are its local routes. Requests this thread's slice of each of them into stage ([route][32 lanes][2]); the caller
// commits the cp.async group. Route rows: rows is the token's token_rows entry, and the routing weight of this
// lane's route is requested along with z.
__device__ __forceinline__ unsigned
stage_token(const Params& p, const Sched& S, int t, int rows, int f, int lane, uint4* stage, int& row0, float& topw) {
  unsigned okm;
  if (ROUTE_ROWS) {
    row0 = (rows & 0xFFFFFF) - p.launch * MAXM;
    okm = (1u << (rows >> 24)) - 1u;
    topw = (okm >> lane & 1) != 0 ? __ldg(p.topw + row0 + lane) : 0.f;
  } else {
    row0 = t * TOPK;
    const int e = lane < TOPK ? (int)S.eid[row0 + lane] : NEXP;
    okm = __ballot_sync(FULL, e < NEXP);
  }
  const uint4* zb = reinterpret_cast<const uint4*>(p.zbuf + S.coff + (size_t)row0 * HD + f);
  // every route's z slice in flight at once (one round trip), straight into shared memory
#pragma unroll 1
  for (unsigned m = okm; m; m &= m - 1) {
    const int r = __ffs(m) - 1;
    cp_async16(smem_u32(stage + (r * 32 + lane) * 2), zb + (size_t)r * (HD / 8));
    cp_async16(smem_u32(stage + (r * 32 + lane) * 2 + 1), zb + (size_t)r * (HD / 8) + 1);
  }
  return okm;
}

// out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid; consumer warp w takes
// features [512 w, 512 w + 512), 16 per lane. Compact on purpose: this code runs once per call, at the very end of
// the kernel, when its instructions may have left L2, so every instruction line can cost a DRAM fetch: rolled slot
// loops, z staged in the (now idle) weight ring, per-token routing weights preloaded at kernel start.
// A route-row launch gives a CTA tens of tokens, each a chain of memory round trips: there the next token's z and
// routing weights are requested (into a second staging buffer) before this token's are waited for, and the
// token_rows entry of the token after that one round trip earlier still.
__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int FPW = HD / NCW;                // features per warp
  constexpr int STAGE_U4 = NCW * CSLOTS * 64;  // uint4 of one staging buffer: [warp][route][32 lanes][2]
  static_assert(NSLOT * SLOT >= 2 * STAGE_U4 * 16, "two staging buffers in the ring");
  const int f = warp * FPW + lane * 16;
  const float* pw = S.postw + f;
  uint4* stages = reinterpret_cast<uint4*>(ring) + (size_t)warp * CSLOTS * 64;
  // this launch's tokens: [tok0, tok0 + ntok) of the output
  const int tok0 = ROUTE_ROWS ? __ldg(p.launch_tokens + p.launch) : 0;
  const int ntok = ROUTE_ROWS ? __ldg(p.launch_tokens + p.launch + 1) - tok0 : p.M;
  // the ring is shared: no warp stages z into it before every consumer warp of the CTA is done with its last unit
  if ((int)blockIdx.x < ntok) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int row0 = 0, row0_next = 0, rows_next = 0;
  unsigned okm = 0, okm_next = 0;
  float topw = 0.f, topw_next = 0.f;
  if (ROUTE_ROWS && (int)blockIdx.x < ntok) {
    const int t = tok0 + blockIdx.x;
    okm = stage_token(p, S, t, __ldg(p.token_rows + t), f, lane, stages, row0, topw);
    asm volatile("cp.async.commit_group;" ::: "memory");
    if ((int)(blockIdx.x + gridDim.x) < ntok) rows_next = __ldg(p.token_rows + t + gridDim.x);
  }
  int it = 0;
  for (int j = blockIdx.x; j < ntok; j += gridDim.x, it++) {
    const int t = tok0 + j;
    uint4* stage = stages + (ROUTE_ROWS ? (it & 1) * STAGE_U4 : 0);
    if (ROUTE_ROWS) {
      okm_next = 0;
      if (j + (int)gridDim.x < ntok)
        okm_next = stage_token(
            p, S, t + gridDim.x, rows_next, f, lane, stages + ((it + 1) & 1) * STAGE_U4, row0_next, topw_next);
      if (j + 2 * (int)gridDim.x < ntok) rows_next = __ldg(p.token_rows + t + 2 * gridDim.x);
      // all but the group just committed: this token's rows
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
    } else {
      okm = stage_token(p, S, t, 0, f, lane, stage, row0, topw);
      asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    }
    const uint4* zb = reinterpret_cast<const uint4*>(p.zbuf + S.coff + (size_t)row0 * HD + f);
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
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        const float ax = a.x * pw[2 * q], ay = a.y * pw[2 * q + 1];
        s += ax * ax + ay * ay;
      }
      zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        const float ax = a.x * pw[8 + 2 * q], ay = a.y * pw[9 + 2 * q];
        s += ax * ax + ay * ay;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) cred[r] = s;
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    float coef = 0.f;
    if (okm >> lane & 1) {
      float tot = 0.f;
#pragma unroll
      for (int ww = 0; ww < NCW; ww++)
        tot += S.cred[it & 1][ww][lane];
      if (!ROUTE_ROWS) topw = it < 8 ? S.ctopw[it * TOPK + lane] : __ldg(p.topw + row0 + lane);
      coef = topw * rsqrtf(tot * (1.f / HD) + 1e-8f);
    }
    float o[16];
#pragma unroll
    for (int q = 0; q < 16; q++)
      o[q] = 0.f;
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      const float cf = __shfl_sync(FULL, coef, r);
      const uint4 z[2] = {stage[(r * 32 + lane) * 2], stage[(r * 32 + lane) * 2 + 1]};
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(z);
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        o[2 * q] += cf * (a.x * pw[2 * q]);
        o[2 * q + 1] += cf * (a.y * pw[2 * q + 1]);
      }
    }
    uint4 ov[2];
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int q = 0; q < 8; q++)
      oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
    op[0] = ov[0];
    op[1] = ov[1];
    okm = okm_next;
    row0 = row0_next;
    topw = topw_next;
  }
}

// warp 0 at kernel start: the expert order and schedule (build_order), phase 0's cost-balanced A range when it has W
// units, and the first weights (slot 0 and, when requested early, slot 1) requested by thread 0
__device__ __forceinline__ void
warp0_schedule(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  build_order(S, lane, p, ring_s, bars_s, false);
  __syncwarp();
  // phase 0's A range of a CTA with W units (cost-balanced) here too: on the reducer warp its cold code held the
  // first weights back by 3-5 us
#ifndef A_PATH_ONLY
  if (S.nW[0] > 0) cta_range_body(S, 0, lane);
#endif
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
        mbar_expect_tx(bars_s, ASTG);
        tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * ASTG, ASTG, bars_s, l2_evict_first());
#ifdef EARLYARR
        mbar_arrive(bars_s);
#endif
      }
      S.first = 1;
      // the second slot too: the producer's own first stage comes ~2 us later (its code is cold)
      if (S.nW[0] == 0 && n_items(S, 0) > 1) {
        Desc d1;
        get_item(S, 0, 1, d1);
        descs[1] = d1;
        mbar_arrive(bars_s + (2 * NSLOT + 1) * 8);
        if (!S.early2) {  // (else requested at kernel start, with the loader's arrival)
          mbar_expect_tx(bars_s + 8, ASTG);
          tma_load_ef(ring_s + SLOT, p.w1 + ((size_t)d1.e * NMT1 + d1.mt) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#ifdef EARLYARR
          mbar_arrive(bars_s + 8);
#endif
        }
        S.first = 2;
      }
    }
  }
}

__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(
    const Params p,
    const __grid_constant__ CUtensorMap tm1,
    const __grid_constant__ CUtensorMap tm2,
    const __grid_constant__ CUtensorMap tm1w,
    const __grid_constant__ CUtensorMap tm2w) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // A launch past the call's last route has no tokens, so no rows: leave before taking part in the call protocol
  // (the generation counter does not see this launch).
  if (ROUTE_ROWS && __ldg(p.launch_tokens + p.launch) == __ldg(p.launch_tokens + p.launch + 1)) return;
  // routing ids first: their DRAM round trip overlaps the barrier set-up
  const int npairs = p.M * TOPK;
  // control counters: two sets alternating by call (generation = exits so far / CTAs); the previous call (stream
  // order: complete) used the other set, which this call clears for the next one -- no fence or last-CTA clean-up
  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
  constexpr int NIDV = 4;
  int idv[NIDV];
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    idv[u] = i < npairs ? __ldg(p.ids + i) : 0;
  }
#if defined(A_PATH_ONLY) && !defined(MPASS)
  const int fid2 = (warp == 0 && 32 + lane < npairs) ? __ldg(p.ids + 32 + lane) : 0;  // routing ids 32..63
#endif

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
  if (tid == 0) {
    S.rr = p.rr;
    S.early = 0;
    S.early2 = 0;
    S.stag2 = 0;
    S.pdone = 0;
    S.p0end = 0;
    S.prdone = 0;
    S.cdone = 0;
  }
#if defined(A_PATH_ONLY) && !defined(MPASS)
  // One token: every routed expert has one token, so build_order's expert order is ascending local index and this
  // CTA's first two phase-0 A units follow from the local-expert mask alone: request them as soon as the 8 routing ids
  // land (warp 0 holds them in idv[0]), before the counts, the barrier and build_order's cold rank code. build_order
  // and warp 0's schedule then skip these two requests (S.early / S.early2); descriptors are filled as before.
  if (p.M <= 8 && warp == 0 && !p.rr) {
    // build_order's order is ascending index for up to 8 tokens: the mask of all ids is enough
    const int le = idv[0] - p.local_start, le2 = fid2 - p.local_start;
    const unsigned lm = __reduce_or_sync(
        FULL,
        ((lane < npairs && (unsigned)le < (unsigned)NEXP) ? 1u << le : 0u) |
            ((32 + lane < npairs && (unsigned)le2 < (unsigned)NEXP) ? 1u << le2 : 0u));
    const int n_a = __popc(lm);
    if (lane == 0 && n_a > 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
      const bool two = n_a >= 2 && P < nA;
      const int cP = acost(P, 0), cA = acost(nA, 0);
      const int a0 = two ? aunit(b * cP / G, 0) : aunit(b * cA / G, 0);
      const int a1 = two ? aunit((b + 1) * cP / G, 0) : aunit((b + 1) * cA / G, 0);
      if (a1 > a0) {
        const int e = (int)__fns(lm, 0, a0 / NMT1 + 1), mt = a0 % NMT1;
        mbar_expect_tx(bars_s, ASTG);
        tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#ifdef EARLYARR
        mbar_arrive(bars_s);
#endif
        S.early = 1;
        S.early_e = e;
        S.early_mt = mt;
        if (a1 > a0 + 1) {  // phase 0's second item: the next A unit of the same range (no W units at bs 1)
          const int u1 = a0 + 1, e1 = (int)__fns(lm, 0, u1 / NMT1 + 1), mt1 = u1 % NMT1;
          S.stag2_e = e1;
          S.stag2_mt = mt1;
          S.stag2_t = gtime();
          S.stag2 = 1;
          S.early2 = 1;
        }
      }
    }
  }
#endif
  __syncthreads();
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    const int le = idv[u] - p.local_start;
    if (i < npairs) S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
  }
#ifndef A_PATH_ONLY  // the A-only builds take at most 256 routing ids: the loads above cover them
  // the rest in groups of 8 loads in flight (one load per iteration is a serial L2 round trip each)
  constexpr int NIDG = 8;
#pragma unroll 1
  for (int i0 = tid + NIDV * NTHREADS; i0 < npairs; i0 += NIDG * NTHREADS) {
    int idg[NIDG];
#pragma unroll
    for (int u = 0; u < NIDG; u++) {
      const int i = i0 + u * NTHREADS;
      idg[u] = i < npairs ? __ldg(p.ids + i) : 0;
    }
#pragma unroll
    for (int u = 0; u < NIDG; u++) {
      const int i = i0 + u * NTHREADS;
      const int le = idg[u] - p.local_start;
      if (i < npairs) S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
    }
  }
#else
  static_assert(MAX_CALL_TOKENS * TOPK <= NIDV * NTHREADS, "routing ids of the A-only builds");
#endif
  if (tid == 0) {
    S.cpar = (int)(gen / gridDim.x & 1u);
    S.cbase = CSET0 + CSET * S.cpar;
    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;
#pragma unroll 1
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
      for (int i = tid - 32; i < HD / 4; i += NCW * 32 - 32)
        cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
      if (tid - 32 < NEXP) {
        cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + tid - 32);
        cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + tid - 32);
      }
      // the combine's routing weights of this CTA's first 8 tokens (t = b, b + G, ...), async as well
      for (int i = tid - 32; !ROUTE_ROWS && i < 8 * TOPK; i += NCW * 32 - 32) {
        const int t = blockIdx.x + (i / TOPK) * gridDim.x;
        if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // (route rows: a launch's tokens can exceed L2, and its rows are read once by the packing)
    const size_t xbytes = ROUTE_ROWS ? 0 : (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128;
         o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
    if (warp == W_LOAD && lane == 0 && *reinterpret_cast<volatile int*>(&S.stag2)) {
      const unsigned long long t1 = S.stag2_t + STAG2;
      while (gtime() < t1) {
      }
      mbar_expect_tx(bars_s + 8, ASTG);
      tma_load_ef(
          ring_s + SLOT, p.w1 + ((size_t)S.stag2_e * NMT1 + S.stag2_mt) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#ifdef EARLYARR
      mbar_arrive(bars_s + 8);
#endif
    }
    if (warp < NCW) {
      build_pairs7(S, p, warp, lane);
    }
  }
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
  __syncthreads();
  if (warp >= NCW) {
    // the support warpgroup (producer, reducer, loader, helper) hands registers to the consumer warpgroups
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2, &tm1w, &tm2w);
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
    if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
    // epilogue constants: copied since kernel start (every thread's cp.async group, then the barrier)
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    combine(p, S, ring, warp, lane);
  }
  __syncthreads();
  if (tid == 0) {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");
  }
}

}  // namespace

namespace {

/// \brief The weights and the per-device scratch every entry point takes.
/// \param w13 [32, 512, 32, 1152] uint8 packed gate/up weights of the local experts.
/// \param w2 [32, 256, 32, 1152] uint8 packed down weights.
/// \param w13_scale [32] fp32, 128 x the BF16 global scale of the gate/up weights.
/// \param w2_scale [32] fp32, 128 x the BF16 global scale of the down weights.
/// \param post_norm_weight [4096] fp32 post-expert norm weight (applied before the norm).
/// \param inter, zbuf [2 * (MAXPAIRS + 1), 4096] bf16 scratch, 0xFFFF between calls.
/// \param token_tiles, inter_tiles uint8 scratch for the packed operand tiles.
/// \param prev_routes [2 * MAXPAIRS] uint8 scratch; ctrl [1024] int32 scratch, zero at first use.
struct ExpertOperands {
  tvm::ffi::TensorView w13;
  tvm::ffi::TensorView w2;
  tvm::ffi::TensorView w13_scale;
  tvm::ffi::TensorView w2_scale;
  tvm::ffi::TensorView post_norm_weight;
  tvm::ffi::TensorView inter;
  tvm::ffi::TensorView zbuf;
  tvm::ffi::TensorView token_tiles;
  tvm::ffi::TensorView inter_tiles;
  tvm::ffi::TensorView prev_routes;
  tvm::ffi::TensorView ctrl;
};

/// \brief Checks the operands and fills what every launch of a call shares.
/// \param maps [4] tensor maps of the two weight banks, for normal and wide W units.
inline Params shared_params(
    const ExpertOperands& ops,
    host::SymbolicDevice& device,
    int64_t local_start,
    int64_t num_blocks,
    CUtensorMap* maps) {
  using namespace host;

  auto tile_bytes = SymbolicSize{"tile_bytes"};
  TensorMatcher({NEXP, NMT1, 32, GRAN}).with_dtype<uint8_t>().with_device(device).verify(ops.w13);
  TensorMatcher({NEXP, NMT2, 32, GRAN}).with_dtype<uint8_t>().with_device(device).verify(ops.w2);
  TensorMatcher({NEXP}).with_dtype<fp32_t>().with_device(device).verify(ops.w13_scale).verify(ops.w2_scale);
  TensorMatcher({HD}).with_dtype<fp32_t>().with_device(device).verify(ops.post_norm_weight);
  TensorMatcher({2 * (MAXPAIRS + 1), HD}).with_dtype<bf16_t>().with_device(device).verify(ops.inter).verify(ops.zbuf);
  TensorMatcher({tile_bytes}).with_dtype<uint8_t>().with_device(device).verify(ops.token_tiles).verify(ops.inter_tiles);
  TensorMatcher({2 * MAXPAIRS}).with_dtype<uint8_t>().with_device(device).verify(ops.prev_routes);
  TensorMatcher({1024}).with_dtype<int32_t>().with_device(device).verify(ops.ctrl);
  CHECK_HOST(tile_bytes.unwrap() >= static_cast<int64_t>(MAXPAIRS + TILE_PAD_ROWS) * 2 * HD)
      << "tile scratch too small: " << tile_bytes.unwrap();
  CHECK_HOST(num_blocks > 0 && num_blocks <= MAX_CTAS) << "num_blocks = " << num_blocks;

  static const auto encode_tiled = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  // Not behind a static: a function-local static here is one object for every build in the process.
  RuntimeDeviceCheck(cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  // [m-tile row][granule][1152 B] views of the two weight banks (8-byte elements); a box is one granule of a W
  // unit's m-tile rows: 16 (maps 0, 1) or, for wide units, 8 (maps 2, 3).
  for (int i = 0; i < 4; i++) {
    const int b = i & 1;
    const auto& bank = b == 0 ? ops.w13 : ops.w2;
    const cuuint64_t dims[3] = {GRAN / 8, 32, static_cast<cuuint64_t>(NEXP) * (b == 0 ? NMT1 : NMT2)};
    const cuuint64_t strides[2] = {GRAN, 32 * GRAN};
    const cuuint32_t box[3] = {GRAN / 8, 1, static_cast<cuuint32_t>(i < 2 ? WMT : WMT_WIDE)};
    const cuuint32_t elem_strides[3] = {1, 1, 1};
    const CUresult res = encode_tiled(
        &maps[i],
        CU_TENSOR_MAP_DATA_TYPE_UINT64,
        3,
        bank.data_ptr(),
        dims,
        strides,
        box,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  }

  Params p{};
  p.xp = static_cast<uint8_t*>(ops.token_tiles.data_ptr());
  p.ip = static_cast<uint8_t*>(ops.inter_tiles.data_ptr());
  p.local_start = static_cast<int>(local_start);
  p.rr = 0;
  p.w1 = static_cast<const uint8_t*>(ops.w13.data_ptr());
  p.w2 = static_cast<const uint8_t*>(ops.w2.data_ptr());
  p.gs1 = static_cast<const float*>(ops.w13_scale.data_ptr());
  p.gs2 = static_cast<const float*>(ops.w2_scale.data_ptr());
  p.postw = static_cast<const float*>(ops.post_norm_weight.data_ptr());
  p.inter = static_cast<__nv_bfloat16*>(ops.inter.data_ptr());
  p.zbuf = static_cast<__nv_bfloat16*>(ops.zbuf.data_ptr());
  p.ctrl = static_cast<int*>(ops.ctrl.data_ptr());
  p.prevr = static_cast<uint8_t*>(ops.prev_routes.data_ptr());
  return p;
}

}  // namespace

#if TOPK_N == 1

namespace {

// A token's routes stay in one launch: the next token opens a new launch once this many rows are laid out, so a
// launch holds at most LAUNCH_FILL - 1 + CSLOTS = MAXM rows.
constexpr int LAUNCH_FILL = MAXM - (CSLOTS - 1);
constexpr int LAYOUT_THREADS = 1024;

/// The route-row layout of one call, in one int32 scratch buffer.
struct RouteTable {
  int* row_ids;        // [launches * MAXM] global expert id of each row, -1 on unused rows
  float* row_weights;  // [launches * MAXM]
  int* row_token;      // [launches * MAXM]
  int* token_rows;     // [tokens] first row | rows << 24
  int* launch_tokens;  // [launches + 1] first token of each launch, tokens past the last used launch
  int* launch_base;    // [launches] packed (gap-free) index of each launch's first row
  int64_t num_launches;

  static int64_t launches(int64_t num_tokens) {
    return (num_tokens * CSLOTS + LAUNCH_FILL - 1) / LAUNCH_FILL;  // enough for every slot being local
  }
  static int64_t ints(int64_t num_tokens) {
    const int64_t n = launches(num_tokens);
    return 3 * n * MAXM + num_tokens + (n + 1) + n;
  }
  RouteTable(int* base, int64_t num_tokens) : num_launches(launches(num_tokens)) {
    row_ids = base;
    row_weights = reinterpret_cast<float*>(row_ids + num_launches * MAXM);
    row_token = row_ids + 2 * num_launches * MAXM;
    token_rows = row_token + num_launches * MAXM;
    launch_tokens = token_rows + num_tokens;
    launch_base = launch_tokens + num_launches + 1;
  }
};

__device__ __forceinline__ int local_routes(const int* ids, int local_start) {
  int n = 0;
#pragma unroll
  for (int k = 0; k < CSLOTS; k++)
    n += (unsigned)(ids[k] - local_start) < (unsigned)NEXP;
  return n;
}

// The layout of a call's local routes as one row each in (token, slot) order, in three steps. With the routes
// packed without gaps, token t starts at index start[t] (the routes of the tokens before it); it belongs to launch
// start[t] / LAUNCH_FILL, and inside the launch its rows keep their packed offset from the launch's first token.

// Step 1 (any grid): the local routes of every token, left in token_rows; every row marked unused.
__global__ void route_counts_kernel(const int* __restrict__ ids, int num_tokens, int local_start, RouteTable table) {
  const int first = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (int t = first; t < num_tokens; t += stride)
    table.token_rows[t] = local_routes(ids + (size_t)t * CSLOTS, local_start);
  const int num_rows = static_cast<int>(table.num_launches) * MAXM;
  for (int r = first; r < num_rows; r += stride)
    table.row_ids[r] = -1;
}

// Step 2 (one block, thread i takes a contiguous run of tokens): the launches' first tokens and every token's
// first row; token_rows goes from the route count to first row | count << 24.
__global__ void __launch_bounds__(LAYOUT_THREADS, 1) route_starts_kernel(int num_tokens, RouteTable table) {
  __shared__ int warp_routes[LAYOUT_THREADS / 32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int run = (num_tokens + LAYOUT_THREADS - 1) / LAYOUT_THREADS;
  const int t0 = min(tid * run, num_tokens), t1 = min(t0 + run, num_tokens);
  for (int l = tid; l <= table.num_launches; l += LAYOUT_THREADS)
    table.launch_tokens[l] = num_tokens;
  int routes = 0;
  for (int t = t0; t < t1; t++)
    routes += table.token_rows[t];
  // start of this thread's run: the routes of the threads before it
  int before = routes;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, before, d);
    if (lane >= d) before += v;
  }
  if (lane == 31) warp_routes[warp] = before;
  __syncthreads();
  before -= routes;
  for (int w = 0; w < warp; w++)
    before += warp_routes[w];
  // the token that opens a launch: its launch differs from the previous token's
  int launch_prev = t0 > 0 && t0 < t1 ? (before - table.token_rows[t0 - 1]) / LAUNCH_FILL : -1;
  int start = before;
  for (int t = t0; t < t1; t++) {
    const int launch = start / LAUNCH_FILL;
    if (launch != launch_prev) {
      table.launch_tokens[launch] = t;
      table.launch_base[launch] = start;
    }
    launch_prev = launch;
    start += table.token_rows[t];
  }
  __syncthreads();
  start = before;
  for (int t = t0; t < t1; t++) {
    const int launch = start / LAUNCH_FILL, n = table.token_rows[t];
    table.token_rows[t] = (launch * MAXM + (start - table.launch_base[launch])) | n << 24;
    start += n;
  }
}

// Step 3 (any grid): the rows.
__global__ void route_rows_kernel(
    const int* __restrict__ ids, const float* __restrict__ weights, int num_tokens, int local_start, RouteTable table) {
  const int stride = gridDim.x * blockDim.x;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < num_tokens; t += stride) {
    int row = table.token_rows[t] & 0xFFFFFF;
#pragma unroll
    for (int k = 0; k < CSLOTS; k++) {
      const int id = ids[(size_t)t * CSLOTS + k];
      if ((unsigned)(id - local_start) < (unsigned)NEXP) {
        table.row_ids[row] = id;
        table.row_weights[row] = weights[(size_t)t * CSLOTS + k];
        table.row_token[row] = t;
        row++;
      }
    }
  }
}

}  // namespace

/// \brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts, for calls of several
/// launches: a launch is filled with local routes (one row each), not with tokens.
/// \param hidden_states [T, 4096] bf16, already through the pre-expert norm.
/// \param topk_ids [T, 8] int32 global expert ids.
/// \param topk_weights [T, 8] fp32 routing weights.
/// \param route_table int32 scratch of RouteTable::ints(T) elements.
/// \param w13 ... ctrl see ExpertOperands.
/// \param out [T, 4096] bf16; tokens without a local route get zeros.
/// \param local_start first global expert id of this rank.
/// \param num_blocks persistent grid size: the device's SM count, at most MAX_CTAS.
inline void muse_spark_nvfp4_experts_rows_forward(
    tvm::ffi::TensorView hidden_states,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView route_table,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w13_scale,
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView post_norm_weight,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView zbuf,
    tvm::ffi::TensorView token_tiles,
    tvm::ffi::TensorView inter_tiles,
    tvm::ffi::TensorView prev_routes,
    tvm::ffi::TensorView ctrl,
    tvm::ffi::TensorView out,
    int64_t local_start,
    int64_t num_blocks) {
  using namespace host;

  auto num_tokens = SymbolicSize{"num_tokens"};
  auto table_ints = SymbolicSize{"route_table"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_tokens, HD}).with_dtype<bf16_t>().with_device(device).verify(hidden_states).verify(out);
  TensorMatcher({num_tokens, CSLOTS}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({num_tokens, CSLOTS}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
  TensorMatcher({table_ints}).with_dtype<int32_t>().with_device(device).verify(route_table);
  const int64_t total_tokens = num_tokens.unwrap();
  CHECK_HOST(total_tokens > 0) << "no tokens";
  CHECK_HOST(table_ints.unwrap() == RouteTable::ints(total_tokens))
      << "route_table has " << table_ints.unwrap() << " elements, need " << RouteTable::ints(total_tokens);
  const RouteTable table(static_cast<int*>(route_table.data_ptr()), total_tokens);
  // token_rows keeps a token's first row in 24 bits.
  CHECK_HOST(table.num_launches * MAXM <= (int64_t{1} << 24)) << "too many tokens: " << total_tokens;

  CUtensorMap maps[4];
  Params p = shared_params(
      {w13, w2, w13_scale, w2_scale, post_norm_weight, inter, zbuf, token_tiles, inter_tiles, prev_routes, ctrl},
      device,
      local_start,
      num_blocks,
      maps);
  const auto* ids = static_cast<const int*>(topk_ids.data_ptr());
  const int layout_tokens = static_cast<int>(total_tokens), layout_start = static_cast<int>(local_start);
  // One token per thread, on at most the persistent grid's blocks.
  const auto layout_blocks = static_cast<uint32_t>(std::min<int64_t>(num_blocks, div_ceil(total_tokens, 256)));
  LaunchKernel(layout_blocks, 256, device.unwrap())(route_counts_kernel, ids, layout_tokens, layout_start, table);
  LaunchKernel(1, LAYOUT_THREADS, device.unwrap())(route_starts_kernel, layout_tokens, table);
  LaunchKernel(layout_blocks, 256, device.unwrap())(
      route_rows_kernel, ids, static_cast<const float*>(topk_weights.data_ptr()), layout_tokens, layout_start, table);
  p.M = MAXM;
  p.dqgrab = 2;
  p.x = static_cast<const __nv_bfloat16*>(hidden_states.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.token_rows = table.token_rows;
  p.launch_tokens = table.launch_tokens;
  for (int64_t launch = 0; launch < table.num_launches; launch++) {
    p.launch = static_cast<int>(launch);
    p.ids = table.row_ids + launch * MAXM;
    p.topw = table.row_weights + launch * MAXM;
    p.row_token = table.row_token + launch * MAXM;
    LaunchKernel(static_cast<uint32_t>(num_blocks), NTHREADS, device.unwrap(), SMEM_BYTES)(
        moe_kernel, p, maps[0], maps[1], maps[2], maps[3]);
  }
}

#else

/// \brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts.
/// \param hidden_states [M, 4096] bf16, already through the pre-expert norm.
/// \param topk_ids [M, 8] int32 global expert ids.
/// \param topk_weights [M, 8] fp32 routing weights.
/// \param w13 ... ctrl see ExpertOperands.
/// \param out [M, 4096] bf16.
/// \param local_start first global expert id of this rank.
/// \param num_blocks persistent grid size: the device's SM count, at most MAX_CTAS.
inline void muse_spark_nvfp4_experts_forward(
    tvm::ffi::TensorView hidden_states,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w13_scale,
    tvm::ffi::TensorView w2_scale,
    tvm::ffi::TensorView post_norm_weight,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView zbuf,
    tvm::ffi::TensorView token_tiles,
    tvm::ffi::TensorView inter_tiles,
    tvm::ffi::TensorView prev_routes,
    tvm::ffi::TensorView ctrl,
    tvm::ffi::TensorView out,
    int64_t local_start,
    int64_t num_blocks) {
  using namespace host;

  auto num_tokens = SymbolicSize{"num_tokens"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_tokens, HD}).with_dtype<bf16_t>().with_device(device).verify(hidden_states).verify(out);
  TensorMatcher({num_tokens, TOPK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({num_tokens, TOPK}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
  const int64_t total_tokens = num_tokens.unwrap();
  // One launch: the route lists live in shared memory (MAXM tokens), and the A-only builds hold fewer.
#ifdef A_PATH_ONLY
  constexpr int64_t max_tokens = MAX_CALL_TOKENS;
#else
  constexpr int64_t max_tokens = MAXM;
#endif
  CHECK_HOST(total_tokens <= max_tokens) << "this build takes at most " << max_tokens << " tokens";
  if (total_tokens == 0) {
    return;
  }

  CUtensorMap maps[4];
  Params p = shared_params(
      {w13, w2, w13_scale, w2_scale, post_norm_weight, inter, zbuf, token_tiles, inter_tiles, prev_routes, ctrl},
      device,
      local_start,
      num_blocks,
      maps);
  p.M = static_cast<int>(total_tokens);
  p.dqgrab = p.M == 1 ? 1 : 2;
  p.x = static_cast<const __nv_bfloat16*>(hidden_states.data_ptr());
  p.ids = static_cast<const int*>(topk_ids.data_ptr());
  p.topw = static_cast<const float*>(topk_weights.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  LaunchKernel(static_cast<uint32_t>(num_blocks), NTHREADS, device.unwrap(), SMEM_BYTES)(
      moe_kernel, p, maps[0], maps[1], maps[2], maps[3]);
}

#endif

}  // namespace sglang
