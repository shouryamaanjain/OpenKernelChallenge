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
#ifndef LT_MAXR
#define LT_MAXR 3  // LTOUCH: runs of at most this many token rows are warmed in L1
#endif
#ifdef STG2
#ifndef BSTAGE
#define BSTAGE  // STG2: the staging buffer; the helper stages two phase-1 runs (see helper())
#endif
#endif
#ifdef PBST
#ifndef BSTAGE
#define BSTAGE  // PBST: the staging buffer and the consumers' side of BSTAGE; the producer issues the copies
#endif
#endif
#ifdef WGATE1
#ifndef WGATE
#define WGATE  // WGATE1: slot 0 goes out right after the routing as before; slots 1+ wait for the warm-up
#endif
#endif
#ifdef WGATE
#ifndef CDRY
#define CDRY  // WGATE: the dry pass of the first A unit is the warm-up the gate waits for
#endif
#endif

namespace {

#ifdef MPASS
#ifndef DBG_NOW
#error "MPASS needs the A-only build (DBG_NOW)"
#endif
// MPASS: the schedule's A "experts" are (expert, pass) entries: an expert's tokens in passes of 8 columns
#define AORD(S_, k) ((int)(S_).vord[k])
#else
#define AORD(S_, k) ((S_).order[(S_).nwe + (k)])
#endif

constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
#ifdef NCW16
#ifndef DBG_NOW
#error "NCW16: A-only builds (DBG_NOW)"
#endif
#if defined(A16S) || defined(BSTAGE) || defined(EDISP) || defined(WGATE)
#error "NCW16 does not support A16S / BSTAGE / EDISP / WGATE"
#endif
constexpr int NCW = 16;                      // consumer warps (four warpgroups): more warps per SM sub-partition
#else
constexpr int NCW = 8;                       // consumer warps (two warpgroups)
#endif
constexpr int KPW = HD / NCW, GPW = KPW / 128, JPW = KPW / 64;  // per consumer warp: K slice, granules, 64-K B groups
#if defined(RED2) && !defined(DBG_NOW)
#undef RED2  // A-only builds only
#endif
#ifdef RED2
// RED2 (A-only builds): two reducer warps on SM sub-partitions 1 and 3 take alternate partial-sum posts (the reducer's
// work slowed the two consumer warps of its sub-partition ~5%, and every A unit waits for its slowest warp); the
// helper moves to sub-partition 0 with the producer
constexpr int NSUP = 8;  // whole warpgroups (setmaxnreg is per warpgroup): warps NCW + 5 .. NCW + 7 stay idle
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_RED2 = NCW + 3, W_HELP = NCW + 4;
#else
constexpr int NSUP = 4;
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_HELP = NCW + 3;
#endif
constexpr int NTHREADS = (NCW + NSUP) * 32;  // + producer, reducer(s), loader and helper warps
#ifndef NPART_N
#define NPART_N 4
#endif
constexpr int NPART = NPART_N;               // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;                   // 16 rows x 128 K: 1024 B codes + 128 B scales
constexpr int STAGE = 32 * GRAN;             // A unit: one m-tile x full K (36 KB)
#ifdef CSC
#ifndef DBG_NOW
#error "CSC: A-only builds"
#endif
#ifdef NCW16
#error "CSC: 8 consumer warps x 4 granules"
#endif
#ifndef CSCL
#define CSCL 1  // the loader expands the scales (tools/patch_cscl.py)
#endif
constexpr int CSC_EXC = 256;                 // exception block: 16-B header (per-warp start offsets) + 120 entries
constexpr int ASTG = 32768 + 2048 + CSC_EXC;  // CSC: an A unit's bytes in global memory (codes, nibbles, exceptions)
#else
constexpr int ASTG = STAGE;
#endif
constexpr int WMT = 16;                      // m-tiles per W unit (two per consumer warp)
// setmaxnreg split of the launch allocation (384 threads x 168): support warpgroup 56, consumer warpgroups 224
#if defined(NCW16) && defined(RED2)
constexpr int REG_LAUNCH = 80, REG_SUPPORT = 56, REG_CONSUMER = 88;  // 768 threads: 16 consumer + 8 support warps
#elif defined(NCW16)
constexpr int REG_LAUNCH = 96, REG_SUPPORT = 56, REG_CONSUMER = 104;
#elif defined(RED2)
constexpr int REG_LAUNCH = 128, REG_SUPPORT = 56, REG_CONSUMER = 200;  // 512 threads
#else
constexpr int REG_LAUNCH = 168, REG_SUPPORT = 56, REG_CONSUMER = 224;
#endif
static_assert(NCW * 32 * REG_CONSUMER + NSUP * 32 * REG_SUPPORT <= ((NCW + NSUP) * 32) * REG_LAUNCH, "register pool");
// W stage: 16 m-tiles x one granule (128 K) of weights (one 3-D tensor-map copy), then the token tile (NV x 128 bf16)
#ifdef WKG2
// WKG2: W stages of N >= 32 take two granules (256 K): 36 KB of weights in an even slot, the token tile in the odd slot
// after it (one full barrier for both), so the per-stage barrier wait / drain / release cost is paid once per 256 K
#if defined(DBG_NOW) || defined(WPIPE) || defined(MOE_ROT) || defined(MOE_PD) || defined(WPROBE) || defined(WPROBE2)
#error "WKG2: full build, default W stage loop only"
#endif
__host__ __device__ constexpr int wkg(int nv) { return nv >= 32 ? 2 : 1; }
#else
__host__ __device__ constexpr int wkg(int nv) { return 1; }
#endif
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
constexpr int C_EXIT = 1, C_XPREP = 2, C_DQ = 4, C_DQS = 8, C_CNT1 = 64, C_CNT2 = 96;  // C_DQS + 2 seg + ph: DQ_SUB
#ifdef PACK7
constexpr int XPREP_PER_CTA = NCW - 1;  // C_XPREP: one release per packing warp (consumer warps 1-7)
#else
constexpr int XPREP_PER_CTA = 1;
#endif
#ifdef LPOOL
constexpr int C_LP = 128;  // + 32 ph + oa: local pool claims of A expert oa (LPOOL)
constexpr int CSET0 = 256, CSET = 192, C_GEN = CSET0 + 2 * CSET;
#else
constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;
#endif
//  // ctrl: [unused 0, 256) [set 0] [set 1] [generation]  // C_DQ + ph: pool claims  // cnt1/cnt2: finished m-tiles per expert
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
// H200 itn medians in A-unit equivalents (lab53-62): N16 ~19.5, N32 ~23.5, N48 ~27, N64 ~32; lab62 wcD -0.70% geo
// (v16 -2.4%: the CTAs holding W units no longer finish 6 us after the median)
#define WC16 152
#define WC32 182
#define WC48 208
#define WC64 244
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
#ifdef MPASS
  unsigned char vord[2 * NEXP], vcol[2 * NEXP];  // A entry k: expert, first token column (passes of 8)
#endif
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
  int early2;                    // FASTD1: slot 1's weights (and its loader arrival) requested at kernel start too
  int fastc[32];                 // FASTD1 + MPASS: warp 0's private routing counts at kernel start
  int fa;                        // FIRSTA: this CTA's phase-0 item 0 is A unit blockIdx.x (phases with W units)
  int rr;                    // Params::rr
  int wtr;                   // trace: first W unit traced
#ifdef MOE_WU
  int wun;                   // MOE_WU: W units traced so far (warp 0)
#endif
  int first;                 // phase 0's first A unit was issued by thread 0 right after the routing
  int pdone;                 // EDISP: warp 0's schedule (build_order, first weights, S.first) is published
  int gate, gatecnt;         // WGATE: the first weights are requested (consumers warm) / consumer warps arrived
  int p0end;                 // HTLATE: the producer is past phase 0's static range (the handoff is a few units away)
  int prdone, cdone;         // EDISP4: pair lists built / epilogue constants copied (support warps)
  int bst_n, bst_k;          // BSTAGE: unit (stage index) whose token rows are staged, and that staging's sequence no.
  int bst_tag, cons_key;     // STG2: (staging no. << 31) | run key of the staged rows; the consumers' current W2 run key
#ifdef DBG_STG
  int dbg_su, dbg_ok;
#endif
  int lp[2];                 // LPOOL: local pool m-tiles per A expert (before its global slice), per phase
  int lg[2];                 // LPOOL: global-pool slice m-tiles per A expert (its last lg[ph] m-tiles), per phase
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
#ifndef XS_M_N
#define XS_M_N 2
#endif
constexpr int XS_M = XS_M_N;
constexpr int XS_OFF = B16_OFF + B16_BYTES;
constexpr int XS_BYTES = XS_M * 4096 * 2 + (XS_M == 0 ? 0 : 0);
#else
constexpr int XS_OFF = B16_OFF + B16_BYTES;
constexpr int XS_BYTES = 0;
#endif
#ifdef BSTAGE
// staged token rows of the next expert switch (loader -> consumers): up to NBST rows of 8 KB
#ifndef NBST_N
#define NBST_N 4
#endif
constexpr int NBST = NBST_N;
constexpr int BST_BYTES = NBST * HD * 2;
#else
constexpr int BST_BYTES = 0;
#endif
constexpr int BST_OFF = XS_OFF + XS_BYTES;
#ifdef CSC
constexpr int CSC_OFF = BST_OFF + BST_BYTES;   // per consumer warp 512 B: its lanes' scale words while patched
constexpr int CSC_BYTES = NCW * 512;
#else
constexpr int CSC_OFF = BST_OFF + BST_BYTES;
constexpr int CSC_BYTES = 0;
#endif
constexpr int BAR_OFF = CSC_OFF + CSC_BYTES;
constexpr int BAR_BST = 4 * NSLOT + 2 * NPART;                 // BSTAGE: staged rows full (loader) / empty (8 consumers)
constexpr int NBARS = 4 * NSLOT + 2 * NPART + 2;               // full, empty, desc, bfull per slot; part full/empty
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
#ifdef SMEM_PAD
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched) + SMEM_PAD;  // (unused: carveout / L1 size test)
#else
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);
#endif
static_assert(SMEM_BYTES <= 232448, "shared memory");
static_assert(wst(32) + 32 * 256 * wkg(32) <= STAGE * wkg(32) && wst(64) + 64 * 256 * wkg(64) <= STAGE * wkg(64), "W stage");
static_assert(NSLOT % 2 == 0, "double W stages take slot pairs");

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
__device__ int g_dbgb[132 * 4];  // DBG_B: per CTA (warp 0): W2 count polls, W2 row retries
#ifdef TRACE_SMEM
// stamps into shared memory, copied out at the kernel's end: a trace's global stores would otherwise stall the next
// release arrive of the same thread (expect_tx before the first TMA, posts) and distort the timeline they measure
__shared__ unsigned long long s_trace[128];
#define TRACE(slot) do { s_trace[(slot)] = gtime(); } while (0)
#define TRACEV(slot, v) do { s_trace[(slot)] = (unsigned long long)(v); } while (0)
#else
#define TRACE(slot) do { g_trace[blockIdx.x * 128 + (slot)] = gtime(); } while (0)
#define TRACEV(slot, v) do { g_trace[blockIdx.x * 128 + (slot)] = (unsigned long long)(v); } while (0)
#endif
#ifdef MOE_WT
#define WT_ON 1
#else
#define WT_ON 0
#endif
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
#ifdef WVOTE
  // the retry branch on a warp vote: uniform, so ptxas needs no convergence barrier / YIELD around the wait and keeps
  // the surrounding loop's counters on the uniform datapath (every lane of a consumer warp waits on the same phase)
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "vote.sync.all.pred p, p, 0xffffffff;\n"
      "@!p bra.uni WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#elif defined(WNOSPIN)
  // SASS experiment only (incorrect): one try_wait, no retry loop
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#elif defined(WUNI)
  // the phase test is the same for every lane of the warp: a uniform branch (no convergence barrier, no YIELD)
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra.uni WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#else
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#endif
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
__device__ __forceinline__ uint64_t l2_evict_normal() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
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
#ifdef PACKSC
// PACKSC: one PRMT + one IMAD build both rows' scales of a k-step group in one bf16x2 (row g low, row g + 8 high);
// the multiplies broadcast a half (HMUL2 .H0_H0 / .H1_H1 operand selectors): two instructions per 4 k-steps fewer.
// k16 = 16 kept opaque so the multiply stays an IMAD (FMA pipe) instead of a shift + add on the ALU pipe.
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
#endif

// LPOOL: every A expert's NMT m-tiles = [static: NMT - lp - lg][local pool: lp][global slice: lg]. Static parts of all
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
    if (wb[mid] <= i) lo = mid; else hi = mid - 1;
  }
  return lo;
}


#ifdef WMIRROR
#define SNAKE_FLIP(r, ph) ((((r) + (ph)) & 1) != 0)
#else
#define SNAKE_FLIP(r, ph) (((r) & 1) != 0)
#endif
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
      if (SNAKE_FLIP(r, ph)) { const int t = G - 1 - hi; hi = G - 1 - lo; lo = t; }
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
#ifdef BOWARM
__device__ __noinline__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s, bool dry) {
#else
__device__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s, bool dry = false) {
#endif
  const int n = S.cnt[lane];
#if defined(IDXORD) && defined(DBG_NOW) && (!defined(MPASS) || defined(FASTD32))
  // IDXORD (bs <= 8 build): active experts in ascending index (a unit's cost does not depend on its <= 8 columns, so
  // the count order buys nothing here), which FASTD1 can derive from the routing mask alone at kernel start
  const int key = ((n > 0) << 5) | (31 - lane);
#else
  const int key = (n << 5) | (31 - lane);
#endif
  int rank = 0;
#ifdef RANKB
  // rank = lanes with a larger key, one ballot per significant key bit (MSB first, among the lanes that share this
  // lane's prefix): a short rolled loop instead of 32 shuffles (cold code at kernel start)
  {
    const unsigned uk = (unsigned)key;
    const int nb = 32 - __clz((int)__reduce_max_sync(FULL, uk));
    unsigned same = FULL;
#pragma unroll 1
    for (int bt = nb - 1; bt >= 0; bt--) {
      const bool one = (uk >> bt) & 1u;
      const unsigned bal = __ballot_sync(FULL, one);
      if (!one) rank += __popc(bal & same);
      same &= one ? bal : ~bal;
    }
  }
#else
#pragma unroll 8
  for (int k = 0; k < 32; k++) rank += __shfl_sync(FULL, key, k) > key;
#endif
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
#ifdef A16S
  const int n16 = __popc(__ballot_sync(FULL, n > 8 && n < WMIN));
#else
  const int n16 = 0;
#endif
  if (lane == 0) S.n16 = n16;
#ifndef MOE_NOEARLY
  // A-only phase 0 (no expert with WMIN+ tokens): this CTA's first A unit is known now (the two-group split below);
  // start its weights before the rest of the schedule (cold code) is built.
  if (!__any_sync(FULL, n >= WMIN) && !S.rr && !S.early) {  // (FASTD1 may have requested it at kernel start)
    __syncwarp();
    if (lane == 0) {
      const int G = gridDim.x, b = blockIdx.x;
#ifdef LPOOL
      const int D0 = min(n_active * NMT1 / 4, DQ_PER_CTA * G), lp = lpool_lp(D0, n_active, NMT1);
      const int NMm = NMT1 - lp - lpool_lg(D0, n_active, NMT1), nA = n_active * NMm;
      const int P = 0;
      const bool two = false;
#else
      const int NMm = NMT1;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
#ifdef NOGRP2
      const bool two = false;
#else
      const bool two = n_a >= 2 && P < nA;
#endif
#endif
      const int n16u = n16 * NMT1, cP = acost(P, n16u), cA = acost(nA, n16u);
      const int a0 = two ? aunit(b * cP / G, n16u) : aunit(b * cA / G, n16u);
      const int a1 = two ? aunit((b + 1) * cP / G, n16u) : aunit((b + 1) * cA / G, n16u);
#if defined(WGATE) && !defined(WGATE1)
      if (false) {  // (the first weights wait for the consumers' warm-up: see consumer())
#else
      if (a1 > a0) {
#endif
#ifdef MPASS
        const int e = S.vord[a0 / NMm], mt = a0 % NMm;
#else
        const int e = S.order[a0 / NMm], mt = a0 % NMm;  // (S.nwe is not set yet: no W experts on this path)
#endif
        if (!dry) {
          mbar_expect_tx(bars_s, ASTG);
          tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
          mbar_arrive(bars_s);  // the loader's arrival too: its first iteration runs cold, behind the in-flight weights
#endif
          TRACE(111);
          S.early = 1;
          S.early_e = e;
          S.early_mt = mt;
        }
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
#ifdef MPASS
  if (lane < n_active) S.nche[S.order[lane]] = (S.cnt[S.order[lane]] + 7) >> 3;  // completion targets NMT x passes
  __syncwarp();
#endif
#ifdef DBG_NOW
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
#ifdef MOE_DF
    if (n_a <= DF_MAXE) S.rr = 1;
#endif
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
#endif
  __syncwarp();
  if (lane < 2) {  // per phase: W rows of this CTA; with no W units the A range is a plain contiguous split
    const int ph = lane, G = gridDim.x, b = blockIdx.x;
    const int nW = S.nW[ph], nAll = S.nA[ph];  // totals (written by lane 31 before the syncwarp)
    // no dynamic pool in a phase whose W units cover the grid (v16 / v32: the static cost-balanced ranges did better;
    // H200 lab39 and a peer's layer probe); phases with few or no W units keep it
#ifdef NOPOOLW
    const int D = nW > 0 ? 0 : min(nAll / 4, DQ_PER_CTA * G);
#elif defined(DQ1_PER_CTA)
#ifdef DQ1A
    // phase 1 without W units: DQ1_PER_CTA (its pool units are mostly expert switches, ~1 us of W2-row B each); phase 1
    // with W units keeps the default pool (it absorbs the W cost model's imbalance)
    const int D = nW >= G ? 0 : min(nAll / 4, (ph == 0 || nW > 0 ? DQ_PER_CTA : DQ1_PER_CTA) * G);
#else
    const int D = nW >= G ? 0 : min(nAll / 4, (ph == 0 ? DQ_PER_CTA : DQ1_PER_CTA) * G);
#endif
#else
    const int D = nW >= G ? 0 : min(nAll / 4, DQ_PER_CTA * G);
#endif
#ifdef LPOOL
    const int nAe_ = n_active - nwe, NMTf_ = ph == 0 ? NMT1 : NMT2;
    const int lp_ = lpool_lp(D, nAe_, NMTf_), lg_ = lpool_lg(D, nAe_, NMTf_);
    S.lp[ph] = lp_;
    S.lg[ph] = lg_;
    const int nA = nAe_ * (NMTf_ - lp_ - lg_);  // static A units (every expert's static part)
    S.dp[ph] = lg_ * nAe_;                       // global pool (every expert's slice)
    S.nA[ph] = nA + S.dp[ph];                    // static list, then the global pool
#else
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;
#endif
#ifdef FIRSTA
    if (ph == 0) S.fa = nW > 0 && b < nA;
#endif
    int nwb = 0;
    for (int r = 0; r * G < nW; r++)
      if (r * G + (SNAKE_FLIP(r, ph) ? G - 1 - b : b) < nW) nwb = r + 1;
    S.nwb[ph] = nwb;
    if (nW == 0) {
      S.a2[ph] = S.a3[ph] = 0;
#ifdef LPOOL
      const int NMT = (ph == 0 ? NMT1 : NMT2) - S.lp[ph] - S.lg[ph];  // static m-tiles per expert
#else
      const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
      const int P = (n_a - nwe + 1) / 2 * NMT;  // the first half of the A experts (they are A experts here)
      if (S.rr) {  // round robin over the A units (expert-major): each CTA takes a share of every expert in turn
        S.a0[ph] = 0;
        S.a1[ph] = (nA - b + G - 1) / G;
#if defined(LPOOL) || defined(NOGRP2)
      } else if (false) {
#elif defined(P1C)
      } else if (n_active - nwe >= 2 && P < nA && ph == 0) {  // P1C: phase 1 split contiguously (no group switch)
#else
      } else if (n_a - nwe >= 2 && P < nA) {
#endif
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
#ifdef CMPCT
#pragma unroll 1
#endif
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
#ifdef CMPCT
#pragma unroll 1
#endif
    for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];
    S.wpos[wi][lane] = base;
  }
  __syncwarp();
#ifdef CMPCT
#pragma unroll 1
#endif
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

#ifdef EDISP4
// EDISP4: the four support warps build the per-expert pair lists (same order as build_pairs7: token order within an
// expert), right after the routing count, while the consumer warps warm their code
__device__ void build_pairs_sup(Sched& S, const Params& p, int wi, int lane) {
  constexpr int NW = 4;
  const int npairs = p.M * TOPK;
  const int seg = ((npairs + NW - 1) / NW + 31) / 32 * 32;
  const int beg = wi * seg, end = min(npairs, beg + seg);
  int off = S.cnt[lane];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, off, d);
    if (lane >= d) off += t;
  }
  off -= S.cnt[lane];
  S.wcnt[wi][lane] = 0;
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[wi][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 5, %0;" ::"n"(NW * 32) : "memory");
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
#endif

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
#if defined(AWMIX) && !defined(DBG_NOW)
  // A and W items interleaved (W items evenly spaced among this CTA's A items): DRAM-bound A units overlap the
  // compute-bound W units of other CTAs instead of every CTA streaming A units first and then all computing W units.
  // AWMIX0: phase 0 only (phase 1 keeps its W2 units last: they wait for their expert's W13 units)
#ifdef AWMIX0
  const int nwk_ = ph == 0 ? S.nwb[ph] : 0;
#else
  const int nwk_ = S.nwb[ph];
#endif
  if (nwk_ > 0 && na > 0) {
#ifdef AWMIXT
    // AWMIXT: the W items are spread over all but the last quarter of this CTA's A items, which (with the dynamic pool)
    // balance the phase's end in small steps
    const int tot = na - na / 4 + nwk_;
#else
    const int tot = na + nwk_;
#endif
    if (k < tot) {
      const int wc = ((k + 1) * nwk_ + tot / 2) / tot, wcp = (k * nwk_ + tot / 2) / tot;  // W items in [0, k] / [0, k)
      k = wc > wcp ? na + wc - 1 : k - wc;  // -> the plain order's index: A items first, then W items
    } else {
      k -= nwk_;  // the reserved tail: A items only
    }
  }
#endif
#ifdef WFIRST
  // W units first: they are long (~23 A units each) and phase 1's W units wait for their expert's W13 units, so
  // starting them early keeps the CTAs that hold them from finishing last
#ifdef DBG_NOW
  constexpr int nwk = 0;  // A-only build: no W items (the W branch below compiles out)
  constexpr bool isw = false;
#else
  const int nwk = S.nwb[ph];
  const bool isw = k < nwk;
#endif
  if (!isw) k -= nwk;
  if (isw) {
    const int kw = k;
#else
#ifdef DBG_NOW
  if (false) {  // A-only build: no W items (this branch compiles out)
#else
  if (k >= na) {
#endif
    const int kw = k - na;
#endif
    const int i = kw * G + (SNAKE_FLIP(kw, ph) ? G - 1 - b : b);
    const int* wb = S.wb[ph];
    const int o = wfind(wb, S.nwe, i);
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o];
    const int U = ph == 0 ? NMT1 / WMT : NMT2 / WMT;
#ifdef WPASSL2
    // an expert's passes interleaved per unit (same m-tile rows, different token columns, on neighbouring CTAs at about
    // the same time): the later passes find the weights in L2 (stages of multi-pass experts load as evict_normal)
    const int r = i - wb[o], rb = r / P, ps = r - rb * P;
#else
    const int r = i - wb[o], ps = r / U, rb = r - ps * U;
#endif
    d.kind = 3 + ph;
    d.e = e;
    d.mt = WMT * rb;
    d.col0 = ps * cnt / P;
    d.ncols = (ps + 1) * cnt / P - d.col0;
    d.nv = S.wnv[o];
    d.boff = S.wqoff[o] + ps * d.nv * 8192;
  } else {
#ifdef DBG_NOW
    const int j = S.rr ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
#else
    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
#endif
#ifdef LPOOL
    const int NMT = (ph == 0 ? NMT1 : NMT2) - S.lp[ph] - S.lg[ph];  // static list: every A expert's static part
#else
    const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
    const int oa = j / NMT;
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
#ifdef LPOOL
  // j < static count: the static list; beyond: the global pool (every expert's last lg m-tiles, expert-major)
  const int NMTf = ph == 0 ? NMT1 : NMT2, lg = S.lg[ph], NMs = NMTf - S.lp[ph] - lg, j0 = S.nA[ph] - S.dp[ph];
  if (j >= j0 && lg > 0) {
    const int q = j - j0, oq = q / lg, e = S.order[S.nwe + oq];
    d.kind = 1 + ph; d.e = e; d.mt = NMTf - lg + (q - oq * lg); d.col0 = 0; d.ncols = S.cnt[e]; d.nv = 0; d.stage = 0;
    d.boff = 0;
    return;
  }
  const int NMT = NMs;
#else
  const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
  const int oa = j / NMT;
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

__device__ void producer(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s, const CUtensorMap* tm1,
                         const CUtensorMap* tm2) {
  int n = 0;
  const uint64_t pol = l2_evict_first();
#ifdef PBST
  int bkey_prev = -1, bst_k = 0;
  if (S.first > 0) {  // thread 0's slots began the first run
    const Desc d0 = descs[S.first - 1];
    bkey_prev = (d0.kind << 24) | (d0.e << 16) | d0.col0;
  }
#endif
#ifdef WGATE
  // no weights before the consumers' warm-up (dry A unit + first token rows): fetched behind in-flight weight bytes,
  // their code and rows wait 2-4 us; the last consumer warp to finish requests thread 0's slots, then opens this gate
  if (S.first) while (!*reinterpret_cast<volatile int*>(&S.gate)) __nanosleep(32);
#endif
#ifdef MOE_SS1
  // slot 0's weights (thread 0, right after the routing) go to DRAM ahead of the other slots' (4 x 132 x 36 KB burst)
  if (S.first) __nanosleep(SS_NS);
#endif
  auto emit = [&](Desc d, int ph) {
#ifdef DBG_NOW
    constexpr bool w = false;  // A-only build: the W-stage path compiles out
#else
    const bool w = d.kind >= 3;
#endif
#ifdef DBG_L2SRC
    const uint8_t* base = (ph == 0 ? p.w1 : p.w2) + (size_t)(d.mt % 32) * ASTG;
#else
    const uint8_t* base = ph == 0 ? p.w1 + ((size_t)d.e * NMT1 + d.mt) * ASTG : p.w2 + ((size_t)d.e * NMT2 + d.mt) * ASTG;
#endif
    const int kg = w ? wkg(d.nv) : 1;
    for (int st = 0; st < (w ? wstages(d.nv) : 1); st++, n++) {
      const int slot = n % NSLOT;
      const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
                     descb = bars_s + (2 * NSLOT + slot) * 8;
      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);
#ifdef PBST
      if (!w) {
        // a new run of A units (expert / token set) with at most NBST token rows: the rows go out now, ahead of this
        // unit's weights, into the staging buffer, so the consumers' B load at the switch reads shared memory instead
        // of waiting behind the SM's in-flight weight bytes. W2 rows only once their expert's W13 units are all done.
        // Never blocks: a staging the consumers have not taken yet means this run is not staged.
        const int keyb = (d.kind << 24) | (d.e << 16) | d.col0;
        if (keyb != bkey_prev) {
          bkey_prev = keyb;
#ifdef PBST_W2
          // phase-1 runs only: phase 0's x rows already come from L1 (~0.3 us), W2 rows never do (~0.95 us)
          if (d.kind == 2 && d.ncols >= 1 && d.ncols <= NBST &&
#else
          if (d.ncols >= 1 && d.ncols <= NBST && !(d.kind == 1 && p.M == 1) &&
#endif
              (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e])) &&
              (bst_k == 0 || mbar_try(bars_s + (BAR_BST + 1) * 8, (bst_k - 1) & 1))) {
            *reinterpret_cast<volatile int*>(&S.bst_k) = bst_k;
            *reinterpret_cast<volatile int*>(&S.bst_n) = n;
            const uint32_t sdst = ring_s - RING_OFF + BST_OFF, fb = bars_s + BAR_BST * 8;
            if (d.kind == 2) asm volatile("fence.proxy.async.global;" ::: "memory");  // rows written by other CTAs
            mbar_expect_tx(fb, d.ncols * HD * 2);
            for (int r = 0; r < d.ncols; r++) {
              const int pair = S.pairs[S.off[d.e] + d.col0 + r];
              const __nv_bfloat16* row = d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + S.coff + (size_t)pair * HD;
              tma_load(sdst + r * HD * 2, row, HD * 2, fb);
            }
            bst_k++;
          }
        }
      } else {
        bkey_prev = -1;  // the consumers reload B at the next A unit after a W unit
      }
#endif
#ifdef DEPTHF
      // descriptor first (the slot is free): the loader sees the unit before the in-flight cap releases its weights,
      // so its L1 touches of the unit's token rows get that much more lead
      d.stage = st;
      descs[slot] = d;
#ifdef CDRY
      mbar_arrive_release(descb);
#else
      mbar_arrive(descb);
#endif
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
#elif defined(DEPTHF_W)
      // only in phases with W units (H200: the cap costs A-only shapes bandwidth, helps W-shape A stages' latency)
      if (!w && S.nW[ph] > 0 && n >= DEPTHF) {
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
#ifdef CDRY
      mbar_arrive_release(descb);
#else
      mbar_arrive(descb);
#endif
#endif
      const uint32_t dst = ring_s + slot * STAGE;
      if (!w) {
        mbar_expect_tx(full, ASTG);
#ifdef TMAP
        // TMAP pieces: in capped A phases the unit's first STAGE / TMAP bytes go out under the depth cap, the rest once
        // stage n-1 has landed: ~36 KB + one piece in flight per SM (TMAP 3: 48 KB, where the H200 already streams at
        // ~99% of its bandwidth with about half the queue latency of 72 KB, per the layer session's probe)
        if (S.nW[ph] == 0 && n >= 1) {
          static_assert(STAGE % (16 * TMAP) == 0, "TMAP pieces");
          constexpr int PB = STAGE / TMAP;
          tma_load_ef(dst, base, PB, full, pol);
          const int m = n - 1;
          mbar_wait_s(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
#pragma unroll
          for (int q = 1; q < TMAP; q++)
            tma_load_ef(dst + q * PB, reinterpret_cast<const unsigned char*>(base) + q * PB, PB, full, pol);
        } else
#endif
#ifdef HALFTMA
        // HALFTMA: in capped A phases the unit goes out in two 18 KB halves, the second once stage n-1 has landed,
        // so ~18-54 KB (not 36-72) are in flight per SM: every dependent load in the GPU-wide DRAM queue (B rows at
        // switches, the handoff, the combine's polls) waits behind fewer weight bytes
        if (S.nW[ph] == 0 && n >= 1) {
          tma_load_ef(dst, base, STAGE / 2, full, pol);
          const int m = n - 1;
          mbar_wait_s(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
          tma_load_ef(dst + STAGE / 2, reinterpret_cast<const unsigned char*>(base) + STAGE / 2, STAGE / 2, full, pol);
        } else
#endif
#if defined(MPL2) && defined(MPASS)
        // MPL2: an expert with more than 8 tokens runs as several column passes over the same weights (MPASS); its
        // units keep evict_normal so the other pass's copy of each unit (another CTA, about the same time) hits L2
        tma_load_ef(dst, base, ASTG, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
        tma_load_ef(dst, base, ASTG, full, pol);
#endif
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
#ifdef WPASSL2
        tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full,
                     S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
        tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
#endif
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
#ifdef LPOOL
    // the local pools (last lp m-tiles) of the A experts this CTA's static range touched, its last expert first (no
    // B reload), then the earlier ones; every A expert is touched by some CTA, so every local pool is drained
    if (S.lp[ph] > 0 && S.a1[ph] > S.a0[ph]) {
      const int NMTf = ph == 0 ? NMT1 : NMT2, lp = S.lp[ph], NMm = NMTf - lp - S.lg[ph];
      const int oa_lo = S.a0[ph] / NMm, oa_hi = (S.a1[ph] - 1) / NMm;
      for (int oa = oa_hi; oa >= oa_lo; oa--) {
        for (;;) {
          const int u = atomicAdd(p.ctrl + S.cbase + C_LP + 32 * ph + oa, 1);
          if (u >= lp) break;
          Desc d;
          const int e = S.order[S.nwe + oa];
          d.kind = 1 + ph; d.e = e; d.mt = NMm + u; d.col0 = 0; d.ncols = S.cnt[e]; d.nv = 0; d.stage = 0; d.boff = 0;
          emit(d, ph);
        }
      }
    }
#endif
    // the phase's dynamic pool: claim DQ_GRAB A units at a time until it is empty
    const int D = S.dp[ph], j0 = S.nA[ph] - D;
#ifdef HTLATE
    if (ph == 0) *reinterpret_cast<volatile int*>(&S.p0end) = 1;  // the helper warms phase 1's first rows now
#endif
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
#elif defined(PC1) || defined(PC01)
    // phase 1's pool, when it holds >= 4 units per CTA: the next claim is in flight while this one's unit is emitted
    // (a phase-1 pool unit usually starts a new run: its W2 rows' L1 touch needs the descriptor earlier than a
    // just-in-time claim, whose reply waits behind this SM's in-flight weights); small pools keep one claim at a time.
    // PC01: phase 0's pool too (its failing last claim otherwise delays the first phase-1 unit by a round trip)
#ifdef PC01
    if (D >= 4 * (int)gridDim.x) {
#else
    if (ph == 1 && D >= 4 * (int)gridDim.x) {
#endif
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
    } else {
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
#elif defined(DQ_SUB)
    // the pool in DQ_SUB contiguous segments (expert-major): a CTA claims from its own segment first, so its
    // consecutive claims are ~G / DQ_SUB units apart (mostly the same expert: fewer B reloads), then from the others
    if (D > 0) {
      const int s0 = (int)blockIdx.x * DQ_SUB / (int)gridDim.x;
      for (int i = 0; i < DQ_SUB; i++) {
        const int sg = (s0 + i) % DQ_SUB, lo = sg * D / DQ_SUB, hi = (sg + 1) * D / DQ_SUB;
        for (;;) {
          const int u = lo + atomicAdd(p.ctrl + S.cbase + C_DQS + 2 * sg + ph, DQ_GRAB);
          if (u >= hi) break;
          for (int q = u; q < min(u + DQ_GRAB, hi); q++) {
            Desc d;
            a_item(S, ph, j0 + q, d);
            emit(d, ph);
          }
        }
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
__device__ __forceinline__ unsigned char* smem_dyn() {
  extern __shared__ __align__(128) unsigned char smem_d[];
  return smem_d;
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

#if defined(CSC) && CSCL
// CSCL (loader warp): once stage n has landed in `slot`, its scale nibbles and exception entries become the 4 KB of
// E5M3 scale bytes ([granule][lane][4 B]) the A loop reads, in place; then every lane arrives on the slot's expanded
// barrier. All compressed bytes are read into registers before the first store (the expanded area overlaps them).
// Loader lane L takes consumer warp w = L / 4, lanes c0 = 8 (L % 4) .. c0 + 7: one 64-B load of their nibble words,
// two 16-B stores per granule of w.
__device__ __forceinline__ void csc_expand(uint32_t bars_s, int slot, int n, int lane) {
  mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
  unsigned char* st = smem_dyn() + RING_OFF + slot * STAGE + 32768;
  const uint4* src = reinterpret_cast<const uint4*>(st + lane * 64);
  const uint4 q0 = src[0], q1 = src[1], q2 = src[2], q3 = src[3];  // consumer lanes c0 .. c0 + 7: (A, B) words each
  const uint2 ex = *reinterpret_cast<const uint2*>(st + 2048 + lane * 8);  // entries 4 lane - 8 .. (header: lanes 0-1)
  const int cnt = __shfl_sync(0xffffffffu, (int)(ex.x & 0xFFFFu), 0);
  __syncwarp();
  const uint32_t A[8] = {q0.x, q0.z, q1.x, q1.z, q2.x, q2.z, q3.x, q3.z};
  const uint32_t B[8] = {q0.y, q0.w, q1.y, q1.w, q2.y, q2.w, q3.y, q3.w};
  const int w = lane >> 2, c0 = (lane & 3) * 8;
  uint4* dst = reinterpret_cast<uint4*>(st);
  auto lo = [](uint32_t v) { return (v & 0x0F0F0F0Fu) | 0xE0E0E0E0u; };
  auto hi = [](uint32_t v) { return ((v >> 4) & 0x0F0F0F0Fu) | 0xE0E0E0E0u; };
  // granule 4 w + g' row: words [(4 w + g') * 32 + c0 .. + 7] = two uint4
  dst[((4 * w + 0) * 32 + c0) / 4] = make_uint4(lo(A[0]), lo(A[1]), lo(A[2]), lo(A[3]));
  dst[((4 * w + 0) * 32 + c0) / 4 + 1] = make_uint4(lo(A[4]), lo(A[5]), lo(A[6]), lo(A[7]));
  dst[((4 * w + 1) * 32 + c0) / 4] = make_uint4(hi(A[0]), hi(A[1]), hi(A[2]), hi(A[3]));
  dst[((4 * w + 1) * 32 + c0) / 4 + 1] = make_uint4(hi(A[4]), hi(A[5]), hi(A[6]), hi(A[7]));
  dst[((4 * w + 2) * 32 + c0) / 4] = make_uint4(lo(B[0]), lo(B[1]), lo(B[2]), lo(B[3]));
  dst[((4 * w + 2) * 32 + c0) / 4 + 1] = make_uint4(lo(B[4]), lo(B[5]), lo(B[6]), lo(B[7]));
  dst[((4 * w + 3) * 32 + c0) / 4] = make_uint4(hi(B[0]), hi(B[1]), hi(B[2]), hi(B[3]));
  dst[((4 * w + 3) * 32 + c0) / 4 + 1] = make_uint4(hi(B[4]), hi(B[5]), hi(B[6]), hi(B[7]));
  __syncwarp();
  if (lane >= 2) {
    const uint32_t e4[4] = {ex.x & 0xFFFFu, ex.x >> 16, ex.y & 0xFFFFu, ex.y >> 16};
    unsigned char old[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) old[k] = (4 * lane - 8 + k < cnt) ? st[e4[k] & 4095u] : 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (4 * lane - 8 + k < cnt) st[e4[k] & 4095u] = (unsigned char)(0xC0u + ((e4[k] >> 12) << 3) + (old[k] & 7u));
  }
  __syncwarp();
  mbar_arrive(bars_s + (3 * NSLOT + slot) * 8);  // (every lane: its own stores released)
}
#endif

__device__ void loader(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  bool xready = false;
  int key_prev = -1;
#ifdef DBG_B
  int dbg_r2 = 0, dbg_t2 = 0;
#endif
#if defined(BSTAGE) && !defined(PBST) && !defined(STG2)
  int bkey_prev = -1, bst_k = 0;
#endif
  for (int n = 0;; n++) {
    const int slot = n % NSLOT;
    mbar_wait_s(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // the producer's descriptor (slot is free)
    const Desc d = descs[slot];
    if (d.kind == 0) {
#if !(defined(CSC) && CSCL)
      mbar_arrive_lane0(bars_s + slot * 8, lane);
#endif
#if defined(CSC) && CSCL
      mbar_arrive(bars_s + (3 * NSLOT + slot) * 8);  // (every lane)
#endif
#ifdef DBG_B
      if (lane == 0) { TRACEV(120, dbg_r2); TRACEV(121, dbg_t2); }
#endif
      break;
    }
#ifdef DBG_NOW
    {  // A-only build: every stage is an A stage (the W token-tile path below compiles out)
#else
    if (d.kind < 3) {  // A stage: the full barrier still takes this warp's arrival (2 per phase)
#endif
#if defined(BSTAGE) && !defined(PBST) && !defined(STG2)
      {
        // a new run of A units (expert / token set) with at most NBST token rows: bulk-copy the rows into the staging
        // buffer now, slots ahead of the consumers' B load (which otherwise waits behind the SM's in-flight weights).
        // Never blocks: a staging the consumers have not taken yet means this run is not staged.
        const int keyb = (d.kind << 24) | (d.e << 16) | d.col0;
        if (keyb != bkey_prev) {
          bkey_prev = keyb;
          if (lane == 0 && d.ncols >= 1 && d.ncols <= NBST && !(d.kind == 1 && p.M == 1) &&
              (bst_k == 0 || mbar_try(bars_s + (BAR_BST + 1) * 8, (bst_k - 1) & 1))) {
            *reinterpret_cast<volatile int*>(&S.bst_k) = bst_k;
            *reinterpret_cast<volatile int*>(&S.bst_n) = n;
            const uint32_t dst = smem_u32(smem_dyn() + BST_OFF), fb = bars_s + BAR_BST * 8;
            mbar_expect_tx(fb, d.ncols * HD * 2);
            for (int r = 0; r < d.ncols; r++) {
              const int pair = S.pairs[S.off[d.e] + d.col0 + r];
              const __nv_bfloat16* row = d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + S.coff + (size_t)pair * HD;
              tma_load(dst + r * HD * 2, row, HD * 2, fb);
            }
            bst_k++;
            __threadfence_block();  // the staging record before this warp's full-barrier arrival (consumers read it after)
          }
          __syncwarp();
        }
      }
#endif
#if !(defined(CSC) && CSCL)
#ifdef EARLYARR
      if (n >= S.first)  // thread 0 made both arrivals of the slots it requested right after the routing
#endif
      mbar_arrive_lane0(bars_s + slot * 8, lane);
#endif
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows for the consumer warps (8 x 512-wide slices)
        key_prev = key;
#ifdef DBG_B
        if (lane == 0 && d.kind == 2) {
          dbg_r2++;
          if (d.ncols <= LT_MAXR && *reinterpret_cast<volatile int*>(&S.ready1[d.e])) dbg_t2++;
        }
#endif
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
#ifdef LTOUCHNC
        // (W2 rows too before their count is seen: stale lines only cost the consumer a sentinel retry through L2)
        if (d.ncols <= LT_MAXR) {
#elif defined(LT_SKIPN)
        // not the first LT_SKIPN descriptors: at start-up the touch traffic queues ahead of / beside slot 0's weights
        if (n >= LT_SKIPN && d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#else
        if (d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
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
#if defined(CSC) && CSCL
      csc_expand(bars_s, slot, n, lane);
#endif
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

#if defined(WNB) && defined(DBG_NOW)
#undef WNB  // A-only builds: no W stages
#endif
#ifdef WNB
#if defined(DBG_NOW) || defined(WPIPE) || defined(MOE_ROT) || defined(MOE_PD) || defined(WKG2) || defined(BSTAGE) || defined(DBG_B) || defined(DBG_NOB)
#error "WNB: full build with the default W stage loop only"
#endif
#ifdef WNB2
// WNB2: one barrier per warpgroup and slot (8 + 2 slot + wg: 4 consumer warps + the loader), so the two consumer
// warpgroups stay as independent as with per-warp mbarrier waits
constexpr int BAR_WS = 8;
static_assert(BAR_WS + 2 * NSLOT <= 16, "named barriers");
#else
constexpr int BAR_WS = 8;  // named barriers 8 .. 8 + NSLOT - 1: W stage of ring slot s landed (loader -> 8 consumer warps)
#endif
// WNB loader: also releases the consumer warps into each W stage through named barrier BAR_WS + slot once the stage's
// weights and token tile have landed, so the consumers' W stage loop has no mbarrier spin (whose divergent retry loop
// costs a convergence barrier, a YIELD and per-thread slot arithmetic every stage). One event loop: signal the oldest
// landed W stage, else take the next descriptor. A W unit's readiness (packing / its expert's W13 units) is polled, not
// waited for: the consumers may need earlier W stages signalled to finish the W13 units it depends on.
__device__ void loader_wnb(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  bool xready = false;
  int key_prev = -1;
  unsigned wbits = 0;  // bit s: ring slot s holds a W stage not yet signalled
  int k = 0;           // next stage (ring index) to signal
  bool have = false;   // descriptor n read, not yet processed
  Desc d;
  for (int n = 0;;) {
    if (k < n) {
      const int sk = k % NSLOT;
      if (!((wbits >> sk) & 1u)) {
        k++;
        continue;
      }
      if (mbar_try(bars_s + sk * 8, (k / NSLOT) & 1)) {
        wbits &= ~(1u << sk);
#ifdef WNB2
        asm volatile("bar.arrive %0, %1;" ::"r"(BAR_WS + 2 * sk), "n"((NCW / 2 + 1) * 32) : "memory");
        asm volatile("bar.arrive %0, %1;" ::"r"(BAR_WS + 2 * sk + 1), "n"((NCW / 2 + 1) * 32) : "memory");
#else
        asm volatile("bar.arrive %0, %1;" ::"r"(BAR_WS + sk), "n"((NCW + 1) * 32) : "memory");
#endif
        k++;
        continue;
      }
    }
    const int slot = n % NSLOT;
    if (!have) {
      if (!mbar_try(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1)) {  // the producer's descriptor
        __nanosleep(k < n ? 32 : 64);
        continue;
      }
      d = descs[slot];
      have = true;
    }
    if (d.kind == 0) {
      if (k < n) {  // every W stage signalled first
        __nanosleep(32);
        continue;
      }
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      break;
    }
    if (d.kind < 3) {  // A stage: the full barrier still takes this warp's arrival (2 per phase)
#if !(defined(CSC) && CSCL)
#ifdef EARLYARR
      if (n >= S.first)  // thread 0 made both arrivals of the slots it requested right after the routing
#endif
      mbar_arrive_lane0(bars_s + slot * 8, lane);
#endif
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows for the consumer warps (8 x 512-wide slices)
        key_prev = key;
#ifdef DBG_B
        if (lane == 0 && d.kind == 2) {
          dbg_r2++;
          if (d.ncols <= LT_MAXR && *reinterpret_cast<volatile int*>(&S.ready1[d.e])) dbg_t2++;
        }
#endif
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
#ifdef LTOUCHNC
        // (W2 rows too before their count is seen: stale lines only cost the consumer a sentinel retry through L2)
        if (d.ncols <= LT_MAXR) {
#elif defined(LT_SKIPN)
        // not the first LT_SKIPN descriptors: at start-up the touch traffic queues ahead of / beside slot 0's weights
        if (n >= LT_SKIPN && d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#else
        if (d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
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
      n++;
      have = false;
      continue;
    }
    if (d.stage == 0 && (d.kind != 3 || !xready)) {
      // ready: all packing done (W13) or the expert's W13 units complete (W2); polled (acquire), then ordered for the
      // async proxy
      const bool w13 = d.kind == 3;
      const int* ctr = w13 ? p.ctrl + S.cbase + C_XPREP : p.ctrl + S.cbase + C_CNT1 + d.e;
      const int target = w13 ? (int)gridDim.x * XPREP_PER_CTA : NMT1 * S.nche[d.e];
      int ok = 0;
      if (lane == 0) ok = ld_acquire(ctr) >= target;
      ok = __shfl_sync(0xffffffffu, ok, 0);
      if (!ok) {
        __nanosleep(64);
        continue;
      }
      if (lane == 0) fence_proxy_async_global();
      if (w13 && !xready && lane == 0) TRACE(119);  // all CTAs' packing seen (first W13 token tile can go)
      if (w13) xready = true;
    }
    if (lane == 0) {
      const uint32_t bytes = d.nv * 256 * wkg(d.nv);
      mbar_expect_tx(bars_s + slot * 8, bytes);
      tma_load(ring_s + slot * STAGE + wst(d.nv), (d.kind == 3 ? p.xp : p.ip) + d.boff + (size_t)d.stage * bytes,
               bytes, bars_s + slot * 8);
    }
    __syncwarp();
    wbits |= 1u << slot;
    n++;
    have = false;
  }
}
#endif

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
#ifdef DBG_NOW
  if (false) {
#else
  if (S.nwe > 0) {  // pack this CTA's share of the W13 token tiles off the consumers' path (they start A units)
#endif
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
#ifdef LPOOL
    if (S.a1[1] > S.a0[1]) te0 = S.order[S.nwe + S.a0[1] / (NMT2 - S.lp[1] - S.lg[1])];
#else
    if (S.a1[1] > S.a0[1]) te0 = AORD(S, S.a0[1] / NMT2);
    if (S.a3[1] > S.a2[1]) te1 = AORD(S, S.a2[1] / NMT2);
#endif
  }
#ifdef STG2
  // The two W2 runs of this CTA's static phase-1 range whose token rows always came from L2 behind the SM's in-flight
  // weights (~1 us each, inter rows never stay in L1): its first run (group 1, complete since mid phase 0) and its
  // group-2 run. Each is bulk-copied into the staging buffer as soon as its expert's W13 count is complete and the
  // consumers have not reached it yet (stage 1 also waits until the consumers released stage 0).
  const uint32_t bars_s_h = smem_u32(smem_dyn() + BAR_OFF);
  int sgA = -1, sgB = -1, stg_n = 0;  // experts; stagings issued so far
#ifndef STG2_NS
#define STG2_NS 3000
#endif
  // the W13 counts are relaxed atomics after the epilogue's stores: copy a run only STG2_NS after its count completed
  // (the copy would otherwise catch rows still in flight: sentinels -> the consumer's reload)
  unsigned long long tA = 0, tB = 0;
  bool stg_done = true;
  if (S.nW[1] == 0 && ld_acquire_cta_c(&S.rready[1])) {
    if (S.a1[1] > S.a0[1]) sgA = S.order[S.nwe + S.a0[1] / NMT2];
    if (S.a3[1] > S.a2[1]) sgB = S.order[S.nwe + S.a2[1] / NMT2];
    if (sgA >= 0 && (S.cnt[sgA] > NBST || S.cnt[sgA] < 1)) sgA = -1;
    if (sgB >= 0 && (S.cnt[sgB] > NBST || S.cnt[sgB] < 1)) sgB = -1;
    stg_done = sgA < 0 && sgB < 0;
  }
  auto stage_run = [&](int e, int k) {  // lane 0
    const int nc = S.cnt[e], base = S.off[e];
    const uint32_t sdst = smem_u32(smem_dyn() + BST_OFF), fb = bars_s_h + BAR_BST * 8;
    asm volatile("fence.proxy.async.global;" ::: "memory");  // rows written by other CTAs' reducers
    mbar_expect_tx(fb, nc * HD * 2);
    for (int r = 0; r < nc; r++) tma_load(sdst + r * HD * 2, p.inter + S.coff + (size_t)S.pairs[base + r] * HD, HD * 2, fb);
    *reinterpret_cast<volatile int*>(&S.bst_tag) = (int)(((unsigned)k << 31) | (2u << 24) | ((unsigned)e << 16));
  };
#endif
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
#ifdef DBG_NOCLR
          if (sv.x == 0x12345u) zr[k] = sv;  // (timing experiment: no restore; later calls see stale rows)
#elif defined(CLRNA)
          // L1::no_allocate: the restore's 16 KB per pair must not displace the consumers' warmed B rows
          asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(zr + k), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w) : "memory");
#ifndef W2READY
          if (aexp) asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ir + k), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w) : "memory");
#endif
#else
          zr[k] = sv;
#ifndef W2READY
          if (aexp) ir[k] = sv;
#endif
#endif
        }
        if (todo == 0) {
          pc += 32 * gridDim.x;
          clr_done = pc >= np2;
        }
      }
    }
    if (!done1 && ld_relaxed(p.ctrl + S.cbase + C_CNT1 + lane) >= t1) {
#ifdef W2READY
      // the count's writers fenced their inter-row stores before adding: fence here (acquire), then publish with
      // release, so a consumer that acquires the flag reads complete rows with plain loads (no sentinel scan)
      __threadfence();
      st_release_cta(&S.ready1[lane], 1);
#else
      *reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
#endif
      done1 = true;
    }
#ifdef HTOUCH
#ifdef STG2
    if (!stg_done) {
      const int ck = *reinterpret_cast<volatile int*>(&S.cons_key);
      const int keyB = sgB >= 0 ? (int)((2u << 24) | ((unsigned)sgB << 16)) : -2;
      if (sgA >= 0 && stg_n == 0) {
        if (ck != -1) {
          sgA = -1;  // the consumers are in phase 1 already: too late for the first run
        } else if (__shfl_sync(FULL, done1, sgA)) {
          if (tA == 0) tA = gtime() + STG2_NS;
          if (gtime() >= tA) {
            if (lane == 0) stage_run(sgA, 0);
            stg_n = 1;
            sgA = -1;
          }
        }
      } else if (sgB >= 0) {
        if (ck == keyB) {
          sgB = -1;  // the consumers reached the group-2 run: too late
        } else if (__shfl_sync(FULL, done1, sgB) && (stg_n == 0 || mbar_try(bars_s_h + (BAR_BST + 1) * 8, 0))) {
          if (tB == 0) tB = gtime() + STG2_NS;
          if (gtime() >= tB) {
            if (lane == 0) stage_run(sgB, stg_n);
            stg_n++;
            sgB = -1;
          }
        }
      }
      stg_done = sgA < 0 && sgB < 0;
      __syncwarp();
    }
#endif
#ifdef HTLATE
    // not before the end of phase 0: rows warmed mid-phase 0 are long evicted when the handoff comes
    if (te0 >= 0 && __shfl_sync(FULL, done1, te0) && *reinterpret_cast<volatile int*>(&S.p0end)) { touch(te0); te0 = -1; }
#else
    if (te0 >= 0 && __shfl_sync(FULL, done1, te0)) { touch(te0); te0 = -1; }
#endif
    if (te1 >= 0 && __shfl_sync(FULL, done1, te1)) { touch(te1); te1 = -1; }
#endif
#ifdef STG2
    if (__all_sync(FULL, done1) && clr_done && stg_done) break;
#else
    if (__all_sync(FULL, done1) && clr_done) break;
#endif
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
  const int kbase = warp * KPW + 16 * c;
#ifdef ALLT
  if (d.kind == 1 && p.M <= 8) {  // columns = tokens 0..M-1
    const bool v = g < p.M;
    if (p.M <= XS_M) {
      const uint4* xs = reinterpret_cast<const uint4*>(smem_dyn() + XS_OFF) + ((size_t)(v ? g : 0) * HD + kbase) / 8;
#pragma unroll
      for (int j = 0; j < JPW; j++) {
        bq[j][0] = v ? xs[j * 8] : make_uint4(0, 0, 0, 0);
        bq[j][1] = v ? xs[j * 8 + 1] : make_uint4(0, 0, 0, 0);
      }
    } else {
      const __nv_bfloat16* src = p.x + (size_t)(v ? g : 0) * HD + kbase;
#pragma unroll
      for (int j = 0; j < JPW; j++) {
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
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
  } else {
    const __nv_bfloat16* src = p.inter + S.coff + (size_t)pair * HD + kbase;
#ifdef W2READY
    // the expert's W13 rows are complete once the helper's flag is set (acquire): load them without a sentinel scan
    if (!ld_acquire_cta_c(&S.ready1[d.e])) {
      int ns = 32;
      while (!ld_acquire_cta_c(&S.ready1[d.e])) {
        __nanosleep(ns);
        ns = min(ns * 2, 256);
      }
    }
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
    return;
#endif
#ifdef DBG_B5
    const unsigned long long b5t0 = gtime();
#endif
    // the expert's W13 count, polled in L2 by one lane (the helper's flag adds a poll period and a hop)
#ifdef NOCNT
    // (not polled: the rows' sentinels tell complete rows from unwritten ones, and at the handoff the count is
    // almost always complete already, so the poll was one more round trip behind the in-flight weights)
    if (false) {
#else
    if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) {
#endif
#ifdef DBG_B
      if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4]++;
#endif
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
#ifdef DBG_B5
    const unsigned long long b5t1 = gtime();
#endif
#ifdef MOE_FR
    int tries = 0;
#endif
#ifdef DBG_B2
    // probe: latency of one 16-B load of this warp's first W2 row slice (L1 hit ~ 300 cycles, L2 ~ 1000+)
    if (warp == 0 && valid) {
      const long long c0 = clock64();
      uint32_t t0_, t1_, t2_, t3_, tdep;
      asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(t0_), "=r"(t1_), "=r"(t2_), "=r"(t3_) : "l"(src));
      asm volatile("add.u32 %0, %1, %2;" : "=r"(tdep) : "r"(t0_), "r"(t3_));  // waits for the load
      const long long c1 = clock64();
      if (lane == 0 && (tdep | 1u) != 0u) {
        g_dbgb[blockIdx.x * 4 + 2] += (int)min(c1 - c0, 200000ll);
        g_dbgb[blockIdx.x * 4 + 3] += 1;
      }
    }
#endif
    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < JPW; j++) {
#ifdef MOE_FR
        if (false) {
#else
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
#endif
#ifdef W2NC
          // the non-coherent path (as phase 0's x rows): it hits the lines the loader warmed with cp.async.ca, which
          // ld.global.ca does not; a line cached before its row was complete shows sentinels -> the .cg retry below
          bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
#else
          bq[j][0] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
#endif
        } else {
          bq[j][0] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        }
        stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
      }
      if (!__any_sync(FULL, stale)) break;
#ifdef DBG_B
      if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4 + 1]++;
#endif
#ifdef MOE_FR
      if (++tries > 4) __nanosleep(32);  // re-read from L2 right away a few times before backing off
#else
      __nanosleep(ns);
      ns = min(ns * 2, 512);
#endif
    }
#ifdef DBG_B5
    if (warp == 0 && lane == 0) {
      const unsigned long long b5t2 = gtime();
      g_dbgb[blockIdx.x * 4 + 2] += (int)((b5t1 - b5t0) >> 4);
      g_dbgb[blockIdx.x * 4 + 3] += (int)((b5t2 - b5t1) >> 4);
      g_dbgb[blockIdx.x * 4 + 1] += 1;
    }
#endif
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
#ifdef APROBE
// APROBE: non-blocking test of two mbarrier phases (the next slot's full barrier, this unit's partial buffer's empty
// barrier) issued after the unit's last shared load, so their latency hides behind the unit's last decode + mma work
// instead of stalling every consumer warp at the unit boundary (a completed try_wait still costs ~100+ cycles)
__device__ __forceinline__ uint32_t mbar_probe2(uint32_t bar0, uint32_t par0, uint32_t bar1, uint32_t par1) {
  uint32_t ok;
  asm volatile(
      "{\n"
      ".reg .pred p0, p1;\n"
      ".reg .b32 r0, r1;\n"
      "mbarrier.test_wait.parity.shared::cta.b64 p0, [%1], %2;\n"
      "mbarrier.test_wait.parity.shared::cta.b64 p1, [%3], %4;\n"
      "selp.u32 r0, 1, 0, p0;\n"
      "selp.u32 r1, 2, 0, p1;\n"
      "or.b32 %0, r0, r1;\n"
      "}\n"
      : "=r"(ok)
      : "r"(bar0), "r"(par0), "r"(bar1), "r"(par1)
      : "memory");
  return ok;
}
#endif
template <bool PROBE = false>
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                          float (&acc)[4], uint32_t pb0 = 0, uint32_t pp0 = 0, uint32_t pb1 = 0,
                                          uint32_t pp1 = 0, uint32_t* pok = nullptr) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef ACC4
  float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};  // ACC4: one accumulator chain per k-step
#endif
#ifdef PACKSC
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16)
#endif
#ifdef ROLLG
  // ROLLG: the granule loop rolled (one granule's decode + 8 mma in the body): a 4x smaller A loop for the SM's
  // instruction caches, which it shares with the support warps' code (the H200 is first-order code-size sensitive)
  constexpr int ROLLG_N = ROLLG;
#pragma unroll ROLLG_N
#else
#pragma unroll
#endif
  for (int G = 0; G < GPW; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
#ifdef APROBE
      if constexpr (PROBE) {
        if (G == GPW - 1 && jj == 1) *pok = mbar_probe2(pb0, pp0, pb1, pp1);
      }
#endif
#ifdef PACKSC
      const uint32_t Sp = scale2p(sw, jj * 2, k16);
#else
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#endif
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
#ifdef PACKSC
        dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif
        const uint4& b = bq[j][s >> 1];
#ifdef ACC4
        mma16816(s == 0 ? acc : s == 1 ? acc2 : s == 2 ? acc3 : acc4, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
#else
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
#endif
      }
    }
  }
#ifdef ACC4
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += (acc2[k] + acc3[k]) + acc4[k];
#else
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
#endif
}

#ifdef CSC
// CSC: codes contiguous per granule (1 KB), this lane's scale word of granule G = sel4(csv, G)
__device__ __forceinline__ void stage_mma_c(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                            float (&acc)[4], const uint4 csv) {
  const unsigned char* piece = st_smem + warp * GPW * 1024;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef ACC4
  float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};  // ACC4: one accumulator chain per k-step
#endif
#ifdef PACKSC
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16)
#endif
#ifdef ROLLG
  // ROLLG: the granule loop rolled (one granule's decode + 8 mma in the body): a 4x smaller A loop for the SM's
  // instruction caches, which it shares with the support warps' code (the H200 is first-order code-size sensitive)
  constexpr int ROLLG_N = ROLLG;
#pragma unroll ROLLG_N
#else
#pragma unroll
#endif
  for (int G = 0; G < GPW; G++) {
    const unsigned char* gr = piece + G * 1024;
#if CSCL
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(st_smem + 32768 + (warp * GPW + G) * 128 + lane * 4);
#else
    const uint32_t sw = sel4(csv, G);
#endif
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
#ifdef PACKSC
      const uint32_t Sp = scale2p(sw, jj * 2, k16);
#else
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#endif
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
#ifdef PACKSC
        dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif
        const uint4& b = bq[j][s >> 1];
#ifdef ACC4
        mma16816(s == 0 ? acc : s == 1 ? acc2 : s == 2 ? acc3 : acc4, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
#else
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
#endif
      }
    }
  }
#ifdef ACC4
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += (acc2[k] + acc3[k]) + acc4[k];
#else
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
#endif
}

#endif

#ifdef CSC
__device__ __forceinline__ uint4 csc_scales(const unsigned char* st_smem, unsigned char* scr, int warp, int lane) {
  const unsigned char* cz = st_smem + 32768;
  const uint2 nb = *reinterpret_cast<const uint2*>(cz + (warp * 32 + lane) * 8);
  uint4 sv;
  sv.x = (nb.x & 0x0F0F0F0Fu) | 0xE0E0E0E0u;
  sv.y = ((nb.x >> 4) & 0x0F0F0F0Fu) | 0xE0E0E0E0u;
  sv.z = (nb.y & 0x0F0F0F0Fu) | 0xE0E0E0E0u;
  sv.w = ((nb.y >> 4) & 0x0F0F0F0Fu) | 0xE0E0E0E0u;
  const int e0 = cz[2048 + warp], e1 = cz[2049 + warp];
  if (e1 > e0) {  // (almost every unit) bytes outside the nibble window: through the warp's scratch
    *reinterpret_cast<uint4*>(scr + lane * 16) = sv;
    __syncwarp();
    const unsigned short* ent = reinterpret_cast<const unsigned short*>(cz + 2048 + 16);
    for (int i = e0 + lane; i < e1; i += 32) {
      const uint32_t en = ent[i];
      scr[en & 511u] = (unsigned char)(0xC0u + (en >> 9));
    }
    __syncwarp();
    sv = *reinterpret_cast<const uint4*>(scr + lane * 16);
    __syncwarp();  // the scratch is rewritten by this warp's next unit
  }
  return sv;
}
#endif

#ifdef AEARLY
// AEARLY: the warp's whole slice of the A unit (GPW granules: 2 code words of 16 B + 1 scale word per granule and lane)
// goes to registers first, then the warp arrives on the slot's empty barrier: the producer refills the slot while the
// warp still decodes (about 4 slots of weights in flight instead of 3, no extra shared memory)
__device__ __forceinline__ void stage_mma_early(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                                float (&acc)[4], uint32_t empty_bar) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  uint4 q[GPW][2];
  uint32_t sw[GPW];
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* gr = piece + G * GRAN;
    sw[G] = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
    q[G][0] = *reinterpret_cast<const uint4*>(gr + lane * 16);
    q[G][1] = *reinterpret_cast<const uint4*>(gr + 512 + lane * 16);
  }
  mbar_arrive_lane0(empty_bar, lane);  // shared loads are performed in order before this arrival (same warp, LSU order)
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < GPW; G++) {
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint32_t Sg = scale2(sw[G], jj * 2), Sh = scale2(sw[G], jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q[G][jj], s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}
#endif

__device__ __forceinline__ void st_na_b16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L1::no_allocate.b16 [%0], %1;" ::"l"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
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
#ifdef INA
    // L1::no_allocate: this SM's 2-byte pieces of the inter rows must not leave partially valid lines in its L1 (the
    // phase-1 B loads of the same rows then missed L1 every time, even right after a load, and waited behind the
    // SM's in-flight weights)
    st_na_b16(inter + (size_t)pa * HD + f, to_bf16(ga / (1.f + __expf(-ga)) * ua));
    st_na_b16(inter + (size_t)pb * HD + f, to_bf16(gb / (1.f + __expf(-gb)) * ub));
#else
    inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
    inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
#endif
  } else {
    const float gsc = S.gs2[d.e];
    const int f0 = 16 * d.mt + g, f1 = f0 + 8;
    const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;
    __nv_bfloat16* zbuf = p.zbuf + S.coff;
#ifdef ZNA
    st_na_b16(zbuf + (size_t)pa * HD + f0, to_bf16(v[0] * w0));
    st_na_b16(zbuf + (size_t)pa * HD + f1, to_bf16(v[2] * w1));
    st_na_b16(zbuf + (size_t)pb * HD + f0, to_bf16(v[1] * w0));
    st_na_b16(zbuf + (size_t)pb * HD + f1, to_bf16(v[3] * w1));
#else
    zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
    zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
    zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
    zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
#endif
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

#ifdef WCE
// WCE: compact W epilogues. The unrolled epilogues were ~9 KB of code per token variant (epilogue_w 24 KB +
// epilogue_w13s 13 KB of the 192 KB kernel), and a CTA's first unit of each variant fetched them cold behind the
// in-flight weights (4-10 us on the H100). Here a rolled loop takes two accumulator quads per iteration, then shifts
// the (register) array down by 8 with static indices: < 1 KB per variant, a few extra moves.
template <int NV>
__device__ __forceinline__ void epilogue_w13c(const Sched& S, const Desc& d, float (&acc)[NV / 2], int mtl,
                                              unsigned char* T, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = S.gs1[d.e];
  const int k = 8 * mtl + g;  // feature within the stage (mtl: m-tile within the unit)
  const int ks = 4 * (k >> 6) + (k >> 2 & 3);
  unsigned char* ptr = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2 + ks * (NV / 8) * 256 + 2 * c * 16;
#pragma unroll 1
  for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float ga = acc[4 * q + h] * gsc, ua = acc[4 * q + 2 + h] * gsc;
        *reinterpret_cast<__nv_bfloat16*>(ptr + (j + q) * 256 + h * 16) = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
      }
    }
#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++) acc[i] = acc[i + 8];
  }
}
template <int NV>
__device__ __forceinline__ void epilogue_wc(const Params& p, const Sched& S, const Desc& d, float (&acc)[NV / 2], int mt,
                                            int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const float gsc = S.gs2[d.e];
  const int f = 16 * mt + g;
  const float w0 = S.postw[f] * gsc, w1 = S.postw[f + 8] * gsc;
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
        zb[row] = to_bf16(acc[4 * q + h] * w0);
        zb[row + 8] = to_bf16(acc[4 * q + 2 + h] * w1);
      }
    }
#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++) acc[i] = acc[i + 8];
  }
}
#endif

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
#if defined(MOE_TRACE) && defined(MOE_WT)
  if (warp == 0 && lane == 0 && !S.wtr) TRACEV(92, NV);  // the traced (first) W unit's token variant
#endif
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
#ifdef MOE_PD
  auto stage = [&](int st) {
    const int n = n0 + st, slot = n % NSLOT;
#ifdef MOE_TRACE
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(70 + 2 * st);  // stage: start waiting
#endif
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(71 + 2 * st);  // stage: data ready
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
#ifdef WGS
    constexpr int GS = WGS;  // (experiment: k-steps per commit group for every N)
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
#if defined(WP16) && defined(WMMA16)
  if constexpr (NV == 16) {
    // WP16: pipelined 16-token stage loop (mma.sync). All of a stage's scales are extracted at its start; once its
    // first-half codes are decoded, the next stage's full-barrier wait and its scale / first-half code loads go out,
    // its second-half codes after this stage's last decode: no stage starts with a barrier wait and dependent loads.
    int slot = n0 % NSLOT;
    mbar_wait(bars_s + slot * 8, (n0 / NSLOT) & 1);
#if defined(MOE_TRACE) && defined(MOE_WU)
    if (warp == 0 && lane == 0 && S.wun < 8) { TRACE(10 + 5 * S.wun + 1); TRACEV(93 + 2 * S.wun, clock64()); }  // W unit: stage-0 data
#endif
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n0 == 0) TRACE(2);
#endif
    uint32_t sa = *reinterpret_cast<const uint32_t*>(ring + slot * STAGE + m0 * GRAN + 1024 + lane * 4);
    uint32_t sb = *reinterpret_cast<const uint32_t*>(ring + slot * STAGE + m1 * GRAN + 1024 + lane * 4);
    uint4 qa0 = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m0 * GRAN + lane * 16);
    uint4 qb0 = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m1 * GRAN + lane * 16);
    uint4 qa1 = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m0 * GRAN + 512 + lane * 16);
    uint4 qb1 = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m1 * GRAN + 512 + lane * 16);
#pragma unroll 1
    for (int st = 0; st < NST; st++) {
      const int n = n0 + st, slot_n = (n + 1) % NSLOT;
      const bool more = st + 1 < NST;
      const uint32_t tb = ring_s + slot * STAGE + wst(NV) + (lane >> 4) * 256 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
      const uint32_t Sga0 = scale2(sa, 0), Sha0 = scale2(sa, 1), Sgb0 = scale2(sb, 0), Shb0 = scale2(sb, 1);
      const uint32_t Sga1 = scale2(sa, 2), Sha1 = scale2(sa, 3), Sgb1 = scale2(sb, 2), Shb1 = scale2(sb, 3);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t A[8], b0, b1, b2, b3;
        ldsm_x4w(tb + s * (NV / 8) * 256, b0, b1, b2, b3);
        dequant(sel4(qa0, s), Sga0, Sha0, A[0], A[1], A[2], A[3]);
        dequant(sel4(qb0, s), Sgb0, Shb0, A[4], A[5], A[6], A[7]);
        mma16816(acc0, A[0], A[1], A[2], A[3], b0, b1);
        mma16816(acc0 + 4, A[0], A[1], A[2], A[3], b2, b3);
        mma16816(acc1, A[4], A[5], A[6], A[7], b0, b1);
        mma16816(acc1 + 4, A[4], A[5], A[6], A[7], b2, b3);
      }
      if (more) {  // the next stage: its barrier, scales and first-half codes (this stage's are consumed)
        mbar_wait(bars_s + slot_n * 8, ((n + 1) / NSLOT) & 1);
        sa = *reinterpret_cast<const uint32_t*>(ring + slot_n * STAGE + m0 * GRAN + 1024 + lane * 4);
        sb = *reinterpret_cast<const uint32_t*>(ring + slot_n * STAGE + m1 * GRAN + 1024 + lane * 4);
        qa0 = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m0 * GRAN + lane * 16);
        qb0 = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m1 * GRAN + lane * 16);
      }
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t A[8], b0, b1, b2, b3;
        ldsm_x4w(tb + (4 + s) * (NV / 8) * 256, b0, b1, b2, b3);
        dequant(sel4(qa1, s), Sga1, Sha1, A[0], A[1], A[2], A[3]);
        dequant(sel4(qb1, s), Sgb1, Shb1, A[4], A[5], A[6], A[7]);
        mma16816(acc0, A[0], A[1], A[2], A[3], b0, b1);
        mma16816(acc0 + 4, A[0], A[1], A[2], A[3], b2, b3);
        mma16816(acc1, A[4], A[5], A[6], A[7], b0, b1);
        mma16816(acc1 + 4, A[4], A[5], A[6], A[7], b2, b3);
      }
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);  // after the stage's last ldmatrix (consumed by its HMMAs)
      if (more) {
        qa1 = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m0 * GRAN + 512 + lane * 16);
        qb1 = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m1 * GRAN + 512 + lane * 16);
      }
      slot = slot_n;
    }
  } else
#endif
#ifdef WPIPE
  // N32 always; N48 / N64 only with WPIPE_ALL (their two groups' A fragments in flight across the back-edge plus
  // 2 x NV/2 accumulators need small groups: WPIPE_GS48, else the kernel spills)
#ifdef WPIPE_ALL
  if constexpr (NV >= 32) {
#else
  if constexpr (NV == 32) {
#endif
    // WPIPE: pipelined stage loop. After a stage's last commit group, the next stage's full-barrier wait and its
    // code / scale loads are issued while that group's wgmmas still run; a stage's slot is released only once its
    // last group is known complete (the next stage's first wait<1>), so no stage ends with a full drain.
    int slot = n0 % NSLOT;
    mbar_wait(bars_s + slot * 8, (n0 / NSLOT) & 1);
#if defined(MOE_TRACE) && defined(MOE_WU)
    if (warp == 0 && lane == 0 && S.wun < 8) { TRACE(10 + 5 * S.wun + 1); TRACEV(93 + 2 * S.wun, clock64()); }  // W unit: stage-0 data
#endif
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n0 == 0) TRACE(2);
#endif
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
#ifdef WPIPE_GS
#ifndef WPIPE_GS48
#define WPIPE_GS48 1
#endif
      constexpr int GS = NV >= 48 ? WPIPE_GS48 : WPIPE_GS;  // (two groups in flight across the back-edge: small groups)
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
          // the previous stage's last group is complete now: release its slot (predicated, branch-free)
          if (jj == 0 && s0 == 0) mbar_arrive_pred(bars_s + (NSLOT + (n + NSLOT - 1) % NSLOT) * 8, lane, st > 0);
        }
      }
      // the next stage: wait for its data and load its codes / scales under this stage's last group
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
      slot = slot_n;
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + (n0 + NST - 1) % NSLOT) * 8, lane);
  } else
#endif
  {
#ifdef MOE_WX
#ifdef MOE_WT
#error "MOE_WX and MOE_WT share trace slots 60+"
#endif
  long long wx_w = 0, wx_c = 0;  // MOE_WX: this unit's stage waits / computes summed (clock64, every warp; warp 0 reports)
#endif
#if defined(WPROBE) || defined(WPROBE2)
  // the next stage's full barrier is probed (non-blocking test_wait, acquire); a stage whose probe succeeded skips its
  // blocking wait (a completed try_wait still costs ~100-190 cycles per warp, and both warps of an SM sub-partition
  // reach it together). WPROBE2: probed right after this stage's code/scale loads, with no wgmma in flight (WPROBE
  // probed between commit groups, where the probe can serialize the wgmma pipeline)
  bool probe_ok = false;
#endif
#if defined(WU2) || defined(WU2_16)
  // WU2: two stages per loop iteration (one loop-top YIELD / branch per two stages); WU2_16: the 16-token loop only
#ifdef WU2
  constexpr int WUR = 2;
#else
  constexpr int WUR = NV == 16 ? 2 : 1;
#endif
#pragma unroll WUR
#else
#pragma unroll 1
#endif
  for (int st = 0; st < NST; st++) {
#ifdef WSLOTU
    // ring index arithmetic on non-negative values (NSLOT a power of two): masks instead of signed div / mod
    static_assert((NSLOT & (NSLOT - 1)) == 0, "WSLOTU");
    const int n = n0 + st, slot = (int)((unsigned)n & (NSLOT - 1));
#else
    const int n = n0 + st, slot = n % NSLOT;
#endif
#ifdef MOE_TRACE
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(70 + 2 * st);  // stage: start waiting
#ifdef MOE_WT
    const long long wt0 = clock64();
#endif
#endif
#endif
#ifdef MOE_WX
    const long long wx0 = clock64();
#endif
#if defined(WPROBE) || defined(WPROBE2)
    if (!probe_ok) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
    probe_ok = false;
#elif defined(WNB) && defined(WNB2)
    asm volatile("bar.sync %0, %1;" ::"r"(BAR_WS + 2 * slot + wg), "n"((NCW / 2 + 1) * 32) : "memory");  // landed
#elif defined(WNB)
    asm volatile("bar.sync %0, %1;" ::"r"(BAR_WS + slot), "n"((NCW + 1) * 32) : "memory");  // the loader saw it land
#else
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
#endif
#ifdef MOE_WX
    const long long wx1 = clock64();
#endif
#if defined(MOE_TRACE) && defined(MOE_WU)
    if (st == 0 && warp == 0 && lane == 0 && S.wun < 8) { TRACE(10 + 5 * S.wun + 1); TRACEV(93 + 2 * S.wun, clock64()); }  // W unit: stage-0 data
#endif
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(71 + 2 * st);  // stage: data ready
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
#ifdef WPROBE2
    if (st + 1 < NST) probe_ok = mbar_try(bars_s + ((n + 1) % NSLOT) * 8, ((n + 1) / NSLOT) & 1);
#endif
#if defined(WMMA16) || defined(WMMA32)
    if constexpr (
#ifdef WMMA16
        NV == 16 ||
#endif
#ifdef WMMA32
        NV == 32 ||
#endif
        false) {
      // 16 tokens: mma.sync (m16n8k16, two n-tiles) instead of RS wgmma, whose ~20 issue cycles per instruction do not
      // overlap the decode; B from the stage's token tile by ldmatrix (K-major core matrices: per k-step two 8-token
      // groups 256 B apart, the two K halves 128 B apart: matrices (group, half) = (0,0) (0,1) (1,0) (1,1)).
      // WMMA32: 32 tokens the same way, one ldmatrix.x4 per 16-token group (512 B apart), 8 mma.sync per k-step
      constexpr int NG = NV / 16;
      const uint32_t tb = ring_s + slot * STAGE + wst(NV) + (lane >> 4) * 256 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
        const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
        for (int s = 0; s < 4; s++) {
#ifdef WPROBE
          if (jj == 1 && s == 0 && st + 1 < NST) probe_ok = mbar_try(bars_s + ((n + 1) % NSLOT) * 8, ((n + 1) / NSLOT) & 1);
#endif
          uint32_t A[8], b[NG][4];
#pragma unroll
          for (int g = 0; g < NG; g++) ldsm_x4w(tb + (4 * jj + s) * (NV / 8) * 256 + g * 512, b[g][0], b[g][1], b[g][2], b[g][3]);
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
#ifdef MOE_WX
      wx_w += wx1 - wx0;
      wx_c += clock64() - wx1;
#endif
      continue;
    }
#endif
#ifdef WGS
    constexpr int GS = WGS;  // (experiment: k-steps per commit group for every N)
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
#ifdef WACC1
        // each accumulator's k-steps back to back (acc0 x GS, then acc1 x GS) instead of alternating acc0 / acc1: same
        // per-accumulator order (bitwise identical), consecutive wgmmas chain on one accumulator
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
        }
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
#else
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
#endif
        wg_commit();
        wg_wait<1>();
#ifdef WPROBE
        if (jj == 1 && s0 == 0 && st + 1 < NST) probe_ok = mbar_try(bars_s + ((n + 1) % NSLOT) * 8, ((n + 1) / NSLOT) & 1);
#endif
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef MOE_WX
    wx_w += wx1 - wx0;
    wx_c += clock64() - wx1;
#endif
#ifdef MOE_WT
    if (warp == 0 && lane == 0 && st < 32 && !S.wtr) {
      const long long wt2 = clock64();
      TRACEV(60 + st, ((unsigned long long)min(wt1 - wt0, 0xFFFFFll) << 20) | (unsigned long long)min(wt2 - wt1, 0xFFFFFll));
    }
#endif
  }
#if defined(MOE_TRACE) && defined(MOE_WX)
  if (warp == 0 && lane == 0 && S.wun < 8)
    TRACEV(60 + S.wun, ((unsigned long long)min(wx_w, 0x7FFFFFFFll) << 32) | (unsigned long long)min(wx_c, 0xFFFFFFFFll));
#endif
  }
#endif
#if defined(MOE_TRACE) && defined(MOE_WU)
  if (warp == 0 && lane == 0 && S.wun < 8) { TRACE(10 + 5 * S.wun + 2); TRACEV(94 + 2 * S.wun, clock64()); }  // W unit: stage loop done
#endif
#ifdef MOE_TRACE
  if (warp == 0 && lane == 0) {
    if (!S.wtr) TRACE(118);
    const_cast<Sched&>(S).wtr = S.wtr + 1;  // WT_SKIP: the (WT_SKIP + 1)-th W unit is the traced one
  }
#endif
  if (d.kind == 3) {
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
#ifdef WCE
    epilogue_w13c<NV>(S, d, acc0, m0, T, lane);
    epilogue_w13c<NV>(S, d, acc1, m1, T, lane);
#else
    epilogue_w13s<NV>(S, d, acc0, m0, T, lane);
    epilogue_w13s<NV>(S, d, acc1, m1, T, lane);
#endif
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    const uint4* src = reinterpret_cast<const uint4*>(T);
    uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT) * NV * 256);
#pragma unroll
    for (int i = 0; i < NV / 16; i++) dst[i * NCW * 32 + warp * 32 + lane] = src[i * NCW * 32 + warp * 32 + lane];
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // the tile is read before the next partials land
  } else {
#ifdef WCE
    epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
#else
    epilogue_w<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);
#endif
  }
#if defined(MOE_TRACE) && defined(MOE_WU)
  if (warp == 0 && lane == 0 && S.wun < 8) TRACE(10 + 5 * S.wun + 3);  // W unit: epilogue done
#endif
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
                                     int warp, int lane, bool pe_ok = false) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
#ifdef MOE_WS
  const unsigned long long pw0 = gtime();
#endif
#ifdef APROBE
  if (!pe_ok)
#endif
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
#ifdef MOE_WS
  if (lane == 0) g_wsp[blockIdx.x * 8 + warp] += gtime() - pw0;
#endif
#ifdef PSTA
  // PSTA: partials (and warp 0's copy of the descriptor) go out as st.async with complete-tx on the buffer's full
  // barrier: no warp barrier and no release arrival waiting for the stores (every post delivers NCW x 512 B + 32 B,
  // zeros for W-unit / stop posts; the reducer arrives with that expect-tx)
  {
    const float4 v = acc != nullptr ? make_float4(acc[0], acc[1], acc[2], acc[3]) : make_float4(0.f, 0.f, 0.f, 0.f);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 ::"r"(smem_u32(&part[(b * NCW + warp) * 32 + lane])), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(pfull)
                 : "memory");
    if (warp == 0 && lane < 2) {
      const int* di = reinterpret_cast<const int*>(&d) + 4 * lane;
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                   ::"r"(smem_u32(&S.pdesc[b]) + 16 * lane), "r"(di[0]), "r"(di[1]), "r"(di[2]), "r"(di[3]), "r"(pfull)
                   : "memory");
    }
  }
#else
  if (acc != nullptr) part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  // every lane's partial must be visible to the reducer when it sees the barrier: warp barrier, then a release
  // arrival (a relaxed one by lane 0 alone let the reducer read other lanes' stale partials, rarely)
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
#endif
}

#if defined(ROTRED) && defined(DBG_NOW)
// ROTRED (A-only builds): the reduction of A unit n (sum of the consumer warps' partials + epilogue) runs on consumer
// warp n % NCW right after its own post, instead of on the reducer warp: the reduction's issue slots spread over the
// four SM sub-partitions (the reducer warp shared one with consumer warps 1 and 5, which paced every A unit ~5%)
__device__ __forceinline__ void rot_reduce(const Params& p, Sched& S, float4* part, uint32_t bars_s, int n, int lane) {
  const int b = n % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
  mbar_wait_s(pfull, (n / NPART) & 1);  // every consumer warp's partial of unit n
  const Desc d = S.pdesc[b];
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
#endif

#ifdef EDISP
#ifdef PACK7
#error "EDISP does not support PACK7"
#endif
// EDISP, consumer warps 1-7 after their dry unit: epilogue / combine constants by cp.async (waited for below), the pair
// lists, the helper's packing signal (once warp 0's schedule is out), then the consumers' start barrier
#ifdef EDISP4
__device__ __forceinline__ void consumer_prologue(const Params& p, Sched& S) {
  while (!ld_acquire_cta_c(&S.prdone) || !ld_acquire_cta_c(&S.cdone) || !ld_acquire_cta_c(&S.pdone)) __nanosleep(32);
  if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}
#else
__device__ __forceinline__ void consumer_prologue(const Params& p, Sched& S) {
  // thread index read here (volatile): nothing of this once-only code is hoisted out of the consumer loop, where it
  // would hold registers across every unit (spills in the W path)
  int tid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
  const int warp = tid >> 5, lane = tid & 31;
  for (int i = tid - 32; i < HD / 4; i += NCW * 32 - 32) cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
  if (tid - 32 < NEXP) {
    cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + tid - 32);
    cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + tid - 32);
  }
  for (int i = tid - 32; i < 8 * TOPK; i += NCW * 32 - 32) {
    const int t = blockIdx.x + (i / TOPK) * gridDim.x;
    if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  build_pairs7(S, p, warp, lane);
  if (warp == 1 && lane == 0) TRACE(112);
  while (!ld_acquire_cta_c(&S.pdone)) __nanosleep(32);
  if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
  asm volatile("cp.async.wait_all;" ::: "memory");
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}
#endif
#endif


#ifdef BSTAGE
// B fragments of a staged run (the loader's bulk copy of the run's token rows): same layout as load_b's global reads.
// W2 rows staged before their expert's W13 units all finished hold sentinels: false -> the caller reloads from global.
__device__ __forceinline__ bool load_b_staged(const Desc& d, int warp, int lane, uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const bool valid = g < d.ncols;
  const uint4* src = reinterpret_cast<const uint4*>(smem_dyn() + BST_OFF + (size_t)(valid ? g : 0) * HD * 2) +
                     (warp * 512 + 16 * c) / 8;
  bool stale = false;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    bq[j][0] = valid ? src[j * 8] : make_uint4(0, 0, 0, 0);
    bq[j][1] = valid ? src[j * 8 + 1] : make_uint4(0, 0, 0, 0);
#ifndef STG2NC
    if (d.kind == 2) stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
#endif
  }
#ifdef STG2NC
  return true;  // (experiment: rows staged after an acquire of the complete W13 count need no sentinel check)
#else
  return !__any_sync(FULL, stale);
#endif
}
#endif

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
  unsigned it2_kc = 0;  // the item started with a key change (expert / token-set switch)
#endif
#ifdef MOE_WS
  unsigned long long ws_dw = 0, ws_bl = 0, ws_mm = 0, ws_po = 0, ws_t = 0;
#endif
#ifdef A16T
  long long a16c[4] = {0, 0, 0, 0}, a16dw = 0, a16fill = 0, a16nf = 0;
  bool a16w = false;
#endif
#ifdef EDISP
#ifdef EDISP4
  // one warp's dry unit warms the SM's instruction cache for all (seven dense dry passes at once starved warp 0's
  // build_order and the support warps' pair lists of issue slots); the other warps only wait for the prologue
  bool edry = warp != 0;
  const bool edry_run = warp == NCW - 1;
#else
  bool edry = warp != 0;  // warps 1-7: one dry A unit through this loop's code before anything else
  const bool edry_run = true;
#endif
#endif
#ifdef CDRY
  // the first A unit runs twice: once on the slot's not-yet-landed bytes (results dropped), right after its descriptor
  // is published, so the A loop's code is fetched before the weights arrive (cold code fetched later queues behind
  // the SM's in-flight weight bytes), then for real after its full barrier
  bool dry = true;
#endif
  for (;;) {
    int slot = n % NSLOT;
#ifdef MOE_IT2
    it2_w0 = gtime();
#endif
    Desc d;
#ifdef EDISP
    if (edry) {  // a dummy A unit (no columns: no token rows are read), on whatever the slot holds
      d.kind = 1; d.e = 0; d.mt = 0; d.col0 = 0; d.ncols = 0; d.nv = 0; d.stage = 0; d.boff = 0;
    } else
#endif
    {
#ifdef CDRY
    if (dry) mbar_wait(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // the descriptor only
    else
#endif
#if defined(CSC) && CSCL
    mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // CSCL: data, expanded scales, descriptor
#else
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
#endif
#ifdef MOE_IT2
    it2_dw = gtime() - it2_w0;
#endif
    d = descs[slot];
    }
#ifdef CDRY
    if (dry && d.kind != 1 && d.kind != 2) {  // no A unit first: plain start
      dry = false;
      if (d.kind != 0) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
    }
#endif
    if (d.kind == 0) break;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
    if (d.kind <= 2) {
      // a run of A units: the B fragments (this warp's 512-K slice of up to 8 tokens) stay in registers
      uint4 bq[8][2];
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif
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
          unsigned long long it2_b0 = gtime();
#endif
#ifdef MOE_WS
          const unsigned long long wsb = gtime();
#endif
#ifdef A16S
          // (an A16 unit's columns 0-7 always reload: tok is -3 for every A16 expert)
          if (!(d.kind == 1 && d.ncols <= 8 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#else
#ifdef BSTAGE
#ifdef STG2
          if (d.kind == 2) *reinterpret_cast<volatile int*>(&S.cons_key) = key;  // (the helper's lateness check)
          const int stg_tag = *reinterpret_cast<volatile int*>(&S.bst_tag);
          if (d.kind == 2 && stg_tag != -1 && (stg_tag & 0x7fffffff) == key) {  // the helper staged this run's W2 rows
#ifdef DBG_STG
            const unsigned long long dst0 = gtime();
#endif
            mbar_wait(bars_s + BAR_BST * 8, (unsigned)stg_tag >> 31);
#ifdef DBG_STG
            const unsigned long long dst1 = gtime();
#endif
            const bool ok = load_b_staged(d, warp, lane, bq);
            __syncwarp();
            mbar_arrive_lane0(bars_s + (BAR_BST + 1) * 8, lane);  // the staging buffer is free again (this warp)
#ifdef DBG_STG
            // (debug) warp 0: staged-path uses, successes, barrier-wait ns, staged-read ns
            if (warp == 0 && lane == 0) {
              const unsigned long long dst2 = gtime();
              TRACEV(100, (unsigned long long)S.dbg_su + 1); S.dbg_su++;
              if (ok) { TRACEV(101, (unsigned long long)S.dbg_ok + 1); S.dbg_ok++; }
              TRACEV(102, dst1 - dst0); TRACEV(103, dst2 - dst1);
            }
#endif
            if (!ok) load_b(p, S, d, warp, lane, bq);
          } else
#else
          if (*reinterpret_cast<volatile int*>(&S.bst_n) == n) {  // the loader staged this run's rows
            mbar_wait(bars_s + BAR_BST * 8, *reinterpret_cast<volatile int*>(&S.bst_k) & 1);
            const bool reuse = d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev);
            const bool ok = reuse || load_b_staged(d, warp, lane, bq);
            __syncwarp();
            mbar_arrive_lane0(bars_s + (BAR_BST + 1) * 8, lane);  // the staging buffer is free again (this warp)
            if (!ok) load_b(p, S, d, warp, lane, bq);
          } else
#endif
#endif
#ifdef WGATE
          if (dry) {  // the warm-up pass reads no token rows (they are requested right after it, before the weights)
#pragma unroll
            for (int j = 0; j < 8; j++) {
              bq[j][0] = make_uint4(0, 0, 0, 0);
              bq[j][1] = make_uint4(0, 0, 0, 0);
            }
          } else
#endif
#ifdef DBG_B3P1X
          // (debug) at a phase-1 switch: load the run's tokens' x rows twice, time the second (L1 in phase 1?)
          if (d.kind == 2) {
            Desc dx = d;
            dx.kind = 1;
            load_b(p, S, dx, warp, lane, bq);
            uint32_t sink_ = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) sink_ |= bq[j][0].x | bq[j][1].w;
            if (sink_ == 0x7fffffffu) S.tscr[lane].x = sink_;
            it2_b0 = gtime();
            load_b(p, S, dx, warp, lane, bq);
#pragma unroll
            for (int j = 0; j < 8; j++) sink_ |= bq[j][0].x | bq[j][1].w;
            if (sink_ == 0x7ffffffeu) S.tscr[lane].y = sink_;
            it2_bl = gtime() - it2_b0;  // (overwritten below by the real load's time unless reported first)
            if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4 + 2] += (int)(it2_bl >> 4), g_dbgb[blockIdx.x * 4 + 3] += 1;
          }
#endif
#if defined(DBG_B3) || defined(DBG_B3X)
          // (debug) phase-1 runs (DBG_B3X: phase-0 runs): load the rows once, then time a second load (L1 retention)
#ifdef DBG_B3X
          if (d.kind == 1) {
#else
          if (d.kind == 2) {
#endif
            load_b(p, S, d, warp, lane, bq);
            uint32_t sink_ = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) sink_ |= bq[j][0].x | bq[j][1].w;
            if (sink_ == 0x7fffffffu) S.tscr[lane].x = sink_;
            it2_b0 = gtime();
          }
#endif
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
          it2_kc = 1;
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
#ifdef EDISP
        if (edry && !edry_run) break;
#endif
#ifdef APROBE
        uint32_t pok = 0;
        {
          const int n1 = n + 1, b = na % NPART;
          stage_mma<true>(ring + slot * STAGE, warp, lane, bq, acc, bars_s + (n1 % NSLOT) * 8, (n1 / NSLOT) & 1,
                          bars_s + (4 * NSLOT + NPART + b) * 8, ((na / NPART) & 1) ^ 1, &pok);
        }
#elif defined(AEARLY)
        stage_mma_early(ring + slot * STAGE, warp, lane, bq, acc, bars_s + (NSLOT + slot) * 8);
#elif defined(CSC)
#if CSCL
        stage_mma_c(ring + slot * STAGE, warp, lane, bq, acc, make_uint4(0u, 0u, 0u, 0u));
#else
        stage_mma_c(ring + slot * STAGE, warp, lane, bq, acc,
                    csc_scales(ring + slot * STAGE, const_cast<unsigned char*>(ring) - RING_OFF + CSC_OFF + warp * 512, warp, lane));
#endif
#else
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#ifdef EDISP
        if (edry) break;
#endif
#ifdef CDRY
        if (dry) {  // the warm-up pass: now the real one, same code (B fragments already loaded: same key)
          dry = false;
#ifdef WGATE
          // the unit's token rows now (in flight ahead of any weight byte of this SM), then the gate: the last warp
          // to get here requests the slots thread 0 described (no barrier: a bar.sync would wait for these loads)
          load_b(p, S, d, warp, lane, bq);
          if (lane == 0 && atomicAdd(&S.gatecnt, 1) == NCW - 1) {
#ifdef WGATE1
            for (int s = 1; s < S.first; s++) {
#else
            for (int s = 0; s < S.first; s++) {
#endif
              const Desc ds = descs[s];
              mbar_expect_tx(bars_s + s * 8, ASTG);
              tma_load_ef(ring_s + s * STAGE, p.w1 + ((size_t)ds.e * NMT1 + ds.mt) * ASTG, ASTG, bars_s + s * 8,
                          l2_evict_first());
            }
            TRACE(114);  // the gate opens: thread 0's slots requested
            *reinterpret_cast<volatile int*>(&S.gate) = 1;
          }
          __syncwarp();
#endif
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          d = descs[slot];
          continue;
        }
#endif
#ifndef AEARLY
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#endif
#ifdef MOE_WS
        const unsigned long long ws1 = gtime();
#endif
#ifdef MOE_IT2
        const unsigned long long it2_p0 = gtime();
#endif
#ifdef APROBE
        post(S, part, bars_s, na++, d, acc, warp, lane, (pok & 2) != 0);
#else
        post(S, part, bars_s, na++, d, acc, warp, lane);
#if defined(ROTRED) && defined(DBG_NOW)
        if ((na - 1) % NCW == warp) rot_reduce(p, S, part, bars_s, na - 1, lane);
#endif
#endif
#ifdef MOE_WS
        ws_mm += ws1 - ws0;
        ws_po += gtime() - ws1;
#endif
#ifdef MOE_IT2
        {
          const unsigned long long t_ = gtime(), pw = t_ - it2_p0;
          auto q10 = [](unsigned long long v) { return (unsigned long long)min(v >> 5, 1023ull); };
          if (warp == 0 && lane == 0 && item < 100)
            TRACEV(10 + item, ((t_ & 0xFFFFFFFFull) << 32) | ((unsigned long long)((d.kind == 2) | (it2_kc << 1)) << 30) |
                              (q10(it2_dw) << 20) | (q10(it2_bl) << 10) | q10(pw));
          it2_bl = 0;
          it2_kc = 0;
        }
#endif
#ifdef A16S
      unit_done:;  // (A16 units join here; A16S builds do not support MOE_WS / MOE_IT2)
#endif
#ifdef MOE_TRACE
#if defined(MOE_IT2)
#elif defined(MOE_IT)
        if (warp == 0 && lane == 0 && item < 100) TRACEV(10 + item, (gtime() & ~7ull) | (unsigned)d.kind);
#elif !defined(MOE_RT) && !defined(MOE_WT) && !defined(MOE_WU)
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
#ifdef APROBE
        if (!(pok & 1))
#endif
#if defined(CSC) && CSCL
        mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);
#else
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#endif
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
#ifdef EDISP
      if (edry) {  // the dry unit is done: the prologue share, then the real first item
        edry = false;
        consumer_prologue(p, S);
        continue;
      }
#endif
      if (d.kind == 0) break;
    }
    // a W unit (32 stages)
#ifdef MOE_TRACE
    const bool trw = !seenw;

#endif
#ifndef DBG_NOW
    // WMAX_NV: builds for small batches compile only the token variants they can meet (bs <= WMAX_NV); every other
    // variant's code stays out of the binary (cold instruction fetch after the L2 flush: a smaller kernel starts faster)
#if defined(MOE_TRACE) && defined(MOE_WU)
    if (warp == 0 && lane == 0 && S.wun < 8) TRACE(10 + 5 * S.wun);  // W unit: start
#endif
    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#if !defined(WMAX_NV) || WMAX_NV > 16
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
#if !defined(WMAX_NV) || WMAX_NV > 32
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#else
      default: asm volatile("trap;"); break;
#endif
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
#if defined(MOE_TRACE) && defined(MOE_WU)
    if (warp == 0 && lane == 0) {
      if (S.wun < 8) { TRACE(10 + 5 * S.wun + 4); TRACEV(50 + S.wun, (unsigned)d.nv | ((unsigned)d.kind << 8) | ((unsigned)d.e << 12)); }
      S.wun++;
    }
#endif
#ifdef MOE_TRACE
#if defined(MOE_IT2)
    // W unit in an IT2 build: a marker record (all three waits saturated) so the per-A-item printer can skip it
    if (warp == 0 && lane == 0 && item < 100) TRACEV(10 + item, ((gtime() & 0xFFFFFFFFull) << 32) | 0x3FFFFFFFull);
#elif defined(MOE_IT)
#ifdef MOE_ITN
    // kind in bits 0-2, W units' token variant (nv / 16 - 1) in bits 3-4
    if (warp == 0 && lane == 0 && item < 100)
      TRACEV(10 + item, (gtime() & ~31ull) | (unsigned)d.kind | (unsigned)(d.kind >= 3 ? ((d.nv / 16 - 1) & 3) << 3 : 0));
#else
    if (warp == 0 && lane == 0 && item < 100) TRACEV(10 + item, (gtime() & ~7ull) | (unsigned)d.kind);
#endif
#elif !defined(MOE_RT) && !defined(MOE_WT) && !defined(MOE_WU)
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
#if !(defined(ROTRED) && defined(DBG_NOW))
  Desc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
#endif
#ifdef RED2
  post(S, part, bars_s, na + 1, stop, nullptr, warp, lane);  // and one for the other reducer
#endif
}

// Reducer warp: for every A unit, in order, sum the consumer warps' partials and run the epilogue (global stores
// stay off the consumer warps); for every W unit, count it (W13: after the consumers' stores are made visible).
__device__ void reducer(const Params& p, Sched& S, float4* part, uint32_t bars_s, int lane, int rk = 0) {
#if defined(ROTRED) && defined(DBG_NOW)
  return;  // ROTRED: the consumer warps reduce A units themselves
#endif
#ifndef DBG_NOW
  if (S.nW[1] > 0) cta_range(S, 1, lane);  // phase 0's: warp 0 at kernel start
#endif
  // n = -2, -1: dry passes through this same loop body (an A unit of each kind with no columns: scratch-row stores,
  // no count, no barriers) while the warp waits for the first unit anyway. Its code is cold, and fetched later
  // under the weight stream the first epilogue took ~4.6 us, which left this warp units behind the consumers and
  // delayed every expert's W13 completion (the W2 handoff).
  for (int n = -2;; n++) {
#ifdef RED2
    if (n >= 0 && (n & 1) != rk) continue;  // the other reducer's post
#endif
    const int b = (n + NPART) % NPART;
    const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
#ifdef MOE_RT
    const unsigned long long rt0 = gtime();
#endif
#ifdef PSTA
    static_assert(sizeof(Desc) == 32, "PSTA: two 16-B descriptor stores");
    if (n >= 0 && lane == 0) mbar_expect_tx(pfull, NCW * 32 * 16 + (int)sizeof(Desc));  // this phase's bytes
#endif
#ifdef RED_SUSP
    // RED_SUSP: the reducer sleeps on its partial-buffer barrier (suspend-time hint) instead of re-polling: its polls
    // take issue slots from the two consumer warps of its SM sub-partition (those warps pace every A unit, ~5% slower)
    if (n >= 0)
      asm volatile("{\n.reg .pred p;\nRS_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra RS_%=;\n}\n"
                   ::"r"(pfull), "r"((n / NPART) & 1), "n"(RED_SUSP) : "memory");
#else
    if (n >= 0) mbar_wait_s(pfull, (n / NPART) & 1);
#endif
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
#ifdef DBG_NOW
    if (true) {  // A-only build
#else
    if (d.kind <= 2) {
#endif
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
#ifdef NCW16
// NCW16: the same combine with 16 consumer warps: 256 features per warp, 8 per lane (one 16-B chunk per route)
__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int FPW = HD / NCW;  // features per warp
  const int f = warp * FPW + lane * 8;
  uint4* stage = reinterpret_cast<uint4*>(ring) + (size_t)warp * TOPK * 32;  // [route][32 lanes]
  // the ring is shared: no warp stages z into it before every consumer warp of the CTA is done with its last unit
  if ((int)blockIdx.x < p.M) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int it = 0;
  for (int t = blockIdx.x; t < p.M; t += gridDim.x, it++) {
    const int e = lane < TOPK ? (int)S.eid[t * TOPK + lane] : NEXP;
    const unsigned okm = __ballot_sync(FULL, e < NEXP);
    if (it == 0 && warp == 0 && lane == 0) TRACE(126);
    const uint4* zb = reinterpret_cast<const uint4*>(p.zbuf + S.coff + (size_t)t * TOPK * HD + f);
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      cp_async16(smem_u32(stage + r * 32 + lane), zb + (size_t)r * (HD / 8));
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    float* cred = S.cred[it & 1][warp];
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      uint4 z0 = stage[r * 32 + lane];
      for (int ns = 32; __any_sync(FULL, has_sent4(z0)); ns = min(ns * 2, 128)) {  // not written yet
        __nanosleep(ns);
        z0 = __ldcg(zb + (size_t)r * (HD / 8));
        stage[r * 32 + lane] = z0;
      }
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
      float s = 0.f;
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
    float o[8];
#pragma unroll
    for (int q = 0; q < 8; q++) o[q] = 0.f;
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      const float cf = __shfl_sync(FULL, coef, r);
      const uint4 z = stage[r * 32 + lane];
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        o[2 * q] += cf * a.x;
        o[2 * q + 1] += cf * a.y;
      }
    }
    uint4 ov;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int q = 0; q < 4; q++) oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
    *reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f) = ov;
  }
}
#else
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
#ifdef CPOLL
    // routes whose z slice is not complete yet are re-read together (one L2 round trip per poll for all of them,
    // instead of one route after another)
    {
      unsigned pend = 0;
#pragma unroll 1
      for (unsigned m = okm; m; m &= m - 1) {
        const int r = __ffs(m) - 1;
        if (__any_sync(FULL, has_sent4(stage[(r * 32 + lane) * 2]) | has_sent4(stage[(r * 32 + lane) * 2 + 1])))
          pend |= 1u << r;
      }
#pragma unroll 1
      for (int ns = 32; pend; ns = min(ns * 2, 128)) {
        __nanosleep(ns);
#pragma unroll 1
        for (unsigned m = pend; m; m &= m - 1) {
          const int r = __ffs(m) - 1;
          cp_async16(smem_u32(stage + (r * 32 + lane) * 2), zb + (size_t)r * (HD / 8));
          cp_async16(smem_u32(stage + (r * 32 + lane) * 2 + 1), zb + (size_t)r * (HD / 8) + 1);
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
        unsigned np = 0;
#pragma unroll 1
        for (unsigned m = pend; m; m &= m - 1) {
          const int r = __ffs(m) - 1;
          if (__any_sync(FULL, has_sent4(stage[(r * 32 + lane) * 2]) | has_sent4(stage[(r * 32 + lane) * 2 + 1])))
            np |= 1u << r;
        }
        pend = np;
      }
    }
#endif
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      uint4 z0 = stage[(r * 32 + lane) * 2], z1 = stage[(r * 32 + lane) * 2 + 1];
#ifndef CPOLL
      for (int ns = 32; __any_sync(FULL, has_sent4(z0) | has_sent4(z1)); ns = min(ns * 2, 128)) {  // not written yet
        __nanosleep(ns);
        z0 = __ldcg(zb + (size_t)r * (HD / 8));
        z1 = __ldcg(zb + (size_t)r * (HD / 8) + 1);
        stage[(r * 32 + lane) * 2] = z0;
        stage[(r * 32 + lane) * 2 + 1] = z1;
      }
#endif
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
#endif  // NCW16

// warp 0 at kernel start: the expert order and schedule (build_order), phase 0's cost-balanced A range when it has W units,
// and the first weights (slot 0, and slot 1 with EARLY2) requested by thread 0
__device__ __forceinline__ void warp0_schedule(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s,
                                               int lane) {
    build_order(S, lane, p, ring_s, bars_s, false);
    __syncwarp();
#ifdef PACK7
    asm volatile("bar.arrive 4, %0;" ::"n"(NCW * 32) : "memory");  // consumer warps 1-7 pack the W13 token tiles now
#endif
#ifdef FIRSTA
    // phase 0 with W units: every CTA's first item is A unit b (fixed before the cost-balanced ranges, which cover
    // the rest), so its weights go out now instead of after cta_range (~3 us later)
    if (lane == 0 && S.fa) {
      const int e = S.order[S.nwe + (int)blockIdx.x / NMT1], mt = (int)blockIdx.x % NMT1;
      mbar_expect_tx(bars_s, ASTG);
      tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
      mbar_arrive(bars_s);
#endif
      S.early = 1;
      S.early_e = e;
      S.early_mt = mt;
    }
    __syncwarp();
#endif
    // phase 0's A range of a CTA with W units (cost-balanced) here too: on the reducer warp its cold code held the
    // first weights back by 3-5 us
#ifndef DBG_NOW
#ifdef CR1
    if (S.nW[0] > 0) cta_range(S, 0, lane);  // one copy of the range code (it runs cold at kernel start)
#else
    if (S.nW[0] > 0) cta_range_body(S, 0, lane);
#endif
#endif
    // The first weights: thread 0 claims slot 0 for phase 0's first A unit and starts its TMA here, before the
    // support warps begin: the producer's code is still cold.
    if (lane == 0) {
      S.first = 0;
#ifdef WFIRST
      if (S.a1[0] > S.a0[0] && S.nwb[0] == 0) {
#elif defined(AWMIX)
      Desc d0_;
      if (S.a1[0] > S.a0[0]) get_item(S, 0, 0, d0_);
      if (S.a1[0] > S.a0[0] && d0_.kind == 1) {
#elif defined(FIRSTA)
      if (S.fa || S.a1[0] > S.a0[0]) {
#else
      if (S.a1[0] > S.a0[0]) {
#endif
        Desc d;
        get_item(S, 0, 0, d);
        descs[0] = d;
#ifdef CDRY
        mbar_arrive_release(bars_s + (2 * NSLOT) * 8);
#else
        mbar_arrive(bars_s + (2 * NSLOT) * 8);
#endif
#if defined(WGATE) && !defined(WGATE1)
        if (false) {  // descriptor only: the TMA is issued by the last consumer warp to finish its warm-up
#else
        if (!S.early) {
#endif
          TRACE(115);  // thread 0's first weights (after build_order / cta_range)
          mbar_expect_tx(bars_s, ASTG);
          tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * ASTG, ASTG, bars_s, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
          mbar_arrive(bars_s);
#endif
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
#ifdef CDRY
          mbar_arrive_release(bars_s + (2 * NSLOT + 1) * 8);
#else
          mbar_arrive(bars_s + (2 * NSLOT + 1) * 8);
#endif
          if (!S.early2) {  // (FASTD1: requested at kernel start, with the loader's arrival)
#ifndef WGATE
            mbar_expect_tx(bars_s + 8, ASTG);
            tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)d1.e * NMT1 + d1.mt) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#endif
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
            mbar_arrive(bars_s + 8);
#endif
          }
          S.first = 2;
        }
#endif
      }
    }
  }

#if defined(PSTA) || defined(CL1)
#define MOE_CLUSTER __cluster_dims__(1, 1, 1)  // st.async (PSTA) needs a cluster launch (a 1-CTA cluster)
#else
#define MOE_CLUSTER
#endif
__global__ void MOE_CLUSTER __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
                                                          const __grid_constant__ CUtensorMap tm2) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if defined(MOE_TRACE) && defined(TRACE_SMEM)
  // one slot per thread cleared at once; thread 0 owns the slots stamped before the first barrier (0, 90, 124)
  if (tid < 128 && tid != 90 && tid != 124) s_trace[tid] = 0;
  if (tid == 0) { s_trace[90] = 0; TRACE(0); TRACEV(124, clock64()); }
#else
  if (tid == 0) { TRACE(0); TRACEV(124, clock64()); }
#endif
  // routing ids first: their DRAM round trip overlaps the barrier set-up
  const int npairs = p.M * TOPK;
  // control counters: two sets alternating by call (generation = exits so far / CTAs); the previous call (stream
  // order: complete) used the other set, which this call clears for the next one -- no fence or last-CTA clean-up
  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
#ifdef IDS8
  constexpr int NIDV = 8;  // bs <= 384 in one round trip (bs 256: 2048 ids)
#else
  constexpr int NIDV = 4;
#endif
  int idv[NIDV];
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    idv[u] = i < npairs ? __ldg(p.ids + i) : 0;
  }
#if defined(FASTD1) && defined(IDXORD) && defined(DBG_NOW) && !defined(MPASS) && !defined(WGATE)
  const int fid2 = (warp == 0 && 32 + lane < npairs) ? __ldg(p.ids + 32 + lane) : 0;  // FASTD1 + IDXORD: ids 32..63
#endif
#if defined(FASTD32) && defined(FASTD1) && defined(IDXORD) && defined(DBG_NOW) && defined(MPASS) && !defined(WGATE)
  int fidm[7];  // FASTD1 + IDXORD + MPASS: warp 0 also loads ids 32..255 (bs <= 32), in flight with the others
#pragma unroll
  for (int k = 0; k < 7; k++) fidm[k] = (warp == 0 && 32 * (k + 1) + lane < npairs) ? __ldg(p.ids + 32 * (k + 1) + lane) : 0;
#endif
  // [ft90]
#ifdef BOWARM
  if (warp == 0) {
#if defined(DBG_NOW) && !defined(MPASS)
    const int dc = lane < 8 ? (lane == 0 ? 3 : lane < 4 ? 2 : 1) : 0;  // bs <= 8: a verify-1-like routing
#elif defined(MPASS)
    const int dc = lane < 16 ? (lane == 0 ? 13 : lane < 3 ? 6 : lane < 5 ? 3 : lane < 9 ? 2 : 1) : 0;  // one 2-pass expert
#else
    const int dc = lane < 25 ? (lane == 0 ? 86 : lane < 4 ? 30 : lane < 12 ? 12 : lane < 16 ? 5 : 2) : 0;  // W + A experts
#endif
    S.cnt[lane] = dc;
    if (lane == 0) S.rr = 0;
    __syncwarp();
    build_order(S, lane, p, ring_s, bars_s, true);
    __syncwarp();
  }
#endif
#ifdef TLBW
  // one 4-byte load per 2 MB page of the local experts' weights (W13 then W2), spread over the CTAs, before anything
  // else: if the judge's L2 flush also evicted their translations, every SM's first weight TMA would walk the page
  // table behind the start-up burst; these walks overlap the routing instead
  if (tid < TLBW) {
    constexpr size_t PG = (size_t)2 << 20;
    const size_t n1 = (size_t)NEXP * NMT1 * ASTG, n2 = (size_t)NEXP * NMT2 * ASTG;
    const int np1 = (int)((n1 + PG - 1) / PG), np = np1 + (int)((n2 + PG - 1) / PG);
    for (int i = blockIdx.x + tid * gridDim.x; i < np; i += TLBW * gridDim.x) {
      const uint8_t* a = i < np1 ? p.w1 + (size_t)i * PG : p.w2 + (size_t)(i - np1) * PG;
      uint32_t v;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(a));
    }
  }
#endif
#ifdef D1B
  // bs 1: every phase-0 unit's B fragments are x[0]. Its 8 KB go into L1 now (cp.async.ca to a scratch destination),
  // ahead of every weight byte of this SM: the first unit's B load hits L1 instead of waiting behind the burst
  if (p.M == 1 && tid < NCW * 32) {
    const uint4* xs = reinterpret_cast<const uint4*>(p.x);
    cp_async16_ca(smem_u32(&S.tscr[tid & 31]), xs + tid);
    cp_async16_ca(smem_u32(&S.tscr[tid & 31]), xs + tid + NCW * 32);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
#endif

  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {
#if defined(CSC) && CSCL
      mbar_init(bars_s + s * 8, 1);  // CSCL: the weights' expect_tx arrival only (landed)
#else
      mbar_init(bars_s + s * 8, 2);  // producer (weights) + loader (token tile, or a plain arrival)
#endif
      mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
#if defined(CSC) && CSCL
      mbar_init(bars_s + (3 * NSLOT + s) * 8, 32);  // CSCL: scales expanded (every loader lane)
#endif
    }
    for (int b = 0; b < NPART; b++) {
#ifdef PSTA
      mbar_init(bars_s + (4 * NSLOT + b) * 8, 1);  // PSTA: the reducer's arrive.expect_tx; consumers st.async
#else
      mbar_init(bars_s + (4 * NSLOT + b) * 8, NCW);
#endif
      mbar_init(bars_s + (4 * NSLOT + NPART + b) * 8, 1);
    }
#ifdef BSTAGE
    mbar_init(bars_s + BAR_BST * 8, 1);
    mbar_init(bars_s + (BAR_BST + 1) * 8, NCW);
#endif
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
#ifndef WT_SKIP
#define WT_SKIP 0
#endif
  if (tid == 0) { S.rr = p.rr; S.wtr = -(WT_SKIP); S.early = 0; S.early2 = 0; S.pdone = 0; S.gate = 0; S.gatecnt = 0; S.p0end = 0; S.prdone = 0; S.cdone = 0; S.bst_n = -1; S.bst_k = 0; S.bst_tag = -1; S.cons_key = -1; }
#if defined(FASTD32) && defined(FASTD1) && defined(IDXORD) && defined(DBG_NOW) && defined(MPASS) && !defined(WGATE)
  // FASTD32 (local judge bs16 +1.2%, bs32 +0.7%: lost). FASTD1 + IDXORD in the MPASS build (bs <= 32): build_order's (expert, pass) order is ascending expert index with
  // ceil(count / 8) passes each; warp 0 counts its <= 256 ids itself (private scratch), scans the passes and requests
  // the CTA's first two phase-0 A units right away (build_order / warp 0's schedule skip them: S.early / S.early2)
  if (warp == 0 && !p.rr) {
    S.fastc[lane] = 0;
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int idk = k == 0 ? idv[0] : fidm[k - 1];
      const int le = 32 * k + lane < npairs ? idk - p.local_start : -1;
      const unsigned m = __match_any_sync(FULL, (unsigned)le < (unsigned)NEXP ? le : NEXP + lane);
      if ((unsigned)le < (unsigned)NEXP && lane == __ffs(m) - 1) atomicAdd(&S.fastc[le], __popc(m));
    }
    __syncwarp();
    const int ps = (S.fastc[lane] + 7) >> 3;  // passes of expert 'lane'
    int incl = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(FULL, incl, d);
      if (lane >= d) incl += t;
    }
    const int n_a = __shfl_sync(FULL, incl, 31);  // (expert, pass) entries
    if (n_a > 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
#ifdef NOGRP2
      const bool two = false;
#else
      const bool two = n_a >= 2 && P < nA;
#endif
      const int a0 = two ? aunit(b * acost(P, 0) / G, 0) : aunit(b * acost(nA, 0) / G, 0);
      const int a1 = two ? aunit((b + 1) * acost(P, 0) / G, 0) : aunit((b + 1) * acost(nA, 0) / G, 0);
      const unsigned h0 = __ballot_sync(FULL, incl > a0 / NMT1 && incl - ps <= a0 / NMT1);
      const unsigned h1 = __ballot_sync(FULL, incl > (a0 + 1) / NMT1 && incl - ps <= (a0 + 1) / NMT1);
      if (lane == 0 && a1 > a0 && h0) {
        const int e = __ffs(h0) - 1, mt = a0 % NMT1;
        mbar_expect_tx(bars_s, ASTG);
        tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
        mbar_arrive(bars_s);
#endif
        TRACE(111);
        S.early = 1;
        S.early_e = e;
        S.early_mt = mt;
#ifdef EARLY2
        if (a1 > a0 + 1 && h1) {
          const int u1 = a0 + 1, e1 = __ffs(h1) - 1, mt1 = u1 % NMT1;
          mbar_expect_tx(bars_s + 8, ASTG);
          tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)e1 * NMT1 + mt1) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
          mbar_arrive(bars_s + 8);
#endif
          S.early2 = 1;
        }
#endif
      }
    }
  }
#endif
#if defined(FASTD1) && defined(DBG_NOW) && !defined(MPASS) && !defined(WGATE)
  // FASTD1 (bs 1): every routed expert has one token, so build_order's expert order is ascending local index and this
  // CTA's first two phase-0 A units follow from the local-expert mask alone: request them as soon as the 8 routing ids
  // land (warp 0 holds them in idv[0]), before the counts, the barrier and build_order's cold rank code. build_order and
  // warp 0's schedule then skip these two requests (S.early / S.early2); descriptors are filled as before.
#ifdef IDXORD
  if (p.M <= 8 && warp == 0 && !p.rr) {
    // IDXORD: build_order's order is ascending index at every bs <= 8: the mask of all ids is enough
    const int le = idv[0] - p.local_start, le2 = fid2 - p.local_start;
    const unsigned lm = __reduce_or_sync(FULL, ((lane < npairs && (unsigned)le < (unsigned)NEXP) ? 1u << le : 0u) |
                                                   ((32 + lane < npairs && (unsigned)le2 < (unsigned)NEXP) ? 1u << le2 : 0u));
#else
  if (p.M == 1 && warp == 0 && !p.rr) {
    const int le = idv[0] - p.local_start;
    const unsigned lm = __reduce_or_sync(FULL, (lane < 8 && (unsigned)le < (unsigned)NEXP) ? 1u << le : 0u);
#endif
    const int n_a = __popc(lm);
    if (lane == 0 && n_a > 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
#ifdef NOGRP2
      const bool two = false;
#else
      const bool two = n_a >= 2 && P < nA;
#endif
      const int cP = acost(P, 0), cA = acost(nA, 0);
      const int a0 = two ? aunit(b * cP / G, 0) : aunit(b * cA / G, 0);
      const int a1 = two ? aunit((b + 1) * cP / G, 0) : aunit((b + 1) * cA / G, 0);
      if (a1 > a0) {
        const int e = (int)__fns(lm, 0, a0 / NMT1 + 1), mt = a0 % NMT1;
        mbar_expect_tx(bars_s, ASTG);
        tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
        mbar_arrive(bars_s);
#endif
        TRACE(111);
        S.early = 1;
        S.early_e = e;
        S.early_mt = mt;
#ifdef EARLY2
        if (a1 > a0 + 1) {  // phase 0's second item: the next A unit of the same range (no W units at bs 1)
          const int u1 = a0 + 1, e1 = (int)__fns(lm, 0, u1 / NMT1 + 1), mt1 = u1 % NMT1;
          mbar_expect_tx(bars_s + 8, ASTG);
          tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)e1 * NMT1 + mt1) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
          mbar_arrive(bars_s + 8);
#endif
          S.early2 = 1;
        }
#endif
      }
    }
  }
#endif
#ifdef DBG_STG
  if (tid == 0) { S.dbg_su = 0; S.dbg_ok = 0; }
#endif
#ifdef MOE_WU
  if (tid == 0) S.wun = 0;
#endif
  __syncthreads();
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    const int le = idv[u] - p.local_start;
    if (i < npairs) S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
#ifdef CNTATOM
    // the routing count straight from registers, one shared atomic per local route (no match_any rounds over shared
    // memory after a barrier: at bs 256 those took ~1 us)
    if (i < npairs && (unsigned)le < (unsigned)NEXP) atomicAdd(&S.cnt[le], 1);
#endif
#ifdef ALLT
    if (p.M <= 8 && i < npairs && (unsigned)le < (unsigned)NEXP) S.tp[le][i >> 3] = (unsigned short)i;
#endif
  }
#pragma unroll 1
  for (int i = tid + NIDV * NTHREADS; i < npairs; i += NTHREADS) {
    const int le = __ldg(p.ids + i) - p.local_start;
    S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
#ifdef CNTATOM
    if ((unsigned)le < (unsigned)NEXP) atomicAdd(&S.cnt[le], 1);
#endif
  }
  if (tid == 0) {
    S.cpar = (int)(gen / gridDim.x & 1u);
    S.cbase = CSET0 + CSET * S.cpar;
    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;
#ifndef CNTATOM
#ifdef CMPCT
#pragma unroll 1
#endif
  for (int b = warp * 32; b < npairs; b += NTHREADS) {
    const int i = b + lane;
    const int e = i < npairs ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
#endif
#ifdef EDISP4
  // the support warpgroup's share of the prologue as its own small branch, laid out next to the routing count (inside
  // the role dispatch ptxas placed it ~127 KB away: every pair-list step was a cold fetch): register split, pair lists,
  // then the epilogue constants
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    {
      // epilogue / combine constants (cp.async, waited for after the pair lists), then the pair lists
      const int st = tid - NCW * 32;  // 0..127
      // the pair lists first: their (cold) code is fetched before the first weight bytes queue up on this SM
      build_pairs_sup(S, p, warp - NCW, lane);
      for (int i = st; i < HD / 4; i += 4 * 32) cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
      if (st < NEXP) {
        cp_async4(smem_u32(S.gs1 + st), p.gs1 + st);
        cp_async4(smem_u32(S.gs2 + st), p.gs2 + st);
      }
      for (int i = st; i < 8 * TOPK; i += 4 * 32) {
        const int t = blockIdx.x + (i / TOPK) * gridDim.x;
        if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_all;" ::: "memory");
      asm volatile("bar.sync 5, %0;" ::"n"(4 * 32) : "memory");  // every support warp's pairs and copies are done
      if (st == 0) {
        st_release_cta(&S.prdone, 1);
        st_release_cta(&S.cdone, 1);
      }
      if (warp == NCW + 1 && lane == 0) TRACE(112);
    }
  }
#endif
#ifdef EDISP
  // Early role dispatch: the register split right after the routing count. Consumer warps 1-7 first run one dry A unit
  // through the consumer loop's own code (fetched now, while the SM has no weight bytes in flight: fetched later it
  // queues behind them, ~2-3 us), then copy the constants and build the pair lists (consumer_prologue); warp 0 builds
  // the schedule and requests the first weights; the support warps prefetch x to L2 and wait for the schedule.
  if (warp >= NCW) {
#ifndef EDISP4
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
#endif
    {
      const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
      const char* xb = reinterpret_cast<const char*>(p.x);
      for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - NCW * 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
           o += (size_t)(4 * 32) * 128)
        prefetch_l2(xb + o);
    }
    while (!ld_acquire_cta_c(&S.pdone)) __nanosleep(64);
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      __syncwarp();
    } else if (warp == W_HELP) {
      helper(p, S, lane);
#ifdef RED2
    } else if (warp == W_RED || warp == W_RED2) {
      reducer(p, S, part, bars_s, lane, warp == W_RED2);  // one copy of the code for both reducers
    } else if (warp > W_HELP) {
      // idle warps (whole-warpgroup register split)
#else
    } else if (warp == W_RED) {
      reducer(p, S, part, bars_s, lane);
#endif
    } else {
#ifdef WNB
      loader_wnb(p, S, descs, ring_s, bars_s, lane);
#else
      loader(p, S, descs, ring_s, bars_s, lane);
#endif
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
    if (warp == 0) {
      warp0_schedule(p, S, descs, ring_s, bars_s, lane);
      __syncwarp();
      if (lane == 0) st_release_cta(&S.pdone, 1);
      if (lane == 0) TRACE(1);
#ifdef EDISP4
      while (!ld_acquire_cta_c(&S.prdone) || !ld_acquire_cta_c(&S.cdone)) __nanosleep(32);
#endif
#ifndef PACK7
      if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
#endif
      asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // warps 1-7: constants copied, pair lists built
      if (lane == 0) TRACE(113);
    }
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    if (warp == 0 && lane == 0) TRACE(5);
#ifndef DBG_NOCOMBINE
    combine(p, S, ring, warp, lane);
#endif
    if (warp == 0 && lane == 0) TRACE(6);
  }
#else
#ifdef W0FIRST
  // warp 0's schedule code first in program order: it falls through from the routing count (sequential instruction
  // fetch on the start-up critical path) instead of jumping over the other warps' block
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
#endif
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
#ifndef W0FIRST
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
#endif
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
#ifdef RED2
    } else if (warp == W_RED || warp == W_RED2) {
      reducer(p, S, part, bars_s, lane, warp == W_RED2);  // one copy of the code for both reducers
    } else if (warp > W_HELP) {
      // idle warps (whole-warpgroup register split)
#else
    } else if (warp == W_RED) {
      reducer(p, S, part, bars_s, lane);
#endif
    } else {
#ifdef WNB
      loader_wnb(p, S, descs, ring_s, bars_s, lane);
#else
      loader(p, S, descs, ring_s, bars_s, lane);
#endif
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
#endif
  __syncthreads();
  if (tid == 0) {
    TRACE(7);
    TRACEV(125, clock64());
#ifdef DBG_B
    TRACEV(122, g_dbgb[blockIdx.x * 4]);
    TRACEV(123, g_dbgb[blockIdx.x * 4 + 1]);
    TRACEV(118, g_dbgb[blockIdx.x * 4 + 2]);
    TRACEV(119, g_dbgb[blockIdx.x * 4 + 3]);
    g_dbgb[blockIdx.x * 4] = 0;
    g_dbgb[blockIdx.x * 4 + 1] = 0;
    g_dbgb[blockIdx.x * 4 + 2] = 0;
    g_dbgb[blockIdx.x * 4 + 3] = 0;
#else
    TRACEV(120, n_items(S, 0));
    TRACEV(121, n_items(S, 1));
    TRACEV(122, S.nwb[0]);
    TRACEV(123, S.nwb[1]);
#endif
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");
  }
#if defined(MOE_TRACE) && defined(TRACE_SMEM)
  __syncthreads();
  if (tid < 128) g_trace[blockIdx.x * 128 + tid] = s_trace[tid];
#endif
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
EXTRA_FLAGS = ["-DWU2", "-DWSLOTU", "-DMOE_SUSP", "-DFASTD1", "-DMPL2", "-DIDXORD"]
BASE_FLAGS = ["-DCMPCT", "-DNOCNT", "-DMOE_CW", "-DEARLY2", "-DDEPTHF=2", "-DLTOUCH", "-DHTOUCH", "-DDQ_GRAB=1", "-DDQ_PER_CTA=6", "-DWMMA16", "-DDQ1_PER_CTA=1", "-DDQ1A"]


_BUILDS = {}


def _bucket(M):
    """smallest build that covers M tokens: 8 -> A units only, 16 / 32 -> W16 / W32 variants only, else all"""
    return 8 if M <= 8 else 32 if M <= 32 else 0


NCW16_A = False  # A-only builds (bs <= 32) with 16 consumer warps


CSC = True  # A-only builds read losslessly compressed scales (tools/patch_csc.py) when the weights fit
_CSC_ON = False


def _bucket_flags(b):
    # bs <= 8: A units only; bs <= 32: A units only, experts with more than 8 tokens in passes of 8 columns (no W path
    # in the binary: its code cost ~6% on W-free routings); larger batches: everything, compact W epilogues
    x = ["-DNCW16"] if NCW16_A else []
    c = ["-DCSC"] if _CSC_ON else []
    return ["-DDBG_NOW", "-DEARLYARR"] + x + c if b == 8 else ["-DDBG_NOW", "-DMPASS", "-DEARLYARR"] + x + c if b else ["-DWCE"]


def _module(M=0):
    b = _bucket(M) if M else 0
    if b not in _BUILDS:
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + (["-DMOE_TRACE"] if TRACE else []) + BASE_FLAGS + _bucket_flags(b) + EXTRA_FLAGS
        _BUILDS[b] = load_inline("muse_moe_v149" + (f"_b{b}" if b else "") + ("_csc" if b and _CSC_ON else "") + ("_trace" if TRACE else "") + "".join(re.sub(r"\W", "_", f.replace("-D", "_")) for f in EXTRA_FLAGS), cpp_sources=CPP_SRC + (TRACE_CPP if TRACE else ""),
                                 cuda_sources=CUDA_SRC + (TRACE_CU if TRACE else ""),
                                 functions=["moe_forward"] + (["get_trace"] if TRACE else []),
                                 extra_cuda_cflags=flags, verbose=False)
    return _BUILDS[b]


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


CSC_EXC = 256
CSC_CAP = (CSC_EXC - 16) // 2


def _csc_pack(wr):
    # old A-stage layout uint8 [n_mt, 32, 1152] -> CSC layout uint8 [n_mt, 34816 + CSC_EXC], fits
    n_mt = wr.shape[0]
    dev = wr.device
    codes = wr[:, :, :1024].reshape(n_mt, 32768)
    sb = wr[:, :, 1024:].reshape(n_mt, 8, 4, 32, 4).to(torch.int32)  # [m-tile, warp, granule of the warp, lane, byte]
    inwin = (sb >= 0xE0) & (sb <= 0xEF)
    exc = ~inwin
    ok = bool(((sb >= 0xC8) & (sb <= 0xF7)).all())
    v = torch.where(inwin, sb - 0xE0, sb & 7)
    wa = v[:, :, 0] | (v[:, :, 1] << 4)  # word 0: byte k = granule 0's byte k | granule 1's byte k << 4
    wb = v[:, :, 2] | (v[:, :, 3] << 4)
    nib = torch.stack([wa, wb], dim=3).to(torch.uint8).reshape(n_mt, 2048)  # [warp][lane][word][byte]
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1)
    g = torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    k = torch.arange(4, device=dev).view(1, 1, 1, 1, 4)
    wv = torch.arange(8, device=dev).view(1, 8, 1, 1, 1)
    ent = ((4 * wv + g) * 128 + lane * 4 + k) | (((sb >> 3) - 24) << 12)  # CSCL: stage position | E5 - 24
    cnt_w = exc.sum(dim=(2, 3, 4))
    tot = cnt_w.sum(dim=1)
    ok = ok and bool((tot <= CSC_CAP).all())
    excb = torch.zeros((n_mt, CSC_EXC), dtype=torch.uint8, device=dev)
    starts = torch.zeros((n_mt, 9), dtype=torch.int64, device=dev)
    starts[:, 1:] = torch.cumsum(cnt_w, dim=1)
    excb[:, 0] = (tot.clamp(max=CSC_CAP) & 255).to(torch.uint8)
    excb[:, 1] = (tot.clamp(max=CSC_CAP) >> 8).to(torch.uint8)
    e_all = ent[exc]  # m-tile, then warp order
    mt_idx = torch.nonzero(exc, as_tuple=True)[0]
    first = torch.zeros(n_mt + 1, dtype=torch.int64, device=dev)
    first[1:] = torch.cumsum(tot, 0)
    idx_in = torch.arange(e_all.numel(), device=dev) - first[mt_idx]
    keep = idx_in < CSC_CAP
    e16 = e_all[keep].to(torch.int32)
    off = 16 + 2 * idx_in[keep]
    excb[mt_idx[keep], off] = (e16 & 0xFF).to(torch.uint8)
    excb[mt_idx[keep], off + 1] = (e16 >> 8).to(torch.uint8)
    return torch.cat([codes, nib, excb], dim=1).contiguous(), ok


def prepare(weights: Weights):
    global _CSC_ON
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
    csc_ok = CSC
    if CSC:
        w1c = torch.empty((LOCAL, 512, 34816 + CSC_EXC), dtype=torch.uint8, device=device)
        w2c = torch.empty((LOCAL, 256, 34816 + CSC_EXC), dtype=torch.uint8, device=device)
        for e in range(LOCAL):
            w1c[e], ok1 = _csc_pack(w1[e])
            w2c[e], ok2 = _csc_pack(w2[e])
            csc_ok = csc_ok and ok1 and ok2
    _CSC_ON = csc_ok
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
    if csc_ok:
        state["w1c"], state["w2c"] = w1c, w2c
    import threading
    ths = [threading.Thread(target=_module, args=(m,)) for m in (1, 32)]
    for th in ths:
        th.start()
    _module()
    for th in ths:
        th.join()
    for m in (1, 32, 0):
        _module(m)  # raise here if a build failed
    torch.cuda.synchronize()
    try:
        _lab(state, _lab_start())
    except Exception as ex:  # diagnostics only
        print("lab failed:", repr(ex)[:400], flush=True)
    return state


# ---------------- lab: H200 A/B timing of compile-time variants + base timeline (diagnostics only, inside prepare) ------
LAB_VARIANTS = [('a8n', ['-DDBG_NOW', '-DEARLYARR', '-DMOE_SUSP', '-DFASTD1', '-DIDXORD']), ('a8nc', ['-DDBG_NOW', '-DEARLYARR', '-DMOE_SUSP', '-DFASTD1', '-DIDXORD', '-DCSC']), ('a8nP', ['-DDBG_NOW', '-DEARLYARR', '-DMOE_SUSP', '-DFASTD1', '-DIDXORD', '-DPACKSC', '-DACC4', '-DROTRED']), ('a8nPc', ['-DDBG_NOW', '-DEARLYARR', '-DMOE_SUSP', '-DFASTD1', '-DIDXORD', '-DPACKSC', '-DACC4', '-DROTRED', '-DCSC']), ('a32n', ['-DDBG_NOW', '-DMPASS', '-DEARLYARR', '-DMOE_SUSP', '-DMPL2']), ('a32nc', ['-DDBG_NOW', '-DMPASS', '-DEARLYARR', '-DMOE_SUSP', '-DMPL2', '-DCSC']), ('a32nP', ['-DDBG_NOW', '-DMPASS', '-DEARLYARR', '-DMOE_SUSP', '-DMPL2', '-DPACKSC', '-DACC4', '-DROTRED']), ('a32nPc', ['-DDBG_NOW', '-DMPASS', '-DEARLYARR', '-DMOE_SUSP', '-DMPL2', '-DPACKSC', '-DACC4', '-DROTRED', '-DCSC'])]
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
    # the decode-layer session's routing (busiest GPU of its judge-like router seed)
    "Ld32": (32, [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]),
    "Lv16": (128, [58, 34, 21, 15, 15, 13, 9, 4, 4, 3, 2, 2, 2, 1, 1, 1, 1]),
    "Lv32": (256, [106, 57, 35, 26, 24, 23, 20, 15, 10, 8, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 1]),
    # W-only routings: all 32 local experts with the same token count (every unit a W unit of one token variant)
    "W16a": (64, [16] * 32),
    "W32a": (128, [32] * 32),
    "W48a": (192, [48] * 32),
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


# judge-like routings: generate_input's 'normal' distribution (busiest-GPU rotation), seeds whose experts / 8-column
# passes / max / pairs sit at the median of 300 samples (computed offline with the reference's generator)
_JL_SEEDS = {"J8": (8, 20053), "J16": (16, 20127), "J32": (32, 20276), "J128": (128, 20221), "J256": (256, 20059)}
# shapes timed in the A/B table (the diag routings keep serving the analyzers)
_LAB_TIME_SHAPES = ["d1", "d16", "d32n", "v1", "v16", "v32", "J8", "J16", "J32", "J128", "J256", "W16a", "W32a", "W48a"]


def _jl_inputs(bs, seed, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    z = torch.randn((256,), generator=gen, device=device)
    u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"local_start": 0, "local_count": 32}}


def _all_shapes(names=None):
    for name in (names if names is not None else list(_DIAG_COUNTS) + list(_JL_SEEDS)):
        if name in _DIAG_COUNTS:
            bs, counts = _DIAG_COUNTS[name]
            yield name, bs, counts, _diag_inputs(bs, counts, "cuda")
        elif name in _JL_SEEDS:
            bs, seed = _JL_SEEDS[name]
            d = _jl_inputs(bs, seed)
            ids = d["topk_ids"].long().flatten()
            cnt = torch.bincount(ids[ids < 32], minlength=32)
            yield name, bs, sorted(cnt[cnt > 0].tolist(), reverse=True), d


def _lab_shapes():
    for name in _LAB_TIME_SHAPES:
        if name in _DIAG_COUNTS:
            bs, counts = _DIAG_COUNTS[name]
            yield name, bs, counts, _diag_inputs(bs, counts, "cuda")
        elif name in _JL_SEEDS:
            bs, seed = _JL_SEEDS[name]
            d = _jl_inputs(bs, seed)
            ids = d["topk_ids"].long().flatten()
            cnt = torch.bincount(ids[ids < 32], minlength=32)
            yield name, bs, sorted(cnt[cnt > 0].tolist(), reverse=True), d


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


BWSS_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ uint64_t pol(int hint) {
  uint64_t p;
  if (hint == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (hint == 3) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void tma(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t p, int hint) {
  if (hint == 0)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
  else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(p) : "memory");
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void stream(const uint8_t* buf, int nst, int stage, int slots, int pattern, int hint, int tsz, unsigned long long* tr) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bars = base + slots * stage;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int G = gridDim.x, b = blockIdx.x;
  if (threadIdx.x == 0) {
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const uint64_t p = pol(hint);
  auto chunk = [&](int i) -> const uint8_t* {
    if (pattern == 1) return buf + ((size_t)i * G + b) * stage;
    if (pattern == 2) { const int h = i & 1; return buf + ((size_t)b * 2 + h) * ((size_t)nst / 2 * stage) + (size_t)(i >> 1) * stage; }
    return buf + ((size_t)b * nst + i) * stage;
  };
  if (warp == 0 && lane == 0) {
    for (int i = 0; i < nst; i++) {
      const int s = i % slots;
      mbar_wait(bars + (slots + s) * 8, ((i / slots) & 1) ^ 1);
      mbar_expect_tx(bars + s * 8, stage);
      for (int off = 0; off < stage; off += tsz) tma(base + s * stage + off, chunk(i) + off, min(tsz, stage - off), bars + s * 8, p, hint);
    }
  } else if (warp == 1 && lane == 0) {
    for (int i = 0; i < nst; i++) {
      const int s = i % slots;
      mbar_wait(bars + s * 8, (i / slots) & 1);
      if (i < 64) tr[b * 64 + i] = gtime();
      mbar_arrive(bars + (slots + s) * 8);
    }
  }
}
void run(torch::Tensor buf, int nst, int stage, int slots, int pattern, int hint, int tsz, torch::Tensor tr) {
  const int smem = slots * stage + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<132, 64, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)buf.data_ptr(), nst, stage, slots, pattern, hint, tsz, (unsigned long long*)tr.data_ptr());
}
"""
BWSS_CPP = "void run(torch::Tensor buf, int nst, int stage, int slots, int pattern, int hint, int tsz, torch::Tensor tr);"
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
        if tag == "cc":
            _LAB_MODS[tag] = None  # analyzer only (_lab_cc), nothing to build
            return
        if tag == "clk":
            _LAB_MODS[tag] = load_inline("sub_lab145_clk", cpp_sources=CLK_CPP, cuda_sources=CLK_SRC, functions=["alu", "dram", "aloop", "tmas", "tmasx"],
                                         verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "bwss":
            _LAB_MODS[tag] = load_inline("sub_lab145_bwss", cpp_sources=BWSS_CPP, cuda_sources=BWSS_SRC, functions=["run"],
                                         verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "depth":
            _LAB_MODS[tag] = load_inline("sub_lab145_depth", cpp_sources="void run(torch::Tensor buf, long long per_sm, int stage, int slots, torch::Tensor hot, torch::Tensor cold, torch::Tensor tr, torch::Tensor lat, int nprobe, int pfd);",
                                         cuda_sources=DEPTH_SRC, functions=["run"], verbose=False,
                                         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "wloop":
            _LAB_MODS[tag] = load_inline("sub_lab145_wloop", cpp_sources="void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid);",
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
        _LAB_MODS[tag] = load_inline("sub_lab145_" + tag, cpp_sources=CPP_SRC + (TRACE_CPP if tr else "") +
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
        if "-DCSC" in fl:
            _CSCM.add(id(_LAB_MODS[tag]))  # compressed-scale weights (tools/patch_csc.py): state w1c / w2c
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
_CSCM = set()  # modules built with -DCSC (read state["w1c"] / state["w2c"])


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
                    state["w1c" if id(mod) in _CSCM else "w1"], state["w2c" if id(mod) in _CSCM else "w2"],
                    state["gs1"], state["gs2"], pw, state["inter"],
                    state["zbuf"], out, state["ctrl"], state["xp"], state["ip"], *extra, state["grid"], rr)
    return out


def _lab_only(tag):
    # a variant flag ONLY:a+b+c limits its analyzers (timelines) to those shapes (the run log keeps 16,000 characters)
    for t, f in LAB_VARIANTS:
        if t == tag:
            for x in f:
                if x.startswith("ONLY:"):
                    return set(x[5:].split("+"))
    return None


def _lab_timeline(mod, state, flush, tag):
    _only = _lab_only(tag)
    for name, bs, counts, d in _all_shapes():
        if _only is not None and name not in _only:
            continue
        if _only is None and (name in _JL_SEEDS or name.startswith("W")):
            continue  # judge-like / W-only shapes only when named (ONLY:...)
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _lab_call(mod, d, state)
        ev = []
        # back to back like the judge's loop (no host sync between replays: the SM clock stays at its loaded value,
        # ~1.97 GHz on the H200; a sync per replay let it drop to ~1.77-1.80); the trace is the last replay's
        evs = []
        for rep in range(8):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record()
            evs.append((a, b))
        torch.cuda.synchronize()
        ev = [a.elapsed_time(b) * 1e3 for a, b in evs[2:]]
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
        _evl = (f"{tag} {name:4s} ev {min(ev):6.1f} | routed {mm(1)} TMA0 {mm(110)} data0 {mm(2)} U0 {mm(10)} | W2data {mm(3, True)} | "
                f"done {mm(5, True)} | red {cmax(4)} | c126 {cmax(126)} c127 {cmax(127)} | comb {mm(6, True)} | end {mm(7, True)} | GHz {gs}")
        print(_evl, flush=True)
        if _only is not None:
            _LAB_KEY.append("key " + _evl)
        if tag.startswith("ft") and int(tr[:, 90].max()) >= t0:  # fine startup trace (tools/mkft.py): this run's stamps only
            def fm(i):
                v = tr[:, i]
                v = v[v >= t0]
                return f"{(v - t0).double().median().item() / 1000.0:.2f}" if v.numel() else "-"
            ftl = " ".join(f"{nm} {fm(i)}" for i, nm in [(90, "idsIss"), (91, "sync1"), (92, "idsIn"), (93, "cnt"), (94, "bo<"),
                                                       (102, "rk"), (103, "eb"), (104, "tma<"), (111, "TMA0"), (95, "bo>"), (105, "cr<"), (106, "cr>"), (115, "tma1"), (96, "cpaw1"), (112, "pairs"), (1, "sync"),
                                                       (97, "prod"), (98, "load"), (99, "ldesc0"), (113, "cloop"), (100, "B0"),
                                                       (10, "U0"), (101, "red0"), (11, "U1"), (12, "U2"), (13, "U3"), (14, "U4")])
            print(f"{tag} {name:4s} ft {ftl}", flush=True)
            _LAB_KEY.append(f"key {tag} {name:4s} ft {ftl}")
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
                    _ln = (f"{tag} {name:4s} reducer units {n_}: mean period {agg['dur']/n_:.2f} us = pfull wait {agg['pf']/n_:.2f} + sum "
                           f"{agg['sm']/n_:.2f} + epilogue {agg['ep']/n_:.2f} (epilogue p50 {eps[len(eps)//2]:.2f} p90 {eps[int(len(eps)*0.9)]:.2f} max {eps[-1]:.2f})")
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
            if "wt" in tag and name in ("d16", "d16n", "d32", "d32n", "v16", "v32", "J128", "J256"):
                # MOE_WT: per stage of each CTA's first W unit (warp 0): full-barrier wait | compute (clock64 cycles)
                _byn = {}
                for b in range(132):
                    _nv = int(tr[b, 92])
                    if _nv not in (16, 32, 48, 64):
                        continue
                    for _st in range(2, 32):
                        _v = int(tr[b, 60 + _st])
                        if _v <= 0:
                            continue
                        _byn.setdefault(_nv, []).append(((_v >> 20) & 0xFFFFF, _v & 0xFFFFF))
                if _byn:
                    def _q(xs, f):
                        xs = sorted(xs)
                        return xs[min(len(xs) - 1, int(f * len(xs)))]
                    _ln = f"{tag} {name:4s} W stages (first W unit, warp 0, stages 2-31; cycles): " + " | ".join(
                        f"N{nv}: n {len(v)} wait p50 {_q([a for a, _ in v], 0.5)} p90 {_q([a for a, _ in v], 0.9)} mean "
                        f"{sum(a for a, _ in v) / len(v):.0f}, compute p50 {_q([c for _, c in v], 0.5)} mean {sum(c for _, c in v) / len(v):.0f}"
                        for nv, v in sorted(_byn.items()))
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
            if "wu" in tag and name in ("d16", "d16n", "d32", "d32n", "v16", "v32", "J128", "J256", "W16a", "W32a", "W48a"):
                # MOE_WU (sub_v128wu): per W unit of warp 0 (first 8 per CTA): unit start | stage-0 data | loop end |
                # epilogue end | post end (globaltimer), meta nv | kind << 8; plus the first unit's stages 0-1 (MOE_WT)
                import statistics as _st
                _cls = {}
                for b in range(132):
                    for k in range(8):
                        _t = [int(tr[b, 10 + 5 * k + j]) for j in range(5)]
                        _m = int(tr[b, 50 + k])
                        if _m <= 0 or min(_t) < t0 or max(_t) - t0 > 10 ** 7:
                            continue
                        _cls.setdefault((((_m >> 8) & 15), _m & 255), []).append(
                            [(_t[1] - _t[0]) / 1000.0, (_t[2] - _t[1]) / 1000.0, (_t[3] - _t[2]) / 1000.0, (_t[4] - _t[3]) / 1000.0, (_t[4] - _t[0]) / 1000.0])
                # the W loop's own clock: clock64 at stage-0 data / loop end (slots 93 + 2k, 94 + 2k) over the same span in ns
                _gz = {}
                for b in range(132):
                    for k in range(8):
                        _m = int(tr[b, 50 + k])
                        c0_, c1_ = int(tr[b, 93 + 2 * k]), int(tr[b, 94 + 2 * k])
                        n0_, n1_ = int(tr[b, 10 + 5 * k + 1]), int(tr[b, 10 + 5 * k + 2])
                        if _m <= 0 or c1_ <= c0_ or n1_ <= n0_ or n1_ - n0_ > 10 ** 6:
                            continue
                        _gz.setdefault((((_m >> 8) & 15), _m & 255), []).append((c1_ - c0_) / (n1_ - n0_))
                if _gz:
                    _ln = f"{tag} {name:4s} W-loop clock (GHz, p10/p50/p90): " + " | ".join(
                        f"{'W13' if _k == 3 else 'W2'} N{_nv} n{len(_v)} {sorted(_v)[len(_v) // 10]:.3f}/{sorted(_v)[len(_v) // 2]:.3f}/{sorted(_v)[len(_v) * 9 // 10]:.3f}"
                        for (_k, _nv), _v in sorted(_gz.items()))
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
                _parts = []
                for (_k, _nv), _v in sorted(_cls.items()):
                    _md = [_st.median([x[i] for x in _v]) for i in range(5)]
                    _parts.append(f"{'W13' if _k == 3 else 'W2'} N{_nv} n{len(_v)}: s0 {_md[0]:.2f} loop {_md[1]:.2f} ({_md[1] * 1000 / 31:.0f} ns/st) "
                                  f"epi {_md[2]:.2f} post {_md[3]:.2f} tot {_md[4]:.2f}")
                if _parts:
                    _ln = f"{tag} {name:4s} W units (us, median): " + " | ".join(_parts)
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
                _s01 = {}
                for b in range(132):
                    _nv = int(tr[b, 92])
                    for _st2 in (0, 1, 2):
                        _v = int(tr[b, 60 + _st2])
                        if _v > 0 and _nv in (16, 32, 48, 64):
                            _s01.setdefault((_nv, _st2), []).append(((_v >> 20) & 0xFFFFF, _v & 0xFFFFF))
                if _s01:
                    _ln = f"{tag} {name:4s} first W unit stages 0-2 (wait/compute cycles, median): " + " | ".join(
                        f"N{nv} s{st}: {_st.median([a for a, _ in v]):.0f}/{_st.median([c for _, c in v]):.0f}" for (nv, st), v in sorted(_s01.items()))
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
            if "wx" in tag:
                # MOE_WX: per W unit of warp 0 (first 8 per CTA): stage waits / computes summed over the unit's 32 stages
                # (clock64, slot 60 + k), with the unit's kind / N (slot 50 + k) and start (globaltimer, slot 10 + 5 k)
                import statistics as _st
                _wx = {}
                _t1 = 0
                for b in range(132):
                    for k in range(8):
                        _m, _v, _ts = int(tr[b, 50 + k]), int(tr[b, 60 + k]), int(tr[b, 10 + 5 * k])
                        if _m <= 0 or _v <= 0 or _ts < t0 or _ts - t0 > 10 ** 7:
                            continue
                        _t1 = max(_t1, _ts - t0)
                        _wx.setdefault((((_m >> 8) & 15), _m & 255), []).append(((_v >> 32) / 32.0, (_v & 0xFFFFFFFF) / 32.0, k, (_ts - t0) / 1000.0))
                _parts = []
                for (_k, _nv), _v in sorted(_wx.items()):
                    _e = [x for x in _v if x[3] < _t1 / 2000.0]
                    _l = [x for x in _v if x[3] >= _t1 / 2000.0]
                    _f = lambda xs, i: _st.median([x[i] for x in xs]) if xs else float('nan')
                    _parts.append(f"{'W13' if _k == 3 else 'W2'} N{_nv} n{len(_v)} wait/comp {_f(_v, 0):.0f}/{_f(_v, 1):.0f} "
                                  f"(1st unit {_f([x for x in _v if x[2] == 0], 0):.0f}/{_f([x for x in _v if x[2] == 0], 1):.0f}, "
                                  f"later {_f([x for x in _v if x[2] > 0], 0):.0f}/{_f([x for x in _v if x[2] > 0], 1):.0f}; "
                                  f"early half {_f(_e, 0):.0f}/{_f(_e, 1):.0f} late {_f(_l, 0):.0f}/{_f(_l, 1):.0f})")
                if _parts:
                    _ln = f"{tag} {name:4s} W stage cycles per unit (median per stage, wait/compute): " + " | ".join(_parts)
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
            if "wsc" in tag and name in ("d1", "v1", "d16n", "d32n", "d16", "d32", "v16", "v32"):
                # MOE_WSC: per phase, same-run A items: stage_mma cycles / ns and whole-item cycles / ns (sum over warps)
                _q = [[0.0] * 5 for _ in range(2)]
                for b in range(132):
                    for w_ in range(8):
                        for ph_ in range(2):
                            for k_ in range(5):
                                _q[ph_][k_] += float(int(tr[b, 10 + 10 * w_ + 5 * ph_ + k_]))
                _parts = []
                for ph_ in range(2):
                    mc, mt, ic, it_, n_ = _q[ph_]
                    if n_ > 0 and mt > 0 and it_ > 0:
                        _parts.append(f"ph{ph_}: items/CTA {n_ / 8 / 132:.1f} item {it_ / n_:.0f} ns {ic / n_:.0f} cyc ({ic / it_:.3f} GHz)"
                                      f" mma {mt / max(n_, 1):.0f} ns {mc / max(n_, 1):.0f} cyc ({mc / mt:.3f} GHz)")
                _ln = f"{tag} {name:4s} same-run A items: " + " | ".join(_parts)
                print(_ln, flush=True)
                _LAB_KEY.append("key " + _ln)
            if "ws" in tag and "wsc" not in tag and name in ("d1", "v1", "d16n", "d32n", "d16", "d32", "v16", "v32"):
                # per A item means (sub_v128ws: slot 60 + w = A items of warp w): data wait, B, stage_mma + arrive, post (ns)
                _tot = [[0.0] * 5 for _ in range(8)]
                for b in range(132):
                    for w_ in range(8):
                        _n = int(tr[b, 60 + w_])
                        if _n <= 0 or _n > 1000:
                            continue
                        for q_ in range(4):
                            _tot[w_][q_] += int(tr[b, 10 + 4 * w_ + q_])
                        _tot[w_][4] += _n
                _ln = f"{tag} {name:4s} per A item (ns, dw/B/mma/post): " + " | ".join(
                    f"w{w_}:{_tot[w_][0] / max(_tot[w_][4], 1):.0f}/{_tot[w_][1] / max(_tot[w_][4], 1):.0f}/{_tot[w_][2] / max(_tot[w_][4], 1):.0f}/"
                    f"{_tot[w_][3] / max(_tot[w_][4], 1):.0f}" for w_ in range(8)) + f" | items/CTA {_tot[0][4] / 132:.1f}"
                print(_ln, flush=True)
                _LAB_KEY.append("key " + _ln)
            if "i2" in tag and name in ("d1", "d1x2", "v1", "d16", "d16n", "d32n", "d32", "v16", "v32", "J8", "J16", "J32", "J128", "J256"):
                # per-A-item breakdown (MOE_IT2 builds): end time (32 bits) | flags (ph1, key change) | data wait | B load |
                # partial-buffer wait (32 ns units)
                T32 = (1 << 32) - 1
                tot = {"n": 0, "slow": 0, "dur": 0.0, "dw": 0.0, "bl": 0.0, "pw": 0.0, "sdur": 0.0, "sdw": 0.0, "sbl": 0.0, "spw": 0.0}
                cls = {}  # (phase, key change, first-of-phase) -> [n, B sum, dw sum, slow n, dur sum]
                worst = []
                for b in range(132):
                    prev = None
                    seen1 = False
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v == 0:
                            break
                        te = (v >> 32) & T32
                        if (v & 0x3FFFFFFF) == 0x3FFFFFFF:  # W unit marker (IT2 builds): only its end time
                            prev = te
                            continue
                        fl = (v >> 30) & 3
                        dw, bl, pw = ((v >> 20) & 1023) * 0.032, ((v >> 10) & 1023) * 0.032, (v & 1023) * 0.032
                        if prev is not None:
                            du = ((te - prev) & T32) / 1000.0
                            if du > 50:
                                break
                            tot["n"] += 1; tot["dur"] += du; tot["dw"] += dw; tot["bl"] += bl; tot["pw"] += pw
                            if du > 1.5:
                                tot["slow"] += 1; tot["sdur"] += du; tot["sdw"] += dw; tot["sbl"] += bl; tot["spw"] += pw
                                worst.append((du, b, k, dw, bl, pw))
                            ph, kc = fl & 1, fl >> 1
                            first1 = ph == 1 and not seen1
                            key_ = (ph, kc, first1)
                            c_ = cls.setdefault(key_, [0, 0.0, 0.0, 0, 0.0])
                            c_[0] += 1; c_[1] += bl; c_[2] += dw; c_[3] += du > 1.5; c_[4] += du
                            if ph == 1:
                                seen1 = True
                        prev = te
                if tot["n"]:
                    n_ = tot["n"]
                    _ln = (f"{tag} {name:4s} items {n_} mean {tot['dur']/n_:.2f} us (data wait {tot['dw']/n_:.2f}, B {tot['bl']/n_:.2f}, "
                           f"post wait {tot['pw']/n_:.2f}) | slow (>1.5 us) {tot['slow']} = {tot['slow']/n_*100:.1f}%: sum/CTA "
                           f"{tot['sdur']/132:.1f} us (data wait {tot['sdw']/132:.1f}, B {tot['sbl']/132:.1f}, post wait {tot['spw']/132:.1f})")
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
                    _nm = {(0, 0, False): "ph0 same", (0, 1, False): "ph0 SWITCH", (1, 0, False): "ph1 same", (1, 1, False): "ph1 SWITCH",
                           (1, 1, True): "ph1 FIRST", (1, 0, True): "ph1 first(same)"}
                    _ln = f"{tag} {name:4s} B by class: " + " | ".join(
                        f"{_nm.get(k_, str(k_))} n/CTA {c_[0]/132:.1f} item {c_[4]/c_[0]:.2f} B {c_[1]/c_[0]:.2f} dw {c_[2]/c_[0]:.2f} "
                        f"Bsum/CTA {c_[1]/132:.2f} slow {c_[3]/132:.1f}" for k_, c_ in sorted(cls.items()))
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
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
            if "it" in tag and name in ("d16", "d32", "v16", "v32", "J16", "J32", "J128", "J256"):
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


def _lab_bwss(m):
    import statistics
    emit = lambda ln: (print(ln, flush=True), _LAB_KEY.append(ln))
    NB = 64 * 36864  # bytes per SM (64 stages of 36 KB)
    buf = torch.randint(0, 255, (132 * NB + (1 << 20),), dtype=torch.uint8, device="cuda")
    fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    tr = torch.zeros(132 * 64, dtype=torch.int64, device="cuda")
    SKIP = 8
    cfgs = [  # (stage, slots, pattern, hint, tsz)
        (36864, 2, 0, 1, 36864), (36864, 3, 0, 1, 36864), (36864, 4, 0, 1, 36864), (36864, 6, 0, 1, 36864),
        (36864, 4, 0, 0, 36864), (36864, 4, 0, 3, 36864), (36864, 2, 1, 1, 36864), (36864, 4, 1, 1, 36864),
        (36864, 4, 2, 1, 36864), (36864, 4, 0, 1, 9216), (73728, 2, 0, 1, 73728), (18432, 8, 0, 1, 18432),
    ]
    for stage, slots, pattern, hint, tsz in cfgs:
        nst = NB // stage
        ss, tot = [], []
        for rep in range(5):
            fl.sum(); torch.cuda.synchronize()
            tr.zero_()
            m.run(buf, nst, stage, slots, pattern, hint, tsz, tr)
            torch.cuda.synchronize()
            t = tr.view(132, 64)[:, :min(nst, 64)].double()
            last = min(nst, 64) - 1
            sk = max(1, min(SKIP * 36864 // stage, last - 4))
            # aggregate steady rate: all SMs' bytes between their stage sk and last, over the common window
            # common window [A, B] where every SM is past its ramp and not yet done: bytes completed inside it
            A, B = t[:, sk].max().item(), t[:, last].min().item()
            if B > A:
                inside = ((t > A) & (t <= B)).sum().item()
                ss.append(inside * stage / ((B - A) * 1e-9) / 1e12)
            tot.append(132 * (last + 1) * stage / ((t[:, last].max() - t[:, 0].min()).item() * 1e-9) / 1e12)
        emit(f"bwss stage {stage // 1024:3d}KB x{slots} pat {pattern} hint {hint} tma {tsz // 1024:2d}KB: steady {statistics.median(ss):.3f} TB/s "
             f"(common window), incl. ramp {statistics.median(tot):.3f}")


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


def _lab_cc(state, flush):
    """cold-code cost: call B (experts shifted by 16: cold weights) right after the flush vs right after a call A on
    the unshifted experts (code warm in L2 and the SMs' i-caches, B's weights still cold); base module and each
    timed variant built for the shape"""
    import statistics
    mods = [("base", _module())] + [(t, _LAB_MODS[t]) for t, f in LAB_VARIANTS
                                    if not isinstance(_LAB_MODS.get(t), Exception) and _LAB_MODS.get(t) is not None
                                    and not any(x.startswith("-DMOE_") or x.startswith("SRC:") for x in f)
                                    and t not in ("wloop", "depth", "bwss", "ctl", "clk")]
    _names = _lab_only("cc") or ("d1", "d1x4", "v1", "d16n", "d32n", "Ld32")
    for name, bs, counts, dA in _all_shapes([n for n in _names if n in _DIAG_COUNTS or n in _JL_SEEDS]):
        dB = dict(dA)
        ids = dA["topk_ids"].clone()
        loc = ids < 32
        ids[loc] = (ids[loc] + 16) % 32
        dB["topk_ids"] = ids
        res = []
        for tag, mod in mods:
            _fl = [f for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2]
            if "-DDBG_NOW" in _fl and (bs > 32 if "-DMPASS" in _fl else max(counts) > 8):
                continue
            if any(f.startswith("-DWMAX_NV=") and max(counts) > int(f.split("=")[1]) for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2):
                continue
            for _ in range(2):
                _lab_call(mod, dA, state); _lab_call(mod, dB, state)
            torch.cuda.synchronize()
            gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(gA):
                _lab_call(mod, dA, state)
            with torch.cuda.graph(gB):
                _lab_call(mod, dB, state)
            cold, warm = [], []
            for rep in range(24):
                for mode in ((0, 1) if rep % 2 == 0 else (1, 0)):
                    flush.sum()
                    if mode == 1:
                        gA.replay()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); gB.replay(); b.record()
                    torch.cuda.synchronize()
                    (cold if mode == 0 else warm).append(a.elapsed_time(b) * 1e3)
            c, wm = statistics.median(cold), statistics.median(warm)
            res.append(f"{tag} {c:6.1f}/{wm:6.1f} ({c - wm:4.1f})")
            del gA, gB
        _ln = f"cc {name:4s} cold/warm-code (diff) us: " + " | ".join(res)
        print(_ln, flush=True)
        _LAB_KEY.append(_ln)


CLK_SRC = r"""
#include <torch/extension.h>
#include <stdint.h>
__global__ void __launch_bounds__(384, 1) alu_k(unsigned* out, long long iters) {
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  unsigned a = threadIdx.x * 0x9E3779B9u, b = blockIdx.x + 1, c = 0x81C081C0u, d = 0x3f803f80u, e = 7;
  for (long long i = 0; i < iters; i++) {
    a = __funnelshift_l(a, b, 10) ^ c;
    b = (a & 0x001B001Bu) * 0x1084u + b;
    unsigned t;
    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(t) : "r"(a), "r"(d));
    d ^= t & 0x00FF00FFu;
    c += a ^ b;
    e = (e << 3) ^ (c >> 5) ^ t;
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = a ^ b ^ c ^ d ^ e;
  if (threadIdx.x == 0) {
    out[132 * 384 + blockIdx.x * 4] = (unsigned)(c1 - c0); out[132 * 384 + blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[132 * 384 + blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[132 * 384 + blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
  }
}
__global__ void __launch_bounds__(384, 1) dram_k(const int4* __restrict__ src, long long n16, int reps, unsigned* out) {
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  const long long per = n16 / gridDim.x;
  const int4* p = src + per * blockIdx.x;
  int4 acc = make_int4(0, 0, 0, 0);
  for (int r = 0; r < reps; r++) {
    for (long long i = threadIdx.x; i + 7 * 384 < per; i += 8 * 384) {
      int4 v[8];
#pragma unroll
      for (int u = 0; u < 8; u++) v[u] = __ldcs(p + i + u * 384);
#pragma unroll
      for (int u = 0; u < 8; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; acc.z ^= v[u].z; acc.w ^= v[u].w; }
    }
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
  }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678) out[132 * 4] = 1;
}
// the kernel's A loop on shared-resident data: MODE 0 decode + HMMA (stage_mma), 1 decode only, 2 HMMA only;
// DRAMCTAS > 0: CTAs below it stream DRAM instead (a chip-wide clock shows on every SM)
__device__ __forceinline__ uint32_t ck_hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t ck_scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t ck_sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void ck_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int MODE>
__global__ void __launch_bounds__(384, 1) aloop_k(const unsigned char* src, const int4* dsrc, long long dn16, int dctas, int iters,
                                                 unsigned* out) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  unsigned long long g0, g1;
  if (blockIdx.x < dctas) {  // DRAM stream CTA
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
    const long long c0 = clock64();
    const long long per = dn16 / dctas;
    const int4* p = dsrc + per * blockIdx.x;
    int4 acc = make_int4(0, 0, 0, 0);
    unsigned long long gn;
    do {
      for (long long i = threadIdx.x; i + 7 * 384 < per; i += 8 * 384) {
        int4 v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = __ldcs(p + i + u * 384);
#pragma unroll
        for (int u = 0; u < 8; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; }
      }
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gn));
    } while (gn - g0 < (unsigned long long)iters * 1000ull);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
    const long long c1 = clock64();
    if (threadIdx.x == 0) {
      out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
      out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32) | ((acc.x ^ acc.y) == 7 ? 0x80000000u : 0);
    }
    return;
  }
  for (int i = threadIdx.x; i < 32 * 1152 / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(src)[i];
  __syncthreads();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  float tot = 0.f;
  uint32_t x = 0;
  if (warp < 8) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane * 0x00010001u, j, 0x3f803f80u, 2); bq[j][1] = make_uint4(j, lane, 3, 0x3f803f80u); }
    unsigned long long gn;
    do {
      for (int u = 0; u < 64; u++) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned char* piece = sm + warp * 4 * 1152;
#pragma unroll
        for (int G = 0; G < 4; G++) {
          const unsigned char* gr = piece + G * 1152;
          uint32_t sw;
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sw) : "r"((unsigned)__cvta_generic_to_shared(gr + 1024 + lane * 4)));
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * G + jj;
            uint4 q4;
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q4.x), "=r"(q4.y), "=r"(q4.z), "=r"(q4.w)
                         : "r"((unsigned)__cvta_generic_to_shared(gr + jj * 512 + lane * 16)));
            const uint32_t Sg = ck_scale2(sw, jj * 2), Sh = ck_scale2(sw, jj * 2 + 1);
#pragma unroll
            for (int s = 0; s < 4; s++) {
              uint32_t a0, a1, a2, a3;
              const uint32_t q = ck_sel4(q4, s);
              if (MODE == 2) { a0 = q; a1 = q ^ Sg; a2 = q ^ Sh; a3 = q; }
              else {
                a0 = ck_hmul2(q & 0x81C081C0u, Sg);
                a1 = ck_hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
                a2 = ck_hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
                a3 = ck_hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
              }
              const uint4& b = bq[j][s >> 1];
              if (MODE == 1) { asm volatile("" :: "r"(a0), "r"(a1), "r"(a2), "r"(a3)); x += a0 + a3; continue; }
              ck_mma((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
            }
          }
        }
        tot += acc[0] + acc2[1];
      }
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gn));
    } while (gn - g0 < (unsigned long long)iters * 1000ull);
  }
  __syncthreads();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
  }
  if (tot == 1.2345f && x == 7) out[132 * 4] = 1;
}
// TMA weight stream like the kernel's A path: 36 KB bulk copies into a 4-slot ring (thread 0 of warp 8), 8 consumer
// warps wait for each slot, optionally run the A loop on it (COMP), and release it; runs for `us` microseconds
__device__ __forceinline__ void ck_mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void ck_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void ck_mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void ck_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
template <int COMP>
__global__ void __launch_bounds__(384, 1) tmas_k(const uint8_t* buf, long long nchunks, int us, unsigned* out) {
  constexpr bool CPA = COMP == 5, LDG = COMP == 6;
  extern __shared__ __align__(128) unsigned char sm[];
  constexpr int ST = 36864, SL = 4;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm), bars = base + SL * ST;
  volatile int* stop = reinterpret_cast<volatile int*>(sm + SL * ST + 2 * SL * 8);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < SL; s++) { ck_mbar_init(bars + s * 8, CPA ? 32 : 1); ck_mbar_init(bars + (SL + s) * 8, 8); }
    *stop = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  long long done = 0;
  if (warp == 8 && !LDG && (CPA || lane == 0)) {
    for (long long i = 0;; i++) {
      const int s = (int)(i % SL);
      ck_mbar_wait(bars + (SL + s) * 8, (unsigned)(((i / SL) & 1) ^ 1));
      unsigned long long gn;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gn));
      const bool last = gn - g0 > (unsigned long long)us * 1000ull;
      if (last && lane == 0) *stop = 1;
      const uint8_t* src = buf + ((blockIdx.x * 977 + i) % nchunks) * (long long)ST;
      if (CPA) {
        for (int o = lane * 16; o < ST; o += 512)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + s * ST + o), "l"(src + o) : "memory");
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bars + s * 8) : "memory");
      } else {
        ck_mbar_expect_tx(bars + s * 8, ST);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"(base + s * ST), "l"(src), "r"(ST), "r"(bars + s * 8) : "memory");
      }
      if (last) break;
    }
  } else if (warp < 8) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane * 0x00010001u, j, 0x3f803f80u, 2); bq[j][1] = make_uint4(j, lane, 3, 0x3f803f80u); }
    float tot = 0.f;
    uint4 pq[8];  // LDG mode: this warp's 32 words of the next unit, loaded one unit ahead
    uint32_t psw[4];
    auto ldg_unit = [&](long long i) {
      const uint8_t* src = buf + ((blockIdx.x * 977 + i) % nchunks) * (long long)ST + warp * 4 * 1152;
#pragma unroll
      for (int G = 0; G < 4; G++) {
        psw[G] = __ldcs(reinterpret_cast<const unsigned*>(src + G * 1152 + 1024 + lane * 4));
#pragma unroll
        for (int jj = 0; jj < 2; jj++) pq[2 * G + jj] = __ldcs(reinterpret_cast<const uint4*>(src + G * 1152 + jj * 512 + lane * 16));
      }
    };
    if (LDG) ldg_unit(0);
    for (long long i = 0;; i++) {
      const int s = (int)(i % SL);
      uint4 cq[8];
      uint32_t csw[4];
      if (LDG) {
#pragma unroll
        for (int k = 0; k < 8; k++) cq[k] = pq[k];
#pragma unroll
        for (int k = 0; k < 4; k++) csw[k] = psw[k];
        ldg_unit(i + 1);
      } else {
        ck_mbar_wait(bars + s * 8, (unsigned)((i / SL) & 1));
      }
      if (COMP) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
        uint32_t xs = 0;
        const unsigned char* piece = sm + s * ST + warp * 4 * 1152;
#pragma unroll
        for (int G = 0; G < 4; G++) {
          const unsigned char* gr = piece + G * 1152;
          const uint32_t sw = LDG ? csw[G] : *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * G + jj;
            const uint4 q4 = LDG ? cq[2 * G + jj] : *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
            if (COMP == 4) { xs ^= q4.x ^ q4.y ^ q4.z ^ q4.w ^ sw; continue; }
            const uint32_t Sg = ck_scale2(sw, jj * 2), Sh = ck_scale2(sw, jj * 2 + 1);
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
              const uint32_t q = ck_sel4(q4, s4);
              uint32_t a0, a1, a2, a3;
              if (COMP == 3) { a0 = q; a1 = q ^ Sg; a2 = q ^ Sh; a3 = q; }
              else {
                a0 = ck_hmul2(q & 0x81C081C0u, Sg);
                a1 = ck_hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
                a2 = ck_hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
                a3 = ck_hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
              }
              if (COMP == 2) { asm volatile("" :: "r"(a0), "r"(a1), "r"(a2), "r"(a3)); xs += a0 + a3; continue; }
              const uint4& b = bq[j][s4 >> 1];
              ck_mma((s4 & 1) ? acc2 : acc, a0, a1, a2, a3, (s4 & 1) ? b.z : b.x, (s4 & 1) ? b.w : b.y);
            }
          }
        }
        tot += acc[0] + acc2[1] + (float)(xs & 1);
      }
      __syncwarp();
      if (!LDG && lane == 0) ck_mbar_arrive(bars + (SL + s) * 8);
      done++;
      if (LDG) {
        unsigned long long gn;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gn));
        if (gn - g0 > (unsigned long long)us * 1000ull) break;
      } else if (*stop && i >= 8) break;  // (the producer's last request may still land: harmless, the CTA waits below)
    }
    if (tot == 1.2345f) out[132 * 4] = 1;
  }
  __syncthreads();
  // the producer's last copy must land before the CTA exits
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
    out[132 * 4 + 1 + blockIdx.x] = (unsigned)done;
  }
}
// cluster-remote TMA: 2-CTA clusters, each CTA's producer streams 36 KB units into the PARTNER's ring (remote
// arrive.expect_tx + TMA into the partner's shared memory window); the consumers run the A loop on their own ring
// (filled by the partner) and release slots on the partner's empty barriers. Fixed unit count (no stop flag).
template <int COMP>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) tmasx_k(const uint8_t* buf, long long nchunks, long long nunits, unsigned* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  constexpr int ST = 36864, SL = 4;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm), bars = base + SL * ST;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const uint32_t peer = rank ^ 1u;
  if (threadIdx.x == 0) {
    for (int s = 0; s < SL; s++) { ck_mbar_init(bars + s * 8, 1); ck_mbar_init(bars + (SL + s) * 8, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  auto remote = [&](uint32_t a) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(peer)); return r; };
  auto wait_cl = [&](uint32_t bar, unsigned par) {
    asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
                 ::"r"(bar), "r"(par) : "memory");
  };
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  long long done = 0;
  if (warp == 8 && lane == 0) {
    for (long long i = 0; i < nunits; i++) {
      const int s = (int)(i % SL);
      wait_cl(bars + (SL + s) * 8, (unsigned)(((i / SL) & 1) ^ 1));  // the peer's consumers released its slot s
      const uint32_t rfull = remote(bars + s * 8), rdst = remote(base + s * ST);
      asm volatile("mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%0], %1;" ::"r"(rfull), "r"(ST) : "memory");
      const uint8_t* src = buf + ((blockIdx.x * 977 + i) % nchunks) * (long long)ST;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(rdst), "l"(src), "r"(ST), "r"(rfull) : "memory");
    }
  } else if (warp < 8) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane * 0x00010001u, j, 0x3f803f80u, 2); bq[j][1] = make_uint4(j, lane, 3, 0x3f803f80u); }
    float tot = 0.f;
    for (long long i = 0; i < nunits; i++) {
      const int s = (int)(i % SL);
      wait_cl(bars + s * 8, (unsigned)((i / SL) & 1));
      if (COMP) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned char* piece = sm + s * ST + warp * 4 * 1152;
#pragma unroll
        for (int G = 0; G < 4; G++) {
          const unsigned char* gr = piece + G * 1152;
          const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * G + jj;
            const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
            const uint32_t Sg = ck_scale2(sw, jj * 2), Sh = ck_scale2(sw, jj * 2 + 1);
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
              const uint32_t q = ck_sel4(q4, s4);
              uint32_t a0, a1, a2, a3;
              if (COMP == 3) { a0 = q; a1 = q ^ Sg; a2 = q ^ Sh; a3 = q; }
              else {
                a0 = ck_hmul2(q & 0x81C081C0u, Sg);
                a1 = ck_hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
                a2 = ck_hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
                a3 = ck_hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
              }
              const uint4& b = bq[j][s4 >> 1];
              ck_mma((s4 & 1) ? acc2 : acc, a0, a1, a2, a3, (s4 & 1) ? b.z : b.x, (s4 & 1) ? b.w : b.y);
            }
          }
        }
        tot += acc[0] + acc2[1];
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote(bars + (SL + s) * 8)) : "memory");
      done++;
    }
    if (tot == 1.2345f) out[132 * 4] = 1;
  }
  __syncthreads();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
    out[132 * 4 + 1 + blockIdx.x] = (unsigned)done;
  }
}
void tmasx(torch::Tensor buf, int64_t comp, int64_t nunits, torch::Tensor out) {
  const int smem = 4 * 36864 + 2 * 4 * 8 + 16;
  const long long nchunks = buf.numel() / 36864;
#define TMASX_L(C) if (comp == C) { cudaFuncSetAttribute(tmasx_k<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    tmasx_k<C><<<132, 384, smem>>>((const uint8_t*)buf.data_ptr(), nchunks, nunits, (unsigned*)out.data_ptr()); }
  TMASX_L(0) TMASX_L(1) TMASX_L(3)
}
void tmas(torch::Tensor buf, int64_t comp, int64_t us, torch::Tensor out) {
  const int smem = 4 * 36864 + 2 * 4 * 8 + 16;
  const long long nchunks = buf.numel() / 36864;
#define TMAS_L(C) if (comp == C) { cudaFuncSetAttribute(tmas_k<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    tmas_k<C><<<132, 384, smem>>>((const uint8_t*)buf.data_ptr(), nchunks, (int)us, (unsigned*)out.data_ptr()); }
  TMAS_L(0) TMAS_L(1) TMAS_L(2) TMAS_L(3) TMAS_L(4) TMAS_L(5) TMAS_L(6)
}
void aloop(torch::Tensor src, torch::Tensor dsrc, int64_t mode, int64_t dctas, int64_t us, torch::Tensor out) {
  const int smem = 32 * 1152;
  const unsigned char* s = (const unsigned char*)src.data_ptr(); const int4* d = (const int4*)dsrc.data_ptr();
  const long long dn = dsrc.numel() / 16; unsigned* o = (unsigned*)out.data_ptr();
  if (mode == 0) aloop_k<0><<<132, 384, smem>>>(s, d, dn, (int)dctas, (int)us, o);
  if (mode == 1) aloop_k<1><<<132, 384, smem>>>(s, d, dn, (int)dctas, (int)us, o);
  if (mode == 2) aloop_k<2><<<132, 384, smem>>>(s, d, dn, (int)dctas, (int)us, o);
}
void dram(torch::Tensor src, torch::Tensor out, int64_t reps) {
  dram_k<<<132, 384>>>((const int4*)src.data_ptr(), src.numel() / 16, (int)reps, (unsigned*)out.data_ptr());
}
void alu(torch::Tensor out, int64_t iters) {
  alu_k<<<132, 384>>>((unsigned*)out.data_ptr(), iters);
}
"""
CLK_CPP = "void alu(torch::Tensor out, int64_t iters); void dram(torch::Tensor src, torch::Tensor out, int64_t reps); void aloop(torch::Tensor src, torch::Tensor dsrc, int64_t mode, int64_t dctas, int64_t us, torch::Tensor out); void tmas(torch::Tensor buf, int64_t comp, int64_t us, torch::Tensor out); void tmasx(torch::Tensor buf, int64_t comp, int64_t nunits, torch::Tensor out);"


def _lab_clk(state, flush):
    """SM clock / power / throttle reasons (NVML, sampled every ~2 ms) while (a) the base kernel replays back to back
    with the judge's flush between replays, (b) the same without the flush, (c) an ALU-only kernel, (d) a DRAM stream"""
    import time, statistics
    emit = lambda ln: (print(ln, flush=True), _LAB_KEY.append(ln))
    try:
        import pynvml as nv
    except Exception as ex:
        emit(f"clk: no pynvml ({ex!r})"[:200]); return
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
    def q(f, *a):
        try:
            return f(h, *a)
        except Exception:
            return -1
    emit(f"clk static: max sm {q(nv.nvmlDeviceGetMaxClockInfo, nv.NVML_CLOCK_SM)} app sm {q(nv.nvmlDeviceGetApplicationsClock, nv.NVML_CLOCK_SM)} "
         f"default app {q(nv.nvmlDeviceGetDefaultApplicationsClock, nv.NVML_CLOCK_SM)} mem {q(nv.nvmlDeviceGetMaxClockInfo, nv.NVML_CLOCK_MEM)} | "
         f"power limit {q(nv.nvmlDeviceGetPowerManagementLimit)} enforced {q(nv.nvmlDeviceGetEnforcedPowerLimit)} | "
         f"temp {q(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU)} | idle sm {q(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM)} "
         f"power {q(nv.nvmlDeviceGetPowerUsage)}")
    def sample(launch, dur):
        smp = []
        launch()
        t_end = time.time() + dur
        while time.time() < t_end:
            smp.append((q(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM), q(nv.nvmlDeviceGetPowerUsage),
                        q(nv.nvmlDeviceGetCurrentClocksThrottleReasons)))
            time.sleep(0.002)
        torch.cuda.synchronize()
        if not smp:
            return "no samples"
        n = len(smp)
        k = smp[n // 4:]  # past the ramp
        clk = statistics.median(x[0] for x in k); pw = statistics.median(x[1] for x in k)
        bits = {}
        for x in k:
            for b in (0x1, 0x2, 0x4, 0x8, 0x20, 0x40, 0x80):
                if x[2] >= 0 and x[2] & b:
                    bits[b] = bits.get(b, 0) + 1
        th = " ".join(f"{b:#x}:{c * 100 // len(k)}%" for b, c in sorted(bits.items()))
        return f"sm {clk:.0f} MHz (min {min(x[0] for x in k)} max {max(x[0] for x in k)}) power {pw / 1000:.0f} W throttle [{th}] n {len(k)}"
    mod = _module()
    for name, bs, counts, d in _all_shapes([n for n in ("J32", "J256") if n in _JL_SEEDS]):
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _lab_call(mod, d, state)
        reps = 3000 if bs <= 32 else 1500
        def run_flush():
            for _ in range(reps):
                flush.sum(); g.replay()
        def run_noflush():
            for _ in range(reps):
                g.replay()
        emit(f"clk {name} kernel+flush: " + sample(run_flush, 0.25))
        emit(f"clk {name} kernel only : " + sample(run_noflush, 0.25))
        del g
    m = _LAB_MODS.get("clk")
    if m is not None and not isinstance(m, Exception):
        out = torch.zeros(132 * 384 + 132 * 4, dtype=torch.int32, device="cuda")
        r = sample(lambda: m.alu(out, 20000000), 0.25)
        cg = out[132 * 384:].view(132, 4).cpu().long() & 0xFFFFFFFF
        cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
        emit("clk alu only        : " + r + f" | clock64/globaltimer {(cyc.double() / ns.double()).median().item():.4f} GHz")
        buf = torch.ones(1 << 28, dtype=torch.float32, device="cuda")  # 1 GB
        o2 = torch.zeros(132 * 4 + 4, dtype=torch.int32, device="cuda")
        t0_ = time.time()
        r = sample(lambda: m.dram(buf.view(torch.uint8), o2, 1000), 0.25)
        torch.cuda.synchronize()
        cg = o2[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
        cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
        emit("clk dram kernel     : " + r + f" | clock64/globaltimer {(cyc.double() / ns.double()).median().item():.4f} GHz"
             f" | {1000 * (1 << 30) / (ns.double().max().item() * 1e-9) / 1e12:.2f} TB/s")
        asrc = torch.randint(0, 255, (32 * 1152,), dtype=torch.uint8, device="cuda")
        o3 = torch.zeros(132 * 4 + 4, dtype=torch.int32, device="cuda")
        for mode, dct, nm in ((0, 0, "A loop (decode+HMMA)"), (1, 0, "decode only"), (2, 0, "HMMA only"),
                              (0, 44, "A loop + 44 DRAM CTAs"), (1, 44, "decode + 44 DRAM CTAs"), (2, 44, "HMMA + 44 DRAM CTAs")):
            r = sample(lambda: m.aloop(asrc, buf.view(torch.uint8), mode, dct, 150000, o3), 0.12)
            torch.cuda.synchronize()
            cg = o3[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
            cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + ((cg[:, 3] & 0x7FFFFFFF) << 32)
            gz = (cyc.double() / ns.double())
            emit(f"clk {nm:22s}: " + r + f" | in-kernel GHz compute CTAs {gz[dct:].median().item():.4f}"
                 + (f" DRAM CTAs {gz[:dct].median().item():.4f}" if dct else ""))
        o4 = torch.zeros(132 * 4 + 1 + 132, dtype=torch.int32, device="cuda")
        for comp, nm in ((0, "TMA stream only"), (1, "TMA stream + A loop"), (2, "TMA + decode only"), (3, "TMA + HMMA only"),
                         (4, "TMA + LDS only"), (5, "cp.async + A loop"), (6, "direct LDG + A loop")):
            r = sample(lambda: m.tmas(buf.view(torch.uint8), comp, 150000, o4), 0.12)
            torch.cuda.synchronize()
            cg = o4[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
            cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
            units = (o4[132 * 4 + 1:].cpu().long() & 0xFFFFFFFF).double()
            bw = (units.sum() * 36864 / (ns.double().max() * 1e-9) / 1e12).item()
            emit(f"clk {nm:22s}: " + r + f" | in-kernel GHz {(cyc.double() / ns.double()).median().item():.4f} | {bw:.2f} TB/s"
                 f" | {(ns.double() / units).median().item():.0f} ns per 36 KB unit")
        for comp, nm in ((0, "XTMA (peer) stream only"), (1, "XTMA (peer) + A loop"), (3, "XTMA (peer) + HMMA only")):
            try:
                r = sample(lambda: m.tmasx(buf.view(torch.uint8), comp, 120000, o4), 0.12)
                torch.cuda.synchronize()
            except Exception as ex:
                emit(f"clk {nm}: failed {ex!r}"[:300]); continue
            cg = o4[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
            cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
            units = (o4[132 * 4 + 1:].cpu().long() & 0xFFFFFFFF).double()
            bw = (units.sum() * 36864 / (ns.double().max() * 1e-9) / 1e12).item()
            emit(f"clk {nm:22s}: " + r + f" | in-kernel GHz {(cyc.double() / ns.double()).median().item():.4f} | {bw:.2f} TB/s"
                 f" | {(ns.double() / units).median().item():.0f} ns per 36 KB unit")
        del buf
    # the trace builds (MOE_TRACE) in the judge-like loop: their in-kernel clock64/globaltimer vs NVML meanwhile
    for t, f in LAB_VARIANTS:
        tm = _LAB_MODS.get(t)
        if "-DMOE_TRACE" not in f or tm is None or isinstance(tm, Exception):
            continue
        _only = _lab_only(t)
        for name, bs, counts, d in _all_shapes([n for n in (_only or ()) if n in _DIAG_COUNTS or n in _JL_SEEDS][:1]):
            for _ in range(2):
                _lab_call(tm, d, state)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _lab_call(tm, d, state)
            def run_tr():
                for _ in range(2000 if bs <= 32 else 1000):
                    flush.sum(); g.replay()
            r = sample(run_tr, 0.25)
            tr = tm.get_trace().view(132, 128).cpu().long()
            okc = (tr[:, 124] > 0) & (tr[:, 125] > tr[:, 124]) & (tr[:, 7] > tr[:, 0])
            ghz = ((tr[:, 125] - tr[:, 124]).double() / (tr[:, 7] - tr[:, 0]).double())[okc]
            emit(f"clk {t} {name} trace build + flush: " + r + f" | in-kernel clock64/globaltimer {ghz.median().item():.4f} GHz")
            del g
    big = torch.ones(1 << 28, dtype=torch.float32, device="cuda")  # 1 GB
    def run_dram():
        for _ in range(1200):
            big.sum()
    emit("clk dram stream     : " + sample(run_dram, 0.25))
    torch.cuda.synchronize()
    del big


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
                                    and "-DMOE_WD" not in f and "-DMOE_AB" not in f and "-DMOE_LB" not in f and t not in ("wloop", "depth", "bwss", "cc", "clk")]
    for name, bs, counts, d in _lab_shapes():
        graphs, ref = {}, None
        for tag, mod in mods:
            _fl = [f for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2]
            if "-DDBG_NOW" in _fl and (bs > 32 if "-DMPASS" in _fl else max(counts) > 8):
                continue  # A-only builds: <= 8 tokens per expert (MPASS: any count, bs <= 32)
            if any(f.startswith("-DWMAX_NV=") and max(counts) > int(f.split("=")[1]) for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2):
                continue  # builds without the larger token variants are valid for bs <= WMAX_NV only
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
        if t == "bwss" and m is not None and not isinstance(m, Exception):
            _lab_bwss(m)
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
    if any(t == "cc" for t, f in LAB_VARIANTS):
        try:
            _lab_cc(state, flush)
        except Exception as ex:  # diagnostics only
            print("cc failed:", repr(ex)[:300], flush=True)
    if any(t == "clk" for t, f in LAB_VARIANTS):
        try:
            _lab_clk(state, flush)
        except Exception as ex:  # diagnostics only
            print("clk failed:", repr(ex)[:300], flush=True)
    # the run's log keeps only its last 16,000 characters: the timing table again, at the end
    for _line in _LAB_KEY:
        print("key " + _line, flush=True)
    for _line in _summary:
        print(_line.replace("lab ", "sum ", 1), flush=True)

_ALT_PATCH = {}


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    assert cfg["local_count"] == LOCAL
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert M <= MAX_M
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    csc = _CSC_ON and M <= 32
    _module(M).moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                          state["w1c" if csc else "w1"], state["w2c" if csc else "w2"], state["gs1"], state["gs2"], state["postw"], state["inter"],
                          state["zbuf"], out, state["ctrl"], state["xp"], state["ip"], state["prevr"], state["grid"], RR)
    return out
