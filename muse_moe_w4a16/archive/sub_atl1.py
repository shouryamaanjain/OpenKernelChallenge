# okc: problem=muse_moe_w4a16
# Hybrid submission. Portions (below the marker 'EXTERNAL KERNEL') are from alygg77/okc-muse-spark-kernels
# (Apache License 2.0, which itself retains portions Copyright vjeux, https://github.com/vjeux/okc-2026);
# their notices are reproduced verbatim at the start of that section.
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
constexpr int NMT1 = 512, NMT2 = 256;
static_assert(NMT1 == 512 && NMT2 == 256, "NMTSH shifts assume 2^9 / 2^8 m-tiles");        // m-tiles per expert: W13 (8 gate + 8 up rows each), W2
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
#ifdef STAG2
  int stag2, stag2_e, stag2_mt;  // STAG2: slot 1 left to the loader warp (expert, m-tile), requested STAG2 ns after slot 0
  unsigned long long stag2_t;
#endif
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
#if defined(LPOOL) || !defined(NMTSH)
    const int oa = j / NMT;
#else
    const int oa = j >> (ph == 0 ? 9 : 8);  // NMTSH: NMT1 = 512, NMT2 = 256 (shift, not a run-time division)
#endif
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
#if defined(LPOOL) || !defined(NMTSH)
  const int oa = j / NMT;
#else
  const int oa = j >> (ph == 0 ? 9 : 8);  // NMTSH: NMT1 = 512, NMT2 = 256 (shift, not a run-time division)
#endif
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
__device__ __forceinline__ float swiglu_a(float g, float u) {
#ifdef ATANH
  const float h = 0.5f * g;  // ATANH: one MUFU (tanh.approx) instead of ex2 + rcp
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
  return fmaf(h, t, h) * u;
#else
  return g / (1.f + __expf(-g)) * u;
#endif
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
    st_na_b16(inter + (size_t)pa * HD + f, to_bf16(swiglu_a(ga, ua)));
    st_na_b16(inter + (size_t)pb * HD + f, to_bf16(swiglu_a(gb, ub)));
#else
    inter[(size_t)pa * HD + f] = to_bf16(swiglu_a(ga, ua));
    inter[(size_t)pb * HD + f] = to_bf16(swiglu_a(gb, ub));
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
  if (tid == 0) { S.rr = p.rr; S.wtr = -(WT_SKIP); S.early = 0; S.early2 = 0;
#ifdef STAG2
    S.stag2 = 0;
#endif
 S.pdone = 0; S.gate = 0; S.gatecnt = 0; S.p0end = 0; S.prdone = 0; S.cdone = 0; S.bst_n = -1; S.bst_k = 0; S.bst_tag = -1; S.cons_key = -1; }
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
#ifdef STAG2
          S.stag2_e = e1;
          S.stag2_mt = mt1;
          S.stag2_t = gtime();
          S.stag2 = 1;
#else
          mbar_expect_tx(bars_s + 8, ASTG);
          tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)e1 * NMT1 + mt1) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
          mbar_arrive(bars_s + 8);
#endif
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
#ifdef STAG2
    if (warp == W_LOAD && lane == 0 && *reinterpret_cast<volatile int*>(&S.stag2)) {
      const unsigned long long t1 = S.stag2_t + STAG2;
      while (gtime() < t1) {}
      mbar_expect_tx(bars_s + 8, ASTG);
      tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)S.stag2_e * NMT1 + S.stag2_mt) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
      mbar_arrive(bars_s + 8);
#endif
    }
#endif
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
EXTRA_FLAGS = ["-DNMTSH", "-DWU2", "-DWSLOTU", "-DMOE_SUSP", "-DFASTD1", "-DMPL2", "-DIDXORD", "-DPACKSC", "-DSTAG2=300"]
BASE_FLAGS = ["-DCMPCT", "-DNOCNT", "-DMOE_CW", "-DEARLY2", "-DDEPTHF=2", "-DLTOUCH", "-DHTOUCH", "-DDQ_GRAB=1", "-DDQ_PER_CTA=6", "-DWMMA16", "-DDQ1_PER_CTA=1", "-DDQ1A"]


_BUILDS = {}


def _bucket(M):
    """smallest build that covers M tokens: 8 -> A units only, 16 / 32 -> W16 / W32 variants only, else all"""
    return 8 if M <= 8 else 32 if M <= 32 else 0


NCW16_A = False  # A-only builds (bs <= 32) with 16 consumer warps


CSC = False  # A-only builds read losslessly compressed scales (tools/patch_csc.py) when the weights fit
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


def _own_prepare(weights: Weights):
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


def _own_kernel_fn(data: Inputs, state) -> torch.Tensor:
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


# ===================================================================================================================
# Hybrid dispatch. Batches of at most 32 tokens run the kernel above (ours); larger batches run the external
# kernel below (its RS-wgmma stream-K path is faster on the H200 for W-heavy routings). The external code is used under
# the Apache License 2.0 with its notices retained; its module-level names carry the prefix _X_ so the two coexist.
# ===================================================================================================================
_HYB_THRESH = 16  # bs 17-32 (decode 32) on the external W kernel
_HYB_HI = 384  # above this many tokens: our full build again (0: never)




# ===================================================================================================================
# D1K: a dedicated kernel for one token (decode bs 1): dynamic unit queue, x[0] B fragments at entry, phase-1 B rows
# prefetched into shared memory per K half by an aux warp, last-arriver reductions, distributed combine.
# ===================================================================================================================
_D1K_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cuda_bf16.h>
#include <stdint.h>

namespace d1k {

constexpr int HD = 4096;
#ifdef D1_NCW16
constexpr int NCW = 16;  // D1_NCW16: 16 consumer warps (4 per SM sub-partition), 256 K each
#else
constexpr int NCW = 8;
#endif
#ifndef D1_SSPR
#define D1_SSPR 1  // tools/patch_d1sspr.py: ssp replicas (combine CTA b polls replica b % D1_SSPR)
#endif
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
#ifdef D1_TMACUT
constexpr int TMA_B = 35072;  // TIMING ONLY (wrong results, never submit): each unit's TMA cut to the CSC size
#else
constexpr int TMA_B = STAGE;
#endif
#ifndef D1_NSLOT
#define D1_NSLOT 4
#endif
#ifndef D1_DEPTH
#define D1_DEPTH 2
#endif
constexpr int NSLOT = D1_NSLOT;
constexpr int DEPTH = D1_DEPTH;
#ifdef D1_PAIR
#ifndef D1_NCW16
#error "D1_PAIR needs D1_NCW16"
#endif
#if defined(D1_EARLY) || defined(D1_P0Z) || defined(D1_COMB1) || defined(D1_CNTHINT) || !defined(D1_LEAN) || !defined(D1_REDLEAN)
#error "D1_PAIR: production flag set only (LEAN, REDLEAN; no EARLY / P0Z / COMB1 / CNTHINT)"
#endif
constexpr int NPP = 2;  // D1_PAIR: units per work item
#ifndef D1_NPART
#define D1_NPART 4
#endif
#else
constexpr int NPP = 1;
#ifndef D1_NPART
#define D1_NPART 8
#endif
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
#ifdef D1_WATCHDOG
#define WD_DECL long long wd_t0 = clock64();
#define WD_CHECK(tag) do { if (clock64() - wd_t0 > 4000000000ll) { printf("D1K WATCHDOG %s cta %d warp %d\n", tag, blockIdx.x, threadIdx.x >> 5); asm volatile("trap;"); } } while (0)
#else
#define WD_DECL
#define WD_CHECK(tag) do { } while (0)
#endif
#ifdef D1_TRACE
#define TR(i) do { p.trace[blockIdx.x * 32 + (i)] = gtime(); } while (0)
#else
#define TR(i) do { } while (0)
#endif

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

#ifdef D1_PAIR
// D1_PAIR: this warp's 256 K of two units (ring slots sa / sb) against the same B fragments, interleaved per k-step
__device__ __forceinline__ void stage_mma2(const unsigned char* sa, const unsigned char* sb, int warp, int lane,
                                           const uint4 (&bq)[JPW][2], float (&acc)[4], float (&accb)[4]) {
  const unsigned char* pa = sa + warp * GPW * GRAN;
  const unsigned char* pb = sb + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f}, accb2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* ga = pa + G * GRAN;
    const unsigned char* gb = pb + G * GRAN;
    const uint32_t swa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint32_t swb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 qa = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      const uint32_t Spa = scale2p(swa, jj * 2, k16), Spb = scale2p(swb, jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint4& b = bq[j][s >> 1];
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(qa, s), Spa, a0, a1, a2, a3);
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        dequant_p(sel4(qb, s), Spb, a0, a1, a2, a3);
        mma16816((s & 1) ? accb2 : accb, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) { acc[k] += acc2[k]; accb[k] += accb2[k]; }
}
#endif

#ifdef D1_EARLY
// D1_EARLY: the same MMA loop from this warp's piece of the stage, copied into registers first (the slot is released
// before the math: one more stage of weights in flight)
__device__ __forceinline__ void stage_load(const unsigned char* st_smem, int warp, int lane, uint32_t (&sw)[GPW],
                                           uint4 (&q4)[GPW][2]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* gr = piece + G * GRAN;
    sw[G] = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
    q4[G][0] = *reinterpret_cast<const uint4*>(gr + lane * 16);
    q4[G][1] = *reinterpret_cast<const uint4*>(gr + 512 + lane * 16);
  }
}
__device__ __forceinline__ void stage_mma_reg(const uint32_t (&sw)[GPW], const uint4 (&q4)[GPW][2], int warp,
                                              const uint4 (&bq)[JPW][2], float (&acc)[4]) {
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint32_t Sp = scale2p(sw[G], jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(q4[G][jj], s), Sp, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}
#endif

// the unit queue of one call: q < 512 E = W13 m-tile (q & 511) of expert q >> 9, then W2 m-tile (j & 255) of expert
// j >> 8, j = q - 512 E. Each CTA takes units b and b + G first (static), then claims q = 2 G + atomicAdd(claim, 1)
// in order: every CTA's sequence is ascending (expert-major, W13 before W2) and the end balances to about a unit.
#ifndef D1_PERM
#define D1_PERM 37  // odd multiplier: the m-tile order inside each 256-tile half (1 = in order)
#endif
#ifdef D1_CONTIG
// (experiment, with D1_STATIC: index i = c + G t of an expert's n m-tiles -> CTA c's t-th tile of a contiguous run)
__device__ __forceinline__ int contig_mt(int i, int n) {
  const int G = gridDim.x, c = i % G, t = i / G, r = n - (n / G) * G, w = n / G;  // CTAs c < r have w + 1 tiles
  return (c < r ? c * (w + 1) : r * (w + 1) + (c - r) * w) + t;
}
#endif
#ifndef D1_RTE
#define D1_RTE 0  // calls with E <= D1_RTE local experts take the low-E knob values (D1_PERMLO, D1_NSTAT)
#endif
#ifndef D1_PERMLO
#define D1_PERMLO D1_PERM
#endif
#ifndef D1_NSTATHI
#define D1_NSTATHI D1_NSTAT
#endif
__device__ __forceinline__ void unit_dec(int q, int E, int& kind, int& k, int& mt) {
#ifdef D1_CONTIG
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = contig_mt(q & 511, 512); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = contig_mt(j & 255, 256); }
#else
  const int perm = E <= D1_RTE ? D1_PERMLO : D1_PERM;
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * perm) & 255); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = (j * perm) & 255; }
#endif
}


// out = sum_k tw_k rsqrt(ss_k / HD + eps) z_k (1 + w) for features [32 b, 32 b + 32): once every route's z values of
// them and every W2 m-tile's partial sum of squares are written (sentinel-polled). It runs once per call, after the
// judge's L2 flush: the aux warp runs it dry (dry = true: no polling, no store) right after the routing so that the
// real pass by consumer warp 0, at the very end, finds its instructions in the SM's caches. Arguments by value only
// (a reference to the kernel's parameter block costs a stack frame).
#ifdef D1_PPOLL
template <int V> struct PPI { static constexpr int value = V; };
#endif
__device__ __noinline__ void d1k_combine(const __nv_bfloat16* zbuf, const float* ssp, __nv_bfloat16* out,
                                          const int* slots, const float* tws, const __nv_bfloat16* pws, int E, int par,
                                          bool dry, int cb, unsigned long long* egp = nullptr,
                                          const int* cnt = nullptr) {
  const int lane = threadIdx.x & 31;
#ifdef D1_EGPROF
  // D1_EGPROF (diagnostics): first poll issue, poll-loop exit (every input seen) and poll count -> egp[0..2]
  unsigned long long eg_t0 = gtime(), eg_t1 = 0;
  int eg_n = 0;
#endif
  const int f = 32 * cb + lane;
  const float pwf = 1.f + __bfloat162float(pws[f]);
  float zf[MAXE], sq[MAXE];
#if defined(D1_PPOLL) && defined(D1_CHOIST)
  int rowk[MAXE];  // (D1_CHOIST, hoisted above the PPOLL branch: its 'else' would scope the declaration)
#pragma unroll
  for (int k = 0; k < MAXE; k++) rowk[k] = k < E ? par * 8 + slots[k] : 0;
#endif
#ifdef D1_PPOLL
  if (!dry && E <= 4) {
    // D1_PPOLL: pipelined polls for E <= 4 (91% of bs-1 routings): two load sets alternate, the next one is issued
    // before the previous one is checked, so a completed set is seen about one L2 round trip after its data (the
    // serial loop took up to two round trips plus its backoff). Volatile loads keep the issue order.
    size_t rows[4];
#pragma unroll
    for (int k = 0; k < 4; k++) rows[k] = (size_t)(par * 8 + slots[k < E ? k : 0]);
    unsigned zv[2][4];
    uint4 s0v[2][4], s1v[2][4];
    auto issue = [&](auto hc) {
      constexpr int h = decltype(hc)::value;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        if (k < E) {
          const unsigned short* zp = reinterpret_cast<const unsigned short*>(zbuf + rows[k] * HD + f);
          const uint4* sp = reinterpret_cast<const uint4*>(ssp + rows[k] * 256) + 2 * lane;
          unsigned short zz;
          asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(zz) : "l"(zp) : "memory");
          zv[h][k] = zz;
          asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(s0v[h][k].x), "=r"(s0v[h][k].y), "=r"(s0v[h][k].z), "=r"(s0v[h][k].w) : "l"(sp) : "memory");
          asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(s1v[h][k].x), "=r"(s1v[h][k].y), "=r"(s1v[h][k].z), "=r"(s1v[h][k].w) : "l"(sp + 1) : "memory");
        }
      }
    };
    auto ready = [&](auto hc) {
      constexpr int h = decltype(hc)::value;
      bool st = false;
#pragma unroll
      for (int k = 0; k < 4; k++)
        if (k < E)
          st |= (zv[h][k] == 0xFFFFu) | (s0v[h][k].x == SENT2) | (s0v[h][k].y == SENT2) | (s0v[h][k].z == SENT2) |
                (s0v[h][k].w == SENT2) | (s1v[h][k].x == SENT2) | (s1v[h][k].y == SENT2) | (s1v[h][k].z == SENT2) |
                (s1v[h][k].w == SENT2);
      return !__any_sync(FULL, st);
    };
    auto take = [&](auto hc) {
      constexpr int h = decltype(hc)::value;
#pragma unroll
      for (int k = 0; k < MAXE; k++) {
        zf[k] = 0.f;
        sq[k] = 0.f;
        if (k < 4 && k < E) {
          const int kk = k < 4 ? k : 0;
          zf[k] = __bfloat162float(__ushort_as_bfloat16((unsigned short)zv[h][kk]));
          sq[k] = __uint_as_float(s0v[h][kk].x) + __uint_as_float(s0v[h][kk].y) + __uint_as_float(s0v[h][kk].z) +
                  __uint_as_float(s0v[h][kk].w) + __uint_as_float(s1v[h][kk].x) + __uint_as_float(s1v[h][kk].y) +
                  __uint_as_float(s1v[h][kk].z) + __uint_as_float(s1v[h][kk].w);
        }
      }
    };
    issue(PPI<0>{});
#pragma unroll 1
    for (;;) {
      __nanosleep(D1_PPOLL);
      issue(PPI<1>{});
      if (ready(PPI<0>{})) { take(PPI<0>{}); break; }
      __nanosleep(D1_PPOLL);
      issue(PPI<0>{});
      if (ready(PPI<1>{})) { take(PPI<1>{}); break; }
    }
  } else
#endif
#ifdef D1_IPOLL
  if (!dry) {
    // D1_IPOLL: incremental polls. A lane re-reads only what it has not yet seen written (z: one value, ssp: two quads
    // of four partials per route) and adds a completed quad into sq once: values are final once they replace the
    // sentinel. The full re-read of every route's 256 partials by 128 warps was ~1-3 TB/s of L2 traffic in the end
    // phase, next to the last units' weight stream. D1_IPOLL = the longest backoff (ns).
    uint32_t pz = 0, ps0 = 0, ps1 = 0;  // pending, bit k = route k: z value, ssp quad 0, ssp quad 1
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      zf[k] = 0.f;
      sq[k] = 0.f;
      if (k < E) { pz |= 1u << k; ps0 |= 1u << k; ps1 |= 1u << k; }
    }
#pragma unroll 1
    for (int ns = 32;; ns = min(ns * 2, D1_IPOLL)) {
      // every pending load first (independent, all in flight together), then the checks
      unsigned short zl[MAXE];
      uint4 sl0[MAXE], sl1[MAXE];
#pragma unroll
      for (int k = 0; k < MAXE; k++) {
        zl[k] = 0xFFFFu;
        sl0[k] = make_uint4(SENT2, 0u, 0u, 0u);
        sl1[k] = make_uint4(SENT2, 0u, 0u, 0u);
        if (k < E) {
          const size_t row = (size_t)(par * 8 + slots[k]);
          if ((pz >> k) & 1u) zl[k] = __ldcg(reinterpret_cast<const unsigned short*>(zbuf + row * HD + f));
          if ((ps0 >> k) & 1u) sl0[k] = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane);
          if ((ps1 >> k) & 1u) sl1[k] = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane + 1);
        }
      }
#pragma unroll
      for (int k = 0; k < MAXE; k++) {
        if (k < E) {
          if (((pz >> k) & 1u) && zl[k] != 0xFFFFu) { zf[k] = __bfloat162float(__ushort_as_bfloat16(zl[k])); pz &= ~(1u << k); }
          const uint4 a0 = sl0[k], a1 = sl1[k];
          if (((ps0 >> k) & 1u) && !((a0.x == SENT2) | (a0.y == SENT2) | (a0.z == SENT2) | (a0.w == SENT2))) {
            sq[k] += __uint_as_float(a0.x) + __uint_as_float(a0.y) + __uint_as_float(a0.z) + __uint_as_float(a0.w);
            ps0 &= ~(1u << k);
          }
          if (((ps1 >> k) & 1u) && !((a1.x == SENT2) | (a1.y == SENT2) | (a1.z == SENT2) | (a1.w == SENT2))) {
            sq[k] += __uint_as_float(a1.x) + __uint_as_float(a1.y) + __uint_as_float(a1.z) + __uint_as_float(a1.w);
            ps1 &= ~(1u << k);
          }
        }
      }
      if (!__any_sync(FULL, (pz | ps0 | ps1) != 0u)) break;
      __nanosleep(ns);
    }
  } else
#endif
#ifndef D1_PMAX
#define D1_PMAX 128  // the combine's longest poll backoff (ns)
#endif
#if defined(D1_CHOIST) && !defined(D1_PPOLL)
  // D1_CHOIST: the routes' rows once, before the poll loop (re-read per poll they cost a shared-window base
  // computation and an LDS per route on every iteration of the call's critical tail)
  int rowk[MAXE];
#pragma unroll
  for (int k = 0; k < MAXE; k++) rowk[k] = k < E ? par * 8 + slots[k] : 0;
#endif
#ifdef D1_CWARM2
  // D1_CWARM2: the post-poll section (route reductions, coefficients, weighted sum) runs twice through the same
  // instructions: a warm pass on zeros before the polls (its code fetched while the inputs are not there yet: the end
  // of the call reads it cold otherwise), then the polls and the real pass
#ifdef D1_PPOLL
#error "D1_CWARM2 and D1_PPOLL are exclusive"
#endif
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < MAXE; k++) { zf[k] = 0.f; sq[k] = 0.f; }
#pragma unroll 1
  for (int pass = dry ? 1 : 0; pass < 2; pass++) {
  if (pass == 1) {
#endif
#ifdef D1_CNTHINT
  // D1_CNTHINT: first wait until every route's per-expert reduction count (relaxed red.add by the W2 reducers, after
  // their z / ssp stores) reached 256: one 4-B poll per lane instead of the z + 1 KB ssp polls of every route; the
  // sentinel-checked loop below then normally completes on its first pass (a count seen before its data retries there)
  if (cnt != nullptr && !dry) {
#pragma unroll 1
    for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
      const bool ok = lane >= E || ld_relaxed_gpu(cnt + lane) >= 256;
      if (__all_sync(FULL, ok)) break;
      __nanosleep(ns);
    }
  }
#endif
#ifdef D1_CPOLL2
  // D1_CPOLL2 (E <= 4, 91% of bs-1 routings): every route's z / ssp loads are issued before any of them is checked
  // (rows of routes >= E repeat route 0's: harmless duplicates, no branches), so a poll costs one L2 round trip for
  // all routes; the per-route form below waited for each route's loads before issuing the next route's
  bool cp2 = false;
  if (!dry && E <= 4) {
    cp2 = true;
#ifndef D1_CHOIST
#error "D1_CPOLL2 needs D1_CHOIST"
#endif
#pragma unroll
    for (int k = 4; k < MAXE; k++) { zf[k] = 0.f; sq[k] = 0.f; }
#pragma unroll 1
    for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
#ifdef D1_EGPROF
      eg_n++;
#endif
      unsigned short zb[4];
      uint4 s0[4], s1[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
#ifdef D1_CPOLL3
        // D1_CPOLL3: only the real routes' loads (predicated on the uniform E, consumed in the loop below)
        zb[k] = 0;
        s0[k] = make_uint4(0u, 0u, 0u, 0u);
        s1[k] = s0[k];
        if (k < E) {
          const size_t row = (size_t)rowk[k];
#else
        {
          const size_t row = (size_t)(k < E ? rowk[k] : rowk[0]);
#endif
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
#ifdef D1_NOWAITC
      break;  // TIMING ONLY (wrong results, never submit)
#endif
      if (!__any_sync(FULL, st)) break;
      __nanosleep(ns);
    }
  }
  if (!cp2)
#endif
#pragma unroll 1
  for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
    bool st = false;
#ifdef D1_EGPROF
    eg_n++;
#endif
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      zf[k] = 0.f;
      sq[k] = 0.f;
      if (k < E && !dry) {
#ifdef D1_CHOIST
        const size_t row = (size_t)rowk[k];
#else
        const size_t row = (size_t)(par * 8 + slots[k]);
#endif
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
#ifdef D1_NOWAITC
    break;  // TIMING ONLY (wrong results, never submit): the combine does not wait for its inputs (tail bound)
#endif
    if (!__any_sync(FULL, st)) break;
    __nanosleep(ns);
  }
#ifdef D1_EGPROF
  eg_t1 = gtime();
#endif
#ifdef D1_CWARM2
  }  // (pass 1: the polls)
  o = 0.f;
#else
  float o = 0.f;
#endif
#ifdef D1_CRED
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
#else
#pragma unroll
  for (int k = 0; k < MAXE; k++) {
    float a = sq[k];
#pragma unroll
    for (int x = 16; x > 0; x >>= 1) a += __shfl_xor_sync(FULL, a, x);
    if (k < E) o += tws[k] * rsqrtf(a * (1.f / HD) + 1e-8f) * zf[k];
  }
#endif
#ifdef D1_CWARM2
  }  // passes
#endif
  if (!dry) out[f] = __float2bfloat16(o * pwf);
#ifdef D1_EGPROF
  if (egp && !dry && lane == 0) { egp[0] = eg_t0; egp[1] = eg_t1; egp[2] = (unsigned long long)eg_n; }
#endif
}

#ifdef D1_COMB1
// D1_COMB1: the last CTA's NCW consumer warps finalize all HD features once each is past its last unit (thread t:
// features [16 t, 16 t + 16)). Every route's 32-B z slice is in flight at once and sentinel-polled; the routes' sums
// of squares of z (1 + w) come from these z values (the reducers write no per-m-tile sums), reduced over the warps
// through shared memory: one L2 round trip after the last z lands, no per-m-tile ssp stores / polls.
__device__ __noinline__ void d1k_comb1(const __nv_bfloat16* zbuf, __nv_bfloat16* out, const int* slots,
                                       const float* tws, const __nv_bfloat16* pws, int E, int par, bool dry,
                                       float (*cred)[MAXE]) {
  const int t = threadIdx.x & (NCW * 32 - 1), lane = t & 31, warp = t >> 5;
  const int f0 = 16 * t;
  float pw[16];
  {
    const uint4* pp = reinterpret_cast<const uint4*>(pws + f0);
    const uint4 a = pp[0], c = pp[1];
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&a);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 v = __bfloat1622float2(h[i]); pw[2 * i] = 1.f + v.x; pw[2 * i + 1] = 1.f + v.y; }
    h = reinterpret_cast<const __nv_bfloat162*>(&c);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 v = __bfloat1622float2(h[i]); pw[8 + 2 * i] = 1.f + v.x; pw[9 + 2 * i] = 1.f + v.y; }
  }
  uint4 z[MAXE][2];
#pragma unroll
  for (int k = 0; k < MAXE; k++) { z[k][0] = make_uint4(0u, 0u, 0u, 0u); z[k][1] = z[k][0]; }
#ifdef D1_COMB1P
  // D1_COMB1P: a thread re-reads only its slices still holding a sentinel (the last poll is the last units' rows)
  unsigned pend = dry ? 0u : (1u << E) - 1u;
#pragma unroll 1
  for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      if ((pend >> k) & 1u) {
        const uint4* zp = reinterpret_cast<const uint4*>(zbuf + (size_t)(par * 8 + slots[k]) * HD + f0);
        z[k][0] = __ldcg(zp);
        z[k][1] = __ldcg(zp + 1);
      }
    }
#pragma unroll
    for (int k = 0; k < MAXE; k++)
      if (((pend >> k) & 1u) && !(has_sent4(z[k][0]) | has_sent4(z[k][1]))) pend &= ~(1u << k);
    if (!__any_sync(FULL, pend != 0u)) break;
    __nanosleep(ns);
  }
#else
#pragma unroll 1
  for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
    bool st = false;
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      if (k < E && !dry) {
        const uint4* zp = reinterpret_cast<const uint4*>(zbuf + (size_t)(par * 8 + slots[k]) * HD + f0);
        z[k][0] = __ldcg(zp);
        z[k][1] = __ldcg(zp + 1);
        st |= has_sent4(z[k][0]) | has_sent4(z[k][1]);
      }
    }
    if (!__any_sync(FULL, st)) break;
    __nanosleep(ns);
  }
#endif
#pragma unroll
  for (int k = 0; k < MAXE; k++) {
    float s = 0.f;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&z[k][hh]);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 v = __bfloat1622float2(h[i]);
        const float a = v.x * pw[8 * hh + 2 * i], b = v.y * pw[8 * hh + 2 * i + 1];
        s += a * a + b * b;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    if (lane == 0 && !dry && k < E) cred[warp][k] = s;
  }
  if (!dry) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  float coef[MAXE];
#pragma unroll
  for (int k = 0; k < MAXE; k++) {
    coef[k] = 0.f;
    if (k < E && !dry) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) tot += cred[w][k];
      coef[k] = tws[k] * rsqrtf(tot * (1.f / HD) + 1e-8f);
    }
  }
  uint4 o[2];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o[hh]);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int k = 0; k < MAXE; k++) {
        const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&z[k][hh])[i]);
        a0 += coef[k] * v.x;
        a1 += coef[k] * v.y;
      }
      const __nv_bfloat162 r = __floats2bfloat162_rn(a0 * pw[8 * hh + 2 * i], a1 * pw[8 * hh + 2 * i + 1]);
      ow[i] = *reinterpret_cast<const uint32_t*>(&r);
    }
  }
  if (!dry) {
    reinterpret_cast<uint4*>(out + f0)[0] = o[0];
    reinterpret_cast<uint4*>(out + f0)[1] = o[1];
  }
}
#endif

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
#ifdef D1_CNTHINT
      if (b == 0)
        for (int k = 0; k < 8; k++) p.ctrl[16 + (par ^ 1) * 8 + k] = 0;  // the next call's per-expert counts
#endif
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
#ifndef D1_STATIC
#ifndef D1_NSTAT
#define D1_NSTAT 2  // static queue entries per CTA (b + G t, t < D1_NSTAT) before the first claim
#endif
      const int nstat = E <= D1_RTE ? D1_NSTAT : D1_NSTATHI;  // D1_RTE: static entries per CTA by E
      if (U > nstat * G) {
#else
      if (false) {
#endif
        cq0 = atomicAdd(claim, 1); npend = 1;
        if (D1_NCLAIM > 1) { cq1 = atomicAdd(claim, 1); npend = 2; }
        if (D1_NCLAIM > 2) { cq2 = atomicAdd(claim, 1); npend = 3; }
      }
      bool endm = false;
#ifdef D1_P0Z
      bool p0z = false;
#endif
      const uint64_t pol = l2_evict_first();
      int n = 0;
      int* descs = M.desc;
#ifdef D1_LEAN
      int pk2 = -1;  // D1_LEAN: the expert of the previous W2 unit issued (every consumer warp sees the same order)
#endif
#pragma unroll 1
      for (int t = 0;; t++) {
        const int slot = n % NSLOT;
        if (n >= NSLOT) mbar_wait_s(bempty + slot * 8, (uint32_t)((n / NSLOT) - 1) & 1u);
        int q;
#ifdef D1_STATIC
        if (true) {  // (experiment: round-robin static units, no claims)
#else
        if (t < nstat) {
#endif
          q = b + G * t;
        } else if (npend > 0) {
          q = nstat * G + cq0;  // the oldest claim
          cq0 = cq1; cq1 = cq2; npend--;
          if (q >= U - D1_ENDX * G) {
            endm = true;  // no new claims ahead: the pending ones, then just in time
#ifdef D1_P0Z
          } else if (q >= 512 * E - D1_P0Z * G && q < 512 * E) {
            // phase 0's last D1_P0Z x G units (the last expert's inter completes with the slowest of them): claims
            // just in time (at most D1_ENDD stages in flight) until phase 1, so they spread over the most-ready CTAs
            p0z = true;
#endif
          } else {
            const int c = atomicAdd(claim, 1);
            if (npend == 0) cq0 = c; else if (npend == 1) cq1 = c; else cq2 = c;
            npend++;
          }
        } else {
          // end zone: claim only now (a slot is free and at most D1_ENDD - 1 stages are in flight), so that every
          // CTA holds few units when the queue runs dry and the fast SMs take the rest
          if (n >= D1_ENDD) mbar_wait_s(bfull + ((n - D1_ENDD) % NSLOT) * 8, (uint32_t)((n - D1_ENDD) / NSLOT) & 1u);
#ifdef D1_ENDB
          // D1_ENDB: and at most D1_ENDB units outstanding (issued, not yet consumed by every consumer warp): a
          // consumer-bound CTA otherwise enters the end zone with a full ring and its last claims wait behind it
          if (n >= D1_ENDB) mbar_wait_s(bempty + ((n - D1_ENDB) % NSLOT) * 8, (uint32_t)((n - D1_ENDB) / NSLOT) & 1u);
#endif
          q = nstat * G + atomicAdd(claim, 1);
#ifdef D1_P0Z
          if (p0z && q >= 512 * E) {  // phase 1 reached: claims ahead again (unless in the queue's end zone)
            p0z = false;
            if (q < U - D1_ENDX * G) { cq0 = atomicAdd(claim, 1); npend = 1; }
            else endm = true;
          }
#endif
        }
        if (q >= U) {
          descs[slot] = -1;  // end of this CTA's units: a plain arrival completes the slot's phase
          mbar_arrive(bfull + slot * 8);
          break;
        }
#ifdef D1_PAIR
        const int qi = q;
#pragma unroll 1
        for (int hh = 0; hh < NPP; hh++) {  // the item's units, consecutive slots
        const int q = qi * NPP + hh;
        const int slot = n % NSLOT;
        if (hh > 0 && n >= NSLOT) mbar_wait_s(bempty + slot * 8, (uint32_t)((n / NSLOT) - 1) & 1u);
#endif
        int kind, k, mt;
        unit_dec(q, E, kind, k, mt);
#ifdef D1_DEPTH0
        // D1_DEPTH0: phase 0 (W13 units, no B loads behind the stream until phase 1) streams deeper
        {
          const int dep = kind == 1 ? D1_DEPTH0 : DEPTH;
          if (!endm && n >= dep) mbar_wait_s(bfull + ((n - dep) % NSLOT) * 8, (uint32_t)((n - dep) / NSLOT) & 1u);
        }
#else
        if (!endm && n >= DEPTH) mbar_wait_s(bfull + ((n - DEPTH) % NSLOT) * 8, (uint32_t)((n - DEPTH) / NSLOT) & 1u);
#endif
        const int e = M.ek[k];
        const uint8_t* src = kind == 1 ? p.w1 + ((size_t)e * 512 + mt) * STAGE : p.w2 + ((size_t)e * 256 + mt) * STAGE;
#ifdef D1_LEAN
        // q (bits 0-26), the expert k (27-29) and a B-switch flag (30): the consumers skip unit_dec and the compare
        const bool sw = kind == 2 && k != pk2;
        if (kind == 2) pk2 = k;
        descs[slot] = q | (k << 27) | (sw ? (1 << 30) : 0);
#else
        descs[slot] = q;
#endif
        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
        if (n == 0) TR(1);
        n++;
#ifdef D1_PAIR
        }
#endif
      }
    }
  } else if (warp >= W_RED) {
    // the reducer: per unit, the 8 consumer warps' partial sums -> the 16 rows -> epilogue (SwiGLU into inter, or
    // z = y * gs and the m-tile's partial sum of squares of z (1 + w))
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;
    const float* partb = reinterpret_cast<const float*>(smem + PART_OFF);
    const uint32_t bpfull = bars + 2 * NSLOT * 8, bpempty = bpfull + NPART * 8;
#ifdef D1_REDLEAN
    // D1_REDLEAN: (1 + w) readiness checked once; progress as a plain shared store (ascending: one reducer warp)
    bool pwr = false;
    const uint32_t prog_s = smem_u32(&M.progress);
#endif
#ifdef D1_WEND
    unsigned long long wlast0 = 0, wlast1 = 0;  // the reducer's last real unit: bpfull seen / epilogue done
    unsigned long long wcyc = 0, wcsum = 0, wcn = 0;  // cycles of the last unit / sum over units / units
#endif
#pragma unroll 1
    for (int n = warp - W_RED;; n += NRED) {
      const int pb = n % NPART;
#ifdef D1_REDSPIN
      mbar_wait(bpfull + pb * 8, (uint32_t)(n / NPART) & 1u);
#else
      mbar_wait_s(bpfull + pb * 8, (uint32_t)(n / NPART) & 1u);
#endif
      const int q = M.pq[pb];
#ifdef D1_WEND
      const unsigned long long wr0 = gtime(), wc0 = clock64();
#endif
      if (q < 0) {
        if (lane == 0 && warp == W_RED) TR(13);
#ifdef D1_WEND
        if (lane == 0 && warp == W_RED) {
          p.trace[blockIdx.x * 32 + 24] = wlast0; p.trace[blockIdx.x * 32 + 25] = wlast1;
          p.trace[blockIdx.x * 32 + 26] = wcyc; p.trace[blockIdx.x * 32 + 27] = wcsum / (wcn ? wcn : 1);
        }
#endif
        break;
      }
      float v = 0.f;
#ifdef D1_PAIR
      // lanes 0-15: the item's first unit's 16 rows, lanes 16-31: the second unit's
#pragma unroll
      for (int w = 0; w < NCW; w++) v += partb[(pb * NCW + w) * 32 + lane];
      const int hl = lane & 15, hb = lane & 16;
#else
      if (lane < 16) {
#pragma unroll
        for (int w = 0; w < NCW; w++) v += partb[(pb * NCW + w) * 16 + lane];
      }
      const int hl = lane, hb = 0;
#endif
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
#ifdef D1_COMB1
        if (lane < 16) p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + lane] = zb;  // (the combine squares z itself)
#else
        float u = 0.f;
#ifdef D1_REDLEAN
        if (!pwr) { while (!ld_acquire_cta(&M.pwok)) __nanosleep(32); pwr = true; }
#endif
        if (hl < 16) {
          p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + hl] = zb;
#ifndef D1_REDLEAN
          while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
#endif
          u = __bfloat162float(zb) * (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF)[16 * mt + hl]));
          u *= u;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) u += __shfl_xor_sync(FULL, u, o);
        if (hl < D1_SSPR) p.ssp[(size_t)hl * 4096 + (size_t)(par * 8 + sl) * 256 + mt] = u;  // (each half's 16 lanes hold its sum)
#ifdef D1_CNTHINT
        __syncwarp();  // (the z stores of lanes 0-15 before lane 0's count)
        if (lane == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + 16 + par * 8 + k) : "memory");
#endif
#endif
      }
      __syncwarp();
#ifdef D1_REDLEAN
      if (lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(prog_s), "r"(q + NPP - 1) : "memory");
#else
      if (lane == 0) atomicMax(&M.progress, q);
#endif
#ifdef D1_WEND
      wlast0 = wr0; wlast1 = gtime(); wcyc = clock64() - wc0; wcsum += wcyc; wcn++;
#endif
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
#ifndef D1_NOWARM
#ifdef D1_COMB1
    if (b == G - 1)  // warm the end's code (the combining CTA's)
      d1k_comb1(p.zbuf, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, true, M.cred);
#else
    if (b < HD / 32)  // warm the end's code (same instructions as consumer warp 0's real pass)
      d1k_combine(p.zbuf, p.ssp + (size_t)(b % D1_SSPR) * 4096, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, true, b);
#endif
#endif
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
#ifdef D1_LATETRIG
        // experts before the last: wait for this CTA's completed position (plenty of slack, fewer premature polls);
        // the last expert: its started position (it is on the critical path)
        const int dqthr = k == E - 1 ? thr : (1 << 30);
#else
        const int dqthr = thr;
#endif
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
#ifdef D1_BPIPE
      // D1_BPIPE (ns between polls): two poll sets in flight, the next issued before the previous is checked, so a
      // completed half is seen about one round trip after its last row lands (each serial poll waited behind the
      // SM's in-flight weight bytes; at E=2 the last expert's half 1 is on the critical path). Volatile loads keep
      // the issue order.
      {
        uint4 w[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = ldcg_v(src + lane + 32 * i);
#pragma unroll 1
        for (;;) {
          WD_CHECK("aux-poll");
          __nanosleep(D1_BPIPE);
#pragma unroll
          for (int i = 0; i < 8; i++) w[i] = ldcg_v(src + lane + 32 * i);
          bool st = false;
#pragma unroll
          for (int i = 0; i < 8; i++) st |= has_sent4(v[i]);
          if (!__any_sync(FULL, st)) break;
          __nanosleep(D1_BPIPE);
#pragma unroll
          for (int i = 0; i < 8; i++) v[i] = ldcg_v(src + lane + 32 * i);
          st = false;
#pragma unroll
          for (int i = 0; i < 8; i++) st |= has_sent4(w[i]);
          if (!__any_sync(FULL, st)) {
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] = w[i];
            break;
          }
        }
      }
#else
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
#endif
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
#ifdef D1_DQA
    const uint32_t dq_s = smem_u32(&M.dq);  // D1_DQA: the progress word's shared address, once (not a generic store per unit)
#endif
#ifdef D1_PROF
    long long pw_t = 0, pm_t = 0, pp_t = 0, pb_t = 0;
#ifdef D1_SWPROF
    long long sw_t = 0, sw_w = 0, sw_n = 0;  // phase-1 B switches: total cycles, bflag-wait cycles, count
#endif
#endif
#pragma unroll 1
    for (;; n += NPP) {
      const int slot = n % NSLOT;
#ifdef D1_PROF
      long long pc0 = clock64();
#endif
#ifdef D1_CSUSP
      mbar_wait_s(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);  // suspended wait: no issue slots taken while waiting
#else
      mbar_wait(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
#endif
#ifdef D1_PROF
      long long pc1 = clock64();
      pw_t += pc1 - pc0;
#endif
#ifdef D1_LEAN
      const int qd = descs[slot];
      if (qd < 0) break;
      const int q = qd & 0x07ffffff;  // (D1_PAIR: the item's first unit)
#ifdef D1_PAIR
      const int slot1 = (n + 1) % NSLOT;
#ifndef D1_PAIRSEQ
      mbar_wait(bfull + slot1 * 8, (uint32_t)((n + 1) / NSLOT) & 1u);
#endif
#endif
#else
      const int q = descs[slot];
      if (q < 0) break;
#endif
#ifndef D1_DONETRIG
      // the aux warp's B trigger: this CTA started unit q (ascending per CTA: a plain store)
#ifdef D1_DQA
      if (warp == 0 && lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(dq_s), "r"(q + NPP - 1) : "memory");
#else
      if (warp == 0 && lane == 0) *reinterpret_cast<volatile int*>(&M.dq) = q;
#endif
#endif
      if (n == 0 && warp == 0 && lane == 0) TR(2);
#if !defined(D1_PROF) && !defined(D1_WEND)
      if (n < 16 && warp == 0 && lane == 0) TR(16 + n);
#endif
#ifdef D1_EARLY
      uint32_t esw[GPW];
      uint4 eq4[GPW][2];
      stage_load(ring + slot * STAGE, warp, lane, esw, eq4);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot * 8);  // (the piece is in registers: the slot may refill now)
#endif
#ifdef D1_LEAN
      if (qd & (1 << 30)) {
        const int k = (qd >> 27) & 7;
#else
      int kind, k, mt;
      unit_dec(q, E, kind, k, mt);
      if (kind == 2 && k != curk) {
#endif
#ifdef D1_SWPROF
        const long long swc0 = clock64();
#endif
        if (curk < 0 && warp == 0 && lane == 0) TR(8);
        if (lane == 0) st_release_cta(&M.wt[warp], k);  // (no earlier expert's buffer is needed by this warp again)
        if (!ld_acquire_cta(&M.bflag[2 * k + hw])) {
          if (warp == 0 && lane == 0) TR(6);
          if (lane == 0) st_release_cta(&M.bwait, 1);
          WD_DECL
#ifdef D1_SWPROF
          const long long sww0 = clock64();
#endif
          while (!ld_acquire_cta(&M.bflag[2 * k + hw])) { __nanosleep(32); WD_CHECK("cons-B"); }
#ifdef D1_SWPROF
          sw_w += clock64() - sww0;
#endif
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
#ifdef D1_SWPROF
        sw_t += clock64() - swc0;
        sw_n++;
#endif
      }
#ifdef D1_PROF
      long long pc2 = clock64();
      pb_t += pc2 - pc1;
#endif
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef D1_PAIR
      float accb[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef D1_PAIRSEQ
      // D1_PAIRSEQ: unit A as soon as it lands, then unit B (its landing overlaps A's math); B fragments shared
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot * 8);
      mbar_wait(bfull + slot1 * 8, (uint32_t)((n + 1) / NSLOT) & 1u);
      stage_mma(ring + slot1 * STAGE, warp, lane, bq, accb);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot1 * 8);
#else
      stage_mma2(ring + slot * STAGE, ring + slot1 * STAGE, warp, lane, bq, acc, accb);
      __syncwarp();
      if (lane == 0) { mbar_arrive(bempty + slot * 8); mbar_arrive(bempty + slot1 * 8); }
#endif
#elif defined(D1_EARLY)
      stage_mma_reg(esw, eq4, warp, bq, acc);
#else
#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else
      // TIMING ONLY (wrong results, never submit): the decode + MMA skipped (bound on consumer-speed levers)
      acc[0] = (float)ring[slot * STAGE + lane];
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot * 8);
#endif
#ifdef D1_PROF
      long long pc3 = clock64();
      pm_t += pc3 - pc2;
#endif
      // post this warp's partial sums of the unit's 16 rows (token column 0) for the reducer warp
      const int ni = n / NPP;  // (D1_PAIR: items)
      const int pb = ni % NPART;
      if (ni >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((ni / NPART) - 1) & 1u);
      float* part = partb + (pb * NCW + warp) * 16 * NPP;
      if (c == 0) { part[g] = acc[0]; part[8 + g] = acc[2]; }
#ifdef D1_PAIR
      if (c == 0) { part[16 + g] = accb[0]; part[24 + g] = accb[2]; }
#endif
      if (warp == 0 && lane == 0) M.pq[pb] = q;
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bpfull + pb * 8);
#ifdef D1_PROF
      pp_t += clock64() - pc3;
#endif
    }
#ifdef D1_PROF
    if (lane == 0 && warp < 4) {
#ifdef D1_SWPROF
      pw_t = sw_w; pp_t = sw_t | (sw_n << 40);  // (SWPROF: slots 0 / 2 carry the switch wait / total + count)
#endif
      p.trace[blockIdx.x * 32 + 16 + warp * 4 + 0] = (unsigned long long)pw_t;
      p.trace[blockIdx.x * 32 + 16 + warp * 4 + 1] = (unsigned long long)pm_t;
      p.trace[blockIdx.x * 32 + 16 + warp * 4 + 2] = (unsigned long long)pp_t;
      p.trace[blockIdx.x * 32 + 16 + warp * 4 + 3] = (unsigned long long)(pb_t | ((long long)n << 40));
    }
#endif
#ifdef D1_WEND
    if (lane == 0) TR(16 + warp);  // D1_WEND: this consumer warp's last post
#endif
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
#ifdef D1_COMB1
    if (b == G - 1) {  // D1_COMB1: this CTA's consumer warps finalize every feature
      while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
      d1k_comb1(p.zbuf, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, false, M.cred);
      if (warp == 0 && lane == 0) TR(7);
    }
#else
    // combine, distributed: warp 0 of CTA c < 128 finalizes features [32 c, 32 c + 32) (d1k_combine)
    if (warp == 0 && b < HD / 32) {
      while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
      for (int cb = b; cb < HD / 32; cb += G)  // (grids below 128 CTAs: H200 emulation runs)
        d1k_combine(p.zbuf, p.ssp + (size_t)(cb % D1_SSPR) * 4096, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, false, cb,
#ifdef D1_EGPROF
                    cb == b ? reinterpret_cast<unsigned long long*>(p.trace) + (size_t)b * 32 + 28 : nullptr,
#else
                    nullptr,
#endif
#ifdef D1_CNTHINT
                    p.ctrl + 16 + par * 8);
#else
                    nullptr);
#endif
      if (lane == 0) TR(7);
    }
#endif
  }
  __syncthreads();
#ifdef D1_ONEGEN
  // D1_ONEGEN: one generation step per call (CTA 0 adds G) instead of one same-address atomic per CTA at exit (the
  // next call is stream-ordered after this one, and every CTA read the generation at its start)
  if (tid == 0 && b == 0) atomicAdd(p.ctrl, G);
#else
  if (tid == 0) atomicAdd(p.ctrl, 1);
#endif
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
"""
_D1K_CPP = r"""
#include <torch/extension.h>
void d1k_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor trace, int64_t grid,
                 torch::Tensor ssp);
"""
_D1K_FLAGS = ['-DD1_PMAX=32', '-DD1_LEAN', '-DD1_DQA', '-DD1_CHOIST', '-DD1_CRED', '-DD1_CPOLL2', '-DD1_CPOLL3', '-DD1_REDLEAN', '-DD1_ONEGEN', '-DD1_SSPR=16', '-DD1_NSTAT=2', '-DD1_RTE=2', '-DD1_NSTATHI=9']
_D1K_MODS = {}


def _d1k_module(flags=None):
    fl = tuple(_D1K_FLAGS if flags is None else flags)
    if fl not in _D1K_MODS:
        name = "sub_v226_d1k" + "".join(re.sub(r"\W", "_", f.replace("-D", "_")) for f in fl)
        _D1K_MODS[fl] = load_inline(name, cpp_sources=_D1K_CPP, cuda_sources=_D1K_CUDA, functions=["d1k_forward"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                                                       "-lineinfo"] + list(fl), verbose=False)
    return _D1K_MODS[fl]


def _d1k_state(device):
    return {
        "inter": torch.full((2 * 8, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "zbuf": torch.full((2 * 8, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "ssp": torch.full((16 * 2 * 8 * 256,), -1, dtype=torch.int32, device=device).view(torch.float32),  # (D1_SSPR <= 16 replicas)
        "ctrl": torch.zeros((64,), dtype=torch.int32, device=device),
        "trace": torch.zeros((132 * 32,), dtype=torch.int64, device=device),
    }


def _d1k_run(mod, data, own, d1, out):
    mod.d1k_forward(data["hidden_states"], data["topk_ids"], data["topk_weights"], data["config"]["local_start"],
                    own["w1"], own["w2"], own["gs1"], own["gs2"], own["postw"], d1["inter"], d1["zbuf"], out, d1["ctrl"],
                    d1["trace"], own["grid"], d1["ssp"])
    return out


def prepare(weights):
    # the external MAIN build compiles in a background thread while our weights are repacked and our builds compile
    import threading
    lo, cnt = _X_LOCAL_START, _X_LOCAL_EXPERTS
    prmt = _X_PRMT_SCALES and _X__scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    # (CSC chains: their prepare adds these defines when the compressed copies fit -- precompile that build)
    if prmt and globals().get("_X_XCSC", False) and globals().get("_X_XCSC_SFX", True):
        sfx = sfx + ("-DOKC_CSC=1",)
        if globals().get("_X_XCSC5_SFX", False):
            sfx = sfx + ("-DOKC_CSC5=1",)
    th = threading.Thread(target=lambda: _X__ext(tuple(_X__main_defines(sfx)) + sfx), daemon=True)
    th.start()
    own = _own_prepare(weights)
    th.join()
    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st


import os
# ---------------- lab: H200 A/B timing of compile-time variants + base timeline (diagnostics only, inside prepare) ------
LAB_VARIANTS = [('a8', ['-DDBG_NOW', '-DEARLYARR', '-DNMTSH', '-DWU2', '-DWSLOTU', '-DMOE_SUSP', '-DFASTD1', '-DMPL2', '-DIDXORD', '-DPACKSC', '-DSTAG2=300']), ('a32', ['-DDBG_NOW', '-DMPASS', '-DEARLYARR', '-DNMTSH', '-DWU2', '-DWSLOTU', '-DMOE_SUSP', '-DFASTD1', '-DMPL2', '-DIDXORD', '-DPACKSC', '-DSTAG2=300']), ('ta8', ['-DDBG_NOW', '-DEARLYARR', '-DNMTSH', '-DWU2', '-DWSLOTU', '-DMOE_SUSP', '-DFASTD1', '-DMPL2', '-DIDXORD', '-DPACKSC', '-DSTAG2=300', '-DMOE_TRACE', '-DTRACE_SMEM', 'ONLY:J8']), ('ta32', ['-DDBG_NOW', '-DMPASS', '-DEARLYARR', '-DNMTSH', '-DWU2', '-DWSLOTU', '-DMOE_SUSP', '-DFASTD1', '-DMPL2', '-DIDXORD', '-DPACKSC', '-DSTAG2=300', '-DMOE_TRACE', '-DTRACE_SMEM', '-DMOE_IT', 'ONLY:J16'])]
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
            _LAB_MODS[tag] = load_inline("sub_atl1_clk", cpp_sources=CLK_CPP, cuda_sources=CLK_SRC, functions=["alu", "dram", "aloop", "tmas", "tmasx"],
                                         verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "bwss":
            _LAB_MODS[tag] = load_inline("sub_atl1_bwss", cpp_sources=BWSS_CPP, cuda_sources=BWSS_SRC, functions=["run"],
                                         verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "depth":
            _LAB_MODS[tag] = load_inline("sub_atl1_depth", cpp_sources="void run(torch::Tensor buf, long long per_sm, int stage, int slots, torch::Tensor hot, torch::Tensor cold, torch::Tensor tr, torch::Tensor lat, int nprobe, int pfd);",
                                         cuda_sources=DEPTH_SRC, functions=["run"], verbose=False,
                                         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "wloop":
            _LAB_MODS[tag] = load_inline("sub_atl1_wloop", cpp_sources="void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid);",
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
        _LAB_MODS[tag] = load_inline("sub_atl1_" + tag, cpp_sources=CPP_SRC + (TRACE_CPP if tr else "") +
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
                    state["zbuf"], out, state["ctrl"], state["xp"], state["ip"], *extra,
                    int(os.environ.get("LAB_GRID", "0") or 0) or state["grid"], rr)  # LAB_GRID: H200 emulation (local)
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


def kernel_fn(data, state):
    M = data["hidden_states"].shape[0]
    if M == 1 and data["config"]["local_count"] == LOCAL:
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device=data["hidden_states"].device)
        return _d1k_run(_d1k_module(), {"hidden_states": data["hidden_states"].contiguous(),
                                         "topk_ids": data["topk_ids"].contiguous(),
                                         "topk_weights": data["topk_weights"].contiguous(),
                                         "config": data["config"]}, state["own"], state["d1k"], out)
    if M <= _HYB_THRESH or (_HYB_HI and M > _HYB_HI):
        return _own_kernel_fn(data, state["own"])
    return _X_kernel_fn(data, state["ext"])


# ============================== EXTERNAL KERNEL (Apache-2.0, notices below) ==============================
# okc: problem=muse_moe_w4a16
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
"""Routed experts (NVFP4 W4A16 MoE) as one persistent CUDA kernel.

Algorithm
---------
For each token, up to ``TOP_K`` of the 256 experts are active, and this rank
owns ``LOCAL_EXPERTS`` of them. The work is a gated MLP per expert:

1.  Routing (``route`` in the CUDA source): every CTA redundantly builds the
    same per-expert token lists from ``topk_ids`` -- counts, offsets, and a
    sorted ``(token, slot)`` entry list -- plus a job list. An expert with
    more than ``SKINNY_MAX_TOKENS`` tokens becomes one or more *fat* jobs
    (chunks of ``FAT_MAX_TOKENS`` tokens); the rest become *skinny* jobs.
    Fat jobs are listed first, largest first.
2.  Phase A (gate + up, ``GEMM1 + SwiGLU``): each job's tokens are
    multiplied by the expert's packed NVFP4 gate/up weights. A *skinny* unit
    is 16 rows x full K with warps splitting K and ``mma.sync``; a *fat*
    unit is 256 rows x full K streamed through shared memory in K-stages.
    The SwiGLU output lands in ``inter`` (bf16).
3.  Phase B (down, ``GEMM2``): the same jobs run again with the expert's
    down weights, reading ``inter``. The epilogue multiplies by
    ``1 + post_norm_w`` (the post-expert RMSNorm weight, kept bf16 as given)
    and writes fp32 rows to ``ybuf`` plus each route's sum of squares to
    ``ss`` (double-buffered per launch generation).
4.  Final pass: ``out[t] = sum_s topk_w[t, s] * rsqrt(ss[pos] / HIDDEN + eps)
    * ybuf[pos]``. A grid barrier between the phases and the final pass
    makes every CTA's phase-B writes visible to every CTA.

Scheduling: one persistent grid (one CTA per SM) runs both phases. Fat
units go first (round-robin over CTAs); skinny units are split by cost so
every CTA carries the same total cost, with a small run-time pool of tail
units claimed atomically (stream-K). With no fat jobs, phase A's last ring
refills already prefetch this CTA's first phase-B units (cross-phase
prefill).

Which kernel runs depends on the batch: ``kernel_fn`` picks one of four
compile-time variants of the same source (``MAIN`` / ``TINY`` / ``TINY2`` /
``MID``), selected by token count; the large-batch variant additionally
switches to an RS-wgmma implementation (``OKC_WGS``) for the main band.
Weights are only repacked (bit/byte permutations) in ``prepare`` -- never
requantized -- into the four layouts the kernel reads: packed
mma.sync order, fat order, unit-contiguous order, and natural-k / WGS
order.

Constraints the code preserves (OKC rules)
------------------------------------------
* One Python file; native CUDA only, via ``torch.utils.cpp_extension.
  load_inline``.
* CUDA-graph capturable: no host synchronisation in the timed path.
  ``kernel_fn`` allocates a fresh ``out`` every call, reads no tensor
  back to host, and launches only ``okc_run``. Host syncs exist only in
  ``prepare`` (one-time setup) and in the ``DIAG`` diagnostics, both
  outside the timed path.
* Fresh inputs each call, no caching across calls: the only
  module-level cache is ``_EXTS``, which maps a compile-time define
  tuple to its compiled extension module. It caches compiled code,
  never activations, weights, or outputs.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class _X_Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


class _X_Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class _X_Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: _X_Config


# ---------------------------------------------------------------- model shape
# These are the task's model dimensions, not tunables. The CUDA source has
# its own copies (HD / ID) because it is compiled standalone; keep them in
# sync by hand -- there is no mechanism to share a constant across the
# Python/CUDA boundary in a load_inline submission.
_X_HIDDEN = 4096            # d_hidden and d_expert (the MoE is square)
_X_TOP_K = 8                # routes per token
_X_N_EXPERTS_TOTAL = 256    # experts across all ranks
_X_LOCAL_START = 0          # first expert owned by this rank
_X_LOCAL_EXPERTS = 32       # experts owned by this rank (ep8 sharding)
_X_SHARDING = "ep8"

# ------------------------------------------------------- per-call chunking
# kernel_fn runs the kernel in slices of at most this many tokens: the
# kernel's scratch (inter / ybuf / ss) is sized for this bound.
_X_CHUNK_TOKENS = 384
_X_EMAX = _X_CHUNK_TOKENS * _X_TOP_K          # max (token, route) entries per chunk
_X_JMAX = 32 + _X_EMAX // 64 + 8           # max jobs per chunk (upper bound)

# ------------------------------------------------------------- WGS scratch
# Stream-K fixup area: mirror of the CUDA-side WGS_FIXF / WGS_XROWS.
_X_WGS_SLOTS = 160                      # fixup slots per phase (>= grid + 1)
_X_WGS_FIXW = 4096                      # floats per (slot, warpgroup) fixup
_X_WGS_FIXF = 2 * _X_WGS_SLOTS * 4 * _X_WGS_FIXW + 2 * _X_WGS_SLOTS * 4 + 136 * 16
_X_WGS_XROWS = _X_EMAX + 8 * (32 + _X_EMAX // 32 + 8)

# ------------------------------------------- compile-time variant selection
# The four variants are the same CUDA source compiled with different
# -D flags -- i.e. different tile / scheduling choices, not different code.
# Flag tuples are part of the submission's tuned behaviour; do not edit
# them without re-gating on GPU. kernel_fn picks by token count M.
_X_MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_FWARM=64", "-DOKC_FINLD=1", "-DOKC_FINPP=1", "-DOKC_RTCOST=1", "-DOKC_EPIPK=1", "-DOKC_EPIRCP=1", "-DOKC_EPITANH=1")
# M <= TINY_MAX_M: skinny-only build; a job never has more than M tokens,
# so there are no fat units.
_X_TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",
                "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
_X_TINY_MAX_M = 4
# TINY_MAX_M < M <= TINY2_MAX_M: a second skinny-only build with a shorter
# helper-warp tail.
_X_TINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0",
                 "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                 "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1")
_X_TINY2_MAX_M = 8
# TINY2_MAX_M < M <= MID_MAX_M: tiny-style build with experts of more than
# SKINNY_MAX_TOKENS tokens split into <= SKINNY_MAX_TOKENS-token jobs.
_X_MID_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0",
               "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",
               "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2",
               "-DOKC_FINPF=1")
_X_MID_MAX_M = 16
# 17 <= M <= _X_W32_MAX_M: the WGS MAIN build with a deeper weight ring (tools/patch_w32.py); () = off
_X_MAIN_ONLY = ("-DOKC_EPITANH=1",)
_X_W32_EXTRA = ('-DOKC_WGSXR=32', '-DOKC_MMAX=32')
_X_W32_MAX_M = 32
# M 17..63 runs on the WGS MAIN build; M >= 64 is MAIN by default below.
# The skinny ring's slot count when the caller does not pin -DOKC_NS.
_X_MAIN_NS = 3

# The M >= 64 build used when the scale bytes rule out the PRMT decode
# (the WGS kernel needs it): the mma.sync kernel with the same shapes.
_X_MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7",
                         "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0")

# ------------------------------------------------------------- feature flags
# Programmatic dependent launch for embedders whose graph runs this kernel
# right after other kernels (the kernel waits on griddepcontrol.wait before
# touching their outputs). Off: one launch per call gains nothing.
_X_PDL = False
# Scale decode with PRMT + IMAD instead of the smem LUT; exact only when
# every block-scale byte of the local experts is a positive normal e4m3
# value (0x08..0x7E). prepare() checks the actual weights and keeps the
# LUT build otherwise.
_X_PRMT_SCALES = True
# DQ7: the bit layout whose decode is 7 ALU ops + 2 IMAD.SHL per 8 weights
# (the kernel gets -DOKC_DQ7=1 via _ext).
_X_DQ7 = True

# ---------------------------------------------------------------- diagnostics
# All off in a submission run. DIAG makes prepare() print an H200 timing
# table (untimed); DIAG_BW additionally runs the BW_SRC microbenchmarks.
_X_DIAG = False
_X_DIAG_VARIANTS = {}         # name -> defines, timed in diag mode
_X_DIAG_BW = False
_X_DIAG_BW_MODES = (5, 8, 12, 16) + tuple(range(17, 25))

# Extension-point for out-of-tree experiments: "@name" in a defines tuple
# swaps the compiled source to ALT_SRCS[name]. Empty in a submission.
_X_ALT_SRCS = {}

# Bit layout of a 32-bit word holding 8 E2M1 codes for one MMA k-step of
# one lane: register R (0..3) is (h, j0) = (0,0) (1,0) (0,2) (1,2): rows
# g+8h, k = base + 4s + j0 (+1 for the upper bf16). Code bits (m, e0, e1, s)
# land at output bits (6, 7, 8, 15) (+16 for the upper half) after the
# per-register rotation used by dq4().
_X__REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


_X_CUDA_SRC = r'''
// ---------------------------------------------------------------- roadmap
// Compile-time knobs (the OKC_* values the host actually passes, plus
// defaults for the rest) -> Params / Smem -> small helpers (dequant,
// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:
// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +
// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,
// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.
// v2: dead #if branches pruned for the only builds the host compiles
// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus
// the MAIN fallback; BW with no -D), sm_90a only; dead functions,
// defines and BW switch cases removed. Taken-path code is unchanged.
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#if 1  // (closed by the guard's original #endif below)
#ifndef OKC_EARLYW
#define OKC_EARLYW 0
#endif
#if OKC_EARLYW && defined(OKC_XFAST) && OKC_XFAST
#error "EARLYW and XFAST"
#endif
#if OKC_EARLYW && defined(OKC_GATHV) && OKC_GATHV
#error "EARLYW: GATHV uses the weight ring as its scratch"
#endif
#ifndef OKC_NOFENCE
#define OKC_NOFENCE 1  // WGS: no fence before a split unit's read-back (tools/patch_nofence.py)
#endif
#ifndef OKC_MERGEF
#define OKC_MERGEF 1  // WGS: one full barrier per slot for weights + x (tools/patch_mergef.py)
#endif
#ifndef OKC_MS1
#define OKC_MS1 1
#endif
#ifndef OKC_CSC
#define OKC_CSC 0
#endif
#ifndef OKC_CSCP
#define OKC_CSCP 0
#endif
#endif
#define OKC_USE_TMA 1
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#ifndef OKC_FT_T
#define OKC_FT_T 64
#endif
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#define OKC_BIGM 64
#define OKC_XPF 0
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#define OKC_NOLOAD 0

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
#ifndef OKC_XREL
#define OKC_XREL 0
#endif
#ifndef OKC_FINLD
#define OKC_FINLD 0  // tools/patch_finld.py
#endif
#ifndef OKC_FINPP
#define OKC_FINPP 0  // tools/patch_finpp.py
#endif
#ifndef OKC_FIN2
#define OKC_FIN2 0
#endif
#ifndef OKC_FWARM
#define OKC_FWARM 0  // > 0: CTAs that are not among the last OKC_FWARM barrier arrivals run the zeroing + final pass once
                     // dry (same code, stores off) while they wait: its first-run instruction fetch leaves the tail
#endif
#ifndef OKC_XFAST
#define OKC_XFAST 0
#endif
#ifndef OKC_EPIPK
#define OKC_EPIPK 0  // tools/patch_epipk.py
#endif
#ifndef OKC_EPITANH
#define OKC_EPITANH 0  // tools/patch_epipk.py: phase-A silu with one tanh.approx (EPIPK path)
#endif
#ifndef OKC_EPIRCP
#define OKC_EPIRCP 0  // tools/patch_epipk.py: phase-A silu 1 / (1 + e) by Newton steps, not MUFU.RCP
#endif
#ifndef OKC_RTCOST
#define OKC_RTCOST 0  // tools/patch_rtcost.py
#endif
#if OKC_RTCOST && !OKC_PRMTSC  // (the scale LUT is in use: compile-time tables)
#undef OKC_RTCOST
#define OKC_RTCOST 0
#endif
#ifndef OKC_GATHV
#define OKC_GATHV 0
#endif
#ifndef OKC_XL2
#define OKC_XL2 0
#endif
#ifndef OKC_XRELNS
#define OKC_XRELNS 64
#endif
#ifndef OKC_XRELB
#define OKC_XRELB 16
#endif
#ifndef OKC_XRELT
#define OKC_XRELT 2000
#endif
constexpr int NTL = NT + (OKC_WGS ? (OKC_XREL ? 96 : 64) : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers
#if OKC_WS || OKC_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL - ((OKC_WGS && OKC_XFAST) ? 32 : 0)) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (OKC_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)
#ifndef OKC_MMAX
#define OKC_MMAX 384
#endif
constexpr int MMAX = OKC_MMAX, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)
  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)
  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)
  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // WGS: per job, rows of xA written
  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit
  int* doneA;      // [JMAX]
  __nv_bfloat16* inter;  // [EMAX, ID]
  float* ybuf;     // [EMAX, HD]
  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1
  float* ss1;      // [EMAX]
  __nv_bfloat16* out;
  unsigned long long* dbg;
  unsigned long long wgsPA, wgsPB;  // RTCOST: this launch's stream-K cost tables (packed bytes, n-tiles 1..8)
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums
#else
  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
  int wglast[4];      // WGS: this warpgroup completed a split unit
  int useg[4];        // USEG: segments started per warpgroup
  int xrq[16][16];    // XREL: per-consumer-warp ring of doneAs indices to publish
  int xrh[16];        // XREL: per-warp enqueue count (st.release.cta by the warp's lane 0)
  int xrd[16];        // XREL: the warp finished phase A (no more enqueues)
  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job
  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job
  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost
#else
  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)
#endif
#if OKC_WGS
  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
  int fwarm;         // OKC_FWARM: this CTA runs the dry pass
};

// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide
// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two 8x8 b16 matrices (rows: lanes 0-7 / 8-15 give the row addresses) -> one register each
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
#ifndef OKC_USEG
#define OKC_USEG 0
#endif
#define USEG(i, f, v) do { if (OKC_DEBUG && OKC_USEG && p.dbg && (i) < 16) p.dbg[gridDim.x * 40 + ((size_t)(blockIdx.x * 4 + wg) * 16 + (i)) * 8 + (f)] = (v); } while (0)
#define DBG2(k) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 32 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,
// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe
  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}


// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
// returns per-token partial sum of squares (2 values) for this lane's two tokens
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}



// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the
// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the
// ALU pipe, which the FP4 decode saturates
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

constexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}

// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units
// from a run-time atomic pool, the #else variant issues a fixed static
// range. The bodies share most of their epilogue code, but the pool-claim
// logic interleaves with the ring refill in ways a merge would risk
// changing; keep them in sync by hand.
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;  // static units: no slot lookup
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B's prefetched units follow)
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else  // static skinny_ring: fixed range, no run-time pool
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
  }
  seq = seq0 + nU;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens
// ---------------------------------------------------------------- fat unit through the smem ring
// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x
// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile
// for the stage is staged by cp.async into two buffers that live in slots 3..4.
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};

// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from
// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads
  // k block cc at byte offset 32 st
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired
  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();  // the previous chunk's group retired: its register set may be rewritten
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f
}

// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}

template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;  // 16
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
      CTA_SYNC();  // x stage visible to every warp
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();  // slot sl and the x stage consumed
      ++xq;
      // refill: the stage NSF ahead, in this unit or the next one
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    // epilogue of unit u (registers -> global)
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}



// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring
#endif
  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B's skinny units are slower, so its ratio is lower)
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}

#if OKC_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#ifndef OKC_WGSNX
#define OKC_WGSNX 3                             // x ring slots
#endif
#ifndef OKC_WGSNS
#define OKC_WGSNS 3
#endif
constexpr int WGS_NS = OKC_WGSNS;               // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_GB = OKC_CSC ? 35072 : 36864;  // a stage's bytes in global memory (CSC: compressed scales)
constexpr int WGS_PIECE = 9216;                 // one warpgroup's weights in a stage
#if OKC_CSC
// this lane's 8 scale bytes of the stage in ring slot ws (compressed: nibble word + the warp's exception entries);
// 32-bit shared addresses throughout (generic pointers cost registers at the 96-register cap: CSC + MS1 spilled)
__device__ __forceinline__ uint2 wgs_csc_scales(const unsigned char* ring, int ws, int w16, int lane) {
  const uint32_t rs = smem_u32(ring);
  const uint32_t cz = rs + (uint32_t)(ws * UNIT_BYTES + 32768);
  uint32_t nb, e0, e1;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(nb) : "r"(cz + (uint32_t)((w16 * 32 + lane) * 4)) : "memory");
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(e0) : "r"(cz + 2048u + (uint32_t)w16) : "memory");
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(e1) : "r"(cz + 2049u + (uint32_t)w16) : "memory");
  uint2 sv;
  sv.x = (nb & 0x0F0F0F0Fu) + 0x68686868u;
  sv.y = ((nb >> 4) & 0x0F0F0F0Fu) + 0x68686868u;
  if (e1 > e0) {  // bytes outside the nibble window (most stages): through a 256-B scratch in a ring slot's free tail
    const uint32_t scr = rs + (uint32_t)((w16 / 7) * UNIT_BYTES + WGS_GB + (w16 % 7) * 256);
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(scr + (uint32_t)lane * 8u), "r"(sv.x), "r"(sv.y) : "memory");
    __syncwarp();
    for (uint32_t i = e0 + (uint32_t)lane; i < e1; i += 32u) {
      uint32_t en;
      asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(en) : "r"(cz + 2048u + 32u + 2u * i) : "memory");
      asm volatile("st.shared.u8 [%0], %1;\n" ::"r"(scr + (en & 255u)), "r"(0x40u + (en >> 8)) : "memory");
    }
    __syncwarp();
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(sv.x), "=r"(sv.y) : "r"(scr + (uint32_t)lane * 8u) : "memory");
    __syncwarp();  // the scratch is rewritten at this warp's next stage
  }
  return sv;
}
#endif
#ifndef OKC_WGSXR
#define OKC_WGSXR OKC_FT_T
#endif
constexpr int WGS_XS = (OKC_WGSXR / 8) * 4096;  // an x slot: up to OKC_WGSXR rows x 256 K (launcher: M <= it)
constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = 2 * WGS_NS + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
static_assert(!OKC_MERGEF || WGS_NX == WGS_NS, "MERGEF: the x and weight rings must have the same slots");
constexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at
// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each
#ifndef OKC_WGSA1
#define OKC_WGSA1 112  // phase-A cost of an 8-token (NTT 1) stage
#endif
#ifndef OKC_WGSA
#define OKC_WGSA OKC_WGSA1, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#endif
#ifndef OKC_WGSB1
#define OKC_WGSB1 100  // phase-B cost of an 8-token (NTT 1) stage
#endif
#ifndef OKC_WGSB
#define OKC_WGSB OKC_WGSB1, 104, 115, 123, 132, 144, 156, 174
#endif
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#if OKC_RTCOST
// RTCOST: the launch's tables, copied into lut[252..255] at kernel entry
#define WGS_COST(S_, pb_, cnt_) ((int)((reinterpret_cast<const unsigned long long*>((S_).lut + 252)[(pb_)] >> (8 * ((((cnt_) + 7) >> 3) - 1))) & 255ull))
#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif
#ifndef OKC_WGSREORD
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#endif
#ifndef OKC_GATHB
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#endif
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#ifndef OKC_WGSDFIN
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#endif
#ifndef OKC_WGSFCI
#define OKC_WGSFCI 3
#endif
#ifndef OKC_WGSGS
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
#endif
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
// two producer warps: the weights warp streams every stage's 36 KB through the weight ring (TMA, lane 0), the x warp
// gathers every stage's x slice into the x ring (cp.async) and, in phase B, first waits for the job's phase-A units;
// so the weights run ahead by the whole ring even while x waits
// Phase A runs a CTA's trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit's
// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase
// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the
// order (its first stages wait for phase A's units in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
#if OKC_XFAST
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_XFAST
  asm volatile("bar.sync 8, %0;\n" ::"n"(NT + 64) : "memory");  // this CTA's stage ranges are ready (x producer)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
      if (n == 0) DBG2(6);
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_GB;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_GB) : "memory");
#if OKC_XL2
      // an expert split into several fat jobs: its chunks stream the same weight stages at other times (other CTAs)
      const bool xl2_multi = j < S.njF && ((j + 1 < S.njF && S.jE[j + 1] == S.jE[j]) || (j > 0 && S.jE[j - 1] == S.jE[j]));
      const unsigned long long xl2_pol = xl2_multi ? (OKC_XL2 == 2 ? 0x14F0000000000000ull : 0x1000000000000000ull) : 0x12F0000000000000ull;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GB), "r"(smem_u32(bar)), "l"(xl2_pol) : "memory");
#else
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GB), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
#else
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_EARLYW
  asm volatile("bar.sync 10, 64;\n" ::: "memory");  // this CTA's stage ranges (the x producer; the gather may still run)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#endif
  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;
  // issue stages until n == limit (resumable: pb / i / gs persist)
  auto run = [&](int limit) {
#pragma unroll 1
    for (; pb < 2; ++pb, i = 0, gs = -1) {
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
      if (gs < 0) gs = wgs_split(pb, g0, g1);
      const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
      const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
      for (; i < g1 - g0; ++i, ++gs, ++n) {
        if (n >= limit) return;
        if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
        uint64_t* bar = S.bars + BW_F + ws;
        if (n == 0) DBG2(6);
        const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_GB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_GB) : "memory");
  #if OKC_XL2
        // an expert split into several fat jobs: its chunks stream the same weight stages at other times (other CTAs)
        const bool xl2_multi = j < S.njF && ((j + 1 < S.njF && S.jE[j + 1] == S.jE[j]) || (j > 0 && S.jE[j - 1] == S.jE[j]));
        const unsigned long long xl2_pol = xl2_multi ? (OKC_XL2 == 2 ? 0x14F0000000000000ull : 0x1000000000000000ull) : 0x12F0000000000000ull;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GB), "r"(smem_u32(bar)), "l"(xl2_pol) : "memory");
  #else
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GB), "r"(smem_u32(bar)) L2H_ARG : "memory");
  #endif
        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      }
    }
  };
#if OKC_EARLYW
  if ((threadIdx.x & 31) == 0) run(OKC_EARLYW);
  __syncwarp();
  WS_JOIN();  // (this warp's part of the CTA-wide join, after its early stages)
  if ((threadIdx.x & 31) != 0) return;
#endif
  run(0x7fffffff);
}
#endif
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#if OKC_EARLYW
  __threadfence_block();
  asm volatile("bar.arrive 10, 64;\n" ::: "memory");  // the weight producer may start
#endif
#if OKC_XFAST
  asm volatile("bar.arrive 8, %0;\n" ::"n"(NT + 64) : "memory");  // ranges ready: weight producer + consumers
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
#if OKC_XFAST
      if (pb == 0 && i < min(WGS_NX, g1 - g0)) {  // built by the consumers (wgs_xlocal): slot already full
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
        continue;
      }
#endif
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32); }
      uint64_t* bar = S.bars + (OKC_MERGEF ? BW_F : BX_F) + xs;  // (MERGEF: the stage's one full barrier)
      if (n == 0) DBG2(5);
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
#if OKC_XFAST
// XFAST: this CTA's first phase-A stages' x slices, built by the consumer threads from x straight into x ring slots
// 0 .. nb-1 (the slot layout the gather + TMA path produces: uint4 (r, G) of stage st at ((r >> 3) * 32 + G) * 8 + (r & 7),
// lane G holding the bf16 pairs B(G) + 32 t, B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)); then the full barriers
__device__ void wgs_xlocal(const Params& p, Smem& S, unsigned char* ring) {
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1), nb = min(WGS_NX, g1 - g0);
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  for (int i = 0; i < nb; ++i) {
    const int gs = sp + i < g1 ? sp + i : g0 + (sp + i - g1);
    const int u = gs >> 4, st = gs & 15, j = u >> 5, cnt = S.jC[j];
    unsigned char* slot = xring + i * WGS_XS;
    for (int r = w; r < cnt; r += NW) {  // one row per warp: its stage slice, 512 B, one 16-B chunk per lane
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + st * 256) + lane);
      const unsigned e4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int P = 4 * lane + e, b = P & 31, t = P >> 5;               // pair P of the stage
        const int Gd = (b & 1) | ((b >> 3) << 1) | (((b >> 1) & 3) << 3);  // the lane whose B(G) is b
        *reinterpret_cast<unsigned*>(slot + ((((r >> 3) * 32 + Gd) * 8 + (r & 7)) * 16) + t * 4) = e4[e];
      }
    }
    for (int r = cnt + w; r < ((cnt + 7) >> 3) << 3; r += NW)  // padding rows: zeros, as in xA (never written there)
      *reinterpret_cast<uint4*>(slot + ((((r >> 3) * 32 + lane) * 8 + (r & 7)) * 16)) = make_uint4(0u, 0u, 0u, 0u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic-proxy stores -> the wgmma's async reads
  CTA_SYNC();
  if (tid == 0)
    for (int i = 0; i < nb; ++i) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BX_F + i)) : "memory");
}
#endif
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
#if OKC_GATHV
          // GATHV: the stage's 512 B, one coalesced 16-B load per lane (permuted below through shared memory)
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256) + (tid & 31));
#else
          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
#endif
        }
      }
    }
#if OKC_GATHV
    {  // KPERM3 through this warp's 512-B scratch (the weight ring: no producer has started yet): lane G takes the
       // bf16 pairs B(G) + 32 t, t = 0..3, of the stage, B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
      const int G = tid & 31, B = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
      unsigned* scr = reinterpret_cast<unsigned*>(S.xbuf_ptr) + (tid >> 5) * 128;
#pragma unroll
      for (int k = 0; k < GB; ++k) {
        const bool act = __any_sync(0xffffffffu, d[k] != nullptr);  // (warp-uniform: one row per k for the whole warp)
        if (!act) continue;
        reinterpret_cast<uint4*>(scr)[G] = v[k];
        __syncwarp();
        const uint4 o = make_uint4(scr[B], scr[B + 32], scr[B + 64], scr[B + 96]);
        __syncwarp();
        if (d[k]) *d[k] = o;
      }
    }
#else
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
#endif
  }
  CTA_SYNC();
  if (tid == 0) DBG2(3);
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
    DBG2(4);
  }
}
// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split
// unit's share and, if that completes the unit, read the summed partials back and run its epilogue.
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout) instead of row-major inter
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
#if OKC_EPIPK
    // EPIPK: bf16 pairs (lane g^1 swaps one value), one 4-byte store per lane: the warp writes the n-tile's whole
    // [8 token rows][8 k] block of 128 B in one instruction
    {
      float v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
#if OKC_EPITANH
        // silu(x) = x / 2 * (1 + tanh(x / 2)): one MUFU (tanh.approx, rel. error ~2^-11, far below bf16's 2^-8)
        // instead of ex2 + rcp on the quarter-rate XU pipe
        const float hg = 0.5f * gt;
        float th;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hg));
        v[h] = probe_q(fmaf(hg, th, hg) * up);
#elif OKC_EPIRCP
        // 1 / (1 + e) without MUFU.RCP: integer seed + 3 Newton steps on the FMA pipe (e clamped: d in [1, 2^100])
        const float dd = 1.f + fminf(__expf(-gt), 1.2676506e30f);
        float r = __int_as_float(0x7EF311C3 - __float_as_int(dd));
        r = r * fmaf(-dd, r, 2.f);
        r = r * fmaf(-dd, r, 2.f);
        r = r * fmaf(-dd, r, 2.f);
        v[h] = probe_q(gt * r * up);
#else
        v[h] = probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up);
#endif
      }
      const bool odd = (g & 1) != 0;
      const float o = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);  // even lanes get g+1's token 2t, odd g-1's 2t+1
      const int tk = nt * 8 + 2 * t + (odd ? 1 : 0);
      if (tk < cnt) {
        const int c0 = col & ~1;  // the pair's first column (even)
        __nv_bfloat162 pr = odd ? __floats2bfloat162_rn(o, v[1]) : __floats2bfloat162_rn(v[0], o);
        uint32_t* dst = reinterpret_cast<uint32_t*>(p.xB + (size_t)S.jrow[j] * HD +
            (size_t)((((c0 >> 8) * ntt + (tk >> 3)) * 32 + ((c0 & 255) >> 3)) * 64 + (tk & 7) * 8 + (c0 & 7)));
        asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(dst), "r"(*reinterpret_cast<uint32_t*>(&pr)),
                     "l"(0x14F0000000000000ull) : "memory");
      }
    }
#else
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
#endif
  } else {
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }
  }
}
#if OKC_XREL
// XREL: this warp's phase-A completion of doneAs index idx (all lanes call it; lane 0 publishes at CTA scope after the
// warp's own stores, which __syncwarp orders). 16 entries per warp ring: a warp completes far fewer phase-A units
// per launch than the release warp can lag behind (it drains every few hundred ns)
__device__ __forceinline__ void xrel_enqueue(Smem& S, int idx) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) {
    const int w = threadIdx.x >> 5, h = S.xrh[w];
    S.xrq[w][h & 15] = idx;
    asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&S.xrh[w])), "r"(h + 1) : "memory");
  }
}
__device__ __forceinline__ void xrel_done(Smem& S) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&S.xrd[threadIdx.x >> 5])), "r"(1) : "memory");
}
// the release warp (lane w watches consumer warp w): every batch -> one fence.acq_rel.gpu, then relaxed red.add's
__device__ __forceinline__ void wgs_xrelease(const Params& p, Smem& S) {
  WS_JOIN();  // (the producers' join: barrier counts stay the same)
  const int ln = threadIdx.x & 31;
  int tl = 0;
  unsigned long long t_first = 0;
#pragma unroll 1
  for (;;) {
    int d = 1, h = 0;
    if (ln < 16) {
      asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(d) : "r"(smem_u32(&S.xrd[ln])) : "memory");
      asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(h) : "r"(smem_u32(&S.xrh[ln])) : "memory");
    }
    // batch: publish once at least OKC_XRELB warp completions are pending (one whole unit = 16), when every warp is
    // done, or when the oldest pending completion has waited OKC_XRELT ns (fewer GPU-scope fences than the base's 4
    // per unit: each fence costs the whole SM)
    int np = (ln < 16 && h > tl) ? h - tl : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) np += __shfl_xor_sync(0xffffffffu, np, o);
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (np == 0) t_first = 0;
    else if (t_first == 0) t_first = now;
    const bool alld = __all_sync(0xffffffffu, d);
    const unsigned pend = (np >= OKC_XRELB || (np > 0 && (alld || now - t_first >= OKC_XRELT))) ? 1u : 0u;
    if (pend) {
      t_first = 0;
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll 1
      for (; tl < h; ++tl)
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.doneAs + S.xrq[ln][tl & 15]) : "memory");
    } else if (alld && np == 0) {
      break;  // every consumer warp finished phase A and nothing is pending (xrd read before xrh: no lost entry)
    } else {
      __nanosleep(OKC_XRELNS);
    }
  }
}
#endif
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {
  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the
  // unit's last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA's end). The others just
  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
  } else {
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  }
  // (NOFENCE: thread 0's GPU-scope acquire of the complete count + the warpgroup barrier above already order the
  // partials' red.adds before this read-back)
  if (!OKC_NOFENCE) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
#if OKC_FINPP
  // FINPP: the next pair's loads are issued before this pair's zeroing stores and epilogue (other fixup tiles)
  {
    float4 v[2], w[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) v[k] = k < ntt ? __ldcg(reinterpret_cast<const float4*>(fb + k * 512)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
#pragma unroll
      for (int k = 0; k < 2; ++k)
        w[k] = nt0 + 2 + k < ntt ? __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + 2 + k) * 512)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (nt0 + k < ntt) {
          *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
          const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
          wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
        }
      v[0] = w[0];
      v[1] = w[1];
    }
  }
  if (false)
#endif
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (!PB) {
#if OKC_XREL
    xrel_enqueue(S, j * 16 + (ub >> 1));
#else
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  if constexpr (OKC_MS1 && NTT == 1) { d[0][0] = 0.f; d[0][1] = 0.f; d[0][2] = 0.f; d[0][3] = 0.f; }
  // MS1: this lane's ldmatrix row address offset inside a k16 step (k8 half lane / 8 & 1, token row lane & 7)
  const uint32_t ms1_off = (uint32_t)((((tid & 31) >> 3) & 1) * 128 + (tid & 7) * 16);
  int segi = 99;
  if (OKC_DEBUG && OKC_USEG && wt == 0) {
    segi = S.useg[wg]; S.useg[wg] = segi + 1;
    USEG(segi, 0, gtimer());
    USEG(segi, 4, (unsigned long long)((PB ? 1 : 0) << 24 | NTT << 16 | (s1 - s0) << 8 | (slot >= 0 ? 1 : 0)));
    USEG(segi, 6, (unsigned long long)u);
  }
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * (OKC_CSC ? 8192 : WGS_PIECE);
#if OKC_CSC && OKC_CSCP
  uint2 nscs = make_uint2(0u, 0u);  // the next stage's scale words, when expanded early
  bool nok = false;
  int rem = s1 - s0;                // stages of this segment not yet run
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    if (!OKC_MERGEF) wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    if (seq == 0 && threadIdx.x == 0) DBG2(7);
    if (FIRST && OKC_USEG && wt == 0) USEG(segi, 1, gtimer());
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    // KPERM3: K is permuted inside the stage so that step j of every load group is scale block 4 t + j for this lane:
    // the 4 scale pairs ([j][h] bytes) come from one 8-byte load per stage and are built once per stage
#if OKC_CSC && OKC_CSCP
    const uint2 scs = nok ? nscs : wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);
    nok = false;
#elif OKC_CSC
    const uint2 scs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);
#else
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scs;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;      // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        if constexpr (OKC_MS1 && NTT == 1) {
          // MS1: mma.sync per warp (its 16 rows x the 8 token columns), B from the x slot by ldmatrix
#pragma unroll
          for (int jj = 0; jj < GS; ++jj) {
            uint32_t b0, b1;
            ldsm_x2(xring_s + (uint32_t)(xs * WGS_XS) + (uint32_t)((lg * 4 + h * GS + jj) * 256) + ms1_off, b0, b1);
            mma_bf16(d[0], af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3], b0, b1);
          }
        } else {
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        }
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == OKC_WGSFCI && pd.kind) {
          if (OKC_USEG && wt == 0) { USEG(segi, 5, gtimer()); USEG(segi, 6, (unsigned long long)u | ((unsigned long long)pd.kind << 20)); }
          wgs_flush<PB>(p, S, pd);
          if (OKC_USEG && wt == 0) USEG(segi, 7, gtimer());
        }
      }
    }
#if OKC_CSC && OKC_CSCP
    if (--rem > 0) {  // the segment's next stage: if it landed, expand its scales now (behind this stage's last group)
      const int wsn = (seq + 1) % WGS_NS;
      const uint32_t parn = (uint32_t)((seq + 1) / WGS_NS) & 1u;
      uint32_t done = 0;
      if (lane == 0)
        asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done) : "r"(smem_u32(S.bars + BW_F + wsn)), "r"(parn) : "memory");
      done = __shfl_sync(0xffffffffu, done, 0);
      if (done) {
        mbar_wait(S.bars + BW_F + wsn, parn);  // (complete: every lane's own acquire)
        nscs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), wsn, wg * 4 + wp, lane);
        nok = true;
      }
    }
#endif
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (OKC_USEG && wt == 0) USEG(segi, 2, gtimer());
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    if (OKC_USEG && wt == 0) USEG(segi, 3, gtimer());
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (OKC_USEG && wt == 0) USEG(segi, 3, gtimer());
#if OKC_XREL
  if (!PB) xrel_enqueue(S, (u >> UBL) * 16 + ((u & ((1 << UBL) - 1)) >> 1));  // this warp's stores are issued
#else
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
#endif
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
#if OKC_XREL
  if (!PB) xrel_done(S);
#endif
}
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)WGS_COST(S, 0, S.jC[j]) << 9;
    accB += (uint32_t)WGS_COST(S, 1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)WGS_COST(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)WGS_COST(S, pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A's last ring
  // refills already fetch those units (same split function as phase B uses)
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#if OKC_XREL
    else if (tid >= NT + 64) wgs_xrelease(p, S);
#endif
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
#if !FAST1_ON
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? (OKC_MERGEF ? 2 : 1) : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    for (int w = 0; w < 4; ++w) S.useg[w] = 0;
#if OKC_WGS && OKC_XREL
    for (int w = 0; w < 16; ++w) { S.xrh[w] = 0; S.xrd[w] = 0; }
#endif
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
#if OKC_RTCOST
    reinterpret_cast<unsigned long long*>(S.lut + 252)[0] = p.wgsPA;
    reinterpret_cast<unsigned long long*>(S.lut + 252)[1] = p.wgsPB;
#endif
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
#endif
  DBG(1);
  if (tid == 0) DBG2(0);
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  if (tid == 0) DBG2(1);
#if OKC_XFAST
  asm volatile("bar.sync 8, %0;\n" ::"n"(NT + 64) : "memory");  // this CTA's stage ranges (x producer)
  wgs_xlocal(p, S, reinterpret_cast<unsigned char*>(xbuf));
#endif
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();  // the helper's last epilogue stores are visible
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
#if OKC_FWARM
    S.fwarm = old < (int)gridDim.x - OKC_FWARM;
#else
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
#endif
  }
#if OKC_FWARM
  CTA_SYNC();
#pragma unroll 1
  for (int fpass = S.fwarm ? 0 : 1; fpass < 2; ++fpass) {
  if (fpass == 1) {
    if (tid == 0) {
      int* bc = p.ctr + 4 + (S.gen & 1);
      while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
    }
#endif
  CTA_SYNC();
  DBG(4);
#if OKC_FWARM
  }
#else
  constexpr int fpass = 1;
#endif
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2 && fpass) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) if (fpass) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) if (fpass) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) if (fpass) p.doneAs[i] = 0;
#endif
  }
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
#if OKC_FIN2
    for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * gridDim.x) {
      const int tkv[2] = {tk0, tk0 + (int)gridDim.x};
      int qv[2][8];
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) qv[u][sl] = tkv[u] < p.M ? S.pos[tkv[u] * 8 + sl] : -1;
      float ps[2][8];
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          ps[u][sl] = 0.f;
          if (qv[u][sl] >= 0) {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[u][sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            ps[u][sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
          }
        }
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[u][sl] >= 0) {  // uniform over the CTA
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps[u][sl] += __shfl_xor_sync(0xffffffffu, ps[u][sl], o);
          }
      if (lane == 0) {
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int sl = 0; sl < 8; ++sl) red[(u * NW + warp) * 8 + sl] = ps[u][sl];
      }
      CTA_SYNC();
      if (tid < 16) {
        const int u = tid >> 3, sl = tid & 7;
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[(u * NW + w) * 8 + sl];
        red[2 * NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (tkv[u] >= p.M) break;  // (uniform)
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[u][sl] >= 0) {
            const float r = p.topk_w[tkv[u] * 8 + sl] * rsqrtf(red[2 * NW * 8 + u * 8 + sl] * (1.f / HD) + 1e-8f);
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[u][sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
            acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
          }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
        *reinterpret_cast<uint4*>(p.out + (size_t)tkv[u] * HD + tid * 8) = o;
      }
      CTA_SYNC();  // red is reused by the next pair
    }
#else
    const int tk_beg = fpass ? (int)blockIdx.x : ((int)blockIdx.x < p.M ? (int)blockIdx.x : 0);
    const int tk_end = fpass ? p.M : tk_beg + 1;
    for (int tk = tk_beg; tk < tk_end; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
#if OKC_FINLD
      unsigned am = 0u;  // the token's local routes (uniform over the CTA)
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) am |= qv[sl] >= 0 ? 1u << sl : 0u;
      if (__popc(am) <= 4) {
        const int na = __popc(am);
        float4 ra[4], rb[4];
        float tw[4], ps4[4];
        // the i-th active slot by static selects (a runtime index into qv[] would put it on the stack)
        int qa[4], sa[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { qa[i] = -1; sa[i] = 0; }
        {
          int c = 0;
#pragma unroll
          for (int sl = 0; sl < 8; ++sl)
            if (qv[sl] >= 0) {
#pragma unroll
              for (int i = 0; i < 4; ++i)
                if (c == i) { qa[i] = qv[sl]; sa[i] = sl; }
              ++c;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ra[i] = make_float4(0.f, 0.f, 0.f, 0.f);
          rb[i] = ra[i];
          tw[i] = 0.f;
          if (i < na) {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qa[i] * HD) + tid * 2;
            ra[i] = __ldcg(src);
            rb[i] = __ldcg(src + 1);
            tw[i] = __ldg(p.topk_w + tk * 8 + sa[i]);
          }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
          ps4[i] = ra[i].x * ra[i].x + ra[i].y * ra[i].y + ra[i].z * ra[i].z + ra[i].w * ra[i].w +
                   rb[i].x * rb[i].x + rb[i].y * rb[i].y + rb[i].z * rb[i].z + rb[i].w * rb[i].w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
          for (int i = 0; i < 4; ++i) ps4[i] += __shfl_xor_sync(0xffffffffu, ps4[i], o);
        }
        if (lane == 0) {
#pragma unroll
          for (int i = 0; i < 4; ++i) red[warp * 8 + i] = ps4[i];
        }
        CTA_SYNC();
        float acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) tot += red[w * 8 + i];
          const float r = i < na ? tw[i] * rsqrtf(tot * (1.f / HD) + 1e-8f) : 0.f;
          acc[0] += r * ra[i].x; acc[1] += r * ra[i].y; acc[2] += r * ra[i].z; acc[3] += r * ra[i].w;
          acc[4] += r * rb[i].x; acc[5] += r * rb[i].y; acc[6] += r * rb[i].z; acc[7] += r * rb[i].w;
        }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
          ow[k] = *reinterpret_cast<uint32_t*>(&v);
        }
        if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
        CTA_SYNC();  // red is reused by the next token
        continue;
      }
#endif
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
#endif
  }
#elif OKC_FINCOL
  // column-parallel: item = (token, 1024-column segment); thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)
  int it0 = blockIdx.x;
  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
#if OKC_FWARM
  }  // fpass
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}

}  // namespace okc

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static_assert(OKC_WGSXR % 8 == 0 && OKC_WGSXR <= OKC_FT_T, "x slot rows");
static size_t okc_smem_bytes() {
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)

void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }

// RTCOST: stream-K cost tables per batch bucket (M <= 48 / <= 96 / <= 192 / larger); defaults = the compiled tables
#if OKC_WGS
static unsigned long long g_okc_costA[4] = {okc::WGS_PA, okc::WGS_PA, okc::WGS_PA, okc::WGS_PA};
static unsigned long long g_okc_costB[4] = {okc::WGS_PB, okc::WGS_PB, okc::WGS_PB, okc::WGS_PB};
#else
static unsigned long long g_okc_costA[4] = {0, 0, 0, 0}, g_okc_costB[4] = {0, 0, 0, 0};
#endif
void okc_set_costs(int64_t bucket, int64_t pa, int64_t pbk) {
  if (bucket < 0 || bucket > 3) return;
  g_okc_costA[bucket] = (unsigned long long)pa;
  g_okc_costB[bucket] = (unsigned long long)pbk;
}
static inline int okc_cost_bucket(int64_t M) { return M <= 48 ? 0 : M <= 96 ? 1 : M <= 192 ? 2 : 3; }

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  // W32: an x slot holds OKC_WGSXR rows; a job has at most min(M, FT_T) tokens
  TORCH_CHECK(OKC_WGSXR >= OKC_FT_T || x.size(0) <= OKC_WGSXR, "OKC_WGSXR build launched with too many tokens");
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
#if OKC_CSC
  TORCH_CHECK(w.size() > 15, "OKC_CSC needs the compressed WGS copies (w[14], w[15])");
  p.wAs = (const unsigned char*)w[14].data_ptr(); p.wBs = (const unsigned char*)w[15].data_ptr();
#else
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#endif
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.wgsPA = g_okc_costA[okc_cost_bucket(x.size(0))];
  p.wgsPB = g_okc_costB[okc_cost_bucket(x.size(0))];
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0; (void)e1;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which
  // leaves the skinny loop's code and registers as tuned
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(okc::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
}


'''

_X_BW_SRC = r'''
// H200 memory-pipeline microbenchmarks (diagnostics only).
#include <cuda_runtime.h>
#include <stdint.h>

namespace bw {






// TMA bulk (cp.async.bulk) ring: thread 0 issues 16 KB bulk copies into NS stages, full/empty mbarriers.
template <int NS>
__global__ void __launch_bounds__(256, 1) tma_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = 1024;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(b));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(16384));
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(d), "l"(src + s * ST16), "r"(16384), "r"(b) : "memory");
    }
  };
  if (tid == 0)
    for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
#pragma unroll
    for (int k = 0; k < 4; ++k) { uint4 v = st[k * 256 + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    if (tid == 0) issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
}


template <int SB, int NS, int P, bool MIX>
__global__ void __launch_bounds__(256) tma2_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = SB / 16;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(MIX ? 257 : 1));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      constexpr int TB = MIX ? SB / 2 : SB;  // bytes via TMA
      if (tid == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(TB));
        for (int k = 0; k < P; ++k) {
          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + k * (TB / 16 / P));
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(d), "l"(src + s * ST16 + k * (TB / 16 / P)), "r"(TB / P), "r"(b) : "memory");
        }
      }
      if (MIX) {
        for (int i = tid; i < (SB - TB) / 16; i += 256) {
          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + TB / 16 + i);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src + s * ST16 + TB / 16 + i));
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(b) : "memory");
      }
    } else if (MIX) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      (void)b;
    }
  };
  for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
    for (int k = tid; k < ST16; k += 256) { uint4 v = st[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
}



}  // namespace bw

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid) {
  const uint4* p = (const uint4*)src.data_ptr();
  size_t n16 = src.numel() * src.element_size() / 16;
  unsigned* o = (unsigned*)out.data_ptr();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch (mode) {
    case 5: {
      size_t sm = 6 * 16384;
      cudaFuncSetAttribute(bw::tma_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 8: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 12: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
    case 16: { constexpr int SB = 36864, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 17: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 18: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 2, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 19: { constexpr int SB = 36864, NS = 3; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 20: { constexpr int SB = 32768, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 21: { constexpr int SB = 16384, NS = 8; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 22: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 23: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 24: { constexpr int SB = 36864, NS = 2; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
  }
}

'''

_X_CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
void okc_set_costs(int64_t bucket, int64_t pa, int64_t pbk);
'''


# ------------------------------------------------------------------ extension
# Compiled extensions, keyed by their define tuple. This caches compiled
# code only -- never weights, activations, or outputs.
_X__EXTS = {}


def _X__ext(defines=None):
    """Compile (once per define tuple) and return the extension module."""
    defines = tuple(_X_MAIN_DEFINES if defines is None else defines)
    if _X_DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if defines not in _X__EXTS:
        src = _X_CUDA_SRC
        defs = [d for d in defines if not d.startswith("@")]
        if torch.cuda.get_device_capability()[0] < 9:
            # Small-smem dev GPUs: keep the ring at 1 slot.
            defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
        for d in defines:
            if d.startswith("@"):
                src = _X_ALT_SRCS[d[1:]]
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
        if len(tag) > 140:  # (long define tuples: a hashed tail keeps the extension name importable)
            import hashlib
            tag = tag[:100] + "_h" + hashlib.md5(tag.encode()).hexdigest()[:12]
        _X__EXTS[defines] = load_inline(
            name=f"okc_moe_w4a16_v216x_{tag}_sm{arch}",
            cpp_sources=_X_CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl", "okc_set_costs"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={_X_MAIN_NS if major >= 9 else 1}"]),
                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
            verbose=False,
        )
        _X__EXTS[defines].okc_set_pdl(1 if _X_PDL else 0)
    return _X__EXTS[defines]


# ------------------------------------------------------------- weight packing
def _X__scales_prmt_exact(*sfs):
    """True if every scale byte is a positive normal e4m3 value (0x08..0x7E),
    which is what makes the PRMT scale decode exact."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _X__stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word.

    The packers scatter each 4-bit code's bits into a 32-bit word at these
    positions; the kernel's dq4() rotates them back. The positions must be
    a permutation of 0..31, which the assert checks.
    """
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit
            for b, o in outb.items():
                if _X_DQ7:
                    # register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,
                    # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14
                    d = (0, 28, 22, 18 if b == 2 else 26)[R]
                elif R == 0:
                    d = 0
                elif R == 1:
                    d = 6
                elif R == 2:
                    d = 10
                else:
                    d = 4 if b == 0 else 28   # m via rotr 4, (e0, e1, s) via rotl 4 == rotr 28
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_X__POS = _X__stored_pos()


def _X__split_nibbles(codes, rows):
    """Packed uint8 codes (2 per byte) for the given rows -> (nibbles, R).

    nibbles is [R, K]: one 4-bit E2M1 code per entry, low nibble first.
    """
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _X__scatter_code_bits(word, code, reg, up):
    """OR one code's 4 bits into `word` at the positions for (reg, up)."""
    for b in range(4):
        word |= ((code >> b) & 1) << _X__POS[(reg, up, b)]
    return word


def _X__pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk)."""
    nib, R = _X__split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_X__REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            word = _X__scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _X__pack_scales(sf, rows):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    s = s.view(nb, 2, 8, 8, 8, 4)  # rb, h, g, w, c, t
    s = s.permute(0, 3, 2, 5, 4, 1)  # rb, w, g, t, c, h
    return s.contiguous().view(-1)


def _X__fat_order(codes, scales):
    """Packed per-expert codes (int32 [rb][w][c][lane][4]) and scales (uint8 [rb][w][lane][c][h]) -> fat order:
    [ub (256-row unit)][ks (16 k-stages of 256)][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
    c = c.view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)


def _X__unit_order(codes, scales):
    """Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (one TMA copy per skinny unit)."""
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _X__pack_codes_nat(codes, rows):
    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    nib, R = _X__split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _X__scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _X__kperm_src():
    """KPERM3: stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane
    t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all
    four load groups are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _X__kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _X__kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _X__kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _X__kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _X__wgs_copy(codes, sf, rows):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = _X__pack_codes_nat(_X__kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, t, j (block 16 st + 4 t + j)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, warp, g, t, j, h (KPERM3)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


_X_XCSC = False  # WGS copies with losslessly compressed scales (tools/patch_xcsc.py) when the weights fit
_X_XCSC_CAP = (256 - 32) // 2


def _X__wgs_csc(cw):
    """WGS copy (uint8, [stage][warpgroup][8 KB codes + 1 KB scales]) -> CSC layout [stage][35072 B], fits."""
    n = cw.numel() // 36864
    c = cw.view(n, 4, 9216)
    dev = c.device
    codes = c[:, :, :8192].reshape(n, 32768)
    sb = c[:, :, 8192:].reshape(n, 4, 4, 32, 2, 4).to(torch.int32)  # stage, warpgroup, warp, lane, word, byte
    inwin = (sb >= 0x68) & (sb <= 0x77)
    ok = bool(((sb >= 0x50) & (sb <= 0x7E)).all())
    v = torch.where(inwin, sb - 0x68, torch.zeros_like(sb))
    nib = (v[:, :, :, :, 0, :] | (v[:, :, :, :, 1, :] << 4)).to(torch.uint8).reshape(n, 2048)
    exc = ~inwin
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1, 1)
    word = torch.arange(2, device=dev).view(1, 1, 1, 1, 2, 1)
    byte = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 4)
    ent = (lane * 8 + word * 4 + byte) | ((sb - 0x40) << 8)
    cnt_w = exc.sum(dim=(3, 4, 5)).reshape(n, 16)
    tot = cnt_w.sum(dim=1)
    ok = ok and bool((tot <= _X_XCSC_CAP).all())
    excb = torch.zeros((n, 256), dtype=torch.uint8, device=dev)
    starts = torch.zeros((n, 17), dtype=torch.int64, device=dev)
    starts[:, 1:] = torch.cumsum(cnt_w, dim=1)
    excb[:, :17] = starts.clamp(max=255).to(torch.uint8)
    e_all = ent[exc]  # stage, then warp order
    st_idx = torch.nonzero(exc, as_tuple=True)[0]
    first = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    first[1:] = torch.cumsum(tot, 0)
    idx_in = torch.arange(e_all.numel(), device=dev) - first[st_idx]
    keep = idx_in < _X_XCSC_CAP
    e16 = e_all[keep].to(torch.int32)
    off = 32 + 2 * idx_in[keep]
    excb[st_idx[keep], off] = (e16 & 0xFF).to(torch.uint8)
    excb[st_idx[keep], off + 1] = (e16 >> 8).to(torch.uint8)
    return torch.cat([codes, nib, excb], dim=1).contiguous().view(-1), ok


def _X__main_defines(sfx):
    """The MAIN variant's defines for this weight set: the WGS build needs
    the PRMT scale decode, so without it fall back to the mma.sync build."""
    if not sfx and "-DOKC_WGS=1" in tuple(_X_MAIN_DEFINES):
        return _X_MAIN_FALLBACK_DEFINES
    return _X_MAIN_DEFINES


def _X__wgs_on():
    """True if any compiled variant uses the WGS (RS-wgmma) kernel, which
    needs the extra WGS weight copies in state["w"]."""
    return any("-DOKC_WGS=1" in tuple(d) for d in (_X_MAIN_DEFINES, _X_TINY_DEFINES, _X_TINY2_DEFINES, _X_MID_DEFINES))


# ---------------------------------------------------------------------- setup
# RTCOST: bucket (0: M <= 48, 1: <= 96, 2: <= 192, 3: larger) -> (phase-A table, phase-B table), 8 costs each (n-tiles 1..8)
_X_RTCOSTS = {0: ((88, 135, 140, 158, 173, 185, 200, 207), (92, 104, 115, 123, 132, 144, 156, 174))}  # tuned on the H200 (tlab1 / tlab2)


def _X__pack8s(t):
    v = 0
    for i, c in enumerate(t):
        v |= (int(c) & 255) << (8 * i)
    return v - (1 << 64) if v >= (1 << 63) else v


def _X_prepare(weights):
    """Repack weights (bit/byte permutations only, never requantized) into
    the layouts the kernel reads, allocate scratch, and compile the
    variants kernel_fn may pick. Called once; not on the timed path."""
    dev = weights["w13"].device
    lo, cnt = _X_LOCAL_START, _X_LOCAL_EXPERTS
    I = weights["w13"].shape[1] // 2   # gate+up rows: w13 stacks [gate; up]
    H = weights["w2"].shape[1]         # down rows
    assert I == _X_HIDDEN and H == _X_HIDDEN
    assert weights["post_norm_w"].dtype == torch.bfloat16  # kept as given (TASK.md: BF16 weights stay BF16)
    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32  # stored as given
    # rowsA: gate rows and up rows interleaved in 8-row groups (the mma
    # row-group size); rowsB: down rows in order.
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(_X__pack_codes(weights["w13"][e], rowsA))
        sA.append(_X__pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_X__pack_codes(weights["w2"][e], rowsB))
        sB.append(_X__pack_scales(weights["w2_sf"][e], rowsB))
    # LUT: fp8 e4m3 byte -> bf16x2(value * 2^64), packed into one int32.
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    state = {
        # w: [packed gate/up codes, scales, group scales,
        #     packed down codes, scales, group scales,
        #     e4m3 LUT, post_norm_w (bf16 as given; kernel forms 1 + w in FP32),
        #     fat-order gate/up, fat-order down,
        #     unit-order gate/up, unit-order down,
        #     (+ WGS copies appended below, w[12] / w[13], when any variant uses WGS)]
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),
              torch.cat([_X__fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_X__fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_X__unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_X__unit_order(a, b) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _X__make_scratch(dev), "scratch32": _X__make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if _X__wgs_on():  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)
        state["w"].append(torch.cat([_X__wgs_copy(weights["w13"][e], weights["w13_sf"][e], _X__kperm_rows(rowsA)) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_X__wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
    prmt = _X_PRMT_SCALES and _X__scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    if _X_XCSC and prmt and _X__wgs_on():
        ca, oka = _X__wgs_csc(state["w"][12])
        cb, okb = _X__wgs_csc(state["w"][13])
        if oka and okb:  # w[14], w[15]: the compressed copies (CSC builds read them; w[12], w[13] stay for the rest)
            state["w"] += [ca, cb]
            state["sfx"] = state["sfx"] + ("-DOKC_CSC=1",)
    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]
    if _X_W32_EXTRA and "-DOKC_WGS=1" in tuple(_X__main_defines(state["sfx"])):
        mods.append(tuple(d for d in _X__main_defines(state["sfx"]) if d not in _X_MAIN_ONLY) + tuple(_X_W32_EXTRA) + state["sfx"])
    for d in (_X_TINY_DEFINES, _X_TINY2_DEFINES, _X_MID_DEFINES):
        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):  # the WGS build needs the PRMT scale decode
            mods.append(tuple(d) + state["sfx"])
    for d in mods:
        _m = _X__ext(d)
        for _b, (_ta, _tb) in _X_RTCOSTS.items():  # RTCOST: tuned stream-K cost tables per batch bucket
            if hasattr(_m, "okc_set_costs"):
                _m.okc_set_costs(_b, _X__pack8s(_ta), _X__pack8s(_tb))
    torch.cuda.synchronize()
    if _X_DIAG:
        _X__diag(state, weights)
    return state


def _X__make_scratch(dev):
    """Per-call scratch, sized for CHUNK_TOKENS tokens. Layout is fixed by
    the CUDA launcher (okc_run), which indexes scratch[0]/[1]/[2] as:
    [0] int32: 8 counters + 1024 doneA slots + the second ss copy
    (ss1, EMAX floats viewed as int32 -- the launcher takes its address
    as ib + 8 + 1024);
    [1] fp32: ss (EMAX) + ybuf (EMAX x HIDDEN) + WGS stream-K fixups;
    [2] bf16: inter (EMAX x HIDDEN) + WGS xA / xB (2 x WGS_XROWS x HIDDEN).
    Zeroed here so the first call starts from a clean grid barrier state;
    the kernel re-zeroes what it needs between launches.
    """
    return [torch.zeros(8 + 1024 + _X_EMAX, dtype=torch.int32, device=dev),
            torch.zeros(_X_EMAX + _X_EMAX * _X_HIDDEN + _X_WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((_X_EMAX + 2 * _X_WGS_XROWS) * _X_HIDDEN, dtype=torch.bfloat16, device=dev)]


# ------------------------------------------------------------------ timed path
def _X_kernel_fn(data, state):
    """Run one MoE layer. Fresh output every call; no host syncs; the only
    per-call work is picking the compiled variant by token count and
    launching it in CHUNK_TOKENS-token slices."""
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, _X_HIDDEN), dtype=torch.bfloat16, device=x.device)
    sfx = state.get("sfx", ())
    if _X_TINY_DEFINES and M <= _X_TINY_MAX_M:
        ext = _X__ext(tuple(_X_TINY_DEFINES) + sfx)
    elif _X_TINY2_DEFINES and M <= _X_TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(_X_TINY2_DEFINES)):
        ext = _X__ext(tuple(_X_TINY2_DEFINES) + sfx)  # (the WGS build needs the PRMT scale decode: else MID/MAIN)
    elif _X_MID_DEFINES and M <= _X_MID_MAX_M:
        ext = _X__ext(tuple(_X_MID_DEFINES) + sfx)
    else:
        ext = _X__ext(tuple(_X__main_defines(sfx)) + sfx)
    scratch = state["scratch"]
    if _X_W32_EXTRA and M <= _X_W32_MAX_M and "-DOKC_WGS=1" in tuple(_X__main_defines(sfx)):
        ext = _X__ext(tuple(d for d in _X__main_defines(sfx) if d not in _X_MAIN_ONLY) + tuple(_X_W32_EXTRA) + sfx)  # (its own scratch: other layout)
        scratch = state["scratch32"]
    for m0 in range(0, M, _X_CHUNK_TOKENS):
        m1 = min(M, m0 + _X_CHUNK_TOKENS)
        ext.okc_run(state["w"], scratch, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])
    return out


# ---------------------------------------------------------------------------------------------- diagnostics
# Everything below runs only when DIAG is set (prepare) or when called
# directly. It is development tooling, not part of the submission's timed
# path, and it is the only place host synchronisation appears besides
# prepare()'s one-time compile wait.
def _X__gen_input(bs, seed, dev):
    """Same distribution as the task's generate_input (normal dist, busiest-GPU relabel), written here."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, _X_HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, _X_N_EXPERTS_TOTAL), generator=gen, device=dev)
    z = torch.randn((_X_N_EXPERTS_TOTAL,), generator=gen, device=dev)
    u = torch.rand((_X_N_EXPERTS_TOTAL,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(_X_TOP_K, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // _X_LOCAL_EXPERTS).flatten(), minlength=_X_TOP_K)
    ids = (ids - _X_LOCAL_EXPERTS * pairs.argmax()) % _X_N_EXPERTS_TOTAL
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"bs": bs, "d_hidden": _X_HIDDEN, "d_expert": _X_HIDDEN, "n_experts": _X_N_EXPERTS_TOTAL, "local_start": _X_LOCAL_START,
                       "local_count": _X_LOCAL_EXPERTS, "top_k": _X_TOP_K, "sharding": _X_SHARDING}}


def _X__time_graph(fn, reps=40):
    """Median / min CUDA-graph replay time of fn in microseconds."""
    dev = torch.device("cuda")
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.add_(1)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    del g
    return ts[len(ts) // 2], ts[0]


def _X__diag_bw(state):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    ext = load_inline(name=f"okc_bw_v216x_sm{arch}", cpp_sources="#include <torch/extension.h>\nvoid bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid);",
                      cuda_sources=_X_BW_SRC, functions=["bw_run"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    src = state["w"][0]
    nbytes = src.numel() * src.element_size()
    out = torch.zeros(4, dtype=torch.int32, device=src.device)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=src.device)
    names = {5: "tma 6x16KB", 8: "tma 4x32KB", 12: "tma 4x16KB 2cta/sm", 16: "tma 5x36KB",
             17: "tma 4x36KB", 18: "tma 4x36KB as 2x18KB", 19: "tma 3x36KB", 20: "tma 5x32KB", 21: "tma2 8x16KB",
             22: "tma2 4x16KB", 23: "tma2 6x16KB", 24: "tma 2x36KB 2cta/sm"}
    for mode in _X_DIAG_BW_MODES:
        if mode >= 5 and mode != 7 and major < 9:
            continue
        ts = []
        for _ in range(5):
            flush.add_(1)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            ext.bw_run(src, out, mode, state["grid"])
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        ts.sort()
        print(f"[diag-bw] {names[mode]:18s}: {ts[2]:8.1f} us  {nbytes / ts[2] / 1e6:6.2f} TB/s", flush=True)


def _X__diag(state, weights):
    import time
    dev = weights["w13"].device
    t0 = time.time()
    if _X_DIAG_BW:
        try:
            _X__diag_bw(state)
        except Exception as ex:  # diagnostics must never break the run
            print(f"[diag-bw] failed: {ex}", flush=True)
    shapes = [1, 16, 32, 8, 128, 256]
    variants = {"main": tuple(_X_MAIN_DEFINES)}
    variants.update(_X_DIAG_VARIANTS)
    # compile the variants concurrently (separate extension dirs; nvcc runs in subprocesses)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_X__ext, [d for d in variants.values() if tuple(d) not in _X__EXTS]))
    print(f"[diag] compiled {len(variants)} variants in {time.time() - t0:.0f}s", flush=True)
    lines = []
    for bs in shapes:
        d = _X__gen_input(bs, 1234 + bs, dev)
        ids = d["topk_ids"]
        touched = int(torch.unique(ids[(ids >= 0) & (ids < _X_LOCAL_EXPERTS)]).numel())
        row = [f"bs={bs:3d} touched={touched:2d}"]
        for name, defs in variants.items():
            ext = _X__ext(defs)
            x = d["hidden_states"]
            idt = ids.to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, _X_HIDDEN), dtype=torch.bfloat16, device=dev)

            def fn():
                ext.okc_run(state["w"], state["scratch"], x, idt, tw, out, _X_LOCAL_START, _X_LOCAL_EXPERTS, state["grid"])

            med, mn = _X__time_graph(fn)
            # 28.31 MB: approx. weight bytes streamed per touched expert
            # (NVFP4 codes + scales for gate/up + down), diagnostic only.
            row.append(f"{name}: {med:7.1f}us ({touched * 28.31 / med:4.2f} TB/s)")
        lines.append("  ".join(row))
        print("[diag] " + lines[-1], flush=True)
    # timeline of the main variant with debug timestamps
    for dbgname in [k for k, v in variants.items() if "-DOKC_DEBUG=1" in v]:
        ext = _X__ext(variants[dbgname])
        G = state["grid"]
        dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)
        sc = list(state["scratch"]) + [dbg]
        names = ["start", "routed", "A done", "B done", "barrier", "final"]
        for bs in shapes:
            d = _X__gen_input(bs, 1234 + bs, dev)
            x = d["hidden_states"]
            idt = d["topk_ids"].to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, _X_HIDDEN), dtype=torch.bfloat16, device=dev)
            flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
            for _ in range(3):
                flush.add_(1)
                dbg.zero_()
                torch.cuda.synchronize()
                ext.okc_run(state["w"], sc, x, idt, tw, out, _X_LOCAL_START, _X_LOCAL_EXPERTS, G)
                torch.cuda.synchronize()
            tt = dbg[:G * 8].view(G, 8).cpu().double()
            t00 = tt[:, 0][tt[:, 0] > 0].min()
            parts = []
            for k, n in enumerate(names):
                col = tt[:, k][tt[:, k] > 0]
                if col.numel():
                    parts.append(f"{n} {(col.min() - t00) / 1000:.1f}-{(col.max() - t00) / 1000:.1f}")
            print(f"[diag] timeline {dbgname} bs={bs}: " + "  ".join(parts), flush=True)
    print(f"[diag] total {time.time() - t0:.0f}s", flush=True)

# Independently implemented helper-warp rotation from research team; only MID uses this source.
_X_ALT_SRCS["helper0"] = '\n// ---------------------------------------------------------------- roadmap\n// Compile-time knobs (the OKC_* values the host actually passes, plus\n// defaults for the rest) -> Params / Smem -> small helpers (dequant,\n// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:\n// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +\n// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,\n// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.\n// v2: dead #if branches pruned for the only builds the host compiles\n// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus\n// the MAIN fallback; BW with no -D), sm_90a only; dead functions,\n// defines and BW switch cases removed. Taken-path code is unchanged.\n// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.\n#include <cuda_bf16.h>\n#include <type_traits>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#define OKC_DEBUG 0\n#define OKC_USE_TMA 1\n#ifndef OKC_NACC\n#define OKC_NACC 2\n#endif\n#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores\n                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)\n#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0\'s barrier inits\n#define OKC_WGSFINSS 1  // WGS: the final pass forms each route\'s sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_FINCOL\n#define OKC_FINCOL 1\n#endif\n#define OKC_WGMIN 9\n#define OKC_XPRE 1\n#define FAST1_ARCH 1\n#ifndef OKC_FAST1\n#define OKC_FAST1 3\n#endif\n#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)\n#ifndef OKC_CPFF\n#define OKC_CPFF 1\n#endif\n#ifndef OKC_FCOSTBB\n#define OKC_FCOSTBB OKC_FCOSTB\n#endif\n#define OKC_FCOSTSB OKC_FCOST\n#define OKC_DYN 1\n#ifndef OKC_DYNK\n#define OKC_DYNK 4\n#endif\n#define OKC_TDYN 0\n#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)\n#define OKC_FT_T 64\n#ifndef OKC_SPLIT\n#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)\n#endif\n#ifndef OKC_TINY\n#define OKC_TINY 0\n#endif\n#ifndef OKC_NW\n#define OKC_NW 8\n#endif\n#ifndef OKC_EARLYN\n#define OKC_EARLYN 1\n#endif\n#define OKC_BIGM 64\n#define OKC_XPF 0\n#ifndef OKC_CPF\n#define OKC_CPF 1\n#endif\n#define OKC_FATSTATIC 1\n#define OKC_FCOST 40\n#ifndef OKC_FCOSTB\n#define OKC_FCOSTB 40\n#endif\n#ifndef OKC_WS\n#define OKC_WS 0  // tiny build: one extra helper warp issues the ring\'s TMA copies and runs every skinny epilogue\n#endif\n#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped\n#ifndef OKC_WGS\n#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp\n#endif\n#define SILU_DIV(a, b) __fdividef((a), (b))\n#ifndef OKC_UWARP\n#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers\n#endif\n#if OKC_UWARP\n#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)\n#else\n#define WARP_IDX(t) ((t) >> 5)\n#endif\n#ifndef OKC_PRMTSC\n#define OKC_PRMTSC 0\n#endif\n#ifndef OKC_FINPF\n#define OKC_FINPF 0   // skinny builds: final item\'s topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)\n#endif\n#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp\n#define OKC_NOLOAD 0\n\nnamespace okc {\n\n#ifndef OKC_L2H\n#define OKC_L2H 1\n#endif\n#if OKC_L2H\n// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in\n// the same call (evict last). Hints only: the math and the memory traffic\'s results are unchanged.\n#define L2H_SUFFIX ".L2::cache_hint"\n#define L2H_OPERAND ", %4"\n#define L2H_ARG , "l"(0x12F0000000000000ull)\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {\n  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");\n}\n__device__ __forceinline__ void st_keep_f32(float* a, float v) {\n  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");\n}\n#else\n#define L2H_SUFFIX ""\n#define L2H_OPERAND ""\n#define L2H_ARG\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }\n__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }\n#endif\n\nconstexpr int HD = 4096, ID = 4096;\nconstexpr int NW = OKC_NW, NT = NW * 32;\nconstexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)\n#ifndef OKC_WSH0\n#define OKC_WSH0 0\n#endif\n#if OKC_WSH0\n#define TIDX ((int)((threadIdx.x + NT) % NTL))\n#else\n#define TIDX ((int)threadIdx.x)\n#endif\nconstexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n#if OKC_WS || OKC_WGS\n// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)\n#define CTA_SYNC() asm volatile("bar.sync 1, %0;\\n" ::"n"(NT) : "memory")\n#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")\n#else\n#define CTA_SYNC() __syncthreads()\n#endif\nconstexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)\n#define OKC_SKT 8\nconstexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)\nconstexpr int RED_W = OKC_SKT > 8 ? 8 : 4;\nstatic_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");\nconstexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)\nconstexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks\nconstexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;\nconstexpr int RB_A_LOG = 9, RB_B_LOG = 8;\nstatic_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");\nconstexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A\n// dynamic tail: the last pool units of a phase\'s skinny work are claimed at run time (OKC_DYNK per CTA)\n__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }\nstatic_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");\nstatic_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)\nconstexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;\nconstexpr int KS = 256;         // fat: K per x stage (4 chunks)\nconstexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)\nconstexpr float TWO62 = 4.611686018427388e18f;\n\nstruct Params {\n  const uint4* wA; const uint4* sA; const float* gsA;\n  const uint4* wB; const uint4* sB; const float* gsB;\n  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here\n  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)\n  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)\n  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)\n  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]\n  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]\n  int* xready;                           // WGS: per job, rows of xA written\n  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n  uint32_t zero;  // always 0 (opaque to the compiler)\n  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;\n  int M, lo, nloc;\n  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit\n  int* doneA;      // [JMAX]\n  __nv_bfloat16* inter;  // [EMAX, ID]\n  float* ybuf;     // [EMAX, HD]\n  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1\n  float* ss1;      // [EMAX]\n  __nv_bfloat16* out;\n  unsigned long long* dbg;\n};\n\nstruct Smem {\n  uint32_t lut[256];\n#if !OKC_WGS\n  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums\n#else\n  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)\n#endif\n#if OKC_WS\n  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free\n  int wsr[4];                          // WS: this CTA\'s phase A and phase B unit ranges\n#endif\n#if OKC_WGS\n  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty\n  int wglast[4];      // WGS: this warpgroup completed a split unit\n  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job\n  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job\n  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)\n  uint32_t wtot;      // WGS: phase-A total cost\n  uint32_t wtotB;     // WGS: phase-B total cost\n#else\n  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)\n#endif\n#if OKC_WGS\n  int wgr[4];         // WGS: this CTA\'s phase A and phase B unit ranges\n#endif\n  int seq, fseq, preissued, preissuedB;\n  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue\'s job -> expert map)\n  void* xbuf_ptr;\n  int cnt[64], off[64];\n  int wc[NW][32];\n  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];\n  int njF, njS;\n  int gen;          // the grid barrier\'s generation at launch start (+1 per launch): picks this launch\'s ss copy\n  float* ssp;       // this launch\'s ss copy\n  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)\n  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)\n  signed char eid[EMAX];\n  short ent[EMAX];   // sorted entries (token*8+slot) by expert\n  short pos[EMAX];   // entry -> pair position, -1 if not local\n};\n\n// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide\n// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up\n__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {\n  const int p = a * c;\n  int q = __float2int_rz((float)p * rG);\n  if (q * G > p) --q;\n  else if ((q + 1) * G <= p) ++q;\n  return q;\n}\n__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)\n__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,\n                                         uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {\n  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);\n  int sz = valid ? 16 : 0;\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" ::"r"(s), "l"(gmem), "r"(sz));\n}\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\\n" ::); }\ntemplate <int N>\n__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\\n" ::"n"(N)); }\n__device__ __forceinline__ unsigned long long gtimer() {\n  unsigned long long t;\n  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));\n  return t;\n}\n#define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)\nextern __shared__ __align__(16) unsigned char smem_raw[];\n__device__ __forceinline__ float* ss_cur();  // this launch\'s ss copy (defined after Smem users)\n__device__ __forceinline__ int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p));\n  return v;\n}\n\n// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).\n// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,\n// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.\n__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  constexpr uint32_t M = 0x81C081C0u;\n  r0 = q & M;\n  r1 = __funnelshift_r(q, q, 6) & M;\n  r2 = __funnelshift_r(q, q, 10) & M;\n  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:\n  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)\n  r1 = (q * 16u) & M;\n  r2 = __funnelshift_l(q, q, 10) & M;\n  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);\n  return;\n  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe\n  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates\n  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);\n}\n\n\n// ---------------------------------------------------------------- routing prologue (every CTA, identical result)\n__device__ void early_issue(const Params& p, Smem& S);\n__device__ void route(const Params& p, Smem& S) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const int E = p.M * 8;\n  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;\n  const int i0 = warp * CH, i1 = min(E, i0 + CH);\n  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;\n#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)\n  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores\n    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;\n    int4 ev[LPT];\n    const int E4 = E >> 2;\n#pragma unroll\n    for (int k = 0; k < LPT; ++k) {\n      const int i4 = tid + k * NT;\n      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);\n    }\n#pragma unroll\n    for (int k = 0; k < LPT; ++k) {\n      const int i4 = tid + k * NT;\n      if (i4 < E4) {\n        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};\n        char4 c;\n        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);\n        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);\n        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);\n        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);\n        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;\n      }\n    }\n  }\n#else\n#pragma unroll 8\n  for (int i = tid; i < E; i += NT) {\n    int e = __ldg(p.topk_ids + i) - p.lo;\n    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);\n  }\n#endif\n  CTA_SYNC();\n  for (int base = i0; base < i1; base += 32) {\n    const int i = base + lane;\n    const int e = (i < i1) ? (int)S.eid[i] : -1;\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\n    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);\n  }\n  CTA_SYNC();\n  if (warp == 0) {\n    int c[NW];\n    int tot = 0;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }\n    int incl = tot;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }\n    int off = incl - tot;\n    S.cnt[lane] = tot;\n    S.off[lane] = off;\n    int o2 = off;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }\n    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each\n#if OKC_SPLIT\n    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");\n    const int nfj = 0;\n    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights\n#else\n    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;\n    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;\n#endif\n    int fi = nfj, si = nsj;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);\n      if (lane >= d) { fi += v1; si += v2; }\n    }\n    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);\n    int fj = fi - nfj, sj = nfTot + si - nsj;\n    for (int q = 0; q < nfj; ++q) {\n      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);\n    }\n#if OKC_SPLIT\n    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }\n#else\n    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }\n#endif\n    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }\n    __syncwarp();\n#if !OKC_WGS  // (the WGS build has no fat queue)\n    // fat queue order: largest n-tile count first (LPT), stable by job index\n    int pos = 0;\n    for (int key = FT_T / 8; key >= 1; --key) {\n      for (int f0 = 0; f0 < nfTot; f0 += 32) {\n        const int f = f0 + lane;\n        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;\n        const unsigned bal = __ballot_sync(0xffffffffu, m);\n        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;\n        pos += __popc(bal);\n      }\n    }\n#endif\n  }\n  CTA_SYNC();\n  early_issue(p, S);\n  for (int base = i0; base < i1; base += 32) {\n    const int i = base + lane;\n    const int e = (i < i1) ? (int)S.eid[i] : -1;\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\n    if (e >= 0) {\n      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));\n      S.ent[q] = (short)i;\n      S.pos[i] = (short)q;\n    } else if (i < i1) {\n      S.pos[i] = -1;\n    }\n    __syncwarp();\n    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);\n    __syncwarp();\n  }\n  CTA_SYNC();\n}\n\n// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)\n// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile\n__device__ __forceinline__ float probe_q(float v) {\n  return v;\n}\n__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    if (tk < ntok) {\n      float gt = r[h] * gsc, up = r[2 + h] * gsc;\n      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));\n    }\n  }\n}\n// returns per-token partial sum of squares (2 values) for this lane\'s two tokens\n__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,\n                                      float* sq) {\n  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;\n    sq[h] = v0 * v0 + v1 * v1;\n    if (tk < ntok) {\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);\n    }\n  }\n}\n__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);\n  }\n  if (g == 0) {\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);\n  }\n}\n\n\n\n// ---------------------------------------------------------------- skinny path: shared-memory weight ring\n// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.\n// Units of the CTA\'s range stream through OKC_NS smem slots (TMA bulk copies on sm_90).\n// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.\nconstexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;\n\n\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n#if OKC_PRMTSC\n// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the\n// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes\n// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.\n#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)\n// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the\n// ALU pipe, which the FP4 decode saturates\n#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)\n#endif\n__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(count));\n}\n__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"\n      ::"r"(smem_u32(bar)), "r"(parity) : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n  const size_t blk = (size_t)S.jE[j] * rbs + rb;\n  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,\n                                            uint4 (&x)[2 * NCH]) {\n  const int g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], st = S.jS[j];\n  {\n    const int r = g;\n    if (r < cnt) {\n      const __nv_bfloat16* row;\n      if (PB) row = p.inter + (size_t)(st + r) * ID;\n      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);\n#pragma unroll\n      for (int c = 0; c < NCH; ++c) {\n        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);\n        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);\n      }\n    } else {\n#pragma unroll\n      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);\n    }\n  }\n}\n\nconstexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16\ntemplate <bool PB>\n__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,\n                                             __nv_bfloat16* x1s) {\n  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4\n  const int cnt = S.jC[j], st = S.jS[j];\n  for (int i = lane; i < 8 * 64; i += 32) {\n    const int r = i >> 6, c = i & 63;\n    uint4 v = make_uint4(0, 0, 0, 0);\n    if (8 + r < cnt) {\n      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;\n      v = PB ? __ldcg(src) : __ldg(src);\n    }\n    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;\n  }\n  __syncwarp();\n}\n\n// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units\n// from a run-time atomic pool, the #else variant issues a fixed static\n// range. The bodies share most of their epilogue code, but the pool-claim\n// logic interleaves with the ring refill in ways a merge would risk\n// changing; keep them in sync by hand.\n#if SKDYN\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows\n  const int rsh = PB ? RB_B_LOG : RB_A_LOG;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight\n  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;\n  bool exh = poolBase >= nSall;\n  int* pctr = p.ctr + (PB ? 1 : 0);\n  auto take = [&]() -> int {\n    if (snext < v1) return snext++;\n    if (exh) return -1;\n    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);\n    const int v = poolBase + cl;\n    if (v >= nSall) { exh = true; pend = -2; return -1; }\n    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill\n    if (!PB) {\n      const int jj = njF + (v >> rsh);\n      S.dync[jj] += 1;\n      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);\n    }\n    return v;\n  };\n  auto refill = [&](int sl) {\n    const int v = take();\n    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }\n    else if (cpf && preB < nB) {\n      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);\n      S.uslot[sl] = BFLAG | (v0B + preB);\n      ++preB;\n    } else {\n      S.uslot[sl] = -1;\n    }\n  };\n  if (tid == 0)\n    for (int i = pre; i < OKC_NS; ++i) {\n      const int sl = (seq0 + i) % OKC_NS;\n      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) {\n    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);\n    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);\n    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n  }\n  int nproc = 0;\n  for (int i = 0;; ++i) {\n    int v;\n    if (i < nU) {\n      v = v0 + i;  // static units: no slot lookup\n    } else {\n      v = S.uslot[(seq0 + i) % OKC_NS];\n      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B\'s prefetched units follow)\n      v &= ~BFLAG;\n    }\n    const int j = njF + (v >> rsh), rb = v & (rbs - 1);\n    float nwn0 = 0.f, nwn1 = 0.f;\n    int vn = -1;\n    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];\n    if (PB && tid < 128 && vn >= 0) {\n      const int rbq = (vn & ~BFLAG) & (rbs - 1);\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n#if OKC_NW == 16\n    // a warp covers half of an 8-warp K slice: its 4 chunks\' scale bytes are 8 of the slice lane\'s 16\n    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);\n    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);\n#else\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n#endif\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (tid == 0) {\n      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n    ++nproc;\n  }\n  seq = seq0 + nproc;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      if (nU > 0) {\n        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);\n        for (int jj = jf; jj <= jl; ++jj) {\n          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n          atomicAdd(p.doneA + jj, b - a);\n        }\n      }\n      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units\n        const int k = S.dync[jj];\n        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#else  // static skinny_ring: fixed range, no run-time pool\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  if (nU <= 0) return;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  for (int i = pre; i < OKC_NS; ++i) {\n    const int sl = (seq0 + i) % OKC_NS;\n    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }\n  }\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    float nwn0 = 0.f, nwn1 = 0.f;\n    if (PB && tid < 128 && i + 1 < nU) {\n      const int rbq = (v + 1) % rbs;\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) {\n#pragma unroll\n      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i + OKC_NS - nU < nB) {\n      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);\n      ++preB;\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n  }\n  seq = seq0 + nU;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;\n      for (int jj = jf; jj <= jl; ++jj) {\n        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n        atomicAdd(p.doneA + jj, b - a);\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#endif\n\n// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens\n// ---------------------------------------------------------------- fat unit through the smem ring\n// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x\n// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile\n// for the stage is staged by cp.async into two buffers that live in slots 3..4.\nconstexpr int NSF = OKC_NSF;\ntemplate <bool PB>\n__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {\n  const int nub = PB ? UB_B : UB_A;\n  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;\n  if (TIDX == 0) {\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n  }\n}\n\n// ---------------------------------------------------------------- fat units: one continuous stream per CTA\n// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps\n// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit\'s weights).\n// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem\n__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);\n}\n__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N>\n__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory"); }\ntemplate <int NTT> struct WG;\ntemplate <> struct WG<1> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<2> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<3> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<4> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<5> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<6> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<7> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<8> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\n\n// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from\n// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {\n  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads\n  // k block cc at byte offset 32 st\n  const int g = lane >> 2;\n  const uint32_t xb = smem_u32(xs);\n  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired\n  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const int sb = cc & 1;\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);\n    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact\n      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2\n      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)\n      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);\n      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);\n#define FMG0(r) bmul2((r), sg0)\n#define FMG80(r) bmul2((r), sg80)\n#define FMG1(r) bmul2((r), sg1)\n#define FMG81(r) bmul2((r), sg81)\n      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;\n      dq4((&w0.x)[st], r0, r1, r2, r3);\n      dq4((&w1.x)[st], q0, q1, q2, q3);\n      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);\n      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);\n      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);\n      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);\n#undef FMG0\n#undef FMG80\n#undef FMG1\n#undef FMG81\n    }\n    wg_fence();\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);\n      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);\n      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);\n    }\n    wg_commit();\n    if (cc >= 1) {\n      wg_wait<1>();  // the previous chunk\'s group retired: its register set may be rewritten\n#pragma unroll\n      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];\n    }\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];\n  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f\n}\n\n// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {\n  const int g = lane >> 2, t = lane & 3;\n  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);\n#if OKC_NW == 8\n  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);\n#endif\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n#if OKC_NW == 8\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n#endif\n#if OKC_PRMTSC\n    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);\n#if OKC_NW == 8\n    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);\n#endif\n#else\n    const int sh = (cc & 1) * 16;\n    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;\n    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;\n    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];\n    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];\n#endif\n    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;\n#pragma unroll\n    for (int sp = 0; sp < 2; ++sp) {\n      uint32_t a0[2][4], a1[2][4];\n      (void)a1;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int s2 = 2 * sp + h;\n        uint32_t r0, r1, r2, r3;\n        dq4((&w0.x)[s2], r0, r1, r2, r3);\n        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);\n#if OKC_NW == 8\n        dq4((&w1.x)[s2], r0, r1, r2, r3);\n        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);\n#endif\n      }\n#pragma unroll\n      for (int nt = 0; nt < NTT; ++nt) {\n        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);\n        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);\n#endif\n        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);\n#endif\n      }\n    }\n  }\n}\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const int g = lane >> 2, t = lane & 3;\n  int* ctr = p.ctr + (PB ? 1 : 0);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n  uint64_t* fb = S.bars + 5;\n  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);\n  constexpr int NKS = HD / KS;  // 16\n  int u = blockIdx.x;\n  (void)ctr;\n  if (u >= nF) return;\n  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)\n  (void)ubs;\n  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };\n  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete\n    if (PB) {\n      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }\n      CTA_SYNC();\n    }\n  };\n  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };\n  auto stage_x = [&](int j, int ks, int xsl) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int ntl = (cnt + 7) >> 3;\n    const int nrow = ntl * 8;\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n    const int per = nrow * (KS / 8);\n    if (is_nat(j)) {\n      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)\n      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);\n      for (int i = tid; i < per; i += NT) {\n        const int r = i >> 5, ch = i & 31;\n        const bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;\n        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);\n      }\n    } else {\n      for (int i = tid; i < per; i += NT) {\n        int r = i / (KS / 8), c = i - r * (KS / 8);\n        bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;\n        cp_async16(xs + r * XP_FT + c * 8, src, v);\n      }\n    }\n    cp_commit();\n  };\n  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)\n  const __nv_bfloat16* xsrc[8];\n  uint32_t xdst[8];\n  uint32_t xval = 0;\n  int xn = 0;\n  auto prep_x = [&](int j) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);\n    xval = 0;\n    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      const int i = tid + k * NT;\n      const int r = i >> 5, c = i & 31;\n      const bool v = i < per && r < cnt;\n      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;\n      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;\n      xdst[k] = r * XP_FT + c * 8;\n      if (v) xval |= 1u << k;\n    }\n  };\n  auto stage_xp = [&](int ks, int xsl) {\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n#pragma unroll\n    for (int k = 0; k < 8; ++k)\n      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);\n    cp_commit();\n  };\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  int f = S.fseq;  // ring position of the current unit\'s k-stage 0\n  int xq = 0;      // x stage parity counter\n  int j, ub;\n  job_of(u, j, ub);\n#pragma unroll\n  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));\n  wait_A(j);\n  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);\n  while (true) {\n    const int un = u + gridDim.x;\n    int jn = 0, ubn = 0;\n    if (un < nF) job_of(un, jn, ubn);\n    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];\n    const int ntile = (cnt + 7) >> 3;\n    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)\n    const bool nat = is_nat(j);\n    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;\n    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];\n#pragma unroll\n    for (int i = 0; i < FT_T / 8; ++i)\n#pragma unroll\n      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }\n    for (int ks = 0; ks < NKS; ++ks) {\n      if (OKC_XPRE) {\n        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }\n        else cp_commit();\n      } else {\n        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }\n        else cp_commit();\n      }\n      cp_wait<1>();\n      const int q = f + ks, sl = q % NSF;\n      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));\n      if (nat) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // cp.async x writes -> wgmma reads\n      CTA_SYNC();  // x stage visible to every warp\n      const unsigned char* slot = ring + sl * UNIT_BYTES;\n      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);\n      if (nat) {\n        switch (ntc) {\n          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n        }\n      } else {\n        switch (ntc) {\n          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;\n          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;\n        }\n      }\n      CTA_SYNC();  // slot sl and the x stage consumed\n      ++xq;\n      // refill: the stage NSF ahead, in this unit or the next one\n      const int kn = ks + NSF;\n      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);\n      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));\n    }\n    // epilogue of unit u (registers -> global)\n    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;\n    if (!PB) {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);\n#if OKC_NW == 8\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);\n#endif\n        }\n      __threadfence();\n      CTA_SYNC();\n      if (tid == 0) atomicAdd(p.doneA + j, 1);\n    } else {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          float sq0[2], sq1[2];\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);\n#if OKC_NW == 8\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);\n          sq0[0] += sq1[0]; sq0[1] += sq1[1];\n#else\n          (void)sq1;\n#endif\n          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);\n        }\n    }\n    f += NKS;\n    if (un >= nF) break;\n    u = un; j = jn; ub = ubn;\n  }\n  cp_wait<0>();\n  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  if (tid == 0) S.fseq = f;\n  CTA_SYNC();\n}\n\ntemplate <bool PB>\n__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  fat_stream<PB, false>(p, S, xbuf, nF, ubs);\n}\n\n\n\n// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)\n__device__ void early_issue(const Params& p, Smem& S) {\n#if FAST1_ON || OKC_WGS\n  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring\n#endif\n  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region\n    if (TIDX == 0) S.preissued = 0;\n    return;\n  }\n  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);\n  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in\n  // skinny_ring issues the rest after routing, so every CTA\'s first unit is served ahead of the second ones\n  const int n = min(OKC_EARLYN, v1 - v0);\n  if (TIDX == NT - 32) {\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }\n    S.preissued = n > 0 ? n : 0;\n  }\n}\n\n// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost\n#if OKC_WS\n// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)\n// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper\n// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit\'s\n// epilogue, so no CTA-wide barrier sits in the per-unit loop.\n// the last WSBLK units keep their partial buffers until the compute warps\' own epilogues: WSBLK > WSNR deadlocks the\n// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)\nstatic_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");\n#define OKC_WSRF 0\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);\ntemplate <bool PB>\n__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  const int seq0 = seq;\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  float lgs = 0.f;                             // the last phase-B unit\'s epilogue constants (warp 0)\n  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs;\n    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {\n      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);\n      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);\n      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);\n    }\n    if (j != curj) {\n      curj = j;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n    }\n    const int q = seq0 + i;\n    const int sl = q % OKC_NS;\n    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t r0, r1, r2, r3;\n        dq4(ww[st], r0, r1, r2, r3);\n        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    // WSB: the compute warps keep the base loop\'s CTA barrier per unit (slot consumed + partials visible), thread 0\n    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop\n    const int bb = q % NRB;\n    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer\'s previous unit\n    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();\n    if (tid == 0) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n    }\n  }\n  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA\'s last units: epilogues here, not behind the helper\'s queue\n    const int ul = nU - 1 - warp;\n    const int q = seq0 + ul, bb = q % NRB;\n    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;\n    const int gg = lane >> 2, tt = lane & 3;\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    const int n0 = rb * 16 + gg;\n    const float gsc = lgs * TWO62;\n    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = 2 * tt + h;\n      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n      float sq = v0f * v0f + v1f * v1f;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n      }\n      sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n    }\n  }\n  seq = seq0 + nU;\n}\n\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {\n  const int sl = q % OKC_NS;\n  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);\n  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);\n}\n\n__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {\n  const int lane = TIDX & 31;\n  WS_JOIN();  // routing tables and this CTA\'s ranges are ready\n  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\n  const int nA = a1 - a0, N = nA + (b1 - b0);\n  const int njF = S.njF;\n  if (lane == 0)\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;\n  for (int q = 0; q < Nh; ++q) {\n    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q\'s slot once every compute warp released it\n      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));\n      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);\n    }\n    const bool PB = q >= nA;\n    const int v = PB ? b0 + (q - nA) : a0 + q;\n    const int rbs = PB ? RB_B : RB_A;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    const int bb = q % NRB;\n    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again\n    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    if (!PB) {\n      const float gsc = p.gsA[ce] * TWO62;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        if (tk < cnt) {\n          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      }\n      if (q == nA - 1) {  // this CTA\'s phase A is done: credit its units to the jobs\' counters\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) {\n          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;\n          for (int jj = jf; jj <= jl; ++jj) {\n            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);\n            atomicAdd(p.doneA + jj, b - a);\n          }\n        }\n      }\n    } else {\n      const float gsc = p.gsB[ce] * TWO62;\n      const int n0 = rb * 16 + gg;\n      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n  }\n  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n#endif\n\ntemplate <bool BIG, bool PB>\n__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {\n  const float rG = __fdividef(1.f, (float)G);\n  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;\n  auto fcost = [](long long k) -> long long {\n    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B\'s skinny units are slower, so its ratio is lower)\n    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);\n    return k > 0 ? (long long)fc * k : 0;\n  };\n  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level\n  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;\n  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;\n  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };\n  const long long WG = W(G);\n  if (nF > 0 && WG > 0) {\n    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))\n    const float sc = __fdividef((float)nS, (float)WG);\n    auto split = [&](int x) -> int {\n      if (x >= G) return nS;\n      const int v = __float2int_rz((float)W(x) * sc);\n      return v < nS ? v : nS;\n    };\n    v0 = split(c); v1 = split(c + 1);\n  } else {\n    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);\n  }\n}\n\n#if OKC_WGS\n// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)\n// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,\n// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales\n// [grp][warp][g][h][j]; the stage\'s x slice (the job\'s token rows, rounded up to 8, x 256 K as wgmma B core matrices\n// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16\n// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).\n// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a\n// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.\n#define OKC_WGSNX 3                             // x ring slots\nconstexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)\nconstexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage\'s last wgmma retired)\nconstexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job\nconstexpr int WGS_PIECE = 9216;                 // one warpgroup\'s weights in a stage\nconstexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K\nconstexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices\nstatic_assert(BX_E + WGS_NX <= 24, "WGS barriers");\nconstexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)\nconstexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]\nconstexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs\n__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {\n  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;\n}\n__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {\n  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;\n}\n// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at\n// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each\n#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)\n#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\nconstexpr unsigned long long wgs_pack8(const int (&c)[8]) {\n  unsigned long long r = 0;\n  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);\n  return r;\n}\nconstexpr int WGS_CA[8] = {OKC_WGSA};\nconstexpr int WGS_CB[8] = {OKC_WGSB};\nconstexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);\nstatic_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");\n__device__ __forceinline__ int wgs_cost(int pb, int cnt) {\n  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);\n}\n#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)\n#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time\n#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather\n#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B\n#define OKC_WGSFCI 3\n#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)\n__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {\n  (void)tag;\n  mbar_wait(bar, parity);\n}\ntemplate <int NTT> struct WGSMMA;\ntemplate <> struct WGSMMA<1> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<2> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<3> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<4> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<5> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<6> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<7> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<8> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\n// two producer warps: the weights warp streams every stage\'s 36 KB through the weight ring (TMA, lane 0), the x warp\n// gathers every stage\'s x slice into the x ring (cp.async) and, in phase B, first waits for the job\'s phase-A units;\n// so the weights run ahead by the whole ring even while x waits\n// Phase A runs a CTA\'s trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit\'s\n// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase\n// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the\n// order (its first stages wait for phase A\'s units in order).\n__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {\n  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range\'s last stage\n  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;\n}\n__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((TIDX & 31) != 0) return;\n  int ws = 0, n = 0;\n  uint32_t wph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job\n    const unsigned char* base = pb ? p.wBs : p.wAs;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);\n      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);\n      uint64_t* bar = S.bars + BW_F + ws;\n      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }\n    }\n  }\n}\n// x producer: one bulk copy per stage (lane 0): the job\'s x slice for the stage is contiguous in xA (phase A, written\n// by every CTA\'s gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B\nconstexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound\n__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {\n  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the\n  // stage ranges while the consumers gather phase A\'s x\n  asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");\n  if ((TIDX & 31) == 0) wgs_ranges(p, S);\n  __syncwarp();\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((TIDX & 31) != 0) return;\n  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  uint32_t xph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;\n    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;\n    int curj = -1, npad = 8;\n    const __nv_bfloat16* jb = xsrc;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl;\n      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);\n      if (j != curj) {\n        curj = j;\n        npad = ((S.jC[j] + 7) >> 3) << 3;\n        jb = xsrc + (size_t)S.jrow[j] * HD;\n        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered\n      }\n      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them\n      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\n      uint64_t* bar = S.bars + BX_F + xs;\n      const uint32_t bytes = (uint32_t)npad * 512u;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\n    }\n  }\n}\n// phase A\'s x gather (all consumer threads of every CTA, once, at the start): this CTA\'s share of the jobs\' padded rows\n// copied into xA\'s per-stage wgmma layout, then counted into xready (padding rows are counted, not written)\n__device__ void wgs_gather(const Params& p, Smem& S) {\n  const int tid = TIDX, nj = S.njF + S.njS;\n  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);\n  int j = 0;\n  // all of a batch\'s row loads first, then the stores: one x row at a time was one dependent HBM round trip per row\n  // (the next row\'s load could not move above the previous row\'s store: they may alias), 1.3-7 us at bs256\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\n  constexpr int GB = OKC_GATHB;\n  for (int qb = q0; qb < q1; qb += GB) {\n    uint4 v[GB];\n    uint4* d[GB];\n#pragma unroll\n    for (int k = 0; k < GB; ++k) {\n      const int q = qb + k;\n      d[k] = nullptr;\n      if (q < q1) {\n        while (S.jrow[j + 1] <= q) ++j;\n        const int r = q - S.jrow[j], cnt = S.jC[j];\n        if (r < cnt) {\n          const int ntt = (cnt + 7) >> 3;\n          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));\n          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);\n        }\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < GB; ++k)\n      if (d[k]) *d[k] = v[k];\n  }\n  CTA_SYNC();\n  if (tid == 0) {  // count this CTA\'s rows per job (release: the CTA\'s stores are ordered before by the barrier)\n    int jj = 0;\n    for (int q = q0; q < q1;) {\n      while (S.jrow[jj + 1] <= q) ++jj;\n      const int e = min(q1, S.jrow[jj + 1]);\n      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");\n      q = e;\n    }\n  }\n}\n// Work left from the previous segment, done after the next segment\'s first wgmma group (so the stores and atomics it\n// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split\n// unit\'s share and, if that completes the unit, read the summed partials back and run its epilogue.\nstruct WgsPend { int kind, u, slot, nst; };\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {\n  const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];\n  if (!PB) {\n    // SwiGLU straight into xB (phase B\'s per-stage wgmma B layout) instead of row-major inter\n    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;\n    const float gsc = p.gsA[e] * TWO62;\n    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = nt * 8 + 2 * t + h;\n      if (tk < cnt) {\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\n                     __float2bfloat16(probe_q(v)));\n      }\n    }\n  } else {\n    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)\n    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;\n    const float gsc = p.gsB[e] * TWO62;\n    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = tok0 + h;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);\n      }\n    }\n  }\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {\n  if (pd.kind == 0) return;\n  const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  if (pd.kind == 1) {\n    // release (cumulative over the warpgroup\'s epilogue stores ordered by the barrier); pairs with the producer\'s\n    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;\n  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase\n  if constexpr (DF) {\n  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the\n  // unit\'s last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA\'s end). The others just\n  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts\n  if (pd.kind == 2) {\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(pd.nst) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  pd.kind = 0;\n  } else {\n  if (wt == 0) {\n    int old;\n    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");\n    S.wglast[wg] = old + pd.nst == 16;\n  }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  const bool last = S.wglast[wg];\n  pd.kind = 0;\n  if (!last) return;\n  }\n  asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");\n  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;\n  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\n  // two n-tiles\' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load\n  // waits behind the previous tile\'s stores (they may alias), ntt serialized L2 round trips under full HBM load\n  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\n    float4 v[2];\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) {\n        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);\n        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};\n        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);\n      }\n  }\n  if (wt == 0) *fc = 0;\n  if (!PB) {\n    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n  }\n}\n// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)\ntemplate <bool PB, int NTT>\n__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,\n                                        int& seq, WgsPend& pd) {\n  const int tid = TIDX, lane = tid & 31;\n  const int warp = WARP_IDX(tid);\n  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode\'s multiply stays an IMAD (FMA pipe)\n  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);\n  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)\n  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas\n  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time\n  constexpr int GS = OKC_WGSGS;\n  uint32_t af[2][GS][4];\n  int prev = -1;  // x slot the last committed group may still read\n  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot\'s offset (the address field cannot\n  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)\n  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);\n  const unsigned char* pc0 = ring + wg * WGS_PIECE;\n  auto stage = [&](auto first) {\n    constexpr bool FIRST = decltype(first)::value;\n    const int ws = seq % WGS_NS, xs = seq % WGS_NX;\n    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\n    const unsigned char* pc = pc0 + ws * UNIT_BYTES;\n    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));\n    // codes and scales one 4-step group at a time (fewer live registers)\n    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);\n    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);\n#pragma unroll\n    for (int lg = 0; lg < 4; ++lg) {\n      const uint4 cwg = cwn;\n      const uint2 scg = scn;\n      if (lg < 3) {\n        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);\n        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);\n      } else if (lane == 0) {\n        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free\n      }\n#pragma unroll\n      for (int h = 0; h < 4 / GS; ++h) {\n        const int ci = lg * (4 / GS) + h;  // commit group index in the stage\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          const int js = h * GS + jj;      // k16 step within the 4-step load group\n          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;\n          uint32_t r0, r1, r2, r3;\n          dq4(q, r0, r1, r2, r3);\n          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows\' scales in\n          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer\n          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\n          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;\n          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);\n          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);\n        }\n        wg_fence();\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          if (FIRST && ci == 0 && jj == 0)\n            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);\n          else\n            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],\n                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));\n        }\n        wg_commit();\n        wg_wait<1>();\n        if (ci == 0) {\n          if (prev >= 0) {  // the previous stage\'s last group just retired: its x slot is free\n            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n            prev = -1;\n          }\n        }\n        // the previous segment\'s deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG\'s\n        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)\n        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);\n      }\n    }\n    prev = xs;\n    ++seq;\n  };\n  stage(std::true_type{});\n#pragma unroll 1\n  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});\n  wg_wait<0>();\n  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }\n  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)\n    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt)\n      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),\n                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");\n    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,\n    // phase B the one holding stage 0\n    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\n    return;\n  }\n  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;\n#pragma unroll\n  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\n  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {\n  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)\n  constexpr int UBL = PB ? 4 : 5;\n  WgsPend pd{0, 0, 0, 0};\n#pragma unroll 1\n  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {\n    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)\n      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);\n      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;\n    }\n    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));\n    // a unit split between CTAs: its fixup slot is the CTA holding its first stage\n    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));\n    const int ntt = (S.jC[u >> UBL] + 7) >> 3;\n    switch (ntt) {\n      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n    }\n    gs += s1 - s0;\n  }\n  wgs_flush<PB>(p, S, pd);\n}\n// cost-weighted stage ranges: per-stage cost by the job\'s n-tiles, a prefix per job and phase (S.wcp, S.wcpB)\n// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run\n// from a cold instruction cache at the start of every launch\n__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {\n  uint32_t acc = 0, accB = 0;\n  for (int j = 0; j < nj; ++j) {\n    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;\n    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;\n    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;\n  }\n  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;\n  S.wtot = acc; S.wtotB = accB;\n}\n// stage at cost position x (phase pb), the stage whose cost interval holds x\n__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n  const int* pre = pb ? S.wcpB : S.wcp;\n  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x\n  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }\n  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);\n  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);\n}\n__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);\n  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);\n}\n// this CTA\'s stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same\n__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n  const int nj = S.njF + S.njS;\n  wgs_prefix(S, nj);\n  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);\n  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);\n}\n// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)\n__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  const int j = s >> (9 - pb);\n  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);\n  // largest c with floor(tot * c / G) < xe\n  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);\n  if (c > G - 1) c = G - 1;\n  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;\n  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;\n  return c;\n}\n#endif\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {\n  const int njF = S.njF, njS = S.njS;\n  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;\n  const int nS = njS * rbs, nF = njF * ubs;\n  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost\n#if OKC_TINY\n  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units\n#else\n  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }\n#endif\n  const int G = gridDim.x, c = blockIdx.x;\n  int v0, v1;\n  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool\n  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);\n  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A\'s last ring\n  // refills already fetch those units (same split function as phase B uses)\n  int cB0 = 0, cBn = 0;\n  bool cpf = false;\n  if (!PB) {\n    const int nFB = njF * UB_B;\n    if (c >= nFB) {\n      int b1;\n      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);\n      cBn = b1 - cB0;\n      cpf = OKC_CPFF || njF == 0;\n    }\n  }\n#if OKC_WS\n  (void)cpf; (void)cBn;\n  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);\n#else\n  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,\n                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);\n#endif\n}\n\n// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register\n// cap: spills)\n__device__ __forceinline__ float* ss_cur() {\n#if OKC_WGS\n  unsigned long long v;\n  asm volatile("ld.volatile.shared.u64 %0, [%1];\\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));\n  return reinterpret_cast<float*>(v);\n#else\n  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist\n#endif\n}\ntemplate <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {\n  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\n  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);\n  const int tid = TIDX;\n  DBG(0);\n  // programmatic dependent launch: everything below reads the previous kernel\'s outputs (routing, x) or writes\n  // scratch, so wait for it here; without the launch attribute this returns at once\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#if OKC_WS\n  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\n#endif\n#if OKC_WGS\n  if (tid >= NT) {\n    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    return;\n  }\n#endif\n#if FAST1_ON\n  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA\'s first units follow\n  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path\n  if (tid >= NT - 32) {\n    const int ln = tid & 31;\n#if OKC_SPLIT\n    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)\n    S.fcnt[ln] = 0;\n    __syncwarp();\n    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {\n      const int i = i0 + ln;\n      int e = -1;\n      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }\n      const unsigned peers = __match_any_sync(0xffffffffu, e);\n      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));\n    }\n    __syncwarp();\n    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }\n    const int njob = __shfl_sync(0xffffffffu, jincl, 31);\n    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);\n    const float rG1 = __fdividef(1.f, (float)gridDim.x);\n    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);\n    const int n1 = min(OKC_FAST1, v11 - v01);\n    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];\n#pragma unroll\n    for (int i = 0; i < OKC_FAST1; ++i) {\n      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)\n      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;\n    }\n#elif OKC_F1EARLY\n    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the\n    // barriers while they are in flight (the inits used to wait behind the cold loads)\n    uint32_t m = 0;\n    const int E8 = p.M * 8;\n    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;\n    if (ln == 0) {\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)\n      const int e = __ldg(p.topk_ids + i) - p.lo;\n      if (e >= 0 && e < p.nloc) m |= 1u << e;\n    }\n    m = __reduce_or_sync(0xffffffffu, m);\n#endif\n    if (ln == 0) {\n#if OKC_SPLIT || !OKC_F1EARLY\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#endif\n#if OKC_SPLIT\n      const int v0 = v01, n = n1;\n#else\n      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)\n      const float rG = __fdividef(1.f, (float)gridDim.x);\n      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n      const int n = min(OKC_FAST1, v1 - v0);\n#endif\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n#if OKC_SPLIT\n#pragma unroll\n      for (int i = 0; i < OKC_FAST1; ++i) {\n        if (i >= n) break;\n        const int v = v0 + i;\n        const int e = fex[i];\n#else\n      for (int i = 0; i < n; ++i) {\n        const int v = v0 + i;\n        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);\n#endif\n        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;\n        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");\n      }\n      S.preissued = n > 0 ? n : 0;\n    }\n  }\n#endif\n  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later\n  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)\n    asm volatile("prefetch.global.L2 [%0];\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));\n  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)\n    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;\n    uint32_t b;\n    if (ex == 15 && mt == 7) {\n      b = 0xFFFFu;\n    } else {\n      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);\n      v *= 0x1p64f;\n      b = __float_as_uint(sgn ? -v : v) >> 16;\n    }\n    S.lut[i] = b | (b << 16);\n  }\n  if (tid == 0) {\n#if !FAST1_ON\n#if OKC_WGS\n    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),\n    // partial buffer free (the epilogue warpgroup)\n    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n#else\n    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n#endif\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    S.preissued = 0;\n#endif\n    S.seq = 0;\n    S.fseq = 0;\n    S.preissuedB = 0;\n    S.xbuf_ptr = xbuf;\n    // the generation can only change at this launch\'s grid barrier, which every CTA reaches after this point\n    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)\n    S.gen = gen;\n    S.ssp = (gen & 1) ? p.ss1 : p.ss;\n  }\n#if SKDYN\n  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;\n#endif\n  route(p, S);\n#if OKC_WGS && OKC_WGSPR\n  __threadfence_block();\n  asm volatile("bar.arrive 7, %0;\\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges\n#endif\n  DBG(1);\n  {  // the previous launch\'s ss copy and barrier counter are the next launch\'s: zero them now (this CTA\'s share)\n    float* other = (S.gen & 1) ? p.ss : p.ss1;\n    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;\n    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;\n  }\n#if OKC_WS\n  if (tid == 0) {  // this CTA\'s unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)\n    const int G = gridDim.x, c = blockIdx.x;\n    const float rG = __fdividef(1.f, (float)G);\n    const int nA = S.njS * RB_A, nB = S.njS * RB_B;\n    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);\n    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);\n  }\n  WS_JOIN();\n#endif\n#if OKC_WGS\n  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)\n    const int nj = S.njF + S.njS;\n    int carry = 0;\n    for (int j0 = 0; j0 < nj; j0 += 32) {\n      const int j = j0 + tid;\n      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;\n      int incl = v;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }\n      if (j < nj) S.jrow[j] = carry + incl - v;\n      carry += __shfl_sync(0xffffffffu, incl, 31);\n    }\n    if (tid == 0) S.jrow[nj] = carry;\n  }\n  CTA_SYNC();\n  // phase A\'s x into xA (this CTA\'s share of the rows), before the producers start: its x reads do not queue behind\n  // every CTA\'s first weight stages\n  wgs_gather(p, S);\n  DBG(7);\n  WS_JOIN();\n  DBG(6);\n  {\n    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n    int seq = 0;\n    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);\n    DBG(2);\n    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);\n    DBG(3);\n  }\n#else\n  run_phase<false, BIG>(p, S, xbuf);\n  DBG(2);\n  run_phase<true, BIG>(p, S, xbuf);\n  DBG(3);\n#endif\n#if OKC_WS\n  WS_JOIN();  // the helper\'s last epilogue stores are visible\n#endif\n  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still\n  // waits for this whole grid to finish and its writes to be visible)\n  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\n  // grid barrier on this launch\'s counter (two, by generation: the other one was zeroed by this launch for the next);\n  // the last arriver bumps the generation, which no CTA of this launch reads again\n#if OKC_FINPF && OKC_FINCOL && !OKC_WGS\n  // the CTA\'s first final item: its routing (pos) and route weights are inputs, so they load before the barrier\n  constexpr int FSEGP = HD / (NT * 4);\n  const int itp = blockIdx.x;\n  const bool hasp = itp < p.M * FSEGP;\n  const int tkp = hasp ? itp / FSEGP : 0;\n  int qvp[8];\n  float wvp[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) {\n    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;\n    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;\n  }\n#endif\n  CTA_SYNC();\n  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);\n    __threadfence();\n    const int old = atomicAdd(bc, 1);\n    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);\n    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);\n  }\n  CTA_SYNC();\n  DBG(4);\n  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA\'s share)\n  {\n    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;\n    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters\n    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;\n#if OKC_WGS\n    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;\n    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;\n#endif\n  }\n  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n#if OKC_WGS && OKC_WGSFINSS\n  // item = one token\'s whole row (thread = 8 columns): pass 1 sums each local route\'s y^2 over the row (warp\n  // shuffles, then the 16 warps\' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)\n  {\n    static_assert(HD == NT * 8, "8 columns per thread");\n    float* red = reinterpret_cast<float*>(xbuf);\n    const int lane = tid & 31, warp = WARP_IDX(tid);\n    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n      int qv[8];\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];\n      float ps[8];\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) {\n        ps[sl] = 0.f;\n        if (qv[sl] >= 0) {\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\n          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;\n        }\n      }\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl)\n        if (qv[sl] >= 0) {  // uniform over the CTA (one token)\n#pragma unroll\n          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);\n        }\n      if (lane == 0) {\n#pragma unroll\n        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];\n      }\n      CTA_SYNC();\n      if (tid < 8) {\n        float tsum = 0.f;\n        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];\n        red[NW * 8 + tid] = tsum;\n      }\n      CTA_SYNC();\n      float acc[8];\n#pragma unroll\n      for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl)\n        if (qv[sl] >= 0) {\n          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\n          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;\n          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;\n        }\n      uint4 o;\n      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n        ow[i] = *reinterpret_cast<uint32_t*>(&v);\n      }\n      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;\n      CTA_SYNC();  // red is reused by the next token\n    }\n  }\n#elif OKC_FINCOL\n  // column-parallel: item = (token, 1024-column segment); thread = 4 columns\n  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)\n  int it0 = blockIdx.x;\n  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math\n    const int col = (itp % FSEG) * (NT * 4) + tid * 4;\n    float ssv[8];\n    float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;\n      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (qvp[s] >= 0) {\n        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);\n        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;\n  }\n  it0 += gridDim.x;\n  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {\n    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = S.pos[tk * 8 + s];\n      if (q >= 0) {\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\n        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));\n        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;\n  }\n#else\n  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n    float acc[16];\n#pragma unroll\n    for (int i = 0; i < 16; ++i) acc[i] = 0.f;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = S.pos[tk * 8 + s];\n      if (q >= 0) {\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\n        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          float4 v = __ldcg(src + i);\n          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;\n        }\n      }\n    }\n    uint4 o[2];\n    uint32_t* ow = reinterpret_cast<uint32_t*>(o);\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n      ow[i] = *reinterpret_cast<uint32_t*>(&v);\n    }\n    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);\n    dst[0] = o[0]; dst[1] = o[1];\n  }\n#endif\n  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered\n}\n\n}  // namespace okc\n\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n\nstatic size_t okc_smem_bytes() {\n  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;\n#if OKC_WGS\n  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;\n#endif\n  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);\n  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;\n  return base + (xa > xb ? xa : xb);\n}\n\nstatic int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)\n\nvoid okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }\n\nvoid okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,\n             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {\n  okc::Params p;\n  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();\n  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();\n  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();\n  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();\n  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();\n  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }\n  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)\n#if OKC_WGS\n  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");\n  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,\n              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");\n  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();\n#else\n  p.wAs = nullptr; p.wBs = nullptr;\n#endif\n  p.zero = 0;\n  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();\n  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;\n#if OKC_WGS && OKC_RLOAD\n  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");\n#endif\n  int* ib = (int*)scratch[0].data_ptr();\n  p.ctr = ib; p.doneA = ib + 8;\n  p.ss = (float*)scratch[1].data_ptr();\n  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");\n  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);\n  p.ybuf = p.ss + okc::EMAX;\n  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();\n#if OKC_WGS\n  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,\n              "OKC_WGS needs xA / xB after inter (scratch[2])");\n  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;\n  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;\n  p.xready = ib + 8 + 512;\n  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;\n#else\n  p.xA = p.xB = nullptr;\n  p.xready = nullptr;\n  p.doneAs = nullptr;\n#endif\n  p.out = (__nv_bfloat16*)out.data_ptr();\n  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;\n  static bool attr = false;\n  size_t sm = okc_smem_bytes();\n  if (!attr) {\n    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    (void)e0; (void)e1;\n    attr = true;\n  }\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which\n  // leaves the skinny loop\'s code and registers as tuned\n  if (g_okc_pdl) {\n    cudaLaunchConfig_t cfg = {};\n    cfg.gridDim = dim3((unsigned)grid);\n    cfg.blockDim = dim3(okc::NTL);\n    cfg.dynamicSmemBytes = sm;\n    cfg.stream = st;\n    cudaLaunchAttribute at[1];\n    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n    at[0].val.programmaticStreamSerializationAllowed = 1;\n    cfg.attrs = at;\n    cfg.numAttrs = 1;\n    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);\n    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);\n    return;\n  }\n  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);\n  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);\n}\n\n\n'
_X_MID_DEFINES += ("-DOKC_WSH0=1", "@helper0")


# Per-thread primary-context bind (hunk copied verbatim from fc85fa2f): the outer kernel_fn binds the device primary
# context in the calling thread first, then runs the unchanged kernel_fn.
import ctypes as _C
import threading as _ContextThreading

_X__CONTEXT_TLS = _ContextThreading.local()
_X__CONTEXT_API = None


def _X__context_api():
    global _X__CONTEXT_API
    if _X__CONTEXT_API is None:
        api = _C.CDLL("libcuda.so.1")
        for name, args in (
            ("cuCtxGetCurrent", [_C.POINTER(_C.c_void_p)]),
            ("cuCtxGetDevice", [_C.POINTER(_C.c_int)]),
            ("cuDeviceGet", [_C.POINTER(_C.c_int), _C.c_int]),
            ("cuDevicePrimaryCtxRetain", [_C.POINTER(_C.c_void_p), _C.c_int]),
            ("cuCtxSetCurrent", [_C.c_void_p]),
        ):
            function = getattr(api, name)
            function.argtypes, function.restype = args, _C.c_int
        _X__CONTEXT_API = api
    return _X__CONTEXT_API


def _X__context_check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with CUDA driver status {status}")


def _X__bind_context(x):
    index = x.device.index if x.device.index is not None else 0
    if getattr(_X__CONTEXT_TLS, "device", None) == index:
        return
    api = _X__context_api()
    context = _C.c_void_p()
    _X__context_check(api.cuCtxGetCurrent(_C.byref(context)), "cuCtxGetCurrent")
    current_device = _C.c_int(-1)
    if context.value:
        _X__context_check(api.cuCtxGetDevice(_C.byref(current_device)), "cuCtxGetDevice")
    if not context.value or current_device.value != index:
        device, primary = _C.c_int(), _C.c_void_p()
        _X__context_check(api.cuDeviceGet(_C.byref(device), index), "cuDeviceGet")
        _X__context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary), device), "cuDevicePrimaryCtxRetain")
        _X__context_check(api.cuCtxSetCurrent(primary), "cuCtxSetCurrent")
    _X__CONTEXT_TLS.device = index


_X__context_parent_kernel = _X_kernel_fn


def _X_kernel_fn(data, state):
    _X__bind_context(data["hidden_states"])
    return _X__context_parent_kernel(data, state)


# hybrid: only the external MAIN build is used (bs > threshold): its smaller variants are not compiled
_X_TINY_DEFINES = ()
_X_TINY2_DEFINES = ()
_X_MID_DEFINES = ()
