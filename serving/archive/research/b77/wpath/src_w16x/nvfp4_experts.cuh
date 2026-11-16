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

#include "nvfp4_experts_ptx.cuh"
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
#define LT_MAXR 3  // runs of at most this many token rows are warmed in L1: about 3 fit next to the ring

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
#define AORD(S_, k) ((S_).order[(S_).n_wexp + (k)])
#endif

// Local experts of one EP8 rank (256 / 8); lane e of a warp handles expert e.
constexpr int NEXP = 32;
constexpr int TOPK = 8;  // routes per token (the router's top-k)
#ifndef ROW_SLOTS_N
#define ROW_SLOTS_N 8
#endif
constexpr int ROW_SLOTS = ROW_SLOTS_N;  // routing slots per input row: TOPK, or 1 in the route-row build
static_assert(ROW_SLOTS == 1 || ROW_SLOTS == TOPK, "routing slots per row");
// One slot per row is the route-row build: every input row is one local route of a token. Launch l takes rows
// [l MAXM, (l + 1) MAXM), which hold exactly the routes of tokens [launch_tokens[l], launch_tokens[l + 1]), grouped
// by local expert and in token order within an expert (the layout kernels of nvfp4_experts_routes.cuh).
constexpr bool ROUTE_ROWS = ROW_SLOTS == 1;
constexpr int MAX_CTAS = 135;  // persistent grid size the schedule's per-CTA arrays hold (H100, H200: 132 SMs)
#ifdef MPASS
constexpr int MAX_CALL_TOKENS = 32;  // the (expert, pass) entries of more tokens overflow vord / vcol
#elif defined(A_PATH_ONLY)
constexpr int MAX_CALL_TOKENS = 8;  // one 8-column pass per expert
#endif
// Hidden size, also the expert intermediate size: K of both GEMMs.
constexpr int HD = 4096;
constexpr int NCW = 8;                                          // consumer warps (two warpgroups)
constexpr int KPW = HD / NCW, GPW = KPW / 128, JPW = KPW / 64;  // per consumer warp: K slice, granules, 64-K B groups
constexpr int NSUP = 4;
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_HELP = NCW + 3;
constexpr int NTHREADS = (NCW + NSUP) * 32;  // + producer, reducer(s), loader and helper warps
constexpr int NPART = 4;                     // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;                   // 16 rows x 128 K: 1024 B codes + 128 B scales
constexpr int STAGE = 32 * GRAN;             // A unit: one m-tile x full K (36 KB)
constexpr int ASTG = STAGE;
constexpr int WMT = 16;      // m-tiles per W unit of at most 64 tokens (two per consumer warp)
constexpr int WMT_WIDE = 8;  // ... of a wide W unit, 65-128 tokens (one per consumer warp)
// setmaxnreg split of the launch allocation (384 threads x 168): support warpgroup 56, consumer warpgroups 224
// b77 w16: -DW16_REG_CONSUMER / -DW16_REG_SUPPORT for the register-split probes (defaults unchanged)
#ifndef W16_REG_CONSUMER
#define W16_REG_CONSUMER 224
#endif
#ifndef W16_REG_SUPPORT
#define W16_REG_SUPPORT 56
#endif
constexpr int REG_LAUNCH = 168, REG_SUPPORT = W16_REG_SUPPORT, REG_CONSUMER = W16_REG_CONSUMER;
static_assert(NCW * 32 * REG_CONSUMER + NSUP * 32 * REG_SUPPORT <= ((NCW + NSUP) * 32) * REG_LAUNCH, "register pool");
// W stage: a unit's m-tiles x one granule (128 K) of weights (one 3-D tensor-map copy), then the token tile
// (NV x 128 bf16). A wide stage (65-128 tokens) has half the m-tiles: each decoded weight word serves twice the tokens.
// b77 w16 variant: every W pass (16..128 tokens) runs as a 16 m-tile unit through run_w (run_wide unused).
__host__ __device__ constexpr int wmt(int nv) {
  return WMT;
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
constexpr int WMIN = 9;  // experts with at least this many tokens take the W path; at most 9: an A unit holds 8
#endif
// b77 w16 variant: ring depth 3 by default (-DW16_NSLOT=4 for the second variant)
#ifndef W16_NSLOT
#define W16_NSLOT 3
#endif
constexpr int NSLOT = W16_NSLOT;
// b77 w16x register-pressure options for the 80..128-token run_w passes (all off by default):
//   W16_JJLOAD    (b) code words and scale word loaded per jj, just before the jj body that uses them
//   W16_WUR1      (c) no two-stage unroll of the stage loop
//   W16_NOINLINE  (d) run_w<NV> called as a __noinline__ function
//   W16_DESC_SMEM (e) the W unit's Desc parked in shared memory (per warp) and re-read after the stage loop
//   W16_BQ_INIT   (e) the A path's B fragments zero-initialized (no undefined value live into the consumer loop)
#ifndef W16_JJLOAD
#define W16_JJLOAD 0
#endif
#ifndef W16_WUR1
#define W16_WUR1 0
#endif
#ifndef W16_NOINLINE
#define W16_NOINLINE 0
#endif
#ifndef W16_DESC_SMEM
#define W16_DESC_SMEM 0
#endif
#ifndef W16_BQ_INIT
#define W16_BQ_INIT 0
#endif
// Ring slot: an A unit, or one W stage (its weights, then its token tile); the widest W stage is the largest.
constexpr int SLOT = HAS_W_PATH ? wst(WMAXN) + WMAXN * 256 : STAGE;
#ifndef MAXM_N
#define MAXM_N 512  // tokens per launch, or rows in the route-row build; bounds the shared-memory route lists
#endif
constexpr int MAXM = MAXM_N;
constexpr int MAXPAIRS = MAXM * ROW_SLOTS;
// Rows per copy of the inter / zbuf scratch and of prev_routes: the same in every build, because calls of
// different builds share the scratch and restore each other's rows.
#ifndef SCRATCH_PAIRS_N
#error "SCRATCH_PAIRS_N: the row scratch's rows per copy, one value for every build of a process"
#endif
constexpr int SCRATCH_PAIRS = SCRATCH_PAIRS_N;
static_assert(SCRATCH_PAIRS >= MAXPAIRS, "scratch rows");
// Padding rows of a launch's packed W-pass tiles: at most 16 P - 1 per expert of P passes (nv rounds ceil(ne / P)
// up to 16), and a launch has at most (MAXPAIRS + NEXP (WMAXN - 1)) / WMAXN passes. Mirrored in the Python op.
constexpr int TILE_PAD_ROWS = 16 * ((MAXPAIRS + NEXP * (WMAXN - 1)) / WMAXN) - NEXP;
// m-tiles of 16 rows per expert: W13 (8 gate + 8 up rows each), W2
constexpr int NMT1 = 512, NMT2 = 256;
static_assert(NMT1 == 512 && NMT2 == 256, "NMTSH shifts assume 2^9 / 2^8 m-tiles");
constexpr int CA = 8;  // schedule cost of an A unit
// Cumulative schedule cost of the first u A units, and its inverse (the unit at cumulative cost c).
__device__ __forceinline__ int acost(int u) {
  return u * CA;
}
__device__ __forceinline__ int aunit(int c) {
  return c / CA;
}
constexpr unsigned FULL = 0xffffffffu;

// control words in global memory (zero between calls), offsets within a counter set: C_DQ + ph pool claims,
// C_CNT1 / C_CNT2 + expert finished m-tiles
constexpr int C_XPREP = 2, C_DQ = 4, C_CNT1 = 64, C_CNT2 = 96;
constexpr int XPREP_PER_CTA = 1;
// Route-row launches release the token-tile packing per block of packing rounds (set-relative ctrl words
// [C_XBLK, C_XBLK + XBLOCKS)), so a W13 unit waits only for the block holding its pass's last item.
constexpr int C_XBLK = 16, XBLOCKS = 32;
// Packing rounds per readiness block: round k is items [32 G k, 32 G (k + 1)), one per lane of every CTA.
__device__ __forceinline__ int pack_rounds_per_block(int total) {
  const int rounds = (total + gridDim.x * 32 - 1) / (gridDim.x * 32);
  return (rounds + XBLOCKS - 1) / XBLOCKS;
}
// ctrl: [0, 256) per-device words (C_PREVN), counter set 0, counter set 1, then the generation
constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;
constexpr int C_PREVN = 16;  // ctrl[C_PREVN + copy]: pairs (M * ROW_SLOTS) of the last call that used that copy
constexpr size_t CROWS = (size_t)(SCRATCH_PAIRS + 1) * HD;  // elements per copy of inter / zbuf

// The helper's sentinel restore starts this long after its warp starts (off the startup burst).
constexpr int CLR_DELAY_NS = 8000;
// Schedule cost of a W unit by token variant, in the units of CA. Measured on H200 (unit time medians of ~19.5 /
// 23.5 / 27 / 32 A units, then tuned so CTAs holding W units finish with the others); re-tune with the stage loop.
constexpr int WC16 = 152, WC32 = 182, WC48 = 208, WC64 = 244;
// Wide units (8 m-tiles): WC64 x stage cycles / 1383, stage cycles measured on H100 (920 at 96, 1088 at 128 tokens);
// 80 and 112 are picked by hand between them (linear: 147 and 177). Not measured on H200.
constexpr int WC80 = 145, WC96 = 162, WC112 = 173, WC128 = 192;
// The hidden-state row of a (token, slot) pair of this launch.
__device__ __forceinline__ int pair_token(const int* row_token, int pair) {
  return ROUTE_ROWS ? __ldg(row_token + pair) : pair / ROW_SLOTS;
}

// Forward declared: Sched follows.
struct Sched;
__device__ __forceinline__ int list_pair(const Sched& S, int i);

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

constexpr int RMAX = 4;      // replica rows a bank can hold after its NEXP own experts; arbitrary, each row gains less
constexpr int MAXRANKS = 8;  // replica_moves packs one byte per rank into a 64-bit word
constexpr int NO_ID = 1 << 30;
// The token builds take replicas. Those of at most 32 tokens decide the moves in warp 0 at kernel start, which
// holds all their ids; the wide build after every warp has read its ids.
constexpr bool REPLICAS = !ROUTE_ROWS;
#ifdef A_PATH_ONLY
constexpr bool REPLICAS_EARLY = REPLICAS;
#else
constexpr bool REPLICAS_EARLY = false;
#endif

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
  int n_active, n_wexp;               // active experts; the W experts are order[0, n_wexp)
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
  int early;                          // slot 0's weights already requested inside build_order (A-only phase 0)
  int early2;                         // slot 1's weights (and its loader arrival) were requested at kernel start too
  int stag2, stag2_e,
      stag2_mt;  // STAG2: slot 1 left to the loader warp (bank row, m-tile), requested STAG2 ns after slot 0
  unsigned long long stag2_t;
  int first;                // phase 0's first A unit was issued by thread 0 right after the routing
  int cbase;                // this call's control counters: ctrl[cbase + C_*] (two sets, alternating by call)
  int cpar;                 // this call's copy of inter / zbuf (the same parity as the counter set)
  size_t coff;              // its element offset
  int cdiff[MAX_CTAS + 1];  // cta_range scratch: W cost difference array over CTAs
  uint4 tscr[32];           // L1 touches: cp.async destination, never read
  int wcnt[NCW][NEXP];
  int wpos[NCW][NEXP];
  float cred[2][NCW][TOPK];     // combine: per-warp partial sums of squares, per local slot
  float ctopw[8 * ROW_SLOTS];   // combine: routing weights of this CTA's first 8 tokens (t = b, b + G, ...)
  Desc pdesc[NPART];            // descriptor of the item in each partial-sum buffer (consumers -> reducer)
#if W16_DESC_SMEM
  Desc wdesc[NCW];  // b77 w16x (e): each consumer warp's current W unit descriptor
#endif
  float gs1[NEXP], gs2[NEXP];   // global scales (x 2^7)
  alignas(16) float postw[HD];  // 1 + post_norm_w
  int ready1[NEXP];             // cnt1 / cnt2 of the expert reached its total (set by the first warp that saw it)
  int ready2[NEXP];
  // Token builds only: route rows arrive grouped by expert, so their lists are the row order itself.
  unsigned short pairs[ROUTE_ROWS ? 1 : MAXPAIRS];
  unsigned char eid[ROUTE_ROWS ? 1 : MAXPAIRS];  // local expert of every (token, slot), NEXP if not local
  // Replicas (see replica_moves), per call:
  unsigned char amap[NEXP];  // bank row a slot's weights and scales come from: its own, or a replica row
  unsigned lent;             // own slots whose routes the host of their replica computes
  // Per replica row: the global id it computes in slot ha, NO_ID if idle. Wide build: the id its row holds.
  int hg[RMAX];
  unsigned char ha[RMAX];
  // Wide build: the call's routed experts per rank, and warp 0's copy of the table for the other warps.
  unsigned tm[MAXRANKS];
  int nrep, rep[MAXRANKS * RMAX];
};

// The (token, slot) pair, or the row, at position i of the per-expert lists (expert e's start at S.off[e]).
__device__ __forceinline__ int list_pair(const Sched& S, int i) {
  return ROUTE_ROWS ? i : (int)S.pairs[i];
}

// The bank row behind local slot e.
__device__ __forceinline__ int bank_row(const Sched& S, int e) {
  return REPLICAS ? (int)S.amap[e] : e;
}

// A thread's copy of what local_slot needs of Sched.
struct Hosted {
  int hg[RMAX];
  unsigned ha;  // byte k: Sched::ha[k]
  unsigned lent;
};

// The local slot that computes routes to global expert id in this call, NEXP if another rank does.
// Wide build, where the moves are not known yet: the own slot, or NEXP + 1 + k for the id of replica row k.
__device__ __forceinline__ int local_slot(const Hosted& h, int id, int local_start) {
  const int le = id - local_start;
  int slot = (unsigned)le < (unsigned)NEXP && !(h.lent >> (le & 31) & 1u) ? le : NEXP;
#pragma unroll
  for (int k = 0; REPLICAS && k < RMAX; k++)
    slot = id == h.hg[k] ? (REPLICAS_EARLY ? (int)(h.ha >> (8 * k) & 255u) : NEXP + 1 + k) : slot;
  return slot;
}

// What this rank's slots compute in a call with replicas.
struct Moves {
  unsigned lent;   // as Sched::lent
  unsigned alias;  // idle own slots that compute a replica row
  unsigned ha;     // byte k: the alias slot of replica row NEXP + k, NEXP if the row is idle
  int hg;          // lane k < RMAX: the id replica row NEXP + k computes, NO_ID if idle
};

__device__ __forceinline__ int alias_row(unsigned ha, int e) {
  int row = e;
#pragma unroll
  for (int k = 0; k < RMAX; k++)
    row = (int)(ha >> (8 * k) & 255u) == e ? NEXP + k : row;
  return row;
}

// A call's routed experts, as replica_moves needs them: accumulated rank by rank.
struct Routed {
  unsigned long long counts;  // byte r: experts rank r computes
  unsigned own;               // this rank's routed experts
  unsigned entry;             // those of the owner of the lane's table entry
};

// Adds rank r's routed experts; rank: this rank, ent: the lane's table entry.
__device__ __forceinline__ void add_rank(Routed& routed, int r, unsigned experts, int rank, int ent) {
  routed.counts |= (unsigned long long)__popc(experts) << (8 * r);
  routed.own = r == rank ? experts : routed.own;
  routed.entry = r == (ent & 255) / NEXP ? experts : routed.entry;
}

// Replicas: a rank's bank can hold copies of other ranks' experts, listed for all ranks in table p.rep (count, then
// id | host rank << 8 | bank row << 16, most popular first). Per call, one pass in that order: a routed entry moves
// to its host if the host then computes fewer experts than the owner did. Every rank reads the same ids and table,
// so all agree on who computes each route. Run by all lanes of a warp; ent: the lane's table entry.
__device__ __forceinline__ Moves replica_moves(const Routed& routed, int nent, int ent, int rank, int lane) {
  Moves mv{0u, 0u, NEXP * 0x01010101u, NO_ID};
  unsigned long long counts = routed.counts;
  unsigned todo = __ballot_sync(FULL, lane < nent && (routed.entry >> ((ent & 255) % NEXP) & 1u));
  while (todo) {
    const int en = __shfl_sync(FULL, ent, __ffs(todo) - 1);
    todo &= todo - 1;
    const int eg = en & 255, host = en >> 8 & 255, owner = eg / NEXP;
    if ((int)(counts >> (8 * host) & 255) + 1 < (int)(counts >> (8 * owner) & 255)) {
      counts += (1ull << (8 * host)) - (1ull << (8 * owner));
      if (owner == rank) mv.lent |= 1u << (eg % NEXP);
      if (host == rank) {
        // an idle slot always exists: the host computes fewer than NEXP experts
        const int k = (en >> 16) - NEXP, a = __ffs((~routed.own | mv.lent) & ~mv.alias) - 1;
        mv.alias |= 1u << a;
        mv.ha = (mv.ha & ~(255u << (8 * k))) | (unsigned)a << (8 * k);
        mv.hg = lane == k ? eg : mv.hg;
      }
    }
  }
  return mv;
}

// Adds id to a thread's routed experts per rank, two ranks per word.
__device__ __forceinline__ void see_id(unsigned long long (&seen)[MAXRANKS / 2], int id, bool valid) {
#pragma unroll
  for (int q = 0; q < MAXRANKS / 2; q++)
    seen[q] |= valid && (unsigned)id / (2 * NEXP) == (unsigned)q ? 1ull << ((unsigned)id % (2 * NEXP)) : 0ull;
}

// The routed experts of a call whose ids one warp holds, 32 per element of ids (a lane's ids below nids count).
template <int N>
__device__ __forceinline__ Routed routed_experts(const int (&ids)[N], int nids, int rank, int ent, int lane) {
  Routed routed{};
#pragma unroll
  for (int r = 0; r < MAXRANKS; r++) {
    unsigned m = 0;
#pragma unroll
    for (int j = 0; j < N; j++)
      m |= (32 * j + lane < nids && (unsigned)ids[j] / NEXP == (unsigned)r) ? 1u << ((unsigned)ids[j] % NEXP) : 0u;
    add_rank(routed, r, __reduce_or_sync(FULL, m), rank, ent);
  }
  return routed;
}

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
#ifdef W16_STRICT_STAGING
// b77 w16 variant: what the W13 epilogue really stages, wmt(nv) * 8 features x nv tokens x 2 B (32 KB at 16 m-tiles x
// 128 tokens); the assert above only covers 16 x 64 and 8 x 128.
static_assert(!HAS_W_PATH || NPART * NCW * 32 * 16 >= wmt(WMAXN) * 16 * WMAXN, "W13 staging tile (w16 strict)");
#endif
static_assert(NSLOT >= 2, "the first two A units are requested into slots 0 and 1 at kernel start");

struct Params {
  const __nv_bfloat16* x;
  uint8_t* xp;  // packed token tiles of the W passes (W13 B operand), written at kernel start
  uint8_t* ip;  // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues
  const int* ids;
  const float* topw;
  const int* row_token;   // route-row build: the token of each row of this launch
  const int* token_rows;  // route-row build: [tokens][TOPK] the rows of a token's local routes in its launch, then -1
  const int* launch_tokens;  // route-row build: first token of each launch, num_tokens past the last token
  const int* launch_counts;  // route-row build: [launches][NEXP] rows of each local expert
  int launch;                // route-row build: this launch's index
  int M, local_start;
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const int* rep;  // [1 + 8 * RMAX] replica table (replica_moves), count 0 without replicas
  const float* postw;
  __nv_bfloat16* inter;  // two copies (by call parity) of [SCRATCH_PAIRS + 1][HD]
  __nv_bfloat16* zbuf;   // two copies, as inter
  __nv_bfloat16* out;
  int* ctrl;
  uint8_t* prevr;  // per copy: the local expert of every (token, slot) of the last call that used it
};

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
// This CTA's work in phase ph: W units i = r G + (r even ? b : G - 1 - b) (snake over CTAs, counted in build_order),
// then a contiguous range of A units sized so every CTA's cost is about equal; the W cost per CTA comes from a
// difference array (per snake row, each W expert's units cover one range of CTAs). Published through S.rready[ph].
__device__ __forceinline__ void cta_range_body(Sched& S, int ph, int lane) {
  // compact code (no unrolled loops, two divisions): it runs cold at kernel start, ahead of the first weights
  const int G = gridDim.x, b = blockIdx.x;
  const int nA = S.nA[ph] - S.dp[ph], n_wexp = S.n_wexp;
  const int* wb = S.wb[ph];
#pragma unroll 1
  for (int i = lane; i <= G; i += 32)
    S.cdiff[i] = 0;
  __syncwarp();
  int tw = 0;
  if (lane < n_wexp) {  // one W expert per lane (n_wexp <= NEXP = 32)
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
  const int Atot = acost(nA);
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
  // A-only phase 0 (no expert with WMIN+ tokens): this CTA's first A unit is known now (the two-group split below);
  // start its weights before the rest of the schedule (cold code) is built.
  if (!__any_sync(FULL, n >= WMIN) && !S.early) {  // (it may have been requested at kernel start)
    __syncwarp();
    if (lane == 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int NMm = NMT1;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
      const bool two = n_a >= 2 && P < nA;
      const int cP = acost(P), cA = acost(nA);
      const int a0 = two ? aunit(b * cP / G) : aunit(b * cA / G);
      const int a1 = two ? aunit((b + 1) * cP / G) : aunit((b + 1) * cA / G);
      if (a1 > a0) {
#ifdef MPASS
        const int e = S.vord[a0 / NMm], mt = a0 % NMm;
#else
        const int e = S.order[a0 / NMm], mt = a0 % NMm;  // (S.n_wexp is not set yet: no W experts on this path)
#endif
        if (!dry) {
          mbar_expect_tx(bars_s, ASTG);
          tma_load_ef(ring_s, p.w1 + ((size_t)bank_row(S, e) * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#ifdef EARLYARR
          mbar_arrive(bars_s);  // the loader's arrival too: its first iteration runs cold, behind the in-flight weights
#endif
          S.early = 1;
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
  // A-only builds: no expert reaches WMIN, so no W classification and no W layout
  S.wp[lane] = 0;
  S.wnv[lane] = 0;
  S.wc[lane] = 0;
  S.wqoff[lane] = 0;
  S.xpre[lane] = 0;
  S.wb[0][lane] = 0;
  S.wb[1][lane] = 0;
  const int n_wexp = 0;
  if (lane == 31) {
    S.xpre[NEXP] = 0;
    S.wb[0][NEXP] = 0;
    S.wb[1][NEXP] = 0;
    S.nW[0] = 0;
    S.nW[1] = 0;
    S.nA[0] = n_a * NMT1;
    S.nA[1] = n_a * NMT2;
    S.n_active = n_active;
    S.n_wexp = 0;
    S.w13_ack = 0;
  }
#else
  const int ne = lane < n_active ? S.cnt[S.order[lane]] : 0;
  const bool isw = ne >= WMIN;
  const int n_wexp = __popc(__ballot_sync(FULL, isw));  // a prefix of the order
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
    S.nA[0] = (n_active - n_wexp) * NMT1;
    S.nA[1] = (n_active - n_wexp) * NMT2;
    S.n_active = n_active;
    S.n_wexp = n_wexp;
    S.w13_ack = 0;
  }
#endif
  __syncwarp();
  if (lane < 2) {  // per phase: W rows of this CTA; with no W units the A range is a plain contiguous split
    const int ph = lane, G = gridDim.x, b = blockIdx.x;
    const int nW = S.nW[ph], nAll = S.nA[ph];  // totals (written by lane 31 before the syncwarp)
    // Dynamic pool: none once a phase's W units cover the grid (measured on H200); else DQ_PER_CTA per CTA, which
    // absorbs the W cost model's imbalance, or DQ1_PER_CTA in phase 1 without W units (mostly expert switches).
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
      const int P = (n_a - n_wexp + 1) / 2 * NMT;  // the first half of the A experts (they are A experts here)
      if (n_a - n_wexp >= 2 && P < nA) {
        // two expert groups, each split over all CTAs, the first group's share first: phase 1 starts on experts
        // whose W13 units were all done by mid phase 0 instead of waiting at the phase boundary
        const int cP = acost(P), cA = acost(nA);
        S.a0[ph] = aunit(b * cP / G);
        S.a1[ph] = aunit((b + 1) * cP / G);
        S.a2[ph] = aunit(cP + b * (cA - cP) / G);
        S.a3[ph] = aunit(cP + (b + 1) * (cA - cP) / G);
      } else {
        const int cA = acost(nA);
        S.a0[ph] = aunit(b * cA / G);
        S.a1[ph] = aunit((b + 1) * cA / G);
      }
      S.rready[ph] = 1;
    } else {
      S.rready[ph] = 0;
    }
  }
}

// Consumer warps 1-7: per-expert pair lists in token order (deterministic, identical in every CTA), built while warp 0
// builds the schedule; offsets come straight from the counts.
__device__ void build_pairs7(Sched& S, const Params& p, int warp, int lane) {
  const int npairs = p.M * ROW_SLOTS, wi = warp - 1;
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

// Item k of phase ph of this CTA: its A units (a contiguous range), then its W units (snake rows). A-first keeps W2
// units last, so their W13 units finish meanwhile, and gives the token packing time to finish.
__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {
  const int G = gridDim.x, b = blockIdx.x;
  d.stage = 0;
  d.boff = 0;
  const int n1 = S.a1[ph] - S.a0[ph], na = n1 + S.a3[ph] - S.a2[ph];  // callers went through n_items (range ready)
  if (HAS_W_PATH && k >= na) {
    const int kw = k - na;
    const int i = kw * G + (SNAKE_FLIP(kw, ph) ? G - 1 - b : b);
    const int* wb = S.wb[ph];
    const int o = wfind(wb, S.n_wexp, i);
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
    const int j = k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
    const int NMT = ph == 0 ? NMT1 : NMT2;
    const int oa = j >> (ph == 0 ? 9 : 8);  // j / NMT as a shift: NMT1 = 2^9, NMT2 = 2^8 (static_assert above)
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
  const int oa = j >> (ph == 0 ? 9 : 8);  // j / NMT as a shift: NMT1 = 2^9, NMT2 = 2^8 (static_assert above)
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
    const uint8_t* base = ph == 0 ? p.w1 + ((size_t)bank_row(S, d.e) * NMT1 + d.mt) * ASTG
                                  : p.w2 + ((size_t)bank_row(S, d.e) * NMT2 + d.mt) * ASTG;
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
      // At most DEPTHF A stages in flight (issued, not landed): the SM's other fetches (B rows, counters, code) queue
      // behind in-flight weight bytes; DEPTHF x 36 KB must still cover the DRAM latency.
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
        const bool wide = wmt(d.nv) == WMT_WIDE;  // b77 w16: the 8 m-tile box only for 8 m-tile units (none here)
        mbar_expect_tx(full, wmt(d.nv) * GRAN);  // the token tile: the loader warp's own arrival and bytes
        // the unit's m-tiles x granule st: one box of the [m-tile row][granule][1152 B] view of the expert bank
        const CUtensorMap* tm = ph == 0 ? (wide ? tm1w : tm1) : (wide ? tm2w : tm2);
        tma_load3_ef(dst, tm, 0, st, bank_row(S, d.e) * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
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

__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// Loader warp (lane 0): the token tile of every W stage, one TMA from the packed tiles (xp: written by every CTA
// at kernel start; ip: written by the W13 epilogues), into the stage's slot after its weights, on the same barrier.
__device__ void loader(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  bool xready = false;
  int xready_blk = -1;  // route-row launches: packing blocks known complete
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
            const int pair = list_pair(S, S.off[d.e] + d.col0 + r);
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
      if (ROUTE_ROWS && w13) {
        // the packing block that holds this pass's last item (prepack_x_blocks)
        int o = 0;
        while (S.order[o] != d.e)
          o++;
        const int last = S.xpre[o] + 64 * (d.col0 + d.ncols) - 1;
        const int blk = last / ((int)gridDim.x * 32) / pack_rounds_per_block(S.xpre[S.n_wexp]);
        if (blk > xready_blk) {
          int ns = 64;
          while (ld_acquire(p.ctrl + S.cbase + C_XBLK + blk) < (int)gridDim.x) {
            __nanosleep(ns);
            ns = min(ns * 2, 512);
          }
          fence_proxy_async_global();
          xready_blk = blk;
        }
      } else if (!w13 || !xready) {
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

// One item of the W13 token-tile packing (xp, by the helper warps of all CTAs): (token, 64-K chunk), 128 B of x
// -> 8 rows of 16 B (k-steps 4 jj + s, halves h) of stage tile j / 2.
__device__ __forceinline__ void pack_item(const Params& p, const Sched& S, int i) {
  {
    const int o = wfind(S.xpre, S.n_wexp, i);
    const int r = i - S.xpre[o];
    const int t = r >> 6, j = r & 63;
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o], NV = S.wnv[o];
    // the pass holding route t: passes end at (ps + 1) cnt / P, rounded down
    const int ps = ((t + 1) * P + cnt - 1) / cnt - 1;
    const int nn = t - ps * cnt / P;
    const int pair = list_pair(S, S.off[e] + t);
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

__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.n_wexp];
  const int nw = gridDim.x;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
    const int i = base + lane;
    if (i >= total) continue;
    pack_item(p, S, i);
  }
}

// Route-row launches: the same items in rounds, each CTA releasing a block once its rounds of the block are packed.
__device__ void prepack_x_blocks(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.n_wexp], nw = gridDim.x, per_block = pack_rounds_per_block(total);
  const int rounds = (total + nw * 32 - 1) / (nw * 32);
#pragma unroll 1
  for (int k = 0; k < rounds; k++) {
    const int i = (k * nw + (int)blockIdx.x) * 32 + lane;
    if (i < total) pack_item(p, S, i);
    if ((k + 1) % per_block == 0 || k + 1 == rounds) {
      __syncwarp();
      if (lane == 0)
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XBLK + k / per_block)
                     : "memory");
    }
  }
}

// Helper warp: lane e polls expert e's completion counters (hints) and raises the CTA's ready flags.
__device__ void helper(const Params& p, Sched& S, int lane) {
  if (HAS_W_PATH && S.n_wexp > 0) {  // pack this CTA's share of the W13 token tiles off the consumers' path
    asm volatile("bar.sync 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the consumers' pair lists are built
    if (ROUTE_ROWS) {
      prepack_x_blocks(p, S, lane);
    } else {
      prepack_x(p, S, lane);
      __syncwarp();
      if (lane == 0)
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
    }
  }
  const bool active = S.cnt[lane] > 0;
  const int t1 = NMT1 * S.nche[lane];
  bool done1 = !active;
  // Sentinel restore, off the critical path: record this call's routing for the next call, and reset to 0xFFFF the rows
  // the previous call wrote in the other copy (the next call's). A route-row launch's rows are its first S.off[NEXP].
  const int npairs = ROUTE_ROWS ? S.off[NEXP] : p.M * ROW_SLOTS, c = S.cpar, c2 = c ^ 1;
  // record: local expert, + 64 for a W expert (its W13 output goes to packed tiles: only its z rows are written)
  for (int i = blockIdx.x * 32 + lane; i < npairs; i += gridDim.x * 32) {
    int e = ROUTE_ROWS ? __ldg(p.ids + i) - p.local_start : (int)S.eid[i];
    if ((unsigned)e > (unsigned)NEXP) e = NEXP;
    p.prevr[c * SCRATCH_PAIRS + i] = (uint8_t)(e < NEXP && S.cnt[e] >= WMIN ? e + 64 : e);
  }
  if (blockIdx.x == 0 && lane == 0) p.ctrl[C_PREVN + c] = npairs;
  const int np2 = ld_relaxed(p.ctrl + C_PREVN + c2);
  int pc = blockIdx.x;           // next candidate pair of the previous call (this CTA's share)
  unsigned todo = 0, wmask = 0;  // local pairs found in the current batch of 32 candidates (W experts)
  // (no startup burst to stay clear of in a launch without a local route)
  const unsigned long long t_clear = gtime() + (__ballot_sync(FULL, active) != 0 ? CLR_DELAY_NS : 0);
  bool clr_done = np2 <= (int)blockIdx.x;
  // Phase handoff: once the W13 count of the first expert of each phase-1 A range completes, pull its inter rows into
  // L1 (cp.async.ca to a scratch target), so the consumers' first W2 B load does not queue behind in-flight weights.
  int te0 = -1, te1 = -1;
  if (S.nW[1] == 0 && ld_acquire_cta_c(&S.rready[1])) {
    if (S.a1[1] > S.a0[1]) te0 = AORD(S, S.a0[1] / NMT2);
    if (S.a3[1] > S.a2[1]) te1 = AORD(S, S.a2[1] / NMT2);
  }
  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds about 3 rows next to the weight ring)
    for (int t = 0; t < nc; t++) {
      const char* row = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)list_pair(S, base + t) * HD);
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
        const int v = q < np2 ? p.prevr[c2 * SCRATCH_PAIRS + q] : NEXP;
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
  const int pair = valid ? list_pair(S, S.off[d.e] + d.col0 + g) : 0;
  if (d.kind == 1) {
    const __nv_bfloat16* src = p.x + (size_t)pair_token(p.row_token, pair) * HD + kbase;
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
  } else {
    const __nv_bfloat16* src = p.inter + S.coff + (size_t)pair * HD + kbase;
    // No W13 count poll: the rows' sentinels tell complete rows from unwritten ones, and at the hand-off a poll
    // would put one more round trip behind the in-flight weights.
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
__device__ __forceinline__ void
stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2], float (&acc)[4]) {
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
  const int pa = ca < d.ncols ? list_pair(S, base + min(ca, d.ncols - 1)) : SCRATCH_PAIRS;
  const int pb = cb < d.ncols ? list_pair(S, base + min(cb, d.ncols - 1)) : SCRATCH_PAIRS;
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

// W epilogues as rolled loops (two accumulator quads per iteration, then the register array shifts down by 8 with
// static indices): unrolled, each token variant's epilogue is ~9 KB of code, fetched cold behind in-flight weights.
// W13: a W unit's 16 m-tiles are 128 inter features, one W2 token-tile stage (NV x 256 B), built in shared memory in
// that layout and copied out with coalesced 16-byte stores.
template <int NV>
__device__ __forceinline__ void
epilogue_w13c(const Sched& S, const Desc& d, float (&acc)[NV / 2], int mtl, unsigned char* T, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = S.gs1[d.e];
  // feature within the W2 stage (mtl: m-tile within the 16 of that stage). A wide unit is the stage's first or second
  // 8 m-tiles = its first or second four k-steps, and T holds just that half.
  const int k = 8 * mtl + g;
  const int ks = (4 * (k >> 6) + (k >> 2 & 3)) & (wmt(NV) == WMT_WIDE ? 3 : 7);  // b77 w16: half stage only if 8 m-tiles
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
        const size_t row = (size_t)(col < d.ncols ? list_pair(S, base + min(col, d.ncols - 1)) : SCRATCH_PAIRS) * HD;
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
// 8 wg + 4 + wi (rows 16 wi of its warpgroup's two m64 tiles) for every token of the pass; a stage waits for all
// its wgmma groups before it releases its slot.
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
    // Two stages per loop iteration: one loop-top yield / branch per two stages
    // b77 w16x (c): one stage per iteration for the 80..128-token passes with W16_WUR1
    constexpr int WUR = (NV > 64 && W16_WUR1) ? 1 : 2;
    // b77 w16x (b): per-jj loads of the code words and the scale word for the 80..128-token passes
    constexpr bool JJL = NV > 64 && W16_JJLOAD;
#pragma unroll WUR
    for (int st = 0; st < NST; st++) {
      // ring index arithmetic on non-negative values (NSLOT a power of two): masks instead of signed div / mod
      // b77 w16: NSLOT 3 is not a power of two (static_assert WSLOTU dropped); unsigned % is the same mask at 4
      const int n = n0 + st, slot = (int)((unsigned)n % NSLOT);
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
      const uint64_t d0 = bdesc(ring_s + slot * SLOT + wst(NV));
      const unsigned char* ga = ring + slot * SLOT + m0 * GRAN;
      const unsigned char* gb = ring + slot * SLOT + m1 * GRAN;
      uint32_t sa = 0, sb = 0;
      uint4 qa[2], qb[2];
      if constexpr (!JJL) {
        sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
        sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
          qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
        }
      }
      if constexpr (NV == 16) {
        // 16 tokens: mma.sync (m16n8k16, two n-tiles) instead of RS wgmma, whose ~20 issue cycles per instruction do
        // not overlap the decode. B by ldmatrix from the K-major token tile: per k-step two 8-token groups 256 B apart,
        // K halves 128 B apart, matrices (group, half) = (0,0) (0,1) (1,0) (1,1).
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
      } else {
#ifndef W16_GS_WIDE
#define W16_GS_WIDE 2
#endif
        // b77 w16: GS of the 80..128-token passes from -DW16_GS_WIDE (default 2, as for 48 / 64)
        constexpr int GS = NV > 64 ? W16_GS_WIDE : NV >= 48 ? 2 : 4;  // k-steps per commit group: register budget with two m-tiles
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          if constexpr (JJL) {
            sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
            sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
            qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
            qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
          }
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
  }
  {
#if W16_DESC_SMEM
    // b77 w16x (e): the descriptor comes back from shared memory (the stage loop's asm volatile memory clobbers
    // force the load), so the caller's Desc need not stay in registers across the loop
    const Desc d = S.wdesc[warp];
#endif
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
}

#if W16_NOINLINE
// b77 w16x (d): the 80..128-token W unit as a called function, so the caller's persistent state is saved around
// the call (once per unit) instead of inside the stage loop
template <int NV>
__device__ __noinline__ void run_w_ni(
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
  run_w<NV>(p, S, d, ring, ring_s, bars_s, n0, warp, lane, part, na);
}
#define RUN_W_WIDE run_w_ni
#else
#define RUN_W_WIDE run_w
#endif

// Wide W unit: 8 m-tiles, full K in 32 stages; warp w takes m-tile w for all 65-128 tokens of the pass. The k order and
// arithmetic per (row, token) match run_w, so a route gets the same bits whichever of the two runs its expert.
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
    // k-steps per commit group (measured on H100: 4 is no faster). The stage drains before its slot is released;
    // releasing it after the next stage's first group measured slower.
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
  // arrival (a relaxed arrival by lane 0 alone does not order the other lanes' stores)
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
#if W16_BQ_INIT
      uint4 bq[8][2] = {};  // b77 w16x (e): no undefined B fragments
#else
      uint4 bq[8][2];
#endif
      int key_prev = -1, tok_prev = -2;
      for (;;) {
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
        if (key != key_prev) {
          // W13 B fragments are the x rows of the unit's tokens: an expert with the same token columns (every expert
          // at bs 1) reuses them as they are; W2 rows (inter) belong to the (token, expert) pair and always reload
          const int tok = d.kind == 1 && (lane >> 2) < d.ncols
                              ? pair_token(p.row_token, list_pair(S, S.off[d.e] + d.col0 + (lane >> 2)))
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
        if (d.kind == 0 || d.kind > 2) break;
      }
      if (d.kind == 0) break;
    }
    // a W unit (32 stages)
#ifndef A_PATH_ONLY
#if W16_DESC_SMEM
    // b77 w16x (e): park the unit's descriptor; it is read back after the unit (here and in run_w's epilogue)
    if (lane == 0) S.wdesc[warp] = d;
    __syncwarp();
#endif
    // The A-only builds compile out every W variant: a smaller kernel starts faster (its code is fetched cold).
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
      // b77 w16: 80..128-token passes through run_w (two m-tiles per warp, 16 m-tile units)
      case 80:
        RUN_W_WIDE<80>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 96:
        RUN_W_WIDE<96>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      case 112:
        RUN_W_WIDE<112>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
      default:
        RUN_W_WIDE<128>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;
    }
#endif
    n += WSTAGES;
#if W16_DESC_SMEM && !defined(A_PATH_ONLY)
    d = S.wdesc[warp];  // b77 w16x (e)
#endif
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
  // n = -2, -1: dry passes through this loop body (an A unit of each kind with no columns: scratch-row stores, no
  // count, no barriers) fetch the epilogue's cold code while the warp waits for its first unit anyway.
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

// This thread's slice of the z row of a token's route r. row is lane r's row of the token (route rows, see
// stage_token), or the token's first row (token builds: its slots' rows are consecutive).
__device__ __forceinline__ const uint4* route_z(const __nv_bfloat16* zbase, int row, int r) {
  const int z_row = ROUTE_ROWS ? __shfl_sync(FULL, row, r) : row + r;
  return reinterpret_cast<const uint4*>(zbase + (size_t)z_row * HD);
}

// Requests this thread's slice of each local route's z of token t into stage ([route][2][32 lanes]; the caller commits)
// and returns the local routes' mask. Route rows: row = row_entry, lane r's row of route r (-1 past the local routes),
// and topw = this lane's routing weight. Token builds: row = the token's first row.
__device__ __forceinline__ unsigned stage_token(
    const Params& p,
    const Sched& S,
    const __nv_bfloat16* zbase,
    int t,
    int row_entry,
    int lane,
    uint4* stage,
    int& row,
    float& topw) {
  unsigned okm;
  if (ROUTE_ROWS) {
    row = row_entry;
    okm = __ballot_sync(FULL, row >= 0);
    topw = row >= 0 ? __ldg(p.topw + row) : 0.f;
  } else {
    row = t * ROW_SLOTS;
    const int e = lane < ROW_SLOTS ? (int)S.eid[row + lane] : NEXP;
    okm = __ballot_sync(FULL, e < NEXP);
  }
  // every route's z slice in flight at once (one round trip), straight into shared memory
#pragma unroll 1
  for (unsigned m = okm; m; m &= m - 1) {
    const int r = __ffs(m) - 1;
    const uint4* z = route_z(zbase, row, r);
    cp_async16(smem_u32(stage + r * 64 + lane), z);
    cp_async16(smem_u32(stage + r * 64 + 32 + lane), z + 1);
  }
  return okm;
}

// Any 0xFFFF halfword in a lane's 32 B of z (has_sent4 of both halves, as one OR of per-word flags): a halfword h is
// 0xFFFF iff ~h is 0, and (x - 0x00010001) & ~x & 0x80008000 is nonzero iff some halfword of x is 0 (x = ~w).
__device__ __forceinline__ uint32_t sent_bits(uint32_t w) {
  return (~w - 0x00010001u) & w & 0x80008000u;
}
__device__ __forceinline__ bool has_sent8(const uint4& a, const uint4& b) {
  return ((sent_bits(a.x) | sent_bits(a.y) | sent_bits(a.z) | sent_bits(a.w)) |
          (sent_bits(b.x) | sent_bits(b.y) | sent_bits(b.z) | sent_bits(b.w))) != 0u;
}

// Lane r's entry of token t's row list (route rows).
__device__ __forceinline__ int token_row(const Params& p, int t, int lane) {
  return lane < TOPK ? __ldg(p.token_rows + (t * TOPK + lane)) : -1;
}

// out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid; consumer warp w takes
// features [512 w, 512 w + 512), 16 per lane. Compact (rolled slot loops, z staged in the idle weight ring): it runs
// once per launch, from code that may have left L2. Route-row launches give a CTA tens of tokens, so the next token's
// z and routing weights (second staging buffer) and the row list after it are requested before this token's wait.
__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int FPW = HD / NCW;              // features per warp
  constexpr int STAGE_U4 = NCW * TOPK * 64;  // uint4 of one staging buffer: [warp][route][2][32 lanes]
  static_assert(NSLOT * SLOT >= 2 * STAGE_U4 * 16, "two staging buffers in the ring");
  const int f = warp * FPW + lane * 16;
  // this lane's 16 post-norm weights, in registers for the whole combine: per-route shared-memory reads would be
  // 16-way bank conflicted (lane stride 64 B)
  float pw[16];
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float4 v = *reinterpret_cast<const float4*>(S.postw + f + q);
    pw[q] = v.x;
    pw[q + 1] = v.y;
    pw[q + 2] = v.z;
    pw[q + 3] = v.w;
  }
  const __nv_bfloat16* zbase = p.zbuf + S.coff + f;  // read once: S.coff would be reloaded after every cp.async
  uint4* stages = reinterpret_cast<uint4*>(ring) + (size_t)warp * TOPK * 64;
  // this launch's tokens: [tok0, tok0 + ntok) of the output
  const int tok0 = ROUTE_ROWS ? __ldg(p.launch_tokens + p.launch) : 0;
  const int ntok = ROUTE_ROWS ? __ldg(p.launch_tokens + p.launch + 1) - tok0 : p.M;
  // the ring is shared: no warp stages z into it before every consumer warp of the CTA is done with its last unit
  if ((int)blockIdx.x < ntok) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int row0 = 0, row0_next = 0, token_row_next = -1;
  unsigned okm = 0, okm_next = 0;
  float topw = 0.f, topw_next = 0.f;
  if (ROUTE_ROWS && (int)blockIdx.x < ntok) {
    const int t = tok0 + blockIdx.x;
    okm = stage_token(p, S, zbase, t, token_row(p, t, lane), lane, stages, row0, topw);
    asm volatile("cp.async.commit_group;" ::: "memory");
    if ((int)(blockIdx.x + gridDim.x) < ntok) token_row_next = token_row(p, t + gridDim.x, lane);
  }
  int it = 0;
  for (int j = blockIdx.x; j < ntok; j += gridDim.x, it++) {
    const int t = tok0 + j;
    uint4* stage = stages + (ROUTE_ROWS ? (it & 1) * STAGE_U4 : 0);
    if (ROUTE_ROWS) {
      okm_next = 0;
      if (j + (int)gridDim.x < ntok)
        okm_next = stage_token(
            p, S, zbase, t + gridDim.x, token_row_next, lane, stages + ((it + 1) & 1) * STAGE_U4, row0_next, topw_next);
      if (j + 2 * (int)gridDim.x < ntok) token_row_next = token_row(p, t + 2 * gridDim.x, lane);
      // all but the group just committed: this token's rows
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
    } else {
      okm = stage_token(p, S, zbase, t, 0, lane, stage, row0, topw);
      asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    }
    float* cred = S.cred[it & 1][warp];
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      uint4 z0 = stage[r * 64 + lane], z1 = stage[r * 64 + 32 + lane];
      for (int ns = 32; __any_sync(FULL, has_sent8(z0, z1)); ns = min(ns * 2, 128)) {  // not written yet
        const uint4* zb = route_z(zbase, row0, r);  // (retry path only: off the common path)
        __nanosleep(ns);
        z0 = __ldcg(zb);
        z1 = __ldcg(zb + 1);
        stage[r * 64 + lane] = z0;
        stage[r * 64 + 32 + lane] = z1;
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
      if (!ROUTE_ROWS) topw = it < 8 ? S.ctopw[it * ROW_SLOTS + lane] : __ldg(p.topw + row0 + lane);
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
      const uint4 z[2] = {stage[r * 64 + lane], stage[r * 64 + 32 + lane]};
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
  // phase 0's cost-balanced A range of a CTA with W units is built here, not on the reducer warp, whose cold code
  // would hold back the first weights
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
        tma_load_ef(ring_s, p.w1 + ((size_t)bank_row(S, d.e) * NMT1 + d.mt) * ASTG, ASTG, bars_s, l2_evict_first());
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
          tma_load_ef(
              ring_s + SLOT,
              p.w1 + ((size_t)bank_row(S, d1.e) * NMT1 + d1.mt) * ASTG,
              ASTG,
              bars_s + 8,
              l2_evict_first());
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
  // A launch past the call's last token has no rows either: it leaves before taking part in the call protocol, so
  // the generation counter does not count it.
  if (ROUTE_ROWS && __ldg(p.launch_tokens + p.launch) == __ldg(p.launch_tokens + p.launch + 1)) return;
  // routing ids first: their DRAM round trip overlaps the barrier set-up
  const int npairs = p.M * ROW_SLOTS;
  // Route rows come counted and grouped by expert: no ids to read, no lists to build.
  const int nlist = ROUTE_ROWS ? 0 : npairs;
  // control counters: two sets alternating by call (generation = exits so far / CTAs); the previous call (stream
  // order: complete) used the other set, which this call clears for the next one -- no fence or last-CTA clean-up
  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
  constexpr int NIDV = 4;
  int idv[NIDV];
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    idv[u] = i < nlist ? __ldg(p.ids + i) : 0;
  }
#ifdef A_PATH_ONLY
  // warp 0 takes every routing id of the call, 32 per element
  constexpr int NIDW = MAX_CALL_TOKENS * ROW_SLOTS / 32;
  int idw[NIDW];
  idw[0] = idv[0];
#pragma unroll
  for (int j = 1; j < NIDW; j++)
    idw[j] = (warp == 0 && 32 * j + lane < npairs) ? __ldg(p.ids + 32 * j + lane) : 0;
#endif
  // the replica table, read by warp 0: its count and, per lane, an entry
  const bool reps = REPLICAS && warp == 0;
  int rep_n = reps ? __ldg(p.rep) : 0, rep_e = reps ? __ldg(p.rep + 1 + lane) : 0;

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
  if (tid < NEXP) S.cnt[tid] = ROUTE_ROWS ? __ldg(p.launch_counts + p.launch * NEXP + tid) : 0;
  if (tid == 0) {
    S.early = 0;
    S.early2 = 0;
    S.stag2 = 0;
  }
  Moves mv{0u, 0u, NEXP * 0x01010101u, NO_ID};
#ifdef A_PATH_ONLY
  if (REPLICAS && warp == 0) {
    Routed routed{};
    if (rep_n > 0) routed = routed_experts(idw, npairs, p.local_start / NEXP, rep_e, lane);
    mv = replica_moves(routed, rep_n, rep_e, p.local_start / NEXP, lane);
  }
#else
  if (REPLICAS && warp == 0) {
    // the ids this rank's replica rows hold, for the fill below; the moves follow once all ids are read
    const bool here = lane < rep_n && (rep_e >> 8 & 255) == p.local_start / NEXP;
#pragma unroll
    for (int k = 0; k < RMAX; k++) {
      const int id = __reduce_max_sync(FULL, here && (rep_e >> 16) == NEXP + k ? rep_e & 255 : -1);
      if (lane == k) S.hg[k] = id < 0 ? NO_ID : id;
    }
    if (lane < MAXRANKS) S.tm[lane] = 0u;
    S.rep[lane] = rep_e;
    if (lane == 0) S.nrep = rep_n;
  }
#endif
#if defined(A_PATH_ONLY) && !defined(MPASS)
  // <= 8-token build: request this CTA's first two phase-0 A units as soon as the routing ids land (idw), before the
  // counts, the barrier and build_order's cold code; build_order and warp0_schedule then skip them (S.early, S.early2).
  if (p.M <= 8 && warp == 0) {
    // build_order's order is ascending index for up to 8 tokens: the mask of all ids is enough
    const int le = idw[0] - p.local_start, le2 = idw[1] - p.local_start;
    const unsigned lm = (__reduce_or_sync(
                             FULL,
                             ((lane < npairs && (unsigned)le < (unsigned)NEXP) ? 1u << le : 0u) |
                                 ((32 + lane < npairs && (unsigned)le2 < (unsigned)NEXP) ? 1u << le2 : 0u)) &
                         ~mv.lent) |
                        mv.alias;
    const int n_a = __popc(lm);
    if (lane == 0 && n_a > 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
      const bool two = n_a >= 2 && P < nA;
      const int cP = acost(P), cA = acost(nA);
      const int a0 = two ? aunit(b * cP / G) : aunit(b * cA / G);
      const int a1 = two ? aunit((b + 1) * cP / G) : aunit((b + 1) * cA / G);
      if (a1 > a0) {
        const int e = (int)__fns(lm, 0, a0 / NMT1 + 1), mt = a0 % NMT1;
        mbar_expect_tx(bars_s, ASTG);
        tma_load_ef(ring_s, p.w1 + ((size_t)alias_row(mv.ha, e) * NMT1 + mt) * ASTG, ASTG, bars_s, l2_evict_first());
#ifdef EARLYARR
        mbar_arrive(bars_s);
#endif
        S.early = 1;
        if (a1 > a0 + 1) {  // phase 0's second item: the next A unit of the same range (A-only build: no W units)
          const int u1 = a0 + 1, e1 = (int)__fns(lm, 0, u1 / NMT1 + 1), mt1 = u1 % NMT1;
          S.stag2_e = alias_row(mv.ha, e1);
          S.stag2_mt = mt1;
          S.stag2_t = gtime();
          S.stag2 = 1;
          S.early2 = 1;
        }
      }
    }
  }
#endif
#ifdef A_PATH_ONLY
  if (REPLICAS && warp == 0) {  // (after the first weights are requested: the other warps read these past the barrier)
    S.amap[lane] = (unsigned char)alias_row(mv.ha, lane);
    if (lane < RMAX) {
      S.hg[lane] = mv.hg;
      S.ha[lane] = (unsigned char)(mv.ha >> (8 * lane) & 255u);
    }
    if (lane == 0) S.lent = mv.lent;
  }
#endif
  __syncthreads();
  Hosted hosted{};
  if (REPLICAS) {
#pragma unroll
    for (int k = 0; k < RMAX; k++) {
      hosted.hg[k] = S.hg[k];
      hosted.ha |= REPLICAS_EARLY ? (unsigned)S.ha[k] << (8 * k) : 0u;
    }
    hosted.lent = REPLICAS_EARLY ? S.lent : 0u;
    if (!REPLICAS_EARLY) rep_n = S.nrep;
  }
  // Wide build with replicas: this thread's routed experts per rank, two ranks per word.
  unsigned long long seen[MAXRANKS / 2] = {};
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    if (i < nlist) S.eid[i] = (unsigned char)local_slot(hosted, idv[u], p.local_start);
    if (!REPLICAS_EARLY && rep_n > 0) see_id(seen, idv[u], i < nlist);
  }
#ifndef A_PATH_ONLY  // the A-only builds take at most 256 routing ids: the loads above cover them
  // the rest in groups of 8 loads in flight (one load per iteration is a serial L2 round trip each)
  constexpr int NIDG = 8;
#pragma unroll 1
  for (int i0 = tid + NIDV * NTHREADS; i0 < nlist; i0 += NIDG * NTHREADS) {
    int idg[NIDG];
#pragma unroll
    for (int u = 0; u < NIDG; u++) {
      const int i = i0 + u * NTHREADS;
      idg[u] = i < nlist ? __ldg(p.ids + i) : 0;
    }
#pragma unroll
    for (int u = 0; u < NIDG; u++) {
      const int i = i0 + u * NTHREADS;
      if (i < nlist) S.eid[i] = (unsigned char)local_slot(hosted, idg[u], p.local_start);
      if (rep_n > 0) see_id(seen, idg[u], i < nlist);
    }
  }
  if (rep_n > 0) {
#pragma unroll
    for (int r = 0; r < MAXRANKS; r++) {
      const unsigned m = __reduce_or_sync(FULL, (unsigned)(seen[r / 2] >> (32 * (r % 2))));
      if (lane == 0 && m) atomicOr(&S.tm[r], m);
    }
  }
#else
  static_assert(MAX_CALL_TOKENS * ROW_SLOTS <= NIDV * NTHREADS, "routing ids of the A-only builds");
#endif
  if (tid == 0) {
    S.cpar = (int)(gen / gridDim.x & 1u);
    S.cbase = CSET0 + CSET * S.cpar;
    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;
  if (REPLICAS && !REPLICAS_EARLY) {
    // the moves, in every warp alike; warp 0 publishes the bank rows
    Routed routed{};
    if (rep_n > 0) {
      rep_e = S.rep[lane];
#pragma unroll
      for (int r = 0; r < MAXRANKS; r++)
        add_rank(routed, r, S.tm[r], p.local_start / NEXP, rep_e);
    }
    mv = replica_moves(routed, rep_n, rep_e, p.local_start / NEXP, lane);
    if (warp == 0) S.amap[lane] = (unsigned char)alias_row(mv.ha, lane);
  }
#pragma unroll 1
  for (int b = warp * 32; b < nlist; b += NTHREADS) {
    const int i = b + lane;
    int e = i < nlist ? S.eid[i] : NEXP;
    if (REPLICAS && !REPLICAS_EARLY && rep_n > 0) {
      // the fill's slots with the moves applied: a lent slot's routes leave, a replica row's take its alias slot
      const int moved = e < NEXP   ? ((mv.lent >> e & 1u) ? NEXP : e)
                        : e > NEXP ? (int)(mv.ha >> (8 * (e - NEXP - 1)) & 255u)
                                   : NEXP;
      if (moved != e) S.eid[i] = (unsigned char)moved;
      e = moved;
    }
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  if (warp != 0) {
    // While warp 0 builds the schedule: epilogue / combine constants to shared memory (cp.async by warps 1-7), and this
    // CTA's share of the hidden states to L2, so the packing and the A units' reads do not queue behind the weights.
    if (warp < NCW) {
      for (int i = tid - 32; i < HD / 4; i += NCW * 32 - 32)
        cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
      if (tid - 32 < NEXP) {
        cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + bank_row(S, tid - 32));
        cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + bank_row(S, tid - 32));
      }
      // the combine's routing weights of this CTA's first 8 tokens (t = b, b + G, ...), async as well
      for (int i = tid - 32; !ROUTE_ROWS && i < 8 * ROW_SLOTS; i += NCW * 32 - 32) {
        const int t = blockIdx.x + (i / ROW_SLOTS) * gridDim.x;
        if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * ROW_SLOTS + i % ROW_SLOTS);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // (route-row launches skip it: their tokens' rows can exceed L2, and each row is read where it is used)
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
    if (!ROUTE_ROWS && warp < NCW) {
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
    if (S.n_wexp > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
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

}  // namespace sglang
