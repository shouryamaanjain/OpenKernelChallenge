"""Lean routed-expert kernel for T <= 8 tokens (decode 1 / verify 1 in the layer): moe8.

Work unit = (local expert e, 64-wide quad q of the intermediate dimension) = W13 m-tiles [8q, 8q + 8) (16 rows each:
8 gate + 8 up, the moe session's packing) + the W2 quad slice q (all 4096 output rows x the 64 inter features). A 2-CTA
cluster takes a contiguous range of units; per unit rank r computes W13 m-tiles 8q + 4r .. 8q + 4r + 3 (32 inter
features), swaps them with its partner through distributed shared memory (st.async on an mbarrier), then multiplies
W2 rows [2048 r, 2048 r + 2048) of the slice by all 64 features and adds its partial sums into z (fp32, zero at rest)
with red.global. No grid-wide dependency: the W2 work of a unit needs only the cluster's own W13 results. A small
combine kernel then applies the post-expert norm per route and the routing weights (and re-zeroes z).

Weights: w1 = the moe session's [32][512][36 KB] m-tiles; w2q = their W2 m-tiles re-cut per quad: [32][64][256][576 B]
(512 B of codes = granule half jj of the m-tile, + 64 B of E5M3 scales [lane][rows g, g + 8]).
"""

MOE8_SRC = r"""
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
// consumer warps (8 or 16), the producer (TMA), the reducer (m-tile sums over the consumers' K pieces, SwiGLU, swap)
constexpr int NCW = M8_NCW, W_PROD = NCW, W_RED = NCW + 1, NTHREADS = (NCW + 2) * 32;
constexpr int GPW = 32 / NCW, JPW = 2 * GPW, KPW = 4096 / NCW;   // W13: granules / 64-K groups / K per warp and m-tile
constexpr int RPW = 64 / NCW, NBAT = RPW / 4;                     // W2: records per warp and stage, batches of 4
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
#ifndef M8_NPK
#define M8_NPK 2
#endif
constexpr int NPK = M8_NPK;                               // partial-sum buffers (unit k uses k % NPK)
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;        // [NPK][4 m-tiles][NCW][32 lanes] float4
constexpr int INTER_OFF = PART_OFF + NPK * 4 * NCW * 32 * 16;  // [NXB][MAXT cols][64 features] bf16
// barriers: full[NSLOT], empty[NSLOT], xch[NXB], fre[NXB], pkb[NPK] (partials stored), pkf[NPK] (partials read),
// ifr[NXB] (our consumers are done with inter buffer j)
constexpr int BAR_OFF = INTER_OFF + NXB * MAXT * 64 * 2;
#ifdef M8_PROG   // the reducer sums each m-tile as soon as its stage is done (per-m-tile pkb barriers)
constexpr int NPKB = 4;
#else
constexpr int NPKB = 1;
#endif
constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 2;
#ifdef M8_NOFUSED
constexpr int XS_BYTES = 0;                               // fused mode compiled out (shared memory for 16 warps)
#else
constexpr int XS_BYTES = HD * 2;                          // fused mode: the normalized activation row (bf16)
#endif
constexpr int XCH = 2 * NSLOT, FRE = XCH + NXB, PKB = FRE + NXB, PKF = PKB + NPK * NPKB, IFR = PKF + NPK;   // barrier indices
constexpr int RDN = IFR + NXB;   // pmode: every consumer warp's router partials are out
constexpr int ESB = RDN + 1;     // pmode: this CTA's escape list landed (partials area + ESO)
constexpr int XS_OFF = (BAR_OFF + NBARS * 8 + 15) / 16 * 16;
constexpr int ZST_LD = 68;                                // staging column stride (floats): conflict-free stores
constexpr int ZST_OFF = XS_OFF + XS_BYTES;                // [NCW][MAXT cols][ZST_LD] fp32: W2 partials -> v4 reductions
constexpr int TAB_OFF = ZST_OFF + NCW * MAXT * ZST_LD * 4;
struct Tab {
  int E;
  int U;                    // units: 64 quads x chunks, summed over the active experts
  int ul[MAXU];             // this CTA's units in order: e | q << 8 | chunk << 16 | (last chunk) << 24
  int gids[MAXT * TOPK];    // fused / pmode: the tokens' experts (global ids) and routing weights
  float gwt[MAXT * TOPK];
  float ssp[NCW];           // fused mode: partial sums of squares of the pooler row
  int ex[NEXP];
  int ntok[NEXP];
  int fill[NEXP];           // hybrid mode: table fill positions
  int ubase[NEXP];          // per expert: its first unit (global unit order) ...
  int unch[NEXP];           // ... and its chunks (0: not active): decodes a dynamically claimed unit
  int ns;                   // this cluster's static units (S.ul[0 .. ns)); later entries are claimed (dynamic tail)
  unsigned pgen[2];         // pmode: router / pooler barrier generations at entry
  int erng[4];              // pmode: this CTA's escape ranges (router tiles, pooler tiles)
  short es[40], ee[40];     // pmode: each tile's escapes in the shared-memory list [es, ee)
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
  // pmode (T = 1): the pooler + router GEMV runs in this kernel first (12-bit tiles, router row blocks first)
  int pmode;
  int pnearly;               // MoE stages issued before the consumers' token-row loads (they queue behind TMA bytes)
  const uint8_t* pwt;        // pr_c tiles [36 row blocks x 128 k-chunks][CT_GSTRIDE]: pooler rows 0..4095, router hi / lo
  const int* pesc_off;       // [4609] escapes per tile (prefix)
  const int4* pesc;          // escapes: row, k, w bits, stand-in bits
  const __nv_bfloat16* ph;   // h [T, 8192]: the pooler's input
  float* ppbuf;              // [2][T * 4096] pooler output accumulators, zero at rest (parity = call generation & 1)
  float* lgbuf;              // [2][T * 256] logits accumulators (hi + lo rows), zero at rest
  unsigned* pbar;            // [5]: router counter / generation, pooler counter / generation, sum-of-squares count
  float* psum;               // [2][MAXT] per-token sums of p^2 (parity as the accumulators)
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
__device__ __forceinline__ void mbar_arrive_rel(uint32_t bar) {   // release: this CTA's prior writes visible to the waiter
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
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
#define M8TR(slot) do { if ((threadIdx.x & 31) == 0) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)
#ifndef M8_TRK
#define M8_TRK 3
#endif
#ifndef M8_TRW
#define M8_TRW 0
#endif
#define M8F(kk, slot) do { if ((kk) == M8_TRK && threadIdx.x == 32 * M8_TRW) g_m8tr[blockIdx.x * 64 + 32 + (slot)] = (unsigned long long)clock64(); } while (0)
#else
#define M8T(slot) do {} while (0)
#define M8TR(slot) do {} while (0)
#define M8F(kk, slot) do {} while (0)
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
// pmode: wgemmc's 12-bit tiles (layout: see _ct_compress in the layer)
constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;
constexpr int PKC = 128, PRB = 32, PRR = 4;   // k-chunks per row (8192 / 64); pooler / router row blocks
constexpr int PTS = 3;                        // pooler-phase stage: 3 tiles' 12288 data bytes (= STAGE exactly)
constexpr int PHB = 4096;                     // per slot in the partials area: 3 x 16 B tile headers, then h chunks (1 KB each)
static_assert(PTS * CT_DATA == STAGE, "pooler-phase stage");
__device__ __forceinline__ uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
// warp w's 16 rows of a 12-bit tile -> the mma A fragments of its 4 k-steps (bf16, exact except the escapes' stand-ins)
__device__ __forceinline__ void ct_decode(const unsigned char* tile, uint32_t base, int w, int lane, uint32_t (&A)[4][4]) {
  const uint4 c0 = *(const uint4*)(tile + (w * 3 + 0) * 512 + lane * 16);
  const uint4 c1 = *(const uint4*)(tile + (w * 3 + 1) * 512 + lane * 16);
  const uint4 cw = *(const uint4*)(tile + (w * 3 + 2) * 512 + lane * 16);
  const uint32_t b4 = base * 0x01010101u;
  const uint32_t lw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  const uint32_t cs[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t C = cs[s];
    const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
    const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
    A[s][0] = prmt32(lw[2 * s], h0, 0x5140); A[s][1] = prmt32(lw[2 * s], h0, 0x7362);
    A[s][2] = prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = prmt32(lw[2 * s + 1], h1, 0x7362);
  }
}
constexpr int ESO = 16384, EMAX = 1024, GSO = 32768;   // (+ gain [4096] fp32 at GSO)      // pmode escape list in the partials area: up to 1024 x 16 B
__device__ __forceinline__ unsigned ld_rlx_u32(const unsigned* a) {
  unsigned v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ unsigned ld_acq_u32(const unsigned* a) {
  unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v;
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
// W2 batch (4 records x 8 token columns) -> the warp's staging buffer [token col][ZST_LD] (rows contiguous per column)
__device__ __forceinline__ void stage_z(float* zst, const float (&acc)[4][4], int g, int c, int nt) {
#ifdef M8_NT1   // one token (T = 1, or a chunk's last token): only column 0 (the lanes with c = 0)
  if (nt == 1) {
    if (c == 0) {
#pragma unroll
      for (int ii = 0; ii < 4; ii++) { zst[16 * ii + g] = acc[ii][0]; zst[16 * ii + g + 8] = acc[ii][2]; }
    }
    return;
  }
#endif
#pragma unroll
  for (int ii = 0; ii < 4; ii++) {
    zst[(2 * c) * ZST_LD + 16 * ii + g] = acc[ii][0];
    zst[(2 * c + 1) * ZST_LD + 16 * ii + g] = acc[ii][1];
    zst[(2 * c) * ZST_LD + 16 * ii + g + 8] = acc[ii][2];
    zst[(2 * c + 1) * ZST_LD + 16 * ii + g + 8] = acc[ii][3];
  }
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
  M8T(0);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the unpooler GEMV may launch (it waits)
  if (tid == 0) {
    for (int i = 0; i < NSLOT; i++) { mbar_init(bars_s + i * 8, 1); mbar_init(bars_s + (NSLOT + i) * 8, NCW); }
    for (int i = 0; i < NXB; i++) {
      mbar_init(bars_s + (XCH + i) * 8, 1); mbar_init(bars_s + (FRE + i) * 8, 1); mbar_init(bars_s + (IFR + i) * 8, NCW);
    }
    for (int i = 0; i < NPK * NPKB; i++) mbar_init(bars_s + (PKB + i) * 8, NCW);
    for (int i = 0; i < NPK; i++) mbar_init(bars_s + (PKF + i) * 8, 1);
    mbar_init(bars_s + RDN * 8, NCW);
    mbar_init(bars_s + ESB * 8, 2);   // the producer's expect_tx arrive + the reducer's (per-tile ranges)
    if (p.pmode) {   // generations at entry (stable until this call's barriers complete) and our escape ranges
      const int G0 = (int)gridDim.x, b0 = (int)blockIdx.x;
      S.pgen[0] = ld_rlx_u32(p.pbar + 1);
      S.pgen[1] = ld_rlx_u32(p.pbar + 3);
      S.erng[0] = p.pesc_off[PRB * PKC + PRR * PKC * b0 / G0];
      S.erng[1] = p.pesc_off[PRB * PKC + PRR * PKC * (b0 + 1) / G0];
      S.erng[2] = p.pesc_off[PRB * PKC * b0 / G0];
      S.erng[3] = p.pesc_off[PRB * PKC * (b0 + 1) / G0];
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == 0)
    for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;
  // inputs / weights that no predecessor writes: before the PDL wait
  const int ls = *p.ls_ptr;
  const float g1pre = warp == 0 ? __ldg(p.gs1 + lane) : 0.f, g2pre = warp == 0 ? __ldg(p.gs2 + lane) : 0.f;
  // ---- pmode: this CTA's pooler tiles (router row blocks first), call parity, the first stages before the PDL wait
  const int pm = p.pmode;
  const int G_ = (int)gridDim.x, b_ = (int)blockIdx.x;
  const int pr0 = PRR * PKC * b_ / G_, pr1 = PRR * PKC * (b_ + 1) / G_;   // router tiles [pr0, pr1) of 512
  const int pp0 = PRB * PKC * b_ / G_, pp1 = PRB * PKC * (b_ + 1) / G_;   // pooler tiles [pp0, pp1) of 4096
  const int nr = pm ? pr1 - pr0 : 0, ntl = pm ? nr + (pp1 - pp0) : 0, npst = (ntl + PTS - 1) / PTS;
  const int npre = npst < NSLOT ? npst : NSLOT;
  auto pm_tile = [&](int ti) -> int { return ti < nr ? PRB * PKC + pr0 + ti : pp0 + (ti - nr); };
  unsigned gR0 = 0, gB0 = 0;
  const float* ppa = p.pp;
  float* ppw = nullptr;
  float* lga = nullptr;
  uint64_t polf = 0, polk = 0;
  auto pm_issue_w = [&](int i) {   // stage i's tiles (data + header); the expected bytes include the h chunks (after the wait)
    const int slot = i % NSLOT;
    const uint32_t fb = bars_s + slot * 8;
    const int nv = min(PTS, ntl - PTS * i);
    mbar_expect_tx(fb, nv * (CT_DATA + 16 + p.T * 128));
    for (int hh = 0; hh < nv; hh++) {
      const uint8_t* src = p.pwt + (size_t)pm_tile(PTS * i + hh) * CT_GSTRIDE;
      tma_load_ef(ring_s + slot * STAGE + hh * CT_DATA, src, CT_DATA, fb, polf);
      tma_load_ef(smem_u32(smem + PART_OFF + slot * PHB + hh * 16), src + CT_DATA, 16, fb, polf);
    }
  };
  int nesc = 0;   // pmode: escapes in the shared-memory list (router tiles' first)
  float rb_pre[8], gs1_pre = 0.f, gs2_pre = 0.f;   // pmode reducer: router bias and global scales (static)
  int eo_r = 0, eo_p0 = 0, eo_p1 = 0;   // pmode reducer: esc_off at its tiles' boundaries (lane-indexed)
  if (pm && warp == W_RED) {   // before the TMA burst (loads queue behind in-flight TMA bytes)
    if (lane <= nr) eo_r = p.pesc_off[PRB * PKC + pr0 + lane];
    const int np_ = ntl - nr;
    if (lane <= np_) eo_p0 = p.pesc_off[pp0 + lane];
    if (lane + 32 <= np_) eo_p1 = p.pesc_off[pp0 + lane + 32];
  }
  if (pm) {
    __syncthreads();   // barrier inits, generations and escape ranges
    gR0 = S.pgen[0];
    gB0 = S.pgen[1];
    ppw = p.ppbuf + (size_t)(gB0 & 1) * (MAXT * 4096);
    ppa = ppw;
    lga = p.lgbuf + (size_t)(gB0 & 1) * (MAXT * 256);
    {
      const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
      const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr);
      nesc = cr + cp;
      if (warp == W_PROD && lane == 0) {
        polf = l2_evict_first();
        polk = l2_evict_normal();
        const uint32_t eb = bars_s + ESB * 8;
        mbar_expect_tx(eb, nesc * 16 + HD * 4);
        tma_load_ef(smem_u32(smem + PART_OFF + GSO), p.gain, HD * 4, eb, polk);
        if (cr) tma_load_ef(smem_u32(smem + PART_OFF + ESO), p.pesc + S.erng[0], cr * 16, eb, polk);
        if (cp) tma_load_ef(smem_u32(smem + PART_OFF + ESO + cr * 16), p.pesc + S.erng[2], cp * 16, eb, polk);
        for (int i = 0; i < npre; i++) pm_issue_w(i);
      }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // (inits visible cluster-wide; waits are later)
    if (warp == W_RED) {   // per-tile ranges of the escape list, then the static loads
      const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
      const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr), np_ = ntl - nr;
      const int r0v = S.erng[0], p0v = S.erng[2];
      for (int it = 0; it < 2; it++) {   // (uniform trip count: the shuffles need every lane)
        const int ti = lane + 32 * it;
        const int rA = __shfl_sync(0xffffffffu, eo_r, min(ti, 31)), rB = __shfl_sync(0xffffffffu, eo_r, min(ti + 1, 31));
        const int j = max(ti - nr, 0);
        const int pA0 = __shfl_sync(0xffffffffu, eo_p0, j & 31), pA1 = __shfl_sync(0xffffffffu, eo_p1, j & 31);
        const int pB0 = __shfl_sync(0xffffffffu, eo_p0, (j + 1) & 31), pB1 = __shfl_sync(0xffffffffu, eo_p1, (j + 1) & 31);
        const int va = j < 32 ? pA0 : pA1, vb = j + 1 < 32 ? pB0 : pB1;
        int a, b;
        if (ti < nr) { a = min(rA - r0v, cr); b = min(rB - r0v, cr); }
        else { a = cr + min(va - p0v, cp); b = cr + min(vb - p0v, cp); }
        if (ti < ntl) { S.es[ti] = (short)a; S.ee[ti] = (short)b; }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bars_s + ESB * 8);
#pragma unroll
      for (int k = 0; k < 8; k++) rb_pre[k] = __ldg(p.rbias + k * 32 + lane);
      gs1_pre = __ldg(p.gs1 + lane);
      gs2_pre = __ldg(p.gs2 + lane);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel
  M8T(1);
  const bool fused = p.pp != nullptr || pm;
  uint4 bq[JPW][2];   // consumers: B of the W13 m-tiles (this warp's K piece of the unit's token rows, token column g)
#ifdef M8_EARLYBQ
  // T = 1 (not fused / hybrid): every unit's B is token 0's row: the consumers load it now, while warp 0 builds the
  // tables. Off: the cluster arrive's release then waits for these loads (first TMA ~0.5 us later at d1)
  const bool early_bq = p.T == 1 && !fused && p.amax == 0;
  if (early_bq && warp < NCW) {
    const __nv_bfloat16* src = p.x + warp * KPW + 16 * (lane & 3);
#pragma unroll
    for (int jj = 0; jj < JPW; jj++)
#pragma unroll
      for (int hh = 0; hh < 2; hh++)
        asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
                     "@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
                     : "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)
                     : "l"(src + jj * 64 + 8 * hh), "r"((unsigned)(lane < 4)));   // token column g = lane / 4 = 0
  }
#else
  const bool early_bq = false;
#endif
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + XS_OFF);
  if (!pm) {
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
  } else {
    // ================= pmode: the pooler GEMV phase (no CTA-wide sync from here on) =================
    if (warp == W_PROD) {
      if (lane == 0) {
        for (int i = 0; i < npst; i++) {   // i < npre: weight tiles issued before the PDL wait
          const int slot = i % NSLOT;
          const uint32_t fb = bars_s + slot * 8;
          if (i >= npre) {
            mbar_wait(bars_s + (NSLOT + slot) * 8, ((i / NSLOT) & 1) ^ 1);
            pm_issue_w(i);
          }
          for (int hh = 0; hh < PTS; hh++) {   // the tiles' h chunks (token rows t < T, 64 k each)
            const int ti = PTS * i + hh;
            if (ti < ntl) {
              const int kc = pm_tile(ti) & (PKC - 1);
              for (int t = 0; t < p.T; t++)
                tma_load_ef(smem_u32(smem + PART_OFF + slot * PHB + 64 + hh * 1024 + t * 128), p.ph + (size_t)t * 8192 + kc * 64, 128, fb, polk);
            }
          }
        }
      }
      M8T(43);
      __syncwarp();
      asm volatile("bar.sync 9, 64;" ::: "memory");   // the reducer's routing tables
      M8T(44);
    } else if (warp < NCW) {
      const int g = lane >> 2, c = lane & 3, grp = warp >> 3, wr = warp & 7;
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      int crb = -1;
      auto flush = [&]() {   // this warp's 16 rows x T columns of row block crb -> the accumulators
        if (crb < 0) return;
        const int row = crb * 128 + 16 * wr + g;
        float* dst = crb < PRB ? ppw : lga;
        const int ld = crb < PRB ? 4096 : 256, r_ = crb < PRB ? row : ((row - PRB * 128) & 255);
        if (2 * c < p.T) {
          atomicAdd(dst + (size_t)(2 * c) * ld + r_, acc[0]);
          atomicAdd(dst + (size_t)(2 * c) * ld + r_ + 8, acc[2]);
        }
        if (2 * c + 1 < p.T) {
          atomicAdd(dst + (size_t)(2 * c + 1) * ld + r_, acc[1]);
          atomicAdd(dst + (size_t)(2 * c + 1) * ld + r_ + 8, acc[3]);
        }
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        crb = -1;
      };
      // tiles of a stage: group 0 (warps 0..7) takes tiles 0 and 2, group 1 (warps 8..15) tile 1
      auto tgrp = [&](int ti) -> int { return (ti % PTS) == 1 ? 1 : 0; };
      int lastr = -1;   // this group's last router tile
      for (int ti = nr - 1; ti >= 0 && ti >= nr - PTS; ti--)
        if (tgrp(ti) == grp) { lastr = ti; break; }
      if (lastr < 0) {   // no router tile for this warp group
        __syncwarp();
        if (lane == 0) mbar_arrive(bars_s + RDN * 8);
      }
      const int4* esl = reinterpret_cast<const int4*>(smem + PART_OFF + ESO);
      mbar_wait(bars_s + ESB * 8, 0);
      for (int i = 0; i < npst; i++) {
        const int slot = i % NSLOT;
        mbar_wait(bars_s + slot * 8, (i / NSLOT) & 1);
        if (i == 0) M8T(40);
        if (i == npst - 1) M8T(42);
#pragma unroll 1
        for (int hh = grp; hh < PTS; hh += 2) {
          const int ti = PTS * i + hh;
          if (ti >= ntl) break;
          const int rb = pm_tile(ti) >> 7;
          if (rb != crb) { flush(); crb = rb; }
          const unsigned char* hb = smem + PART_OFF + slot * PHB;
          uint32_t A[4][4];
          ct_decode(ring + slot * STAGE + hh * CT_DATA, *reinterpret_cast<const uint32_t*>(hb + hh * 16), wr, lane, A);
          const __nv_bfloat16* hs = reinterpret_cast<const __nv_bfloat16*>(hb + 64 + hh * 1024) + (g < p.T ? g : 0) * 64 + 2 * c;
#pragma unroll
          for (int s4_ = 0; s4_ < 4; s4_++) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(hs + 16 * s4_);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(hs + 16 * s4_ + 8);
            mma16816(acc, A[s4_][0], A[s4_][1], A[s4_][2], A[s4_][3], b0, b1);
          }
#ifndef M8_NOESC
          {   // this tile's escapes in this warp's 16 rows: out[t][row] += (w - stand-in) h[t][k] (h from the stage)
            const int kc_ = pm_tile(ti) & (PKC - 1), r16 = rb * 128 + 16 * wr;
            for (int e = S.es[ti] + lane; e < S.ee[ti]; e += 32) {
              const int4 r = esl[e];
              if ((r.x >> 7) == rb && (r.y >> 6) == kc_ && (unsigned)(r.x - r16) < 16u) {
                const float dv = __int_as_float(r.z) - __int_as_float(r.w);
                float* o = r.x < PRB * 128 ? ppw : lga;
                const int ld = r.x < PRB * 128 ? 4096 : 256, r2 = r.x < PRB * 128 ? r.x : ((r.x - PRB * 128) & 255);
                const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(hb + 64 + hh * 1024) + (r.y & 63);
                for (int t = 0; t < p.T; t++) atomicAdd(o + (size_t)t * ld + r2, dv * __bfloat162float(hk[t * 64]));
              }
            }
          }
#endif
          if (ti == lastr) {   // this group's last router tile: its logits partials, then the reducer
            M8T(41);
            flush();
            __threadfence();
            __syncwarp();
            if (lane == 0) mbar_arrive(bars_s + RDN * 8);
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
      }
      flush();
      __threadfence();
      // grid barrier: every CTA's pooler partials and escapes are in (the reducer joins bar 8 after its tables)
      asm volatile("bar.sync 8, %0;" ::"n"(NCW * 32 + 32) : "memory");
      M8T(56);
      if (tid == 0) {
        if (atomicAdd(p.pbar + 2, 1u) == (unsigned)G_ - 1) {
          atomicExch(p.pbar + 2, 0u); atomicExch(p.pbar + 4, 0u); __threadfence(); atomicAdd(p.pbar + 3, 1u);
        }
        else { while (ld_acq_u32(p.pbar + 3) == gB0) {} }
      }
      asm volatile("bar.sync 10, %0;" ::"n"(NCW * 32) : "memory");
      M8T(57);
    } else {   // reducer warp: router counter, routing, tables (the escapes are the consumers')
      const float gs1v = gs1_pre, gs2v = gs2_pre;
      mbar_wait(bars_s + RDN * 8, 0);   // our consumer warps' router partials (and their tiles' escapes) are out, fenced
      M8TR(50);
      if (lane == 0 && atomicAdd(p.pbar, 1u) == (unsigned)G_ - 1) { atomicExch(p.pbar, 0u); __threadfence(); atomicAdd(p.pbar + 1, 1u); }
      if (lane == 0) { while (ld_acq_u32(p.pbar + 1) == gR0) {} }
      __syncwarp();
      M8TR(58);
#pragma unroll 1
      for (int tt = 0; tt < p.T; tt++) {   // every token's routing from the complete logits (moeprep's warp code)
      float bi[8], sc[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        bi[k] = rb_pre[k];
        sc[k] = __fdividef(1.f, 1.f + __expf(-__ldcg(lga + tt * 256 + k * 32 + lane) * 0.1767766952966369f));
      }
      M8TR(38);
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
        S.gids[tt * TOPK + lane] = eg;
        S.gwt[tt * TOPK + lane] = wv;
        if (blockIdx.x == 0) { p.ids_out[tt * TOPK + lane] = eg; p.wts_out[tt * TOPK + lane] = wv; }
      }
      }
      __syncwarp();   // S.gids before the table build
      M8TR(39);
      {
    const int npairs = p.T * TOPK;
    int v0 = lane < npairs ? S.gids[lane] - ls : -1;
    int v1 = lane + 32 < npairs ? S.gids[lane + 32] - ls : -1;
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
    S.gs1[lane] = gs1v;
    S.gs2[lane] = gs2v;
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
      }
      __syncwarp();
      M8TR(47);
      asm volatile("bar.arrive 9, 64;" ::: "memory");   // tables -> the producer
      {   // escapes beyond the shared-memory list (none at the scored sizes): from global
        const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
        const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr);
        auto esc_g = [&](int e0, int e1) {
          for (int e = e0 + lane; e < e1; e += 32) {
            const int4 r = p.pesc[e];
            const float dv = __int_as_float(r.z) - __int_as_float(r.w);
            float* o = r.x < PRB * 128 ? ppw : lga;
            const int ld = r.x < PRB * 128 ? 4096 : 256, r2 = r.x < PRB * 128 ? r.x : ((r.x - PRB * 128) & 255);
            for (int t = 0; t < p.T; t++) atomicAdd(o + (size_t)t * ld + r2, dv * __bfloat162float(p.ph[(size_t)t * 8192 + r.y]));
          }
        };
        esc_g(S.erng[0] + cr, S.erng[1]);   // (router-tile overflow would be late for the routing: EMAX >> any CTA's count)
        esc_g(S.erng[2] + cp, S.erng[3]);
      }
      {   // zero the other parity's accumulators (this CTA's share): the next call's
        float* zp = p.ppbuf + (size_t)((gB0 & 1) ^ 1) * (MAXT * 4096);
        float* zl = p.lgbuf + (size_t)((gB0 & 1) ^ 1) * (MAXT * 256);
        for (int i = b_ * 32 + lane; i < MAXT * 4096; i += G_ * 32) zp[i] = 0.f;
        for (int i = b_ * 32 + lane; i < MAXT * 256; i += G_ * 32) zl[i] = 0.f;
        if (b_ == 0 && lane < MAXT) p.psum[((gB0 & 1) ^ 1) * MAXT + lane] = 0.f;
      }
      __threadfence();
      asm volatile("bar.arrive 8, %0;" ::"n"(NCW * 32 + 32) : "memory");   // escapes + tables -> the consumers
    }
  }
  if (!pm) __syncthreads();
  M8T(2);
  const int U = S.U, E = S.E, Dg = dyn_groups(E, U, ncl, p.dynpct), Gs = 64 * E - Dg, ns = S.ns;
  // barrier inits visible cluster-wide before any remote access (fence.mbarrier_init above): everyone arrives now;
  // consumers wait before their first swap, the producer (no remote accesses) at the end. Only the dynamic tail
  // needs a release here (the partner's claims write into our unit list after its wait); a release arrive waits for
  // every outstanding memory operation of the thread (~0.5-0.8 us at d1)
  if (!pm) {   // (pmode: arrived at entry)
#ifndef M8_RELARR
  if (Dg == 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  else
#endif
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  }
  M8T(53);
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
    if (!pm) asm volatile("bar.sync 6, %0;" ::"n"((NCW + 1) * 32) : "memory");
    else if (lane != 0) asm volatile("barrier.sync 11, %0;" ::"n"((NCW + 1) * 32) : "memory");
    M8T(54);
    if (lane == 0) {   // stage order: W13 (k), then W2 (k - 1): one unit of lag hides the swap
#ifdef M8_POLFIRST
      const uint64_t pol_first = l2_evict_first(), pol_keep = pol_first;
#else
      const uint64_t pol_first = l2_evict_first(), pol_keep = l2_evict_normal();
      M8T(55);
#endif
      uint64_t pol = pol_first;
      int n = pm ? npst : 0;
      bool synced = !pm;
      auto issue = [&](const uint8_t* src) {
        if (!synced && n - npst >= p.pnearly) {   // pmode: the consumers' token-row loads go out before more weight bytes
          asm volatile("barrier.sync 11, %0;" ::"n"((NCW + 1) * 32) : "memory");
          synced = true;
          M8T(46);
        }
        if (pm && n == npst) M8T(45);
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
        if (n == 0) M8T(49);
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
      if (!synced) asm volatile("barrier.sync 11, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    __syncwarp();
    if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else if (warp < NCW) {
    const int g = lane >> 2, c = lane & 3;
    int n = pm ? npst : 0;
    bool gsm = false;   // pmode: the first token-row load takes the gain from shared memory
    // B of the W13 m-tiles for unit ui: this warp's K piece of the chunk's token rows (token column g); global loads
    // are issued in place (asm volatile) so the next unit's rows load during this unit's reduce / W2 phase
    auto load_bq = [&](int ui) {
      const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
      const bool valid = idx < S.ntok[e];
      if (fused) {   // bf16(p * gain) straight from the pooler output (lanes of token column 0)
        const float* pr = ppa + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
        const float* gr = (gsm ? reinterpret_cast<const float*>(smem + PART_OFF + GSO) : p.gain) + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++) {
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            uint32_t w4[4] = {0u, 0u, 0u, 0u};
            if (valid) {
              const float4 a = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh));
              const float4 b = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh + 4));
              const float4 ga = gsm ? *reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh) : __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh));
              const float4 gb = gsm ? *reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4) : __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4));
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
      if (pm) { mbar_wait(bars_s + ESB * 8, 0); gsm = true; }
      if (u_first != UL_END && !early_bq) load_bq(u_first);
      gsm = false;   // later loads: the partials area is in use; gain from global (L2)
    }
    if (!pm) asm volatile("bar.arrive 6, %0;" ::"n"((NCW + 1) * 32) : "memory");   // first loads issued: the producer may start
    else asm volatile("bar.arrive 11, %0;" ::"n"((NCW + 1) * 32) : "memory");
    if (pm) {
      if (warp < p.T) {   // token warp: sum p^2 over this CTA's 1/G of the features -> psum, then count
        const int f0 = 4096 * b_ / G_, f1 = 4096 * (b_ + 1) / G_;
        float ss = 0.f;
        for (int f = f0 + lane; f < f1; f += 32) { const float v = __ldcg(ppa + (size_t)warp * 4096 + f); ss += v * v; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
        if (lane == 0) { atomicAdd(p.psum + (gB0 & 1) * MAXT + warp, ss); __threadfence(); atomicAdd(p.pbar + 4, 1u); }
      }
    }
    M8T(51);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    M8T(52);
    auto ztargets = [&](int u2, float* (&zt)[MAXT / 2]) -> int {   // W2 reduction targets of unit u2; returns its tokens
      const int e2 = u2 & 255, ch2 = (u2 >> 16) & 255, nt2 = min(MAXT, S.ntok[e2] - MAXT * ch2);
#ifdef M8_BULKRED   // lane t < nt: token t's z row (one bulk reduction per token and batch)
      zt[0] = p.z + (size_t)S.route[e2][MAXT * ch2 + (lane < nt2 ? lane : 0)] * HD;
#else
#pragma unroll
      for (int i = 0; i < MAXT / 2; i++) {   // token col (lane + 32 i) >> 4, rows 4 x ((lane + 32 i) & 15)
        const int t = (lane + 32 * i) >> 4;
        zt[i] = p.z + (size_t)S.route[e2][MAXT * ch2 + (t < nt2 ? t : 0)] * HD + 4 * ((lane + 32 * i) & 15);
      }
#endif
      return nt2;
    };
    for (int k = 0;; k++) {
      const int ui = getu(k);
      const bool has = ui != UL_END;
      float* zt[MAXT / 2];
#ifdef M8_HOIST
      const int nt = k >= 1 ? ztargets(getu(k - 1), zt) : 0;   // before W13(k): the shared loads overlap its stages
#endif
      if (has) {   // ---- W13 of unit k: 4 m-tiles -> this warp's partial sums (the reducer warp sums, SwiGLUs, swaps)
#ifdef M8_NOPF
        if (k > 0 && p.T > 1 && (getu(k - 1) & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(ui);
#endif
        const int kb = k % NPK;
        float4* pk = part + kb * (4 * NCW * 32);
#pragma unroll 1
        for (int i = 0; i < 4; i++, n++) {
          const int slot = n % NSLOT;
          M8F(k, 2 * i);
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          M8F(k, 2 * i + 1);
          if (k == 0 && i == 0) M8T(48);
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
          stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
          // before our first store into buffer kb: the reducer has read unit k - NPK's partials from it
          if (i == 0 && k >= NPK) mbar_wait(bars_s + (PKF + kb) * 8, ((k / NPK) - 1) & 1);
          pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
          // slot free only after the store of the MMA results: an arrive right after the last shared loads can
          // complete before their data has been read (the next TMA, an L2 hit, then overwrote it: chunked experts
          // without the old per-unit barrier failed ~1 in 3 runs)
          __syncwarp();
          if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
#ifdef M8_PROG
          if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb * NPKB + i) * 8);   // m-tile i's partial is stored
#endif
        }
#ifndef M8_PROG
        __syncwarp();
        if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb) * 8);   // this warp's partials of unit k are stored
#endif
        M8F(k, 8);
        M8T(3 + 2 * k);
#ifndef M8_NOPF
        // the next unit's token rows, if its (expert, chunk) differs (T = 1: never). Only after the partial stores
        // above: this warp's MMAs have certainly read bq (loads issued while they were in flight corrupted it)
        {
          const int un = getu(k + 1);
#ifdef M8_DBGBAR
          asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
#endif
          if (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(un);
        }
#endif
      }
      if (k >= 1) {   // ---- W2 of unit k - 1: rows [2048 rank, +2048) of its quad slice x all 64 features
        const int kk = k - 1;
#ifndef M8_HOIST
        const int nt = ztargets(getu(kk), zt);   // this chunk's tokens
#endif
        const int j = kk % NXB;
        M8F(kk + 1, 13);
        // both halves of the unit's features: ours (the reducer's release arrive), the partner's (st.async complete_tx)
        mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
        M8F(kk + 1, 14);
        M8T(4 + 2 * kk);
        const __nv_bfloat16* ib = inter + j * (MAXT * 64);
        const uint4 b0 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c);
        const uint4 b1 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c + 8);
        float* zst = reinterpret_cast<float*>(smem + ZST_OFF) + warp * (MAXT * ZST_LD);
#pragma unroll 1
        for (int h = 0; h < 2; h++, n++) {
          const int slot = n % NSLOT;
          M8F(kk + 1, 15 + 3 * h);
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          M8F(kk + 1, 16 + 3 * h);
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

#if defined(M8_BULKRED)
            // the bulk reductions (TMA) of this warp's previous batch have read its staging buffer
            if (lane < MAXT) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            __syncwarp();
            stage_z(zst, acc, g, c, nt);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the staged values -> the async proxy
            __syncwarp();
            if (hb == NBAT - 1 && lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);   // after the dependent stores
            if (lane < nt) {   // token lane's 64 rows: one 256-byte bulk reduce-add into its z row
              const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
              asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;"
                           :: "l"(zt[0] + rb), "r"(smem_u32(zst + lane * ZST_LD)) : "memory");
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
#elif !defined(M8_NORED)
            __syncwarp();   // the previous batch's staged values are consumed
            stage_z(zst, acc, g, c, nt);
            __syncwarp();
            if (hb == NBAT - 1 && lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);   // after the dependent stores
            const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
            for (int i = 0; i < MAXT / 2; i++) {   // 16 float4 groups per token column: up to 128 per batch
              const int idx = lane + 32 * i;
              if (idx < 16 * nt) {
                const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
#ifdef M8_NORED2   // debug: staging without the global reductions
                if (v.x == 12345.f) p.z[g] = v.y;
#else
                red_add_v4(zt[i] + rb, v);
#endif
              }
            }
#else
            if (acc[0][0] == 12345.f) p.z[g] = acc[1][1] + acc[2][2] + acc[3][3];
            __syncwarp();
            if (hb == NBAT - 1 && lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
#endif
          }
          M8F(kk + 1, 17 + 3 * h);
        }
        if (kk < 16) M8T(32 + kk);
        __syncwarp();
        if (lane == 0) mbar_arrive(bars_s + (IFR + j) * 8);   // done with buffer j (b0 / b1 went into the MMAs above)
      }
      M8F(k, 21);
      if (!has) break;
    }
#ifdef M8_BULKRED
    if (lane < MAXT) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");   // our bulk reductions are complete
#endif
    M8T(59);
  } else {
    // ---- reducer: per unit, the 4 m-tile sums over the consumers' K pieces, SwiGLU, and our 32 features into both
    // CTAs' inter buffer j (ours: plain stores + a release arrive on our xch barrier; the partner's: st.async)
    const int g = lane >> 2, c = lane & 3;
    bool rr_ok = false;   // pmode: per-token RMS factors loaded (lane t: token t's)
    float rtok = 1.f;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int k = 0;; k++) {
      const int ui = getu(k);
      if (ui == UL_END) break;
      const int e = ui & 255, j = k % NXB, b = k % NPK;
      M8F(k, 0);
      const float4* pk = part + b * (4 * NCW * 32);
      float4 s4[4];
#ifdef M8_PROG
#pragma unroll
      for (int i = 0; i < 4; i++) {   // m-tile i as soon as every consumer stored it (spreads the shared-memory reads)
        mbar_wait(bars_s + (PKB + b * NPKB + i) * 8, (k / NPK) & 1);
        s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
        for (int w = 1; w < NCW; w++) {
          const float4 v = pk[(i * NCW + w) * 32 + lane];
          s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
        }
      }
      M8F(k, 22);
#else
      mbar_wait(bars_s + (PKB + b) * 8, (k / NPK) & 1);   // every consumer stored its partials of unit k
      M8F(k, 22);
#pragma unroll
      for (int i = 0; i < 4; i++) s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
      for (int w = 1; w < NCW; w++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float4 v = pk[(i * NCW + w) * 32 + lane];
          s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
        }
#endif
      M8F(k, 23);
      float gsc = S.gs1[e], gsa, gsb;
      if (pm) {   // token columns 2c, 2c + 1: r = rsqrt(mean p^2 + 1e-5) of their token rows (bq held p * gain)
        if (!rr_ok) {
          if (lane == 0) { while (ld_acq_u32(p.pbar + 4) < (unsigned)(G_ * p.T)) {} }
          __syncwarp();
          rtok = lane < p.T ? rsqrtf(__ldcg(p.psum + (gB0 & 1) * MAXT + lane) * (1.f / 4096.f) + 1e-5f) : 1.f;
          rr_ok = true;
        }
        const int c_ = lane & 3, ch_ = (ui >> 16) & 255, nt_ = S.ntok[e] - MAXT * ch_;
        const float ra = __shfl_sync(FULL, rtok, S.tok[e][MAXT * ch_ + (2 * c_ < nt_ ? 2 * c_ : 0)]);
        const float rb2 = __shfl_sync(FULL, rtok, S.tok[e][MAXT * ch_ + (2 * c_ + 1 < nt_ ? 2 * c_ + 1 : 0)]);
        gsa = gsc * ra; gsb = gsc * rb2;
      } else {
        if (fused) {   // r = rsqrt(mean p^2 + 1e-5) of the token row (bq held p * gain)
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) tot += S.ssp[w];
          gsc *= rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
        }
        gsa = gsb = gsc;
      }
      uint32_t wa[4], wb[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float ga = s4[i].x * gsa, gb = s4[i].y * gsb, ua = s4[i].z * gsa, ub = s4[i].w * gsb;
        const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua, vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
        const float na = __shfl_down_sync(FULL, va, 4), nb = __shfl_down_sync(FULL, vb, 4);
        wa[i] = bf2(va, na); wb[i] = bf2(vb, nb);
      }
      if (k >= NXB) {   // buffer j: our consumers are done with unit k - 3: tell the partner, wait for its consumers
        mbar_wait(bars_s + (IFR + j) * 8, ((k / NXB) - 1) & 1);
        if (lane == 0) mbar_arrive_remote(map_rank(bars_s + (FRE + j) * 8, other));
        mbar_wait_cl(bars_s + (FRE + j) * 8, ((k / NXB) - 1) & 1);
      }
      M8F(k, 24);
      if ((g & 1) == 0) {
        __nv_bfloat16* ib = inter + j * (MAXT * 64);
        const uint32_t rbar = map_rank(bars_s + (XCH + j) * 8, other);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int f = 8 * (4 * (int)rank + i) + g;
          uint32_t* la = reinterpret_cast<uint32_t*>(ib + (2 * c) * 64 + f);
          uint32_t* lb = reinterpret_cast<uint32_t*>(ib + (2 * c + 1) * 64 + f);
          *la = wa[i];
          *lb = wb[i];
          st_async_b32(map_rank(smem_u32(la), other), wa[i], rbar);
          st_async_b32(map_rank(smem_u32(lb), other), wb[i], rbar);
        }
      }
      __syncwarp();
      // partials buffer b free (after stores that depend on every value read from it: a relaxed arrive right after
      // the loads could complete before they have read); our half visible to our consumers (release), the
      // partner's half completes the phase as tx bytes
      if (lane == 0) { mbar_arrive(bars_s + (PKF + b) * 8); mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2); }
      M8F(k, 25);
    }
  }
  __syncwarp();
  cluster_sync();   // neither CTA leaves while its partner may still access its shared memory
  M8T(60);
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
  M8T(61);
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
#ifndef M8_NOCPRE
  // before the PDL wait: weights / constants only (ls and the W2 global scales); ids and the routing weights come
  // from a kernel before moe8, which may still be running when this kernel starts (moe8 releases it at its start)
  const int ls = *ls_ptr;
  const float gsl = __ldg(gs2 + lane);   // lane e: expert e's W2 global scale (shuffled per route below)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  M8T(62);
  // ids and routing weights in one round trip, then only the local routes' z slices (all 8 rows at T = 1 is 4x the
  // bytes on one SM: slower)
  int idv[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++) idv[s] = __ldcg(ids + t * TOPK + s);
  const float twv = tid < TOPK ? __ldcg(topw + t * TOPK + tid) : 0.f;
  if (pz) {   // fused mode: the pooler output row and the logits are zero at rest (moeprep cleared them before)
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tid < 64) reinterpret_cast<float4*>(lz + (size_t)t * 256)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;   // hybrid mode: moe8's experts only
  unsigned local = 0;
  float zz[TOPK][8];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = idv[s] - ls;
    const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
    const float gg = __shfl_sync(FULL, gsl, e & 31);
    if (lo) local |= 1u << s;
    float ss = 0.f;
    if (lo) {
      float* zr = z + (size_t)(t * TOPK + s) * HD + f0;
      const float4 za_ = __ldcg(reinterpret_cast<const float4*>(zr)), zb_ = __ldcg(reinterpret_cast<const float4*>(zr + 4));
      zz[s][0] = za_.x * gg * pw[0]; zz[s][1] = za_.y * gg * pw[1]; zz[s][2] = za_.z * gg * pw[2]; zz[s][3] = za_.w * gg * pw[3];
      zz[s][4] = zb_.x * gg * pw[4]; zz[s][5] = zb_.y * gg * pw[5]; zz[s][6] = zb_.z * gg * pw[6]; zz[s][7] = zb_.w * gg * pw[7];
      reinterpret_cast<float4*>(zr)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(zr)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; k++) ss += zz[s][k] * zz[s][k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) zz[s][k] = 0.f;
    }
#else
  asm volatile("griddepcontrol.wait;" ::: "memory");
  M8T(62);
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
#endif
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  __syncthreads();
  if (tid < TOPK) {
    float ss = 0.f;
    for (int w = 0; w < 16; w++) ss += red[tid][w];
#ifndef M8_NOCPRE
    coef[tid] = (local >> tid & 1) ? twv * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
#else
    coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
#endif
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
  M8T(63);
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

void moe8_trace(torch::Tensor out) {   // copies the trace out and clears it (slots a launch does not write stay 0)
#ifdef M8_TRACE
  cudaMemcpyFromSymbol(out.data_ptr(), m8::g_m8tr, sizeof(unsigned long long) * 264 * 64);
  static unsigned long long zeros[264 * 64] = {};
  cudaMemcpyToSymbol(m8::g_m8tr, zeros, sizeof(zeros));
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

// pmode (T = 1): pooler + router GEMV, routing and the experts in one kernel. ids / wts are outputs.
void moe8_run_p(torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
                torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pwt, torch::Tensor pesc_off, torch::Tensor pesc,
                torch::Tensor h, torch::Tensor ppbuf, torch::Tensor lgbuf, torch::Tensor rbias, torch::Tensor gain,
                torch::Tensor pbar, torch::Tensor psum, int64_t nearly) {
  m8::Params p = {};
  TORCH_CHECK(h.size(0) <= m8::MAXT && h.size(1) == 8192, "moe8 pmode: T <= 8");
  TORCH_CHECK(ppbuf.numel() >= 2 * m8::MAXT * 4096 && lgbuf.numel() >= 2 * m8::MAXT * 256 && psum.numel() >= 2 * m8::MAXT &&
              pbar.numel() >= 5, "moe8 pmode: buffers");
  p.psum = psum.data_ptr<float>();
  p.pmode = 1;
  p.pnearly = (int)nearly;
  p.pwt = pwt.data_ptr<uint8_t>();
  p.pesc_off = pesc_off.data_ptr<int>();
  p.pesc = reinterpret_cast<const int4*>(pesc.data_ptr<int>());
  p.ph = reinterpret_cast<const __nv_bfloat16*>(h.data_ptr());
  p.ppbuf = ppbuf.data_ptr<float>();
  p.lgbuf = lgbuf.data_ptr<float>();
  p.pbar = reinterpret_cast<unsigned*>(pbar.data_ptr<int>());
  p.pp = p.ppbuf; p.lg = p.lgbuf; p.rbias = rbias.data_ptr<float>(); p.gain = gain.data_ptr<float>();
  p.ids_out = ids.data_ptr<int>(); p.wts_out = wts.data_ptr<float>();
  p.x = p.ph;   // (unused: the token row is bf16(p * gain))
  p.ids = ids.data_ptr<int>();
  p.ls_ptr = ls.data_ptr<int>();
  p.T = (int)h.size(0);
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2q = w2q.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.z = z.data_ptr<float>();
  grid &= 0xFFFF;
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
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8_kernel, p) == cudaSuccess, "moe8 pmode launch");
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

MOE8_CPP = """
void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask);
void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask);
void moe8_trace(torch::Tensor out);
void moe8c_slices(int64_t s);
void moe8_run_p(torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
                torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pwt, torch::Tensor pesc_off, torch::Tensor pesc,
                torch::Tensor h, torch::Tensor ppbuf, torch::Tensor lgbuf, torch::Tensor rbias, torch::Tensor gain,
                torch::Tensor pbar, torch::Tensor psum, int64_t nearly);
"""


def w2_quads(mw2):
    """moe session W2 m-tiles [E, 256, 32 granules, 1152] -> per quad [E, 64, 256, 576]: quad q = granule q >> 1,
    half jj = q & 1: its 512 code bytes, then the 64 scale bytes [lane][rows g, g + 8] of that half."""
    E = mw2.shape[0]
    codes = mw2[..., :1024].reshape(E, 256, 32, 2, 512)                      # [E, mt, G, jj, 512]
    sc = mw2[..., 1024:].reshape(E, 256, 32, 32, 2, 2)                       # [E, mt, G, lane, jj, row]
    sc = sc.permute(0, 1, 2, 4, 3, 5).reshape(E, 256, 32, 2, 64)             # [E, mt, G, jj, lane * 2 + row]
    rec = __import__("torch").cat([codes, sc], dim=-1)                       # [E, mt, G, jj, 576]
    return rec.reshape(E, 256, 64, 576).permute(0, 2, 1, 3).contiguous()   # [E, q = 2 G + jj, mt, 576]
