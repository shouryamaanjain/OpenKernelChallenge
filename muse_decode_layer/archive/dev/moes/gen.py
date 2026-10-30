"""moeS: the layer's own MoE kernel for 9 <= T <= 256 with a decoupled schedule.
Design (Oct 30): every CTA streams weight units of (expert, kind) through a TMA ring at the DRAM rate; no phase
barriers. Units: m-tile groups x full K (rclass 0: 4 m-tiles = 64 rows, 1: 8 = 128 rows, 2: 16 = 256 rows) chosen by
the expert's padded token count Np (8 / 16 / 24..64); experts with more than 64 tokens are split into 64-token groups
(virtual experts). Per stage 18 KB of weights (16 granules) + the B tile (Np x stage-K bf16, K-major, 128B swizzle)
from the packed token rows (Xp for W13, H1 for W2). W2 units wait (B loads only) on the expert's W13 counter polled
by a scout warp; the static schedule is a snake over the cost-sorted unit list, the last units form a dynamic pool.
W13 epilogue: silu(gate) * up -> H1 (bf16, the packed K-permuted order); W2 epilogue: y * postw * gs2 -> Z (bf16 per
row) + sum of squares per row; a combine kernel forms out = sum_k w_k * Z_k * rsqrt(ss_k / 4096 + 1e-8).
Weight layout = the sibling's mw1 / mw2 (dev: _sib_repack), scales = e5m3 bytes, dequant = 8 int + 4 HMUL2.
"""
import os

NS_LIST = [8, 16, 24, 32, 40, 48, 56, 64]


def wgmma_fn(n):
    nreg = n // 2
    outs = ", ".join(f"%{i}" for i in range(nreg))
    a = ", ".join(f"%{nreg + i}" for i in range(4))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{{a}}}, %{nreg + 4}, 1, 1, 1, 0;\\n"\n'
            f'               : {cons} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n}}\n')


WG = "".join(wgmma_fn(n) for n in NS_LIST)
DISPATCH = "\n".join(f"  {'if' if i == 0 else 'else if'} constexpr (N == {n}) wgmma_n{n}(d, a0, a1, a2, a3, desc);" for i, n in enumerate(NS_LIST))

SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace ms {
constexpr int HD = 4096;
constexpr int GRAN = 1152;
constexpr int NGR = 32;                    // granules (128-K blocks) per m-tile
constexpr int MT1 = 512, MT2 = 256;        // m-tiles per expert (W13: 8192 rows, W2: 4096 rows)
// weight layout (prepare): [expert][unit of 16 m-tiles][32 granules][16 m-tiles][1152]: a 16 x 1 stage is 18 KB contiguous,
// an 8 x 2 stage two 9 KB pieces (the sibling's [m-tile][granule] order gave 16 scattered 1.1 KB pieces: DRAM row bound)
constexpr int WB2 = 16 * GRAN;             // rc 2 stage: 16 m-tiles x 1 granule = 18432 weight bytes (K 128)
constexpr int WB1 = 32 * GRAN;             // rc 1 stage: 8 m-tiles x 4 granules = 36864 weight bytes (K 512)
constexpr int BMAX = 16384;                // B tile max: Np 64 x 256 B (rc 2) or Np 16 x 1024 B (rc 1)
constexpr int STAGE = WB1 + BMAX;          // 53248
#ifndef MS_NS
#define MS_NS 4
#endif
constexpr int NS = MS_NS;                  // ring stages
constexpr int NTHREADS = 384;              // warps 0-7 consumers, 8 producer, 9 scout, 10-11 gather helpers
constexpr int NEXP = 32;
constexpr int MAXVE = 64;
constexpr int MAXU = 4096;
constexpr int QN = 32;                     // unit queue ring
#ifndef MS_QA
#define MS_QA 2
#endif
constexpr int QA = MS_QA;                  // units claimed ahead of the producer (dynamic balance needs this small)
// sched buffer (int32): header, VE table, unit list, route tables
constexpr int SH_NV = 0, SH_NU13 = 1, SH_NU2S = 2, SH_NUP = 3, SH_ROWS = 4, SH_T = 5;
constexpr int SH_VE = 16;                  // 8 ints per ve: e, row0, Np, nreal, nU13, rclass, mt1 (m-tiles per W13 unit), nU2
constexpr int SH_UL = 1024;                // unit list [MAXU]
constexpr int SH_TR = SH_UL + MAXU;        // tokrows [256][8]: packed row of token t's local route k (or -1)
constexpr int SH_RT = SH_TR + 2048;        // rt[row]: token of the packed row (or -1 for padding)
constexpr int SH_RV = SH_RT + 2560;        // rv[row]: virtual expert of the packed row
constexpr int SH_SIZE = SH_RV + 2560;
// ctrl buffer (int32, zeroed by the prep kernel): cnt13[ve], rows-ready[ve], pool claim counter
constexpr int C_CNT13 = 0, C_ROWS = 64, C_POOL = 128, C_CNT2 = 192, C_TOK = 256, C_FIN = 257, C_TRF = 258, C_SIZE = 320;   // C_POOL: next unit to claim (starts at the grid size)
// tensor maps in a device buffer: 0-2 W1 (rclass 0,1,2), 3-5 W2, 6+ B maps: (buffer x 8 Np classes): 6 + 16*b + npc
constexpr int TM_W1 = 0, TM_W2 = 3, TM_B = 6;   // B maps: TM_B + 8 * buffer (0 xp, 1 h1) + Np / 8 - 1

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
#ifdef MS_WD
#define WD_DECL(id) unsigned wd_##id = 0;
#define WD_TICK(id, ctrlp) if (++wd_##id > 4000000u) { atomicAdd((ctrlp) + 300 + (id), 1); break; }
#else
#define WD_DECL(id)
#define WD_TICK(id, ctrlp)
#endif
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity);
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity);
__device__ __forceinline__ void mbar_wait_wd(uint32_t bar, uint32_t parity, int* ctrlp, int id) {
#ifdef MS_WD
  unsigned n = 0;
  while (!mbar_try(bar, parity)) { if (++n > 4000000u) { atomicAdd(ctrlp + 300 + id, 1); return; } }
#else
  mbar_wait(bar, parity);
#endif
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0; }
__device__ __forceinline__ void mbar_arrive_pred(uint32_t bar, int lane, bool pred) {
  asm volatile("{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
               "@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane), "r"((int)pred) : "memory"); }
__device__ __forceinline__ uint64_t l2_evict_first() { uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory"); }
__device__ __forceinline__ void tma3_ef(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
               ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ void tmap_prefetch(const CUtensorMap* tm) { asm volatile("prefetch.tensormap [%0];" ::"l"(tm) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void ldsm_x2(uint32_t& b0, uint32_t& b1, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr)); }
__device__ __forceinline__ void ldsm_x4(uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr)); }
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__WGMMA__
template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
__DISPATCH__
}
// B smem tile: [chunks of 64 K][Np rows][128 B], 128B-swizzled (TMA SWIZZLE_128B); K-major descriptor: SBO 1024 (8 rows),
// layout type 1 (128B swizzle); per k16 step the start address advances 32 B inside the 128-B swizzle atom.
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// the sibling's scale bytes: e5m3 of sf * 2^7 -> bf16x2 (s, s) with the exponent offset folded (0x7000)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t m) {   // (a | b) & m in one LOP3
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xA8;" : "=r"(d) : "r"(a), "r"(b), "r"(m));   // 0xA8 = (a | b) & c
  return d;
}
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
#ifdef MS_DQ_SHF
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
#else
  // rotations on the FMA pipe (IMAD / IMAD.HI) + one LOP3: the INT pipe (16 lanes) is the consumer's bottleneck
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(lop3_or_and(q * 1024u, __umulhi(q, 1024u), 0x81C081C0u), Sh);
  a2 = hmul2(lop3_or_and(q * 8192u, __umulhi(q, 8192u), 0x81C081C0u), Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
#endif
}
// packed K order inside every 64-wide chunk: logical k-step s, index i -> physical 16 * ((i % 8) / 2) + 4 s + 2 (i / 8) + i % 2
__device__ __forceinline__ int kperm(int o) {   // o in [0, 64): packed position -> physical offset
  const int s = o >> 4, i = o & 15;
  return 16 * ((i & 7) >> 1) + 4 * s + 2 * (i >> 3) + (i & 1);
}
__device__ __forceinline__ int kperm_inv(int ph) {   // physical offset -> packed position
  const int c = ph >> 4, r = ph & 15, s = r >> 2, hi = (r >> 1) & 1, lo = r & 1;
  return 16 * s + 2 * c + 8 * hi + lo;
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

struct Params {
  const uint8_t* w1; const uint8_t* w2;
  const __nv_bfloat16* pn;       // [T][4096] normalized pooled rows
  const int* ids; const float* wts; const int* ls_ptr;
  const float* gs1; const float* gs2; const float* postw;
  __nv_bfloat16* xp;             // [RMAX][4096] packed, K-permuted token rows (W13 B)
  __nv_bfloat16* h1;             // [RMAX][4096] packed inter rows (W2 B)
  __nv_bfloat16* z;              // [RMAX][4096] per-row W2 outputs (x postw x gs2)
  float* ss;                     // [RMAX] per-row sums of squares (zero at rest)
  int* sched; int* ctrl;
  const CUtensorMap* tmaps;
  __nv_bfloat16* out;            // [T][4096]
  unsigned long long* dbg;       // MS_TRACE: [G][8] globaltimer stamps
  int T; int grid;
};
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#ifdef MS_TRACE
#define MST(i) p.dbg[blockIdx.x * 8 + (i)] = gtime()
#else
#define MST(i)
#endif

__device__ __forceinline__ int unit_ve(int u) { return u & 63; }
__device__ __forceinline__ int unit_kind(int u) { return (u >> 6) & 1; }
__device__ __forceinline__ int unit_mt0(int u) { return (u >> 7) & 511; }
__device__ __forceinline__ int unit_rc(int u) { return (u >> 16) & 3; }
__device__ __forceinline__ int make_unit(int ve, int kind, int mt0, int rc) { return ve | (kind << 6) | (mt0 << 7) | (rc << 16); }

// ------------------------------------------------------------------ main kernel
struct __align__(16) Shared {
  unsigned long long full[NS], empty[NS];
  int sdesc[NS];               // per slot: unit | (stage index << 20)
  int ve_e[MAXVE], ve_row0[MAXVE], ve_np[MAXVE], ve_nr[MAXVE], ve_u13[MAXVE], ve_rc[MAXVE], ve_g[MAXVE];
  int te[MAXVE], tnr[MAXVE], tnp[MAXVE], tg[MAXVE];   // sort scratch
  int pre13[MAXVE + 1], pre2[MAXVE + 1];
  int vemap[NEXP][4];
  int cnt[NEXP];
  int wcnt[12][NEXP + 1];      // per-warp running route counts (stable ranking within an expert)
  int wpre[12][NEXP];          // exclusive prefix of wcnt over warps
  int plist[48], pltok[48], plve[48], npl;   // rows this CTA packs: row, token, virtual expert
  int ready[MAXVE];            // bit 0: token rows packed, bit 1: W13 complete
  int queue[QN];               // unit codes (-1: end)
  int defer[8];                // claimed W2 units whose expert's W13 is not complete yet
  int qhead, qtail;            // producer consumes at qhead, scout fills at qtail
  int nv, nu13, nu2, rows;
  float ssum[64];              // per-unit sum of squares per token column (W2 epilogue)
  float gs1[NEXP], gs2[NEXP];
  int crow[16];                // combine phase: the CTA's (up to 2) tokens' packed rows
  float coef[16];
  int relq[32];                // pending counter releases: ve | kind << 8 (kind 0: W13 done, 1: W2 done); drained by the scout
  int relq_tail;               // consumers push (warp 0 lane 0), the scout pops at its own head
  int scout_done;              // the scout has released every unit of this CTA
};
// unit k of the implicit list: W13 units (ve-major, hottest first) then W2 units (same order)
__device__ __forceinline__ int decode_unit(const Shared& S, int k) {
  int v = 0;
  if (k < S.nu13) { while (S.pre13[v + 1] <= k) v++; return make_unit(v, 0, (k - S.pre13[v]) * (4 << S.ve_rc[v]), S.ve_rc[v]); }
  k -= S.nu13;
  while (S.pre2[v + 1] <= k) v++;
  return make_unit(v, 1, (k - S.pre2[v]) * (4 << S.ve_rc[v]), S.ve_rc[v]);
}

// consumer: one stage of one unit for this warp. TM m64 tiles; the warp's granules at gidx(t, gi); k-steps over GI granules.
template <int N, int TM, int GI, int WBYTES>
__device__ __forceinline__ void stage_mma(const uint8_t* stg, uint32_t stg_s, int np, float (*acc)[N / 2], int gbase, int gstride, int gistride, int bchunk0, int wi, int lane) {
  // gbase + t * gstride + gi * gistride: smem granule index of tile t, granule gi; B chunk = bchunk0 + 2 * gi + jj
  const uint64_t d0 = bdesc(stg_s + WBYTES);
  const uint32_t bstride = (uint32_t)np * 128;   // bytes per 64-K chunk of the B tile
#pragma unroll
  for (int gi = 0; gi < GI; gi++) {
    uint4 q0[TM], q1[TM];
    uint32_t sw[TM];
#pragma unroll
    for (int t = 0; t < TM; t++) {
      const uint8_t* mt = stg + (gbase + t * gstride + gi * gistride) * GRAN;
      q0[t] = *reinterpret_cast<const uint4*>(mt + lane * 16);
      q1[t] = *reinterpret_cast<const uint4*>(mt + 512 + lane * 16);
      sw[t] = *reinterpret_cast<const uint32_t*>(mt + 1024 + lane * 4);
    }
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      uint32_t Sg[TM], Sh[TM];
#pragma unroll
      for (int t = 0; t < TM; t++) { Sg[t] = scale2(sw[t], 2 * jj); Sh[t] = scale2(sw[t], 2 * jj + 1); }
#ifndef MS_NOMMASYNC
      if constexpr (N <= 16) {   // mma.sync path: B fragments by ldmatrix from the swizzled K-major tile (TM == 1)
        // lane -> (row n, k-half h) address provider: x2 (N 8) uses lanes 0-15, x4 (N 16) lanes 0-31 (rows + 8 for 16-31)
        const int n_ = (lane & 7) + ((N == 16) ? 8 * (lane >> 4) : 0), h_ = (lane >> 3) & 1;
        const uint32_t rowb = stg_s + WBYTES + (uint32_t)(bchunk0 + 2 * gi + jj) * bstride + (uint32_t)n_ * 128;
        constexpr int NB = N / 8;   // n8 blocks
        uint32_t B[4][2 * NB];      // the chunk's 4 k-steps of B fragments, loaded together
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const uint32_t addr = rowb + (uint32_t)((((2 * s + h_) ^ (n_ & 7))) << 4);
          if constexpr (N == 8) ldsm_x2(B[s][0], B[s][1], addr);
          else ldsm_x4(B[s][0], B[s][1], B[s][2], B[s][3], addr);
        }
#pragma unroll
        for (int s = 0; s < 4; s++) {
          uint32_t a0, a1, a2, a3;
#ifdef MS_NODQ
          const uint32_t m = sel4(jj == 0 ? q0[0] : q1[0], s) & 0x3FFF3FFFu; a0 = m ^ Sg[0]; a1 = m ^ 1u; a2 = m ^ Sh[0]; a3 = m ^ 3u;
#else
          dequant(sel4(jj == 0 ? q0[0] : q1[0], s), Sg[0], Sh[0], a0, a1, a2, a3);
#endif
#ifdef MS_NOMMA
          acc[0][0] += __uint_as_float((a0 ^ a1 ^ a2 ^ a3 ^ B[s][0]) & 0x007FFFFFu);
#else
          constexpr int KSX = 32 / N;   // chains: N 8 -> 4 (one per k-step), N 16 -> 2
          float* ac = acc[s % KSX];
          mma16816(ac, a0, a1, a2, a3, B[s][0], B[s][1]);
          if constexpr (N == 16) mma16816(ac + 4, a0, a1, a2, a3, B[s][2], B[s][3]);
#endif
        }
        continue;
      }
#endif
      uint32_t A[4][TM][4];
#pragma unroll
      for (int s = 0; s < 4; s++)
#pragma unroll
        for (int t = 0; t < TM; t++) {
#ifdef MS_NODQ
          const uint32_t m = sel4(jj == 0 ? q0[t] : q1[t], s) & 0x3FFF3FFFu; A[s][t][0] = m ^ Sg[t]; A[s][t][1] = m ^ 1u; A[s][t][2] = m ^ Sh[t]; A[s][t][3] = m ^ 3u;
#else
          dequant(sel4(jj == 0 ? q0[t] : q1[t], s), Sg[t], Sh[t], A[s][t][0], A[s][t][1], A[s][t][2], A[s][t][3]);
#endif
        }
#ifdef MS_NOMMA
      {
        uint32_t x = 0;
#pragma unroll
        for (int s = 0; s < 4; s++)
#pragma unroll
          for (int t = 0; t < TM; t++) x ^= A[s][t][0] ^ (A[s][t][1] << 1) ^ (A[s][t][2] << 2) ^ (A[s][t][3] << 3);
        acc[0][0] += __uint_as_float(x & 0x007FFFFFu);
        continue;
      }
#endif
      wg_fence();
      const uint32_t boff = (uint32_t)(bchunk0 + 2 * gi + jj) * bstride;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + ((boff + 32 * s) >> 4));
#pragma unroll
        for (int t = 0; t < TM; t++) wgmma<N>(acc[t], A[s][t][0], A[s][t][1], A[s][t][2], A[s][t][3], desc);
      }
      wg_commit();
      wg_wait<1>();
    }
  }
}

template <int N, int RC>
__device__ void consumer(const Params& p, Shared& S, uint8_t* ring, uint32_t ring_s, int& c, int unit, int wg, int wi, int lane, unsigned long long* tacc) {
#ifdef MS_TRACE2
  const unsigned long long t0_ = gtime();
#endif
  constexpr int rc = RC;
  const int ve = unit_ve(unit), kind = unit_kind(unit), mt0 = unit_mt0(unit);
  const int np = S.ve_np[ve], nreal = S.ve_nr[ve], row0 = S.ve_row0[ve], e = S.ve_e[ve];
  constexpr int nst = rc == 2 ? 32 : 8;    // stages per unit (K 4096 / stage K: 128 / 512)
  constexpr int TM = rc == 2 ? 2 : 1;
  constexpr int KS = (N <= 16) ? 32 / N : 1;   // mma.sync path: independent accumulator chains over k-steps (latency)
  constexpr int TMX = TM > KS ? TM : KS;
  float acc[TMX][N / 2];
#pragma unroll
  for (int t = 0; t < TMX; t++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[t][i] = 0.f;
  const uint32_t full = smem_u32(&S.full[0]), empty = smem_u32(&S.empty[0]);
  for (int g = 0; g < nst; g++, c++) {
    const int s = c % NS;
    mbar_wait_wd(full + s * 8, (c / NS) & 1, p.ctrl, 10);
    const uint8_t* stg = ring + s * STAGE;
    const uint32_t stg_s = ring_s + s * STAGE;
#ifndef MS_NOCOMP
    if constexpr (rc == 2) stage_mma<N, 2, 1, WB2>(stg, stg_s, np, acc, 4 * (2 * wg) + wi, 4, 0, 0, wi, lane);     // box [1 granule][16 m-tiles]: tile t -> m-tile 4(2wg+t)+wi
    else stage_mma<N, 1, 4, WB1>(stg, stg_s, np, acc, 4 * wg + wi, 0, 8, 0, wi, lane);                              // box [4 granules][8 m-tiles]: m-tile 4wg+wi, granule gi at +8 gi
#endif
    __syncwarp();
    mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, g > 0);   // the previous stage's wgmmas are complete (wait<1>)
  }
  wg_wait<0>();
  __syncwarp();
  mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, true);
  if constexpr (KS > 1) {
#pragma unroll
    for (int k = 1; k < KS; k++)
#pragma unroll
      for (int i = 0; i < N / 2; i++) acc[0][i] += acc[k][i];
  }
#ifdef MS_TRACE2
  const unsigned long long t1_ = gtime();
#endif
  const int g_ = lane >> 2, cc = lane & 3;
  const bool store = true;
  constexpr int ntile = TM;
  if (kind == 0) {   // W13: features 8 mt + g (gate rows g, up rows g + 8), tokens 8 j + 2 cc + h
    const float gsc = S.gs1[e];
    if (store) {
#pragma unroll
      for (int t = 0; t < ntile; t++) {
        const int mt = mt0 + (rc == 2 ? 4 * (2 * wg + t) + wi : 4 * wg + wi);
        const int f = 8 * mt + g_;
        const int col = (f >> 6) * 64 + kperm_inv(f & 63);
        __nv_bfloat16* dst = p.h1 + col;
#pragma unroll
        for (int j = 0; j < N / 8; j++) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int n = 8 * j + 2 * cc + h;
            const float ga = acc[t][4 * j + h] * gsc, ua = acc[t][4 * j + 2 + h] * gsc;
            if (n < nreal) dst[(size_t)(row0 + n) * HD] = __float2bfloat16(silu(ga) * ua);
          }
        }
      }
    }
#ifndef MS_NOPFENCE
    fence_proxy_async();   // this thread's H1 stores for the async proxy (W2 B tiles are TMA loads)
#endif
    named_bar(1, 256);
    if (wg == 0 && wi == 0 && lane == 0) {   // the fence + release are the scout's (a fence here stalls behind the stream)
      const int k = S.relq_tail;
      S.relq[k & 31] = ve;
      __threadfence_block();
      *reinterpret_cast<volatile int*>(&S.relq_tail) = k + 1;
    }
  } else {   // W2: output rows 16 mt + g / + 8, z = y * postw * gs2 (bf16), sum of squares per token row
    const float gsc = S.gs2[e];
    float ssq[N / 4];
#pragma unroll
    for (int i = 0; i < N / 4; i++) ssq[i] = 0.f;
    if (store) {
#pragma unroll
      for (int t = 0; t < ntile; t++) {
        const int mt = mt0 + (rc == 2 ? 4 * (2 * wg + t) + wi : 4 * wg + wi);
        const int f0 = 16 * mt + g_, f1 = f0 + 8;
        const float w0 = __ldg(p.postw + f0) * gsc, w1 = __ldg(p.postw + f1) * gsc;
#pragma unroll
        for (int j = 0; j < N / 8; j++) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int n = 8 * j + 2 * cc + h;
            const float z0 = acc[t][4 * j + h] * w0, z1 = acc[t][4 * j + 2 + h] * w1;
            const __nv_bfloat16 b0 = __float2bfloat16(z0), b1 = __float2bfloat16(z1);
            const float r0 = __bfloat162float(b0), r1 = __bfloat162float(b1);
            ssq[2 * j + h] += r0 * r0 + r1 * r1;
            if (n < nreal) {
              __nv_bfloat16* zr = p.z + (size_t)(row0 + n) * HD;
              zr[f0] = b0; zr[f1] = b1;
            }
          }
        }
      }
    }
    // reduce over the 8 lanes sharing cc (g = 0..7), then over warps / tiles through shared memory
#pragma unroll
    for (int i = 0; i < N / 4; i++) {
      float v = ssq[i];
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      ssq[i] = v;
    }
    if (g_ == 0 && store) {
#pragma unroll
      for (int i = 0; i < N / 4; i++) atomicAdd(&S.ssum[8 * (i >> 1) + 2 * cc + (i & 1)], ssq[i]);
    }
    named_bar(1, 256);
    if (wg == 0 && wi == 0) {
      for (int n = lane; n < np; n += 32) {
        const float v = S.ssum[n];
        S.ssum[n] = 0.f;
        if (n < nreal) atomicAdd(p.ss + row0 + n, v);
      }
      __syncwarp();
      if (lane == 0) {   // W2 done: the scout fences and releases the expert's counter
        const int k = S.relq_tail;
        S.relq[k & 31] = ve | (1 << 8);
        __threadfence_block();
        *reinterpret_cast<volatile int*>(&S.relq_tail) = k + 1;
      }
    }
  }
#ifdef MS_TRACE2
  if (wg == 0 && wi == 0 && lane == 0) { tacc[0] += t1_ - t0_; tacc[1] += gtime() - t1_; tacc[2] += 1; }
#endif
}

__device__ __forceinline__ void pack_row(const Params& p, int row, int t, int ve, int lane) {
  // one warp: packed row <- token row with the 64-chunk K permutation (4-byte pairs), then the row's ve readiness count.
  // lane l loads source pairs 4l..4l+3 of each 128-B chunk (one uint4) and scatters them to their packed positions:
  // source pair q = 8 cc + 2 s + hi -> packed pair 8 s + 4 hi + cc
  {
    const uint4* src = reinterpret_cast<const uint4*>(p.pn + (size_t)t * HD);
    uint32_t* dst = reinterpret_cast<uint32_t*>(p.xp + (size_t)row * HD);
    // two 128-B chunks per iteration are covered by lanes 0-7 / 8-15 / 16-23 / 24-31 each taking chunk 4 i + (lane >> 3)
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const int ch = 4 * i + (lane >> 3);
      const uint4 w = __ldg(src + ch * 8 + (lane & 7));
      const int q0 = 4 * (lane & 7);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int q = q0 + k, cc = q >> 3, s = (q & 7) >> 1, hi = q & 1;
        dst[ch * 32 + 8 * s + 4 * hi + cc] = k == 0 ? w.x : k == 1 ? w.y : k == 2 ? w.z : w.w;
      }
    }
    __threadfence();
    fence_proxy_async();
  }
  __syncwarp();
  if (lane == 0) red_release_add(p.ctrl + C_ROWS + ve, 1);
}

__global__ void __launch_bounds__(NTHREADS, 1) moes_kernel(const Params p) {
  extern __shared__ __align__(1024) unsigned char smem[];
  uint8_t* ring = smem;
  Shared& S = *reinterpret_cast<Shared*>(smem + NS * STAGE);
  const uint32_t ring_s = smem_u32(ring);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  if (tid == 0) MST(0);
  if (tid == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(smem_u32(&S.full[i]), 1); mbar_init(smem_u32(&S.empty[i]), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    S.qhead = 0; S.qtail = 0;
  }
  if (tid < 64) S.ssum[tid] = 0.f;
  if (tid < NEXP) { S.gs1[tid] = __ldg(p.gs1 + tid); S.gs2[tid] = __ldg(p.gs2 + tid); }
  if (warp == 8 && lane < 22) tmap_prefetch(p.tmaps + lane);
  for (int i = tid; i < 12 * (NEXP + 1); i += NTHREADS) (&S.wcnt[0][0])[i] = 0;
  if (tid == 0) { S.npl = 0; S.relq_tail = 0; S.scout_done = 0; }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  // ---- schedule: every CTA derives the same tables from ids (counts, virtual experts, rows, unit prefix sums)
  const int T = p.T, ls = __ldg(p.ls_ptr), R = T * 8;
  const int per = ((R + 12 * 32 - 1) / (12 * 32)) * 32, nit = per / 32;   // routes per warp (multiple of 32), iterations
  const int r0 = warp * per;
  int my_e[6], my_rank[6];
#pragma unroll
  for (int it = 0; it < 6; it++) {   // the ids loads first (all in flight)
    const int r = r0 + it * 32 + lane;
    my_e[it] = (it < nit && r < R) ? __ldg(p.ids + r) : -1;
    my_rank[it] = 0;
  }
#pragma unroll
  for (int it = 0; it < 6; it++) {
    if (it < nit) {
      int e = -1;
      if (my_e[it] >= 0) { const int ee = ((my_e[it] - ls) % 256 + 256) % 256; if (ee < NEXP) e = ee; }
      const unsigned m = __match_any_sync(0xffffffffu, e);
      const int below = __popc(m & ((1u << lane) - 1));
      const int base = e >= 0 ? S.wcnt[warp][e] : 0;
      my_e[it] = e; my_rank[it] = base + below;
      __syncwarp();
      if (e >= 0 && below == 0) S.wcnt[warp][e] = base + __popc(m);
      __syncwarp();
    }
  }
  __syncthreads();
  if (tid < NEXP) {
    int acc = 0;
    for (int w = 0; w < 12; w++) { S.wpre[w][tid] = acc; acc += S.wcnt[w][tid]; }
    S.cnt[tid] = acc;
  }
  __syncthreads();
  if (warp == 0) {   // virtual experts (expert, 64-token group): lane e's groups at the scanned offset
    const int c = S.cnt[lane], ng = (c + 63) >> 6;
    int x = ng;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    const int base = x - ng;
    for (int g = 0; g < ng; g++) { const int nr = min(64, c - 64 * g); S.ve_e[base + g] = lane; S.ve_nr[base + g] = nr; S.ve_np[base + g] = (nr + 7) & ~7; S.ve_g[base + g] = g; }
    if (lane == 31) S.nv = x;
  }
  __syncthreads();
  const int nv = S.nv;
  if (tid < nv) {   // hottest first: rank = entries sorting before (Np desc, nreal desc, index asc)
    const int knp = S.ve_np[tid], knr = S.ve_nr[tid];
    int rank = 0;
    for (int j = 0; j < nv; j++) rank += (S.ve_np[j] > knp || (S.ve_np[j] == knp && (S.ve_nr[j] > knr || (S.ve_nr[j] == knr && j < tid)))) ? 1 : 0;
    S.te[rank] = S.ve_e[tid]; S.tnr[rank] = S.ve_nr[tid]; S.tnp[rank] = S.ve_np[tid]; S.tg[rank] = S.ve_g[tid];
  }
  __syncthreads();
  if (tid < nv) { S.ve_e[tid] = S.te[tid]; S.ve_nr[tid] = S.tnr[tid]; S.ve_np[tid] = S.tnp[tid]; S.ve_g[tid] = S.tg[tid]; S.ready[tid] = 0; }
  __syncthreads();
  if (warp == 0) {   // rows / W13 units / W2 units: exclusive scans over the ve list (two entries per lane)
    int np0 = 0, np1 = 0, u0 = 0, u1 = 0, w0 = 0, w1 = 0;
    const int v0 = 2 * lane, v1 = 2 * lane + 1;
    if (v0 < nv) { np0 = S.ve_np[v0]; const int rc = np0 >= 24 ? 2 : 1; u0 = MT1 >> (2 + rc); w0 = MT2 >> (2 + rc); S.ve_rc[v0] = rc; S.ve_u13[v0] = u0; S.vemap[S.ve_e[v0]][S.ve_g[v0]] = v0; }
    if (v1 < nv) { np1 = S.ve_np[v1]; const int rc = np1 >= 24 ? 2 : 1; u1 = MT1 >> (2 + rc); w1 = MT2 >> (2 + rc); S.ve_rc[v1] = rc; S.ve_u13[v1] = u1; S.vemap[S.ve_e[v1]][S.ve_g[v1]] = v1; }
    int a = np0 + np1, bu = u0 + u1, cw = w0 + w1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int ya = __shfl_up_sync(0xffffffffu, a, o), yb = __shfl_up_sync(0xffffffffu, bu, o), yc = __shfl_up_sync(0xffffffffu, cw, o);
      if (lane >= o) { a += ya; bu += yb; cw += yc; }
    }
    const int ra = a - np0 - np1, rb = bu - u0 - u1, rc_ = cw - w0 - w1;   // exclusive prefixes at v0
    if (v0 < nv) { S.ve_row0[v0] = ra; S.pre13[v0] = rb; S.pre2[v0] = rc_; }
    if (v1 < nv) { S.ve_row0[v1] = ra + np0; S.pre13[v1] = rb + u0; S.pre2[v1] = rc_ + w0; }
    if (lane == 31) { S.rows = a; S.nu13 = bu; S.nu2 = cw; S.pre13[nv] = bu; S.pre2[nv] = cw; }
  }
  __syncthreads();
  if (tid == 0) {
    S.qhead = 0;
    S.queue[0] = (b < S.nu13 + S.nu2) ? decode_unit(S, b) : -1;   // the first unit: list index = CTA index
    S.qtail = 1;
  }
  __syncthreads();
  if (tid == 0) MST(1);
  // ---- this thread's routes -> packed rows; CTA 0 writes the token -> rows table for the combine kernel
#pragma unroll
  for (int it = 0; it < 6; it++) {
    if (it < nit) {
      const int r = r0 + it * 32 + lane, e = my_e[it];
      if (e >= 0) {
        const int pos = S.wpre[warp][e] + my_rank[it];
        const int v = S.vemap[e][pos >> 6];
        const int row = S.ve_row0[v] + (pos & 63);
        if (b == 0) p.sched[SH_TR + r] = row;
        if (r % G == b) { const int k = atomicAdd(&S.npl, 1); S.plist[k] = row; S.pltok[k] = r >> 3; S.plve[k] = v; }
      } else if (b == 0 && r < R) p.sched[SH_TR + r] = -1;
    }
  }
  __syncthreads();
  if (b == 0 && tid == 0) { __threadfence(); red_release_add(p.ctrl + C_TRF, 1); }
  const int nu13 = S.nu13, nu2 = S.nu2;
  for (int k = warp; k < S.npl; k += 12) pack_row(p, S.plist[k], S.pltok[k], S.plve[k], lane);
  if (warp == 9 && lane == 0) MST(5);
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8) {
      // ---------------- producer (lane 0)
      if (lane == 0) {
        const uint64_t pol = l2_evict_first();
        const uint32_t full = smem_u32(&S.full[0]), empty = smem_u32(&S.empty[0]);
        int c = 0, qi = 0;
        for (;;) {
          { WD_DECL(7) while (qi >= *reinterpret_cast<volatile int*>(&S.qtail)) { __nanosleep(64); WD_TICK(7, p.ctrl) } }
          const int unit = *reinterpret_cast<volatile int*>(&S.queue[qi % QN]);
          qi++;
          *reinterpret_cast<volatile int*>(&S.qhead) = qi;
          if (unit < 0) break;
          const int ve = unit_ve(unit), kind = unit_kind(unit), mt0 = unit_mt0(unit), rc = unit_rc(unit);
          const int np = S.ve_np[ve], row0 = S.ve_row0[ve], e = S.ve_e[ve];
          const int nst = rc == 2 ? 32 : 8, gpm = rc == 2 ? 1 : 4, nchunk = rc == 2 ? 2 : 8, wb = rc == 2 ? WB2 : WB1;
          const CUtensorMap* tw = p.tmaps + (kind == 0 ? TM_W1 : TM_W2) + rc;
          const CUtensorMap* tb = p.tmaps + TM_B + 8 * kind + (np / 8 - 1);
          // layout [expert][unit16][granule][m-tile16]: block index = (e * units + mt0 / 16) * 32 + granule, m-tile offset mt0 % 16
          const int blk0 = (e * ((kind == 0 ? MT1 : MT2) >> 4) + (mt0 >> 4)) * NGR, m0 = mt0 & 15;
          const int need = kind == 0 ? 1 : 3;
          for (int g = 0; g < nst; g++, c++) {
            const int s = c % NS;
            if (c >= NS) mbar_wait_wd(empty + s * 8, ((c / NS) - 1) & 1, p.ctrl, 1);
            const uint32_t dst = ring_s + s * STAGE, bar = full + s * 8;
            *reinterpret_cast<volatile int*>(&S.sdesc[s]) = unit | (g << 20);
            if (c == 0) MST(2);
#ifdef MS_NOLOAD
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");   // consumer-only rate: no data
            continue;
#endif
#ifdef MS_NOB
            mbar_expect_tx(bar, wb);
#else
            mbar_expect_tx(bar, wb + np * (nchunk * 128));
#endif
            tma3_ef(dst, tw, 0, m0, blk0 + g * gpm, bar, pol);
            // the B tile needs the rows (W13: packed; W2: packed + the expert's inter rows complete)
#ifndef MS_NOB
            { WD_DECL(2) while ((*reinterpret_cast<volatile int*>(&S.ready[ve]) & need) != need) { __nanosleep(32);
#ifdef MS_WD
                if (wd_2 == 4000000u) { p.ctrl[320] = unit; p.ctrl[321] = g; p.ctrl[322] = S.ready[ve]; p.ctrl[323] = blockIdx.x; }
#endif
                WD_TICK(2, p.ctrl) } }
            tma3(dst + wb, tb, 0, row0, g * nchunk, bar);
#endif
          }
        }
        // end marker: one more phase of the next slot with sdesc -1 (no tx)
        const int s = c % NS;
        if (c >= NS) mbar_wait(empty + s * 8, ((c / NS) - 1) & 1);
        *reinterpret_cast<volatile int*>(&S.sdesc[s]) = -1;
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(full + s * 8) : "memory");
        MST(3);
      }
    } else if (warp == 9) {
      // ---------------- scout: dynamic claims (list order), W2 units deferred until their W13 is done; counter releases
      const int nu = nu13 + nu2;
      int relh = 0;
#ifdef MS_WD
      unsigned wd4 = 0, wd8 = 0;
#endif
      int ndefer = 0;            // lane-0 state: deferred W2 units (not yet complete W13)
      bool list_done = false;
      for (;;) {
        // readiness of the queued / deferred units' experts (lane-parallel): rows packed (bit 0), W13 complete (bit 1)
        const int qh = *reinterpret_cast<volatile int*>(&S.qhead), qt = *reinterpret_cast<volatile int*>(&S.qtail);
        const int nd = __shfl_sync(0xffffffffu, ndefer, 0);
        for (int q = (qh > 0 ? qh - 1 : 0) + lane; q < qt + nd; q += 32) {
          const int unit = q < qt ? *reinterpret_cast<volatile int*>(&S.queue[q % QN]) : S.defer[q - qt];
          if (unit >= 0) {
            const int ve = unit_ve(unit);
            const int rd = *reinterpret_cast<volatile int*>(&S.ready[ve]);
            int nrd = rd;
            if (!(rd & 1) && ld_acquire(p.ctrl + C_ROWS + ve) >= S.ve_nr[ve]) nrd |= 1;
            if (!(rd & 2) && ld_acquire(p.ctrl + C_CNT13 + ve) >= S.ve_u13[ve]) nrd |= 2;
            if (nrd != rd) atomicOr(&S.ready[ve], nrd);   // lanes may update the same ve concurrently
          }
        }
        __syncwarp();
        bool fin = false;
        if (lane == 0) {
          while (relh < *reinterpret_cast<volatile int*>(&S.relq_tail)) {   // consumers' completed units: fence, release
            const int e_ = *reinterpret_cast<volatile int*>(&S.relq[relh & 31]);
            __threadfence();
            fence_proxy_async();
            red_release_add(p.ctrl + ((e_ >> 8) ? C_CNT2 : C_CNT13) + (e_ & 255), 1);
            relh++;
          }
          int qt2 = S.qtail;
          // deferred units whose W13 is complete go to the queue
          for (int i = 0; i < ndefer && qt2 - *reinterpret_cast<volatile int*>(&S.qhead) < QA;) {
            const int u = S.defer[i];
            if (*reinterpret_cast<volatile int*>(&S.ready[unit_ve(u)]) & 2) {
              S.queue[qt2 % QN] = u; __threadfence_block(); qt2++; *reinterpret_cast<volatile int*>(&S.qtail) = qt2;
              S.defer[i] = S.defer[ndefer - 1]; ndefer--;
            } else i++;
          }
          // claim more while the queue + deferred set has room
          while (!list_done && qt2 - *reinterpret_cast<volatile int*>(&S.qhead) + ndefer < QA) {
            const int k = atomicAdd(p.ctrl + C_POOL, 1);
            if (k >= nu) { list_done = true; break; }
            const int u = decode_unit(S, k);
            if (unit_kind(u) == 1 && !(*reinterpret_cast<volatile int*>(&S.ready[unit_ve(u)]) & 2) && ndefer < 8) { S.defer[ndefer++] = u; continue; }
            S.queue[qt2 % QN] = u; __threadfence_block(); qt2++; *reinterpret_cast<volatile int*>(&S.qtail) = qt2;
          }
          if (list_done && ndefer == 0) {   // end marker
            S.queue[qt2 % QN] = -1; __threadfence_block(); qt2++; *reinterpret_cast<volatile int*>(&S.qtail) = qt2;
            fin = true;
          }
        }
        if (__shfl_sync(0xffffffffu, fin ? 1 : 0, 0)) break;
#ifdef MS_WD
        if (++wd8 > 400000u) { if (lane == 0) atomicAdd(p.ctrl + 308, 1); break; }
#endif
        __nanosleep(100);
      }
      // keep the rows-ready / W13 flags updated until the producer has issued everything (W13 units still need bit 0),
      // and drain the release FIFO until every unit of this CTA has been released (nunits = units issued)
      for (;;) {
        const int qh = *reinterpret_cast<volatile int*>(&S.qhead), qt = *reinterpret_cast<volatile int*>(&S.qtail);
        if (lane == 0) {
          while (relh < *reinterpret_cast<volatile int*>(&S.relq_tail)) {
            const int e_ = *reinterpret_cast<volatile int*>(&S.relq[relh & 31]);
            __threadfence();
            fence_proxy_async();
            red_release_add(p.ctrl + ((e_ >> 8) ? C_CNT2 : C_CNT13) + (e_ & 255), 1);
            relh++;
          }
        }
        if (qh >= qt && __shfl_sync(0xffffffffu, relh, 0) >= qh - 1) break;   // qh - 1 units were issued (the end marker was popped)
#ifdef MS_WD
        if (++wd4 > 400000u) { if (lane == 0) atomicAdd(p.ctrl + 304, 1); break; }
#endif
        for (int q = (qh > 0 ? qh - 1 : 0) + lane; q < qt; q += 32) {
          const int unit = *reinterpret_cast<volatile int*>(&S.queue[q % QN]);
          if (unit >= 0) {
            const int ve = unit_ve(unit);
            const int rd = *reinterpret_cast<volatile int*>(&S.ready[ve]);
            int nrd = rd;
            if (!(rd & 1) && ld_acquire(p.ctrl + C_ROWS + ve) >= S.ve_nr[ve]) nrd |= 1;
            if (!(rd & 2) && ld_acquire(p.ctrl + C_CNT13 + ve) >= S.ve_u13[ve]) nrd |= 2;
            if (nrd != rd) atomicOr(&S.ready[ve], nrd);   // lanes may update the same ve concurrently
          }
        }
        __syncwarp();
        __nanosleep(100);
      }
      if (lane == 0) { __threadfence(); *reinterpret_cast<volatile int*>(&S.scout_done) = 1; }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    const int wg = warp >> 2, wi = warp & 3;
    int c = 0;
    const uint32_t full = smem_u32(&S.full[0]);
    unsigned long long tacc[3] = {0ull, 0ull, 0ull};
    for (;;) {
      const int s = c % NS;
      mbar_wait_wd(full + s * 8, (c / NS) & 1, p.ctrl, 3);
      const int d = *reinterpret_cast<volatile int*>(&S.sdesc[s]);
      if (d < 0) break;
      const int unit = d & 0xFFFFF;
      const int npv = S.ve_np[unit_ve(unit)];
      if (unit_rc(unit) == 2) {
        switch (npv) {
          case 24: consumer<24, 2>(p, S, ring, ring_s, c, unit, wg, wi, lane, tacc); break;
          case 32: consumer<32, 2>(p, S, ring, ring_s, c, unit, wg, wi, lane, tacc); break;
          case 40: consumer<40, 2>(p, S, ring, ring_s, c, unit, wg, wi, lane, tacc); break;
          case 48: consumer<48, 2>(p, S, ring, ring_s, c, unit, wg, wi, lane, tacc); break;
          case 56: consumer<56, 2>(p, S, ring, ring_s, c, unit, wg, wi, lane, tacc); break;
          default: consumer<64, 2>(p, S, ring, ring_s, c, unit, wg, wi, lane, tacc); break;
        }
      } else {
        if (npv == 8) consumer<8, 1>(p, S, ring, ring_s, c, unit, wg, wi, lane, tacc);
        else consumer<16, 1>(p, S, ring, ring_s, c, unit, wg, wi, lane, tacc);
      }
    }
    // ---------------- combine phase: tokens t = b, b + G (static); out[t] = sum_k w_k Z_k rsqrt(ss_k / HD + 1e-8)
    if (tid == 0) { WD_DECL(5) while (ld_acquire(p.ctrl + C_TRF) == 0) { __nanosleep(100); WD_TICK(5, p.ctrl) } }   // CTA 0's token -> rows table
    named_bar(1, 256);
    {
      const int nt = (T - b + G - 1) / G;   // tokens of this CTA (0, 1 or 2 for T <= 264)
      if (tid < 8 * nt) {   // 8 lanes per token: row, readiness, coefficient
        const int t = b + (tid >> 3) * G, k = tid & 7;
        const int row = __ldcg(p.sched + SH_TR + 8 * t + k);
        S.crow[tid] = row;
        float cf = 0.f;
        if (row >= 0) {
          int lo = 0, hi = nv - 1;   // the row's virtual expert (ve_row0 ascending)
          while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (S.ve_row0[mid] <= row) lo = mid; else hi = mid - 1; }
          const int ve = lo, need2 = MT2 >> (2 + S.ve_rc[ve]);
          { WD_DECL(6) while (ld_acquire(p.ctrl + C_CNT2 + ve) < need2) { __nanosleep(200); WD_TICK(6, p.ctrl) } }
          cf = __ldg(p.wts + 8 * t + k) * rsqrtf(__ldcg(p.ss + row) * (1.f / HD) + 1e-8f);
          p.ss[row] = 0.f;   // zero at rest (one token per packed row)
        }
        S.coef[tid] = cf;
      }
      named_bar(1, 256);
      float acc[2][16];
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int i = 0; i < 16; i++) acc[u][i] = 0.f;
      uint4 zv[2][8][2];
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const int row = u < nt ? S.crow[8 * u + k] : -1;
          if (row >= 0) {
            const uint4* zr = reinterpret_cast<const uint4*>(p.z + (size_t)row * HD + 16 * tid);
            zv[u][k][0] = __ldcg(zr); zv[u][k][1] = __ldcg(zr + 1);
          } else { zv[u][k][0] = make_uint4(0, 0, 0, 0); zv[u][k][1] = make_uint4(0, 0, 0, 0); }
        }
#pragma unroll
      for (int u = 0; u < 2; u++) {
        if (u >= nt) break;
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float coef = S.coef[8 * u + k];
          const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&zv[u][k][0]);
          const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&zv[u][k][1]);
#pragma unroll
          for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(h0[q]); acc[u][2 * q] += coef * a.x; acc[u][2 * q + 1] += coef * a.y; }
#pragma unroll
          for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(h1[q]); acc[u][8 + 2 * q] += coef * a.x; acc[u][8 + 2 * q + 1] += coef * a.y; }
        }
        uint4 o[2];
        __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(o);
#pragma unroll
        for (int q = 0; q < 8; q++) oh[q] = __floats2bfloat162_rn(acc[u][2 * q], acc[u][2 * q + 1]);
        uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)(b + u * G) * HD + 16 * tid);
        dst[0] = o[0]; dst[1] = o[1];
      }
    }
#ifdef MS_TRACE2
    if (tid == 0) { p.dbg[blockIdx.x * 8 + 6] = tacc[0] | (tacc[2] << 48); p.dbg[blockIdx.x * 8 + 7] = tacc[1]; }
#endif
    if (tid == 0) {   // the last CTA to finish resets the counters for the next call (after this CTA's scout released everything)
      { WD_DECL(9) while (*reinterpret_cast<volatile int*>(&S.scout_done) == 0) { __nanosleep(100); WD_TICK(9, p.ctrl) } }
      __threadfence();
      const int f = atomicAdd(p.ctrl + C_FIN, 1);
      if (f == G - 1) {
        for (int i = 0; i < 64; i++) { p.ctrl[C_CNT13 + i] = 0; p.ctrl[C_ROWS + i] = 0; p.ctrl[C_CNT2 + i] = 0; }
        p.ctrl[C_FIN] = 0; p.ctrl[C_TRF] = 0; p.ctrl[C_POOL] = G;
        __threadfence();
      }
      MST(4);
    }
  }
}

}  // namespace ms
using namespace ms;
// ------------------------------------------------------------------ host
static void encode_maps(CUtensorMap* maps, const torch::Tensor& w1, const torch::Tensor& w2, const torch::Tensor& xp, const torch::Tensor& h1) {
  PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  cudaDriverEntryPointQueryResult q;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
  TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
  for (int b = 0; b < 2; b++) {
    const torch::Tensor& w = b == 0 ? w1 : w2;
    const cuuint64_t blocks = (cuuint64_t)(w.numel() / (16 * GRAN));   // [expert x unit16 x granule] blocks of 16 m-tiles
    cuuint64_t dims[3] = {GRAN / 8, 16, blocks};
    cuuint64_t strides[2] = {GRAN, 16 * GRAN};
    cuuint32_t es[3] = {1, 1, 1};
    for (int rc = 1; rc < 3; rc++) {
      cuuint32_t box[3] = {GRAN / 8, (cuuint32_t)(4 << rc), (cuuint32_t)(rc == 2 ? 1 : 4)};
      CUresult r = enc(maps + (b == 0 ? TM_W1 : TM_W2) + rc, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (w) failed ", (int)r);
    }
  }
  for (int b = 0; b < 2; b++) {
    const torch::Tensor& x = b == 0 ? xp : h1;
    const cuuint64_t rows = (cuuint64_t)x.size(0);
    cuuint64_t dims[3] = {64, rows, 64};
    cuuint64_t strides[2] = {(cuuint64_t)HD * 2, 128};
    cuuint32_t es[3] = {1, 1, 1};
    for (int npc = 0; npc < 8; npc++) {
      const int np = 8 * (npc + 1);
      const int rc = np >= 24 ? 2 : 1;
      cuuint32_t box[3] = {64, (cuuint32_t)np, (cuuint32_t)(rc == 2 ? 2 : 8)};
      CUresult r = enc(maps + TM_B + 8 * b + npc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (b) failed ", (int)r);
    }
  }
}

constexpr int SMEM = NS * STAGE + (int)sizeof(Shared);
#ifdef MS_TRACE
static unsigned long long* g_dbg = nullptr;
#endif
void moes_trace(torch::Tensor dbg) {
#ifdef MS_TRACE
  g_dbg = (unsigned long long*)dbg.data_ptr<int64_t>();
#endif
}

void moes_reset(torch::Tensor ctrl, int64_t grid) {   // counters at rest: zero, the claim counter at the grid size
  cudaMemsetAsync(ctrl.data_ptr(), 0, C_SIZE * 4, at::cuda::getCurrentCUDAStream());
  const int g = (int)grid;
  cudaMemcpyAsync(ctrl.data_ptr<int>() + C_POOL, &g, 4, cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream());
  cudaStreamSynchronize(at::cuda::getCurrentCUDAStream());
}

void moes_maps(torch::Tensor tmaps, torch::Tensor w1, torch::Tensor w2, torch::Tensor xp, torch::Tensor h1) {
  // tmaps: uint8 [22 * 128] device buffer
  TORCH_CHECK(tmaps.numel() >= 22 * 128, "tmaps too small");
  CUtensorMap host[22];
  encode_maps(host, w1, w2, xp, h1);
  cudaMemcpyAsync(tmaps.data_ptr(), host, sizeof(host), cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream());
  cudaStreamSynchronize(at::cuda::getCurrentCUDAStream());
}

void moes_forward(torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2,
                  torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor xp, torch::Tensor h1, torch::Tensor z,
                  torch::Tensor ss, torch::Tensor sched, torch::Tensor ctrl, torch::Tensor tmaps, torch::Tensor out, int64_t grid, int64_t flags) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moes_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    init = true;
  }
  Params p;
  p.w1 = (const uint8_t*)w1.data_ptr(); p.w2 = (const uint8_t*)w2.data_ptr();
  p.pn = (const __nv_bfloat16*)pn.data_ptr();
  p.ids = ids.data_ptr<int>(); p.wts = wts.data_ptr<float>(); p.ls_ptr = ls.data_ptr<int>();
  p.gs1 = gs1.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>(); p.postw = postw.data_ptr<float>();
  p.xp = (__nv_bfloat16*)xp.data_ptr(); p.h1 = (__nv_bfloat16*)h1.data_ptr(); p.z = (__nv_bfloat16*)z.data_ptr();
  p.ss = ss.data_ptr<float>(); p.sched = sched.data_ptr<int>(); p.ctrl = ctrl.data_ptr<int>();
  p.tmaps = (const CUtensorMap*)tmaps.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = (unsigned long long*)out.data_ptr();   // MS_TRACE builds pass a dedicated buffer through moes_trace
#ifdef MS_TRACE
  p.dbg = g_dbg;
#endif
  p.T = (int)pn.size(0);
  p.grid = (int)grid;
  TORCH_CHECK(p.T <= 256 && sched.numel() >= SH_SIZE && ctrl.numel() >= C_SIZE, "moes: sizes");
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = SMEM; cfg.stream = stream;
    cfg.attrs = attr; cfg.numAttrs = (flags & 2) ? 0 : 1;   // flags bit 1: launch without the PDL attribute
    cudaError_t e = cudaLaunchKernelEx(&cfg, moes_kernel, p);
    TORCH_CHECK(e == cudaSuccess, "moes launch: ", cudaGetErrorString(e));
  }
}
'''

CPP = """
void moes_trace(torch::Tensor dbg);
void moes_reset(torch::Tensor ctrl, int64_t grid);
void moes_maps(torch::Tensor tmaps, torch::Tensor w1, torch::Tensor w2, torch::Tensor xp, torch::Tensor h1);
void moes_forward(torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2,
                  torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor xp, torch::Tensor h1, torch::Tensor z,
                  torch::Tensor ss, torch::Tensor sched, torch::Tensor ctrl, torch::Tensor tmaps, torch::Tensor out, int64_t grid, int64_t flags);
"""


def source():
    return SRC.replace("__WGMMA__", WG).replace("__DISPATCH__", DISPATCH)


if __name__ == "__main__":
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moes_src.cu"), "w").write(source())
    print("wrote moes_src.cu", len(source()))
