// wqx (agent_m128b, Oct 28): m <= 128 GEMM on the 12-bit compressed BF16 weights (natural-k units: compress_nat +
// wg_units(units, 2), stream order per K rank: scratch/agent_m128/wqg_host.py wqg_stream), wgmma m64n128k16 with
// A = decoded weights in registers, B = x tile (TMA, 128B swizzle, all 128 tokens; rows past m are stale and only
// feed tokens >= m, which are never stored).
// CTA = 128 weight rows x all 128 tokens over one of S K ranges (S = 1, or S = 2 on a cluster pair). 2 consumer
// warpgroups (64 rows each, every k-block of the range: no K-phase sum) at 240 registers + 1 producer warpgroup (24).
// Per consumer warpgroup: two A buffers; while group j runs on A[j & 1], k-block j + 1 (raw unit already in
// registers) is decoded into A[(j + 1) & 1] BETWEEN the 4 wgmma issues of group j (the issue of wgmma i + 1 blocks
// until wgmma i starts, so the decode rides in that shadow), then k-block j + 2's raw unit is loaded (LDS).
// S = 2 epilogue: CTA c (cluster rank) owns tokens 64c .. 64c + 63; every consumer thread sends the 32 accumulators of
// the other token half to the same thread of the partner (st.async into a dedicated 32 KB receive buffer, mbarrier
// complete_tx), adds the partner's 32 FP32 values to its own, converts once to BF16 and the warpgroup TMA-stores its
// 64 rows x 64 tokens. No partial is ever summed in BF16.
// Loop (per consumer warpgroup, DP = 2): issue group j on A[j & 1], then wait<1> (group j - 1 retired), decode k-block
// j + 1 (raw unit loaded one k-block earlier) into A[(j + 1) & 1], patch its escapes, release its W slot and load k-block
// j + 2's raw unit. The x / W "full" barriers of k-blocks j + 1 / j + 2 are probed with a non-blocking test_wait right
// after the fence of group j (their smem round trip overlaps the wgmma issue); only a failed probe waits later.
// ABL (diagnostics, inexact unless only exact options are set): 1 no wgmma, 2 no x data, 4 fake decode input (no LDS),
// 8 no W data, 16 no K-split reduction (own half stored), 32 NOWAIT (no consumer barrier waits / arrives, producers
// load nothing), 64 no decode ALU (A = raw words), 256 no escape patch; exact options: 2048 no early test_wait probes,
// 4096 UB = 2 (two k-blocks per wgmma group: 8 wgmma per commit; needs an even k-block count per K rank),
// 8192 IL (decode of the next group interleaved between the wgmma issues), 65536 DS (direct BF16 stores),
// 131072 ST (stmatrix tile in an old W slot, S = 2), 262144 CH = 2 (2 k-blocks per ring slot), 524288 JT (escape
// patch by jump table). Diagnostics: 1048576 WATCH (W / x chunk arrival stamps, dbg rows of 160),
// exact options 2097152 EV (escape test by mask shift + warp vote), 4194304 EQ (2-deep record queue), 8388608 STAG
// (staggered W start), 16384 no full-barrier waits /
// probes in the loop (empty arrives kept), 32768 (with NOWAIT) early probes issued but ignored.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif

namespace wqx {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV uint32_t mbar_test(uint32_t bar, uint32_t phase) {   // non-blocking probe: 1 if the phase with this parity completed
  uint32_t r;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r;
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {   // acquire at cluster scope (data pushed by the partner CTA)
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV float4 lds128f(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
DEV uint32_t lds16(uint32_t a) { unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return (uint32_t)v; }
DEV void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
DEV void sts16(uint32_t a, uint32_t v) { asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"((unsigned short)v) : "memory"); }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B (8 rows of 128 B)
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV uint64_t make_desc32(uint32_t saddr) {   // K-major, 32B swizzle (16 k per row), SBO = 256 B (8 rows of 32 B)
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(256 >> 4) << 32;
  d |= (uint64_t)3 << 62;
  return d;
}
DEV void sts128z(uint32_t a) { asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(a), "r"(0u) : "memory"); }
DEV void bulk_s2c(uint32_t dst_cl, uint32_t src, uint32_t bytes, uint32_t bar_cl) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cl), "r"(src), "r"(bytes), "r"(bar_cl) : "memory");
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void st_async4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

constexpr int NCW = 8, WB = NCW * 1536, XT = 128 * 128, HALF = 16384;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqg_stream(wg_units(units, 2), starts))
  const uint32_t* esc;           // plan_wqx: [RT * S * 8][44]
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
  __nv_bfloat16* out;            // [m, N] (DS: direct stores)
  int nsub;                      // XM: 32-token x sub-boxes per tile (ceil(m / 32))
  const __nv_bfloat16* x;        // XPF: x [m, K] (token rows prefetched into L2 at kernel start)
  int K;
  float* stg;                    // S = 4: LL staging [RT][4 dest][2 src slot][2 h][128 t][16 x (FP32 data, epoch)]
  unsigned* tick;                // S = 4: per-CTA call counters [G] (epoch), monotonic, zeroed once
  unsigned* flg;                 // S = 4: per (CTA, warpgroup) release flags [G][2] (= epoch once its staging is written)
};

template <int WS, int XS, int CH = 1, bool NORECV = false, int RB = 2 * 16384>
struct Geo {   // CH = k-blocks per ring slot (x and W); NORECV: no receive buffer (no-reduction diagnostic with ST); RB: receive bytes
  static constexpr int XR = XS * XT * CH, WR = WS * WB * CH;
  static constexpr int RECS = NCW * 176;   // per consumer warp: 32 linked records, 8 first-index words, 2 mask words, 2 pad
  static constexpr int RECV = NORECV ? 0 : RB;                 // [2 warpgroups][parts][128 threads][16 B]; also the store tiles
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 16 + 1 + 3; // x full/empty, W full/empty, records, receive [2][8], epoch, VEB stash + rfree[2]
  static constexpr int OFF_EPW = OFF_BAR + NBAR * 8;
  static constexpr int SMEM = 1024 + OFF_EPW + 16;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 384, RCONS = 240;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap,
     const __grid_constant__ CUtensorMap xmap2) {
  // CH (ABL 262144): 2 consecutive k-blocks per x / W ring slot (one barrier wait / probe / arrive per 2 k-blocks, 24 KB
  // W bulk copies; W stream order wqg_stream(.., GW = 2)); WS / XS then count 2-k-block slots
  constexpr int CH = (ABL & 262144) ? 2 : 1;
  constexpr bool NORECV = (ABL & 16) && (ABL & 131072);
  using GG = Geo<WS, XS, CH, NORECV, 32768>;
  // WATCH (ABL 1048576, diagnostic): two idle producer-warpgroup threads stamp the arrival (globaltimer) of every W / x
  // chunk into dbg[b][16 + c] / dbg[b][80 + c] (dbg rows of 160 words; the host allocates them)
  constexpr bool WATCH = ABL & 1048576;
  constexpr bool XPF = ABL & 4096;        // exact option: x rows prefetched into L2 at kernel start
  constexpr bool STAG = ABL & 8388608;   // exact option: staggered W start (chunk 0 first, rest of the ring after it lands)
  // PR (ABL 1073741824, with ST): pipelined receive: one barrier per 2 KB part of the partner's data; each part is added,
  // and every 2 parts converted + stmatrix'ed, as soon as they land (overlaps the DSMEM transfer)
  constexpr bool PR = (ABL & 1073741824) && (ABL & 131072);
  // R0 (ABL 1024, S >= 4): pair 0 reads both token halves (the other pairs only write): with more k-blocks for ranks
  // 0, 1 (skewed K boundaries) the writers finish early and their LL data is waiting when the readers get there
  constexpr bool R0 = ABL & 1024;
  // A2A (ABL 128, S = 4): symmetric all-to-all split-K exchange. CTA ks of a row tile owns token quarter ks; every
  // consumer thread sends quarter ks ^ 1 to its cluster partner (DSMEM st.async) and the other pair's two quarters
  // through L2 staging (plain FP32 stores, then one release flag per warpgroup and destination, CUTLASS-barrier
  // style); the receiver adds the 4 contributions in rank order (deterministic) and rounds once to BF16. No skew.
  constexpr bool A2A = (ABL & 128) && S == 4 && !(ABL & 512);   // (ABL 128 with PL selects PLT instead)
  // PL (ABL 512, S = 4 with R0): the R0 one-way cross-pair exchange as plain FP32 + one release flag per warpgroup
  // instead of LL words: the writer pair finishes early (skew), so its store-completion fence is hidden behind the
  // readers' extra k-blocks; readers poll one flag and read half the bytes of the LL scheme
  constexpr bool PL = (ABL & 512) && S == 4;
  // PLT (ABL 512 | 128): the PL writers stage their pair sum in their own receive slots and publish it with one TMA
  // bulk store per warpgroup (bulk wait + proxy fence + release flag) instead of 8 st.global.cg per thread + fence.acq_rel
  constexpr bool PLT = PL && (ABL & 128);
  static_assert(!PL || (R0 && !A2A), "PL: R0 reader pair, not A2A");
  static_assert(!A2A || !R0, "A2A is symmetric (no R0 reader pair)");
  constexpr int DBGW = WATCH ? 160 : 16;
  static_assert(S == 1 || S == 2 || S == 4 || S == 6, "wqx: S = 1, 2, 4 or 6");
  static_assert(S < 4 || ((ABL & 131072) && !(ABL & (16 | 1048576 | 536870912 | 1073741824 | 65536 | 16777216))),
                "S >= 4 needs ST and no no-reduction / WATCH / XM / PR / DS / DSW (the epoch helper uses warp 10)");
  constexpr bool NOW = ABL & 32;
  // VEB (ABL 8192; the bit of the dropped IL option): no escape work by the consumers inside the loop (in the H200
  // regime any consumer-side escape work there - patch or x stash - costs ~1 us, H100 L2H; scattered cp.async gathers
  // of x from global cost far more). Producer warp 11 (stash warp) copies each escape's x column (128 tokens) out of its
  // landed x ring slot into the idle receive area and is a third xempty arrival (the slot cannot be refilled before);
  // after the loop each warpgroup adds w x - v x for its escapes: B = a duplicated-x tile written into a free x ring
  // slot, A = (w, -v) pairs, one RS wgmma per 8 escapes (exact, fused, as rd VE); a second cluster phase among the
  // consumers then guards the receive area. Consumers never wait for the records before k-block 0. Records
  // (plan_wqx_veb): per warpgroup [32][row | kk << 6 | n << 12, hb | lb << 8], k-block mask, count (272 B each).
  constexpr bool VEB = ABL & 8192;
  static_assert(!VEB || ((ABL & 134217728) && !(ABL & (1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 536870912 | 1048576))), "VEB: LF pipeline, real x loads, stash warp 11 free, pair exchange (S <= 2 or PL)");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recv = sb + GG::OFF_RECV, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [2][8]: per consumer warpgroup (the partner's half of its tile); PR: per 2 KB part
  uint64_t* epbar = rbar + 16;    // S = 4: the call epoch is in smem (epw)
  uint64_t* stbar = epbar + 1;    // VEB: the stash warp copied every escape x column
  uint64_t* rfree = stbar + 1;    // VEB [2]: the partner's warpgroup h finished reading its receive half (remote arrive)
  uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQX_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
  if (tid == 0) {
    WQX_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
  }
  // XM (ABL 536870912): every x tile is loaded as 32-token sub-boxes (xmap2) issued by 3 producer warps (9, 10, 11) on
  // one barrier (a single issuing thread caps a shared small L2 footprint at ~7 TB/s on H100)
  constexpr bool XM = ABL & 536870912;
  static_assert(!(XM && WATCH), "XM uses the watcher warps");
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const int xi = warp - (NCW + 1);   // XM issuer index (0..2) for warps 9..11
  const int NCH = KBc / CH;                       // ring slots (chunks) of this CTA
  const size_t wstride = (size_t)p.RT * S * WB * CH;
#ifdef WQX_L2H
  const uint8_t* wsrc = p.w;   // diagnostic (wrong output): every CTA streams CTA 0's W chunks (L2 hits, no DRAM bound)
#else
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * CH;
#endif
  uint64_t pol = 0;
  auto wload = [&](const int c) {   // chunk c = k-blocks c CH .. c CH + CH - 1
    const int slot = c % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB * CH);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB * CH, wsrc + (size_t)c * wstride, WB * CH, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int c) {
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    if constexpr (XM) {
      mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
      for (int sb = 0; sb < 4 * CH; sb++)
        if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
      return;
    }
    mbar_expect_tx(bar, p.xtb * CH);
#pragma unroll
    for (int u = 0; u < CH; u++) tma_2d(xring + (slot * CH + u) * XT, &xmap, (kb0 + c * CH + u) * 64, 0, bar);
  };
  auto xload_part = [&](const int c, const int who) {   // XM steady state: issuer who's share of chunk c
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (who == 0) mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
    for (int sb = who; sb < 4 * CH; sb += 3)
      if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if constexpr (XPF) {
      // XPF (ABL 4096): x token rows b, b + G, .. into L2 before the W burst (x's first DRAM misses otherwise queue
      // behind ~12 MB of initial W requests and the x ring lags W by ~1 us for the whole loop)
      for (int r = b; r < p.m; r += (int)gridDim.x)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x + (size_t)r * p.K), "r"((uint32_t)(p.K * 2)) : "memory");
    }
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 44), GG::RECS, s2u(recbar));
    if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < NCH; c++) wload(c);
  }
  if (xprod) {
#ifdef WQX_VEB_NOWARP
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }   // diagnostic: no stash warp
#else
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), VEB ? 3 : 2); }   // VEB: + stash warp
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (XM) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap2) : "memory");
    if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);
  }
  if (tid == 0) {
    // receive barriers: the partner's 16 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      if constexpr (PR) {
        for (int k = 0; k < 8; k++) {
          mbar_init(s2u(&rbar[8 * i + k]), 1);
          mbar_expect_tx(s2u(&rbar[8 * i + k]), (S == 2 && !(ABL & 16)) ? HALF / 8 : 0);
        }
      } else {
        mbar_init(s2u(&rbar[8 * i]), 1);
        mbar_expect_tx(s2u(&rbar[8 * i]), (S >= 2 && !(ABL & 16)) ? (A2A ? HALF / 2 : HALF) : 0);
      }
    }
    if (S >= 4) mbar_init(s2u(epbar), 1);
    if (VEB) { mbar_init(s2u(stbar), 1); mbar_init(s2u(&rfree[0]), 1); mbar_init(s2u(&rfree[1]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S >= 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (S >= 4 && warp == NCW + 2 && lane == 0) {
      // call epoch: this CTA's call count (all CTAs of a row tile run the same calls: equal epochs)
      const unsigned ep = atomicAdd(p.tick + b, 1u) + 1u;
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(s2u(epw)), "r"(ep) : "memory");
      asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epbar)) : "memory");
    }
    if (!NOW) {
      if (wprod) {
        if constexpr (STAG) {   // the rest of the initial W ring only after chunk 0 landed (first chunks arrive sooner)
          mbar_wait(s2u(&wfull[0]), 0);
          for (int c = 1; c < WS && c < NCH; c++) wload(c);
        }
        for (int c = WS; c < NCH; c++) {
          mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
          wload(c);
        }
      } else if (XM && lane == 0 && xi >= 0 && xi < 3 && !(ABL & 2)) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload_part(c, xi);
        }
      } else if (xprod) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload(c);
        }
      } else if (VEB && warp == NCW + 3) {
        // VEB stash warp: copy every escape's x column (128 tokens) out of its landed x ring slot into the B tiles of the
        // correction in the idle receive area, before the slot can be refilled (third xempty arrival), then signal stbar
#ifdef WQX_VEB_NOWARP
        if constexpr (false) {   // diagnostic: no stash warp (xempty count 2; wrong correction values)
#else
        {
#endif
        mbar_wait(s2u(recbar), 0);
        // per-CTA list (plan_wqx_veb words 136..199, sorted by k-block) and per-k-block start indices (words 200..264):
        // one batch of up to 2 escapes = 8 independent LDS then 8 STS, so a chunk costs ~3 smem round trips; the
        // xempty arrival (which gates the slot's refill) follows the batch loads of the chunk
        const uint32_t fl = recs + 136u * 4u, ksw = recs + 200u * 4u;
        const uint32_t lrow = (uint32_t)lane * 128u, l7 = (uint32_t)(lane & 7);
        // VEB data in warpgroup h's own receive half (recv + 16 KB h, filled by the partner only after this warpgroup's
        // rfree handshake): B tiles [2 sub-blocks][128 t][16 k] (32B swizzle, 4 KB each) at +0, A tables
        // [sub-block][w | -v][128 threads][4 regs] (2 KB each) at +8 KB
        for (int c = 0; c < NCH; c++) {
          const int sl = c % XS;
          const int i0 = (int)lds32(ksw + (uint32_t)(c * CH) * 4u), i1 = (int)lds32(ksw + (uint32_t)((c + 1) * CH) * 4u);
          mbar_wait(s2u(&xfull[sl]), (uint32_t)((c / XS) & 1));
#ifdef WQX_VEB_NOCOPY
          if constexpr (false)   // diagnostic: the stash warp only gates the slots (wrong correction values)
#endif
          for (int i = i0; i < i1; i += 2) {
            const bool two = i + 1 < i1;
            const uint32_t w0 = lds32(fl + (uint32_t)i * 4u), w1 = two ? lds32(fl + (uint32_t)(i + 1) * 4u) : w0;
            const uint32_t sb0 = xring + (uint32_t)((sl * CH + (int)((w0 >> 12) & 63u) - c * CH) * XT);
            const uint32_t sb1 = xring + (uint32_t)((sl * CH + (int)((w1 >> 12) & 63u) - c * CH) * XT);
            const uint32_t k0 = (w0 >> 6) & 63u, k1 = (w1 >> 6) & 63u;
            const uint32_t A0 = sb0 + lrow + ((((k0 >> 3) ^ l7) & 7u) << 4) + (k0 & 7u) * 2u;
            const uint32_t A1 = sb1 + lrow + ((((k1 >> 3) ^ l7) & 7u) << 4) + (k1 & 7u) * 2u;
            const uint32_t e0 = (w0 >> 1) & 31u, e1 = (w1 >> 1) & 31u, l2 = ((uint32_t)lane >> 2) & 1u;
            const uint32_t D0 = recv + (w0 & 1u) * 16384u + (e0 >> 4) * 4096u + (uint32_t)lane * 32u + (((((e0 & 15u) >> 3) ^ l2) & 1u) << 4) + (e0 & 7u) * 2u;
            const uint32_t D1 = recv + (w1 & 1u) * 16384u + (e1 >> 4) * 4096u + (uint32_t)lane * 32u + (((((e1 & 15u) >> 3) ^ l2) & 1u) << 4) + (e1 & 7u) * 2u;
            const uint32_t a0 = lds16(A0), a1 = lds16(A0 + 4096u), a2 = lds16(A0 + 8192u), a3 = lds16(A0 + 12288u);
            const uint32_t b0 = lds16(A1), b1 = lds16(A1 + 4096u), b2 = lds16(A1 + 8192u), b3 = lds16(A1 + 12288u);
            sts16(D0, a0); sts16(D0 + 1024u, a1); sts16(D0 + 2048u, a2); sts16(D0 + 3072u, a3);   // rows t = lane + 32 i
            sts16(D1, b0); sts16(D1 + 1024u, b1); sts16(D1 + 2048u, b2); sts16(D1 + 3072u, b3);   // two == false: same again
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(s2u(&xempty[sl]));
        }
        __syncwarp();
        }
        {   // tail work (the last chunk landed ~2 chunks before the consumers finish): zero the unused B columns of each
            // warpgroup's last sub-block, zero the used A tables, then write the escapes' (w, -v) entries
          const uint32_t b7 = p.base4 & 0x7Fu, l2 = ((uint32_t)lane >> 2) & 1u;
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            const uint32_t vr = recs + (uint32_t)(hh * 272), half = recv + (uint32_t)(hh * 16384);
            const int ne = (int)lds32(vr + 264u);
            if (ne > 0) {
              const int sbl = (ne - 1) >> 4;
              const uint32_t tb = half + (uint32_t)(sbl * 4096) + (uint32_t)lane * 32u;
              for (int k = ne - sbl * 16; k < 16; k++) {
                const uint32_t ad = tb + (((((uint32_t)k >> 3) ^ l2) & 1u) << 4) + ((uint32_t)k & 7u) * 2u;
                sts16(ad, 0u); sts16(ad + 1024u, 0u); sts16(ad + 2048u, 0u); sts16(ad + 3072u, 0u);
              }
              for (int j = 0; j < (sbl + 1) * 8; j++) sts128z(half + 8192u + (uint32_t)(j * 32 + lane) * 16u);   // 4 KB per sub-block
            }
          }
          __syncwarp();
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            const uint32_t vr = recs + (uint32_t)(hh * 272);
            if (lane < (int)lds32(vr + 264u)) {   // lane = escape index e of warpgroup hh
              const uint2 r_ = lds64(vr + (uint32_t)(lane * 8));
              const uint32_t row = r_.x & 63u, hb = r_.y & 0xFFu, lb = (r_.y >> 8) & 0xFFu;
              const uint32_t i = (uint32_t)lane & 15u, sb = (uint32_t)lane >> 4;
              const uint32_t th = (row >> 4) * 32u + (row & 7u) * 4u + ((i & 7u) >> 1);
              const uint32_t reg = ((i >> 3) << 1) | ((row >> 3) & 1u);
              const uint32_t aw = recv + (uint32_t)(hh * 16384) + 8192u + sb * 4096u + th * 16u + reg * 4u + (i & 1u) * 2u;
              sts16(aw, (hb << 8) | lb);                                              // w
              sts16(aw + 2048u, ((((hb & 0x80u) | b7) << 8) | lb) ^ 0x8000u);         // -v (decoded value, sign flipped)
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // B tiles: generic writes -> async-proxy reads (wgmma)
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(stbar)) : "memory");
      } else if (WATCH && p.dbg && lane == 0 && (warp == NCW + 2 || warp == NCW + 3)) {
        const bool wx = warp == NCW + 2;   // warp 10: W chunks, warp 11: x chunks
        for (int c = 0; c < NCH && c < 64; c++) {
          const int n_ = wx ? WS : XS;
          mbar_wait(s2u(wx ? &wfull[c % n_] : &xfull[c % n_]), (uint32_t)((c / n_) & 1));
          long long t_;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
          p.dbg[b * DBGW + (wx ? 16 : 80) + c] = t_;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  // Ring state is kept incrementally (slot, phase per CH-k-block chunk) instead of j % XS arithmetic on the chain.
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 176;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;   // em: warp-uniform mask of local k-blocks with escapes
  uint32_t nxrec = 0xFFFFFFFFu;                        // EQ: the lane's record after myrec (loaded one event ahead)
  uint32_t A0[16], A1[16];
  uint4 wr[3];
  // LF (ABL 134217728): raw units double-buffered (wq2[k-block parity]), the LDS of k-block j + 2 issued right after the
  // fence of step j (wgmma.fence waits for in-flight register loads: an LDS at the end of a step stalls the next fence)
  constexpr bool LF = ABL & 134217728;
  // RQ (ABL 268435456): the lane's next escape records in registers q0..q3 (no LDS at an escape event; refill only for
  // lanes with more than 4 records)
  constexpr bool RQ = (ABL & 268435456) && false;   // (RQ retired: bit 268435456 is now FCS, the final cluster sync)
  uint4 wq2[LF ? 2 : 1][3];
  uint32_t q0 = 0xFFFFFFFFu, q1 = 0xFFFFFFFFu, q2 = 0xFFFFFFFFu, q3 = 0xFFFFFFFFu;
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_unit = [&](const uint32_t slot, const int sub, const int j) {   // k-block j = sub-th of the chunk in slot
    if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int sub, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  // decode the raw unit w (default: wr) into Ab (4 slices of 16 k)
  auto decw = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) {
      const uint32_t lg = s_ == 0 ? w[0].x : s_ == 1 ? w[0].y : s_ == 2 ? w[0].z : w[0].w;
      const uint32_t lg8 = s_ == 0 ? w[1].x : s_ == 1 ? w[1].y : s_ == 2 ? w[1].z : w[1].w;
      const uint32_t cw = s_ == 0 ? w[2].x : s_ == 1 ? w[2].y : s_ == 2 ? w[2].z : w[2].w;
      if constexpr (ABL & 64) {
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 0]) : "r"(lg));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 1]) : "r"(lg8));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 2]) : "r"(cw));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 3]) : "r"(lg ^ cw));
      } else {
        HG2(cw, b4, hg, hg8)
        Ab[4 * s_ + 0] = prmt(lg, hg, 0x5140);
        Ab[4 * s_ + 1] = prmt(lg8, hg8, 0x5140);
        Ab[4 * s_ + 2] = prmt(lg, hg, 0x7362);
        Ab[4 * s_ + 3] = prmt(lg8, hg8, 0x7362);
      }
    }
  };
  auto dec = [&](uint32_t (&Ab)[16]) { decw(Ab, wr); };
  // patch this lane's escapes of k-block j into Ab. Records (scratch/agent_m128b/wqx_host.py plan_wqx):
  // n | same << 8 | elem << 13 | hb << 18 | next << 26 (same = the lane's next record has the same n: only then is the
  // next record's LDS waited on here)
  // EV (ABL 2097152): the warp-uniform mask is consumed by a per-k-block shift and a warp vote (uniform branch: no
  // convergence barrier on the common path); the per-lane record test only runs inside
  constexpr bool EV = ABL & 2097152;
  constexpr bool EQ = ABL & 4194304;   // EQ: 2-deep per-lane record queue (no LDS stall per escape event)
  // EC (ABL 33554432): converged patch: a warp-vote-driven uniform loop in which every lane runs the predicated select
  // (no divergent branch / reconvergence per escape event)
  constexpr bool EC = ABL & 33554432;
  auto patch = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (VEB) return;
    if constexpr (RQ && !(ABL & 256)) {
      const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
      if ((em & 1u) && (q0 & 0xFFu) == (uint32_t)j) {
        uint32_t more;
        do {
          const int e = (q0 >> 13) & 31;
          const uint32_t hb = (q0 >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int r = 0; r < 16; r++)
            if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          more = (q0 >> 8) & 1u;
          q0 = q1; q1 = q2; q2 = q3;
          const uint32_t nx = q2 >> 26;   // refill: the record after the new q2 (lanes with > 4 records only)
          q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
      return;
    }
    if constexpr (EC && !(ABL & 256)) {
      if (!__any_sync(0xffffffffu, (myrec & 0xFFu) == (uint32_t)j)) return;
      bool hit = (myrec & 0xFFu) == (uint32_t)j;
      while (true) {
        const uint32_t e = (myrec >> 13) & 31u;
        const uint32_t sel = hit ? (e >> 1) : 99u;          // 99: no register selected
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1u) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1u) ? (hb << 24) : (hb << 8);
        // predicated lop3 per register (inline asm: no runtime-indexed access for NVVM to turn into local memory)
#define WQX_PU(r) asm("{ .reg .pred q; setp.eq.u32 q, %1, " #r "; @q lop3.b32 %0, %0, %2, %3, 0xEA; }" : "+r"(Ab[r]) : "r"(sel), "r"(msk), "r"(val));
        WQX_PU(0) WQX_PU(1) WQX_PU(2) WQX_PU(3) WQX_PU(4) WQX_PU(5) WQX_PU(6) WQX_PU(7)
        WQX_PU(8) WQX_PU(9) WQX_PU(10) WQX_PU(11) WQX_PU(12) WQX_PU(13) WQX_PU(14) WQX_PU(15)
#undef WQX_PU
        const bool more = hit && ((myrec >> 8) & 1u);
        if (hit) {
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        }
        if (!__any_sync(0xffffffffu, more)) break;
        hit = more;
      }
      return;
    }
    if constexpr (!(ABL & 256)) {
      bool hit;
      if constexpr (EV) {
        hit = __any_sync(0xffffffffu, em0 & 1u);
        em0 = (em0 >> 1) | (em1 << 31); em1 >>= 1;
        if (!hit) return;
        hit = (myrec & 0xFFu) == (uint32_t)j;
      } else {
        const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
        hit = (em & 1u) && (myrec & 0xFFu) == (uint32_t)j;
      }
      if (hit) {
        uint32_t more;
        do {
          const int e = (myrec >> 13) & 31;
          const uint32_t hb = (myrec >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
          if constexpr (ABL & 524288) {   // JT: brx.idx jump table on the register index (one LOP3 per case)
            const uint32_t ri = (uint32_t)(e >> 1);
            asm volatile("{\n"
                "T%=: .branchtargets L0%=, L1%=, L2%=, L3%=, L4%=, L5%=, L6%=, L7%=, L8%=, L9%=, L10%=, L11%=, L12%=, L13%=, L14%=, L15%=;\n"
                "brx.idx %16, T%=;\n"
                "L0%=: lop3.b32 %0, %0, %17, %18, 0xEA; bra.uni E%=;\n"
                "L1%=: lop3.b32 %1, %1, %17, %18, 0xEA; bra.uni E%=;\n"
                "L2%=: lop3.b32 %2, %2, %17, %18, 0xEA; bra.uni E%=;\n"
                "L3%=: lop3.b32 %3, %3, %17, %18, 0xEA; bra.uni E%=;\n"
                "L4%=: lop3.b32 %4, %4, %17, %18, 0xEA; bra.uni E%=;\n"
                "L5%=: lop3.b32 %5, %5, %17, %18, 0xEA; bra.uni E%=;\n"
                "L6%=: lop3.b32 %6, %6, %17, %18, 0xEA; bra.uni E%=;\n"
                "L7%=: lop3.b32 %7, %7, %17, %18, 0xEA; bra.uni E%=;\n"
                "L8%=: lop3.b32 %8, %8, %17, %18, 0xEA; bra.uni E%=;\n"
                "L9%=: lop3.b32 %9, %9, %17, %18, 0xEA; bra.uni E%=;\n"
                "L10%=: lop3.b32 %10, %10, %17, %18, 0xEA; bra.uni E%=;\n"
                "L11%=: lop3.b32 %11, %11, %17, %18, 0xEA; bra.uni E%=;\n"
                "L12%=: lop3.b32 %12, %12, %17, %18, 0xEA; bra.uni E%=;\n"
                "L13%=: lop3.b32 %13, %13, %17, %18, 0xEA; bra.uni E%=;\n"
                "L14%=: lop3.b32 %14, %14, %17, %18, 0xEA; bra.uni E%=;\n"
                "L15%=: lop3.b32 %15, %15, %17, %18, 0xEA;\n"
                "E%=:\n}\n"
                : "+r"(Ab[0]), "+r"(Ab[1]), "+r"(Ab[2]), "+r"(Ab[3]), "+r"(Ab[4]), "+r"(Ab[5]), "+r"(Ab[6]), "+r"(Ab[7]),
                  "+r"(Ab[8]), "+r"(Ab[9]), "+r"(Ab[10]), "+r"(Ab[11]), "+r"(Ab[12]), "+r"(Ab[13]), "+r"(Ab[14]), "+r"(Ab[15])
                : "r"(ri), "r"(msk), "r"(val));
          } else {
#pragma unroll
            for (int r = 0; r < 16; r++)
              if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          }
          more = (myrec >> 8) & 1u;
          if constexpr (EQ) {
            // 2-deep queue: nxrec was loaded at the previous event (available); the load issued here is consumed only at
            // the lane's next event (no stall on the LDS here, unless two escapes share this k-block: "more")
            myrec = nxrec;
            const uint32_t nx = myrec >> 26;
            nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          } else {
            const uint32_t nx = myrec >> 26;
            myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          }
        } while (more);
      }
    }
  };
  constexpr bool NF = ABL & 16384;                            // diagnostic: no full waits / probes (arrives kept)
  constexpr bool EP = (!(ABL & 2048) && !NOW && !NF) || ((ABL & 32768) && NOW);
  Ring xc = {0, 0};          // x chunk of the current k-block
  Ring xr = {0, 0};          // next x chunk to release
  Ring wrl = {0, 0};         // next W chunk to release
  Ring wl = {0, 0};          // W chunk of the next k-block to load (LDS)
  uint32_t xok = 0, wok = 0; // early probes: x of the next chunk, W of the chunk loaded at the end of this step
  const uint32_t vrec = recs + (uint32_t)(h * 272);   // VEB: this warpgroup's records
  int vne = 0;
  // one k-block j (sub-index par = j % CH of its chunk, a literal at both call sites): group j on Ac, then decode k-block
  // j + 1 (raw unit in wr) into An, patch it, release its W chunk if complete, load k-block j + 2's raw unit
  auto step = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc;
        adv(x, XS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[wl.s]), wl.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {                                                 // k-block j - 1 closed its x chunk
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    dec(An);
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {                                                        // k-block j + 1 closed its W chunk
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
      if (j + 2 < KBc) {
        if (cfirst && !NOW && !NF && !(EP && wok)) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
        lds_unit(wl.s, par, j + 2);
        if (clast) adv(wl, WS);
      }
    }
  };
  // LF step: k-block j (sp = j & 1, a literal at both call sites)
  // late (literal): the W full wait for k-block j + 2 sits after the commit (used for the two peeled first steps, so the
  // first group only needs W chunk 0); otherwise before the fence (no branch between the commit and the LDS: ptxas then
  // hoists the LDS in between the wgmma issues)
  auto stepLF = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par, const int sp, const bool late) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    const uint32_t wok_now = wok;   // probe result for the chunk of k-block j + 2 (taken at the previous cfirst step)
    if (!late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc, w = wl;
        adv(x, XS); adv(w, WS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[w.s]), w.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    // raw unit of k-block j + 2, right after the issue (ptxas sinks wgmma.fence to the first wgmma, so an LDS placed
    // between them is waited on; here it has the whole decode / patch / barrier window to land before the next fence).
    // Its W full wait sits here too (not before the fence: the first group must not wait for chunk 1). Unconditional
    // LDS: past the last k-block it re-reads a valid slot (unused).
    if (late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[sp], wl.s, par, j + 2);
    if (clast) adv(wl, WS);
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    decw(An, wq2[1 - sp]);                                                 // k-block j + 1 (loaded at step j - 1)
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
    }
  };
  if (LF && KBc > 0) {
    // LF prologue: k-block 0 decoded into A0 (raw via wq2[0]), k-block 1's raw unit in wq2[1]
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[0], wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    if constexpr (!VEB) {   // VEB: no in-loop patch, the records are first needed after the peeled steps (no start wait)
      mbar_wait(s2u(recbar), 0);
      const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
      myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
      if constexpr (RQ) {
        q0 = myrec;
        uint32_t nx = q0 >> 26; q1 = (q0 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        nx = q1 >> 26; q2 = (q1 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        nx = q2 >> 26; q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      }
      em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    }
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; q0 = q1 = q2 = q3 = 0xFFFFFFFFu; em0 = 0; em1 = 0; }
    decw(A0, wq2[0]);
    patch(0, A0);
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_into(wq2[1], wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  } else if (KBc > 0) {
    // prologue: k-block 0 decoded into A0, k-block 1's raw unit loaded
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_unit(wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    if constexpr (EQ) { const uint32_t nx = myrec >> 26; nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu; }
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; nxrec = 0xFFFFFFFFu; em0 = 0; em1 = 0; }   // diagnostic: records ignored
    dec(A0);
    patch(0, A0);   // (EV: consumes mask bit 0; patch(j) is then called for j = 1, 2, .. in order)
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_unit(wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  }
  if (tid == 0) WQX_TS(1)
  long long lc0 = 0;   // loop cycles of thread 0 (dbg[b][15] in TL mode): precise per-CTA loop length
  if (tid == 0 && p.dbg) asm volatile("mov.u64 %0, %%clock64;" : "=l"(lc0) :: "memory");
  // two k-blocks per iteration, unconditionally (KBc even, checked on the host): a conditional second step made NVVM
  // carry the accumulators across the back-edge as integer registers, which ptxas answers by serializing every wgmma
  if constexpr (LF) {
    stepLF(0, A0, A1, 0, 0, true);
    stepLF(1, A1, A0, 1 % CH, 1, true);
  }
#pragma unroll 1
  for (int j0 = LF ? 2 : 0; j0 < KBc; j0 += 2) {
    if constexpr (LF) {
      stepLF(j0, A0, A1, 0, 0, false);
      stepLF(j0 + 1, A1, A0, 1 % CH, 1, false);
    } else {
      step(j0, A0, A1, 0);
      step(j0 + 1, A1, A0, 1 % CH);
    }
  }
  wg_wait<0>();
  if (tid == 0) WQX_TS(5)
  if constexpr (VEB) {
    // escape correction: A tables (w | -v pairs as two half-tables) and B tiles (x of the escape columns) were built in
    // the receive area by the stash warp; up to 2 sub-blocks of 16 escapes, two RS wgmmas each (+w x, then -v x)
    mbar_wait(s2u(stbar), 0);
    mbar_wait(s2u(recbar), 0);
    vne = (int)lds32(vrec + 264);
    if (tid == 0) WQX_TS(9)
    if (vne > 0) {   // uniform per warpgroup
      const uint32_t at = recv + (uint32_t)(h * 16384) + 8192u + (uint32_t)t * 16u, bt = recv + (uint32_t)(h * 16384);
      const uint4 w0 = lds128(at), v0 = lds128(at + 2048u);
      const uint32_t Aw0[4] = {w0.x, w0.y, w0.z, w0.w}, Av0[4] = {v0.x, v0.y, v0.z, v0.w};
      if (vne > 16) {
        const uint4 w1 = lds128(at + 4096u), v1 = lds128(at + 6144u);
        const uint32_t Aw1[4] = {w1.x, w1.y, w1.z, w1.w}, Av1[4] = {v1.x, v1.y, v1.z, v1.w};
        wg_fence();
        wgmma128(acc, Aw0, make_desc32(bt));
        wgmma128(acc, Av0, make_desc32(bt));
        wgmma128(acc, Aw1, make_desc32(bt + 4096u));
        wgmma128(acc, Av1, make_desc32(bt + 4096u));
        wg_commit();
      } else {
        wg_fence();
        wgmma128(acc, Aw0, make_desc32(bt));
        wgmma128(acc, Av0, make_desc32(bt));
        wg_commit();
      }
      wg_wait<0>();
      if (tid == 0) WQX_TS(11)
    }
    // this warpgroup's receive half held its correction data: tell the partner's warpgroup h it may send now (one
    // remote mbarrier arrive after the whole warpgroup's wgmma reads; phase 0 wait = the partner's barriers exist)
    if constexpr (S >= 2) {
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      if (t == 0) {
        uint32_t cr;
        asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(s2u(&rfree[h]), cr ^ 1u)) : "memory");
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQX_TS(2)
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 15] = c_ - lc0; }
  if (tid == 128) WQX_TS(7)
  // ---------------- epilogue ----------------
#ifdef WQX_ECLK
  // epilogue stage clocks of thread 0 (dbg[8..14] as cycle deltas): 8 cluster wait, 9 sends, 10 receive wait, 11 adds,
  // 12 bar + BF16 tile, 13 TMA store issue + read wait, 14 total
  long long ec0, ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ec0) :: "memory");
  ecl = ec0;
#define ECK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK(k)
#endif
  const uint32_t myrecv = recv + (uint32_t)(h * (GG::RECV / 2));   // this warpgroup's receive area (16 KB, S = 4: 8 KB)
  // DS (ABL 65536): BF16 row pairs straight from registers to global (no tile, no barrier, no TMA read wait)
  constexpr bool DS = ABL & 65536;
  // ST (ABL 131072): stmatrix.x4.trans writes the BF16 tile (4 instructions per thread) into the W slot of k-block
  // KBc - WS + h (its last use is long consumed: wait for its empty phase), so the receive slots need no barrier
  constexpr bool STM = ABL & 131072;
  constexpr bool DSW = STM && (ABL & 16777216);   // ST tile + per-warp 16 B global stores instead of the TMA store
  static_assert(!STM || WS >= 2, "ST needs 2 W slots");
  auto stm_tile = [&]() -> uint32_t {
    // W chunk whose (long consumed) slot holds this warpgroup's tile: CH = 1 one 12 KB slot per warpgroup, CH = 2 one
    // 24 KB slot for both (8 KB each)
    const int jt = NCH - WS + (CH == 1 ? h : 0);
    const uint32_t tslot = (uint32_t)(jt % WS);
    if (!NOW) mbar_wait(s2u(&wempty[tslot]), (uint32_t)((jt / WS) & 1));
    return wring + tslot * WB * CH + (CH == 1 ? 0u : (uint32_t)(h * 8192));
  };
  auto stm_pair = [&](const float* v, const uint32_t tile, const int k) {   // n8 blocks 2k, 2k + 1 of the owned half
    const int q = lane >> 3, r_ = lane & 7;
    const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
    // lane l addresses stored row r_ (token 8 (2k + (q >> 1)) + r_) of matrix q (rows 16 w4 + 8 (q & 1) ..)
    const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
    const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
                    "r"(*(const uint32_t*)&m3) : "memory");
  };
  auto stm_finish = [&](const int hf, const uint32_t tile) {
    if constexpr (DSW) {
      // each warp reads back its own two 16 B chunks (rows 16 w4 .. 16 w4 + 15) of every token row and stores them with
      // 16 B global stores (a warp instruction covers 16 tokens x 32 contiguous bytes): no CTA barrier, no TMA wait
      __syncwarp();
      ECK(12)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int tok = 16 * i + (lane >> 1), chunk = 2 * w4 + (lane & 1);
        const uint4 v = lds128(tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)));
        const int gt = 64 * hf + tok;
        if (gt < p.m) {
          uint4* o = (uint4*)(p.out + (size_t)gt * p.N + rt * 128 + 64 * h + chunk * 8);
          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    } else {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECK(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  };
  auto store_stm = [&](const int hf) {
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 4; k++) stm_pair(acc + 32 * hf + 8 * k, tile, k);
    stm_finish(hf, tile);
  };
  auto store_half = [&](const int hf, const uint32_t tile) {
    // BF16 (one rounding of the FP32 sum). Lanes g, g ^ 1 swap one value so that each holds a row pair (2 rp, 2 rp + 1)
    // of one token: tile mode writes a [64 tokens][64 rows] 128B-swizzled tile + one TMA store, DS mode 4-byte stores
    const int g = lane >> 2, cc = lane & 3;
    const bool odd = g & 1;
    const int rp = 8 * w4 + (g >> 1);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float* v = acc + 32 * hf + 4 * i;
      const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
      if constexpr (DS) {
        const int tok = 64 * hf + tk;
        if (tok < p.m) {
          uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
        }
      } else {
        const uint32_t row = tile + (uint32_t)(tk * 128);
        const uint32_t a0 = row + (uint32_t)((((rp >> 2) ^ (tk & 7)) << 4) + ((rp & 3) << 2));
        const uint32_t a1 = row + (uint32_t)(((((rp + 4) >> 2) ^ (tk & 7)) << 4) + (((rp + 4) & 3) << 2));
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a0), "r"(*(const uint32_t*)&lo) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1), "r"(*(const uint32_t*)&hi) : "memory");
      }
    }
    if constexpr (!DS) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECK(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    } else {
      ECK(12)
    }
  };
  // PR receive: parts k = 0..7 (n8 block k of the owned half) are added as they land; blocks 2m, 2m + 1 are converted
  // and stmatrix'ed right after part 2m + 1 (HF: the owned half, a compile-time constant in both branches)
  auto recv_pipe = [&](auto hfc) {
    constexpr int HF = decltype(hfc)::value;
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 8; k++) {
      mbar_wait_cl(s2u(&rbar[8 * h + k]), 0);
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      acc[32 * HF + 4 * k] += r.x; acc[32 * HF + 4 * k + 1] += r.y; acc[32 * HF + 4 * k + 2] += r.z; acc[32 * HF + 4 * k + 3] += r.w;
      if (k & 1) stm_pair(acc + 32 * HF + 8 * (k >> 1), tile, k >> 1);
    }
    ECK(11)
    stm_finish(HF, tile);
  };
  // S = 2P >= 4 (PX: P cluster pairs per row tile, ks = 2 p + c): the pair reduces in DSMEM as for S = 2 (CTA c keeps
  // token half c), then half c is summed across the pairs one way: pair rp = c % P reads, the other pairs write their
  // FP32 pair sums as LL words (4 B data + 4 B call epoch per 8 B word, 16 B stores) into staging
  // [RT][2 c][2 h][P - 1 writer slots][16 pieces][128 t][4 words]. Writers never wait (only on their own pair's
  // DSMEM data) and fewer than half of the CTAs read, so the readers' spins cannot deadlock even without co-residency.
  // The reader adds the pair sums in pair order (deterministic) and rounds once to BF16.
  auto epiP = [&](auto cc) {
    constexpr int C = decltype(cc)::value, P = S / 2, RP = R0 ? 0 : C % P;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
    if constexpr (VEB) mbar_wait_cl(s2u(&rfree[h]), 0);            // the partner's warpgroup h read its correction data
    ECK(8)
    {
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), (uint32_t)(C ^ 1)), bar = mapa(s2u(&rbar[8 * h]), (uint32_t)(C ^ 1));
#pragma unroll
      for (int k = 0; k < 8; k++)
        st_async4(dst + k * 2048, acc[32 * (1 - C) + 4 * k], acc[32 * (1 - C) + 4 * k + 1], acc[32 * (1 - C) + 4 * k + 2],
                  acc[32 * (1 - C) + 4 * k + 3], bar);
    }
    ECK(9)
    if (tid == 0) WQX_TS(3)
    mbar_wait(s2u(epbar), 0);
    const unsigned ep = lds32(s2u(epw));
    float4 rq[PL ? 8 : 1];   // PL reader: the writer pair's sums, loaded while the partner's DSMEM data is in flight
    if constexpr (PL) {
      if ((ks >> 1) == RP) {
        const unsigned* fl0 = p.flg + (size_t)(rt * 2 + C) * 2 + h;
        const float* pg0 = p.stg + (size_t)((rt * 2 + C) * 2 + h) * 4096;
        if (t == 0) {
          asm volatile("{ .reg .pred P, Q; .reg .u32 v, n; mov.u32 n, 0;\n"
                       "R_%=: ld.acquire.gpu.global.u32 v, [%0];\n"
#if defined(WQX_PLREL) && WQX_PLREL == 3
                       "setp.ge.u32 P, v, %1;\n"
#else
                       "setp.eq.u32 P, v, %1;\n"
#endif
                       "@P bra D_%=;\n"
                       "add.u32 n, n, 1; setp.gt.u32 Q, n, 67108864; @Q trap; bra R_%=;\n"
#if defined(WQX_PLREL) && WQX_PLREL == 3
                       "D_%=: }" :: "l"(fl0), "r"(ep * 128u) : "memory");   // 128 thread releases per call
#else
                       "D_%=: }" :: "l"(fl0), "r"(ep) : "memory");
#endif
        }
        asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
#pragma unroll
        for (int k = 0; k < 8; k++)
          asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(rq[k].x), "=f"(rq[k].y), "=f"(rq[k].z), "=f"(rq[k].w)
                       : "l"(pg0 + (k * 128 + t) * 4) : "memory");
      }
    }
    mbar_wait_cl(s2u(&rbar[8 * h]), 0);
    #ifdef WQX_FCS_EARLY
    if constexpr (!(ABL & 16)) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // FCS arrive: this CTA received
    #endif
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      acc[32 * C + 4 * k] += r.x; acc[32 * C + 4 * k + 1] += r.y; acc[32 * C + 4 * k + 2] += r.z; acc[32 * C + 4 * k + 3] += r.w;
    }
    ECK(10)
    if (tid == 0) WQX_TS(4)
    uint32_t* sg = (uint32_t*)p.stg + (size_t)((rt * 2 + C) * 2 + h) * (P - 1) * 8192;
    const int pme = ks >> 1;
    if constexpr (PL) {
      // staging [RT][2 C][2 h][8 k][128 t][4 floats] (k-major: a warp's store / load = 512 B contiguous); flags [RT][2][2]
      float* const pg = p.stg + (size_t)((rt * 2 + C) * 2 + h) * 4096;
      unsigned* const fl = p.flg + (size_t)(rt * 2 + C) * 2 + h;
      if (pme != RP) {   // writer pair: plain FP32 pair sums, then one release flag per warpgroup
        if constexpr (PLT) {
          // each thread rewrites exactly the receive slots it just read (k 2048 + 16 t): no cross-thread hazard
#pragma unroll
          for (int k = 0; k < 8; k++)
            asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(myrecv + (uint32_t)(k * 2048 + t * 16)),
                         "f"(acc[32 * C + 4 * k]), "f"(acc[32 * C + 4 * k + 1]), "f"(acc[32 * C + 4 * k + 2]), "f"(acc[32 * C + 4 * k + 3]) : "memory");
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
          if (t == 0) {
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 16384;" :: "l"(pg), "r"(myrecv) : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(fl), "r"(ep) : "memory");
          }
          ECK(11)
          return;
        }
#pragma unroll
        for (int k = 0; k < 8; k++)
          asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(pg + (k * 128 + t) * 4), "f"(acc[32 * C + 4 * k]),
                       "f"(acc[32 * C + 4 * k + 1]), "f"(acc[32 * C + 4 * k + 2]), "f"(acc[32 * C + 4 * k + 3]) : "memory");
#if defined(WQX_PLREL) && WQX_PLREL == 3
        // per-thread release: each thread's red.release orders only its own 8 stores; the reader waits for 128 ep
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(fl) : "memory");
#else
        asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
        if (t == 0) {
#if defined(WQX_PLREL) && WQX_PLREL == 2
          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(fl), "r"(ep) : "memory");
#else
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(fl), "r"(ep) : "memory");
#endif
        }
#endif
        ECK(11)
        return;
      }
#pragma unroll
      for (int k = 0; k < 8; k++) {   // pair order 0 (reader, R0) then 1 (writer); rq prefetched before the DSMEM wait
        acc[32 * C + 4 * k] += rq[k].x; acc[32 * C + 4 * k + 1] += rq[k].y;
        acc[32 * C + 4 * k + 2] += rq[k].z; acc[32 * C + 4 * k + 3] += rq[k].w;
      }
      ECK(11)
      const uint32_t tile = stm_tile();
#pragma unroll
      for (int k = 0; k < 4; k++) stm_pair(acc + 32 * C + 8 * k, tile, k);
      stm_finish(C, tile);
      return;
    }
    if (pme != RP) {   // writer: piece k = floats 2k, 2k + 1 of the owned half (a warp's store = 512 B contiguous)
      uint32_t* d = sg + (size_t)(pme - (pme > RP ? 1 : 0)) * 8192 + t * 4;
#pragma unroll
      for (int k = 0; k < 16; k++)
        asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(d + 512 * k), "r"(__float_as_uint(acc[32 * C + 2 * k])),
                     "r"(ep), "r"(__float_as_uint(acc[32 * C + 2 * k + 1])), "r"(ep) : "memory");
      ECK(11)
      return;
    }
    if (t == 0) {
      // one poller per warpgroup: the last piece written by every writer's thread 127 carries this call's epoch
#pragma unroll
      for (int q = 0; q < P - 1; q++) {
        const uint32_t* a = sg + (size_t)q * 8192 + (15 * 128 + 127) * 4;
        asm volatile("{ .reg .pred P, Q; .reg .u32 n, e0, e1, a, b; mov.u32 n, 0;\n"
                     "R_%=: ld.volatile.global.v4.u32 {a, e0, b, e1}, [%0];\n"
                     "setp.ne.u32 P, e0, %1; setp.ne.or.u32 P, e1, %1, P;\n"
                     "@!P bra D_%=;\n"
                     "nanosleep.u32 100;\n"
                     "add.u32 n, n, 1; setp.gt.u32 Q, n, 33554432; @Q trap; bra R_%=;\n"
                     "D_%=: }" :: "l"(a), "r"(ep) : "memory");
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    // every piece of every writer in flight at once (one L2 round trip), then the epochs are verified; a stale piece
    // (rare: thread 0 saw the last pieces) is re-loaded until it carries this call's epoch
    uint4 r_[P - 1][16];
#pragma unroll
    for (int q = 0; q < P - 1; q++)
#pragma unroll
      for (int k = 0; k < 16; k++)
        asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r_[q][k].x), "=r"(r_[q][k].y), "=r"(r_[q][k].z), "=r"(r_[q][k].w)
                     : "l"(sg + (size_t)q * 8192 + t * 4 + 512 * k) : "memory");
#pragma unroll
    for (int q = 0; q < P - 1; q++)
#pragma unroll
      for (int k = 0; k < 16; k++) {
        if (r_[q][k].y != ep || r_[q][k].w != ep) {
          uint32_t a0, e0, a1, e1;
          asm volatile("{ .reg .pred P, Q; .reg .u32 n; mov.u32 n, 0;\n"
                       "R_%=: ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                       "setp.ne.u32 P, %1, %5; setp.ne.or.u32 P, %3, %5, P;\n"
                       "@!P bra D_%=;\n"
                       "nanosleep.u32 32;\n"
                       "add.u32 n, n, 1; setp.gt.u32 Q, n, 33554432; @Q trap; bra R_%=;\n"
                       "D_%=: }"
                       : "=r"(a0), "=r"(e0), "=r"(a1), "=r"(e1) : "l"(sg + (size_t)q * 8192 + t * 4 + 512 * k), "r"(ep) : "memory");
          r_[q][k].x = a0; r_[q][k].z = a1;
        }
      }
#pragma unroll
    for (int k = 0; k < 16; k++) {
      // pair order 0 .. P - 1 (writer slot q = p - (p > RP))
      float s0 = RP == 0 ? acc[32 * C + 2 * k] : __uint_as_float(r_[0][k].x);
      float s1 = RP == 0 ? acc[32 * C + 2 * k + 1] : __uint_as_float(r_[0][k].z);
#pragma unroll
      for (int pp = 1; pp < P; pp++) {
        if (pp == RP) { s0 += acc[32 * C + 2 * k]; s1 += acc[32 * C + 2 * k + 1]; }
        else { const int q = pp - (pp > RP ? 1 : 0); s0 += __uint_as_float(r_[q][k].x); s1 += __uint_as_float(r_[q][k].z); }
      }
      acc[32 * C + 2 * k] = s0; acc[32 * C + 2 * k + 1] = s1;
    }
    ECK(11)
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 4; k++) stm_pair(acc + 32 * C + 8 * k, tile, k);
    stm_finish(C, tile);
  };
  // A2A epilogue (see the A2A note at the top of the kernel); KS = this CTA's rank in its row tile (compile time, so
  // every accumulator index is a literal)
  auto epiA = [&](auto kc) {
    constexpr int KS = decltype(kc)::value, C = KS & 1, PO = (KS >> 1) ^ 1, QP = KS ^ 1, QX0 = 2 * PO, QX1 = 2 * PO + 1;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
    {
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), (uint32_t)(C ^ 1)), bar = mapa(s2u(&rbar[8 * h]), (uint32_t)(C ^ 1));
#pragma unroll
      for (int k = 0; k < 4; k++)
        st_async4(dst + k * 2048, acc[16 * QP + 4 * k], acc[16 * QP + 4 * k + 1], acc[16 * QP + 4 * k + 2],
                  acc[16 * QP + 4 * k + 3], bar);
    }
    // L2 legs: staging [RT][4 dest][2 src slot = sender's cluster rank][2 h][128 t][16 floats]
    float* const sgb = p.stg + (size_t)rt * 32768;
    {
      float* d0 = sgb + (size_t)(((QX0 * 2 + C) * 2 + h) * 128 + t) * 16;
      float* d1 = sgb + (size_t)(((QX1 * 2 + C) * 2 + h) * 128 + t) * 16;
#pragma unroll
      for (int k = 0; k < 4; k++)
        asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d0 + 4 * k), "f"(acc[16 * QX0 + 4 * k]),
                     "f"(acc[16 * QX0 + 4 * k + 1]), "f"(acc[16 * QX0 + 4 * k + 2]), "f"(acc[16 * QX0 + 4 * k + 3]) : "memory");
#pragma unroll
      for (int k = 0; k < 4; k++)
        asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d1 + 4 * k), "f"(acc[16 * QX1 + 4 * k]),
                     "f"(acc[16 * QX1 + 4 * k + 1]), "f"(acc[16 * QX1 + 4 * k + 2]), "f"(acc[16 * QX1 + 4 * k + 3]) : "memory");
    }
    mbar_wait(s2u(epbar), 0);
    const unsigned ep = lds32(s2u(epw));
    unsigned* const fb = p.flg + (size_t)rt * 16;   // flags [RT][4 dest][2 src slot][2 h]
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread of the warpgroup stored its pieces
    if (t == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(fb + (QX0 * 2 + C) * 2 + h), "r"(ep) : "memory");
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(fb + (QX1 * 2 + C) * 2 + h), "r"(ep) : "memory");
    }
    if (tid == 0) WQX_TS(3)
    // partner quarter (DSMEM)
    mbar_wait_cl(s2u(&rbar[8 * h]), 0);
    float sp[16];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      sp[4 * k] = r.x; sp[4 * k + 1] = r.y; sp[4 * k + 2] = r.z; sp[4 * k + 3] = r.w;
    }
    if (tid == 0) WQX_TS(4)
    // other pair (L2): one poller per warpgroup, then every thread loads its two 64 B pieces
    if (t == 0) {
#pragma unroll
      for (int s_ = 0; s_ < 2; s_++) {
        const unsigned* f = fb + (KS * 2 + s_) * 2 + h;
        asm volatile("{ .reg .pred P, Q; .reg .u32 v, n; mov.u32 n, 0;\n"
                     "R_%=: ld.acquire.gpu.global.u32 v, [%0];\n"
                     "setp.eq.u32 P, v, %1;\n"
                     "@P bra D_%=;\n"
                     "add.u32 n, n, 1; setp.gt.u32 Q, n, 67108864; @Q trap; bra R_%=;\n"
                     "D_%=: }" :: "l"(f), "r"(ep) : "memory");
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    if (tid == 0) WQX_TS(8)
    float sx[2][16];
#pragma unroll
    for (int s_ = 0; s_ < 2; s_++) {
      const float* q = sgb + (size_t)(((KS * 2 + s_) * 2 + h) * 128 + t) * 16;
#pragma unroll
      for (int k = 0; k < 4; k++)
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(sx[s_][4 * k]), "=f"(sx[s_][4 * k + 1]),
                     "=f"(sx[s_][4 * k + 2]), "=f"(sx[s_][4 * k + 3]) : "l"(q + 4 * k) : "memory");
    }
    // rank order 0..3: own (KS), partner (QP), pair PO's ranks 2 PO (slot 0) and 2 PO + 1 (slot 1)
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
      float s0 = 0.f;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float c_ = r == KS ? acc[16 * KS + i] : r == QP ? sp[i] : r == QX0 ? sx[0][i] : sx[1][i];
        s0 = r == 0 ? c_ : s0 + c_;
      }
      v[i] = s0;
    }
    // BF16 row pairs straight to global (as store_half's DS branch): tokens 32 KS .. 32 KS + 31
    const int g = lane >> 2, cc = lane & 3;
    const bool odd = g & 1;
    const int rp = 8 * w4 + (g >> 1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float* u = v + 4 * i;
      const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? u[0] : u[1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? u[2] : u[3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, u[1]) : __floats2bfloat162_rn(u[0], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, u[3]) : __floats2bfloat162_rn(u[2], x2);
      const int tok = 32 * KS + tk;
      if (tok < p.m) {
        uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
        asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
        asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
      }
    }
  };
  if constexpr (A2A) {
    if (ks == 0) epiA(std::integral_constant<int, 0>{});
    else if (ks == 1) epiA(std::integral_constant<int, 1>{});
    else if (ks == 2) epiA(std::integral_constant<int, 2>{});
    else epiA(std::integral_constant<int, 3>{});
  } else if constexpr (S >= 4) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if (c == 0) epiP(std::integral_constant<int, 0>{}); else epiP(std::integral_constant<int, 1>{});
  } else if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
      if constexpr (VEB) mbar_wait_cl(s2u(&rfree[h]), 0);            // the partner's warpgroup h read its correction data
      ECK(8)
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[8 * h]), c ^ 1u);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[32 + 4 * k], acc[33 + 4 * k], acc[34 + 4 * k], acc[35 + 4 * k], PR ? bar + 8 * k : bar);
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], PR ? bar + 8 * k : bar);
      }
      ECK(9)
      if (tid == 0) WQX_TS(3)
      if constexpr (PR) {
        if (c == 0) recv_pipe(std::integral_constant<int, 0>{}); else recv_pipe(std::integral_constant<int, 1>{});
        goto epi_done;
      }
      mbar_wait_cl(s2u(&rbar[8 * h]), 0);
      ECK(10)
      if (tid == 0) WQX_TS(4)
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[32 + 4 * k] += r.x; acc[33 + 4 * k] += r.y; acc[34 + 4 * k] += r.z; acc[35 + 4 * k] += r.w;
        }
      }
      ECK(11)
      if constexpr (!DS && !STM) asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread read its slots
    }
    if constexpr (STM) { if (c == 0) store_stm(0); else store_stm(1); }
    else { if (c == 0) store_half(0, myrecv); else store_half(1, myrecv); }
  epi_done:;
  } else {
    store_half(0, myrecv);
    store_half(1, myrecv + 8192);
  }
  if (!DS && !DSW && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
  // FCS: a CTA must not exit while its outgoing DSMEM stores (st.async to the partner) may still be in flight: final
  // cluster barrier among the consumer threads (the producer warps have exited). Always for S = 4 (the early st.async
  // is followed by unrelated global waits: a launch hung with the sender gone); option 268435456 for S = 2.
  if constexpr (S >= 4 || (S == 2 && (ABL & 268435456))) {
    if constexpr (!(ABL & 16)) {
#ifdef WQX_FCS_EARLY
      // S >= 4: the arrive was issued right after this CTA's receive wait (epiP): only the wait is left here, so the
      // barrier's round trip overlaps the adds / BF16 tile / store
      if constexpr (S < 4) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#else
      asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
  ECK(13)
#ifdef WQX_ECLK
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 14] = c_ - ec0; }
#endif
  if (tid == 0) WQX_TS(6)
}
}  // namespace wqx

#ifndef WQX_LIST   // (WS, XS, S, ABL)
#define WQX_LIST(X) X(7, 6, 2, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqx_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqg_stream(wg_units(units, 2), starts) uint8; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wqg(.., KQ = 1)
void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg,
             torch::Tensor sync) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqx: m <= 128");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqx: shape");
  const int RT = N / 128;
  const int G = RT * (int)S;
  wqx::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.K = K;
  TORCH_CHECK(S == 1 || S == 2 || S == 4 || S == 6, "wqx: S = 1, 2, 4 or 6");
  if (S >= 4) {
    TORCH_CHECK(stg.numel() >= (int64_t)RT * 2 * 2 * (S / 2 - 1) * 8192 && stg.scalar_type() == torch::kFloat32, "wqx: S >= 4 staging buffer (LL words; zeroed once: epoch 0 never matches)");
    TORCH_CHECK(sync.numel() >= (int64_t)G && sync.scalar_type() == torch::kInt32, "wqx: S >= 4 tick buffer [G] (zeroed once)");
    p.stg = (float*)stg.data_ptr();
    p.tick = (unsigned*)sync.data_ptr();
    p.flg = nullptr;
    if (abl & (128 | 512)) {
      TORCH_CHECK(S == 4 && sync.numel() >= (int64_t)G + (int64_t)RT * 16, "wqx: A2A / PL need S = 4 and sync [G + RT * 16]");
      p.flg = (unsigned*)sync.data_ptr() + G;
    }
  } else {
    p.stg = nullptr; p.tick = nullptr; p.flg = nullptr;
  }
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqx: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqx: kbs must span [0, KB]");
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 4 && (p.kb[r + 1] - p.kb[r]) % 2 == 0,
                                          "wqx: each rank needs an even k-block count >= 4");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap, xmap2;
  p.nsub = (m + 31) / 32;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, 32};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&xmap2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: x sub-box tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 128 ? ((m + 7) & ~7) : 128;   // x rows per tile: ceil8(m) (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 64};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQXL(ws, xs, s, ab)                                                                                            \
  if (WS == ws && XS == xs && S == s && abl == ab) {                                                                  \
    using GG = wqx::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), 32768>;                                                           \
    auto kf = wqx::kern<ws, xs, s, ab>;                                                                               \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqx::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (s) >= 2 ? 2 : 1;                       \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap, xmap2);                                               \
    TORCH_CHECK(e == cudaSuccess, "wqx launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQX_LIST(WQXL)
  TORCH_CHECK(false, "wqx: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}
