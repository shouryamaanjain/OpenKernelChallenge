// wqg (agent_m128, Oct 28): m <= 128 GEMM on the 12-bit compressed BF16 weights (natural-k units: compress_nat +
// wg_units(units, 2), stream order per K rank: scratch/agent_m128/wqg_host.py), wgmma m64n128k16 with A = decoded
// weights in registers, B = x tile (TMA, 128B swizzle, all 128 tokens; rows past m are stale and only feed tokens >= m,
// which are never stored).
// CTA = 128 weight rows (2 row warpgroups, 64 rows each) x all 128 tokens over one of S K ranges, KQ = 2 K phases
// (phase q takes the range's k-blocks j = q, q + 2, ...): 4 consumer warpgroups (setmaxnreg 112) + 1 producer
// warpgroup (24 registers: W bulk copies, x TMA, call epoch). A single-buffered (DP = 1): k-block j + 2's unit is
// read from shared memory while the wgmma group of j runs, decoded once the group retired.
// K split, no cluster larger than 2: ranks (0, 1), (2, 3), .. form cluster pairs; for odd S rank S - 1 is a "single"
// (clustered with the single of the next row tile only for placement). The 128 x 128 FP32 tile = 8 pieces (row half
// h, token quarter u: 64 rows x 32 tokens = 8 KB); a pair's warpgroup (c, q, h) ends owning piece (h, 2c + q), a
// single's warpgroup (q, h) pieces (h, q), (h, q + 2). S > 2: the units (pairs, single) combine through an FP32
// staging buffer: non-owner units store their piece sums and bump a per-piece counter (release); the owner waits for
// count >= epoch * NWR (acquire; epoch = per-CTA call counter taken at kernel start), pulls the staged sums with bulk
// copies, adds them in FP32 and converts once to BF16. No partial is ever summed in BF16; the staging buffer needs no
// zeroing (overwritten every call, counters monotonic).
// Template ABL = diagnostics (inexact, timing only): 1 no wgmma, 2 no x data, 4 no W decode dependency, 8 no W data,
// 16 no K-split reduction; plus exact options: 32 DS (BF16 straight to global), 64 XE (x wait of k-block j + 2 in
// the shadow of group j), 128 SC (two commit groups per k-block, half the next decode overlaps), 256 DO (piece owner
// unit (u + h) % NU instead of pair 0), 512 / 1024 EXB / EXC (older exchange variants), 2048 EXD (2-step exchange:
// phase sums in smem, then one 8 KB piece per warpgroup to the partner), 4096 EXE (EXD's remote piece into a
// dedicated buffer: no cluster barrier), 8192 x log2(GW) chunked W (one bulk copy per GW k-blocks), 32768 RB (EXD's
// remote piece by one bulk DSMEM copy). Host-side skew (wqg_starts) moves k-blocks from writer to owner ranks.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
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

namespace wqg {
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
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void st_async4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void stg4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEV float4 ldg4cg(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

DEV void wgmma64(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

constexpr int NT = 128, NWG = 2, NCW = 8, WB = NCW * 1536, XT = NT * 128, PIECE = 8192;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wq_stream(wg_units(units, 2), KB, S))
  const uint32_t* esc;           // plan_wq(S_, KB, 2, S, .., KQ): [RT * S][KQ * 8][40]
  float* stg;                    // [RT][NWR][8 pieces][4 chunks][128 threads][4] FP32 piece sums of the writer ranks
  unsigned* cnt;                 // [RT * 8][32] per-piece arrival counters (one per 128 B line), monotonic
  unsigned* tick;                // [G] per-CTA call counters (epoch)
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1]) (uneven splits allowed)
  __nv_bfloat16* out;            // [m, N] (DS: direct stores)
};

template <int KQ, int WS, int XS, int DED = 0, int GW = 1, int TSF = 0>   // DED: dedicated receive buffer (EXE); GW: k-blocks per W slot; TSF: token split
struct Geo {
  static constexpr int NCT = NCW * KQ;                 // consumer warps
  static constexpr int XR = XS * XT, WR = WS * WB * GW;
  static constexpr int RECS = (TSF ? 1 : KQ) * NCW * 160;   // per strip (TS) / consumer warp: 32 linked records + 8 first-index words
  static constexpr int OFF_W = XR, OFF_REC = XR + WR, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 4 + 1;   // x full/empty, W full/empty, records, receive x4, epoch
  static constexpr int OFF_EPW = OFF_BAR + NBAR * 8;
  static constexpr int OFF_DED = (OFF_EPW + 16 + 127) / 128 * 128;
  static constexpr int SMEM = 1024 + OFF_DED + DED;
  static constexpr int RECV = 4 * 3 * PIECE;           // receive area (aliases the rings once every loop is over)
  static_assert(KQ == 2, "wqg: KQ = 2 (4 consumer warpgroups)");
  static_assert(RECV + 4 * 2 * PIECE <= XR + WR, "receive area + EXC staging");
  static_assert(SMEM <= 232448, "shared memory");
};

// register split: launch L = 96 (640 threads), producer warpgroup 24, consumers 112
template <int NCT> struct RA {
  static constexpr int THREADS = NCT * 32 + 128;
  static constexpr int L = (65536 / THREADS) / 8 * 8;
  static constexpr int cons0 = L + ((L - 24) * 128 / (NCT * 32)) / 8 * 8;
  static constexpr int cons = cons0 > 256 ? 256 : cons0;
};

template <int KQ, int WS, int XS, int CL, int S, int ABL>
DEV void epi_impl(float (&acc)[64], const int b, const int tid, const Params& p, const CUtensorMap& omap, unsigned char* smem);

// ABL (diagnostics; inexact except 0): 1 no wgmma, 2 no x data, 8 no W data, 4 fake decode (no LDS dependency),
// 16 skip the K-split reduction (each CTA stores its own partial: wrong values, timing of the loop + store only)
template <int KQ, int WS, int XS, int CL, int S, int ABL>
__global__ void __launch_bounds__(RA<NCW * KQ>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<KQ, WS, XS, (ABL & 4096) ? 4 * PIECE : 0, 1 << ((ABL >> 13) & 3), (ABL & 65536) ? 1 : 0>;
  constexpr int NCT = GG::NCT;
  constexpr bool ODD = (S & 1) && CL == 2;
  constexpr int NP = S / 2;                                   // cluster pairs per row tile (CL == 2)
  constexpr int NWR = CL == 2 ? NP - 1 + (S & 1) : S - 1;     // writer units per piece
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [4] one per consumer warpgroup (its receive slots)
  uint64_t* epbar = rbar + 4;
  uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // work item: row tile rt, K rank ks (recomputed after the main loop from an opaque %ctaid read, so none of the
  // epilogue's values stay live through the loop: the consumers have 112 registers, 92 of them acc + A + unit)
  auto item = [&](const int bb, int& rt_, int& ks_) {
    if constexpr (ODD) {
      if (bb < p.RT * (S - 1)) { rt_ = bb / (S - 1); ks_ = bb % (S - 1); }
      else { rt_ = bb - p.RT * (S - 1); ks_ = S - 1; }
    } else {
      rt_ = bb / S; ks_ = bb % S;
    }
  };
  const int b = blockIdx.x;
  int rt, ks;
  item(b, rt, ks);
  const bool owner = CL == 2 ? (ks < 2) : (ks == 0);
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQG_TS(k) if (p.dbg && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * 16 + (k)] = t_; }
  WQG_TS(0)
  if (p.dbg && tid == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * 16 + 5] = sm_; }
  const bool wprod = warp == NCT && lane == 0, xprod = warp == NCT + 1 && lane == 0, helper = warp == NCT + 2 && lane == 0;
  // option 8192 x log2(GW) (chunked W): one bulk copy / ring slot holds GW consecutive k-blocks of this CTA (stream
  // layout [KBm / GW][G][GW][WB]); big copies stream better on the H200 (coordinator probe47: 24-48 KB chunks)
  constexpr int GW = 1 << ((ABL >> 13) & 3);
  const int NCH = (KBc + GW - 1) / GW;   // W chunks of this CTA (a partial last chunk carries zero padding)
  const size_t wstride = (size_t)p.RT * S * WB * GW;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * GW;
  uint64_t pol = 0;
  auto wload = [&](const int jc) {   // chunk jc (k-blocks GW jc ..)
    const int slot = jc % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB * GW);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB * GW, wsrc + (size_t)jc * wstride, WB * GW, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int j) {
    const int slot = j % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, p.xtb);
    tma_2d(xring + slot * XT, &xmap, (kb0 + j) * 64, 0, bar);
  };
  if (wprod) {
    // TS (65536): every k-block's units are read by both token-half warpgroups of each row block (16 warps)
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), ((ABL & 65536) ? 2 : 1) * NCW * GW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * ((ABL & 65536) ? NCW : NCT) * 40), GG::RECS, s2u(recbar));
    for (int j = 0; j < WS && j < NCH; j++) wload(j);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), (ABL & 65536) ? 4 : NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int j = 0; j < XS && j < KBc; j++) xload(j);
  }
  if (tid == 0) {
    // receive barriers: one per consumer warpgroup, expecting its incoming partial bytes (3 pieces in a pair, 2 single)
    for (int i = 0; i < 4; i++) {
      // EXB / EXC (512 / 1024): the local piece(s) arrive by plain shared stores + one arrive per sender thread
      const bool sgl = CL == 1 || (ODD && ks == S - 1);
      mbar_init(s2u(&rbar[i]), (ABL & (512 | 1024)) && !(ABL & (2048 | 65536)) ? 1 + 128 : 1);
      mbar_expect_tx(s2u(&rbar[i]), (ABL & (2048 | 65536)) ? (sgl ? 0 : PIECE)
                                    : (ABL & (512 | 1024)) ? (sgl ? 0 : 2 * PIECE) : (sgl ? 2 : 3) * PIECE);
    }
    mbar_init(s2u(epbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCT) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (wprod) {
      for (int j = WS; j < NCH; j++) {
        mbar_wait(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
        wload(j);
      }
    } else if (xprod) {
      for (int j = XS; j < KBc; j++) {
        mbar_wait(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
        xload(j);
      }
    } else if (helper) {
      if ((owner || (ABL & 256)) && NWR > 0 && !(ABL & 16)) {
        const unsigned ep = atomicAdd(p.tick + b, 1u) + 1u;
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(s2u(epw)), "r"(ep) : "memory");
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epbar)) : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RA<NCT>::cons) : "memory");
  const int q = warp / NCW, sw = warp % NCW, h = sw >> 2, w4 = sw & 3, wg = warp >> 2, t = tid & 127;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + ((ABL & 65536) ? sw : warp) * 160;   // TS: both token halves read the strip's records
  uint32_t myrec = 0xFFFFFFFFu;
  uint32_t A[16];
  uint4 wr[3];
  auto ldw = [&](const int j) {   // wait for k-block j's weights and load this warp's unit
    const int slot = (j / GW) % WS;
    mbar_wait(s2u(&wfull[slot]), ((j / GW) / WS) & 1);
    const uint32_t ua = wring + (slot * GW + j % GW) * WB + sw * 1536 + lane * 16;
    if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  auto dec = [&](const int s0 = 0, const int s1 = 4) {   // decode slices [s0, s1) (16 k each) of the unit in wr into A
    const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w};
    const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int s = s0; s < s1; s++) {
      HG2(cw[s], b4, hg, hg8)
      A[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      A[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      A[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      A[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
  };
  // k-block j's unit is decoded: release the W slot, patch this lane's escapes of k-block j (exact high bytes)
  auto fin = [&](const int j) {
    __syncwarp();
    if (lane == 0) mbar_arrive(s2u(&wempty[(j / GW) % WS]));
    while ((myrec & 0xFFu) == (uint32_t)j) {
      const int e = (myrec >> 13) & 31;
      const uint32_t hb = (myrec >> 18) & 0xFFu;
      const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
      const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
      for (int r = 0; r < 16; r++)
        if ((e >> 1) == r) A[r] = (A[r] & msk) | val;
      const uint32_t nx = myrec >> 26;
      myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
    }
  };
  // options (exact): 64 (XE) wait for k-block j + 2's x tile next to its W wait, in the shadow of group j (not at the
  // issue of j + 2; needs XS >= 4); 128 (SC) two commit groups per k-block (slices 0-1, 2-3): slices 0-1 of the next
  // unit are decoded once the first half retired, while the second half still runs
  constexpr bool XE = ABL & 64, SC = ABL & 128;
  static_assert(!XE || XS >= 4, "XE needs XS >= 4");
  constexpr bool TS = ABL & 65536;
  if constexpr (TS) {
    // TS: warpgroup (q = token half, h = row block) runs m64n64k16 over ALL k-blocks of the range on its 64 tokens
    // (B = x tile rows 64 q ..), decoding its row block's unit itself; DPT A buffers (wgmma groups in flight)
    constexpr int DPT = (ABL & 131072) ? 3 : 2;
    static_assert(!TS || (!SC && (!XE || XS >= DPT + 1) && (ABL & 4096)), "TS: no SC, XE needs XS > DP, EXE");
    uint32_t AT[DPT][16];
    auto dect = [&](uint32_t (&Ab)[16]) {
      const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w};
      const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
      const uint32_t b4 = p.base4;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        HG2(cw[s], b4, hg, hg8)
        Ab[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        Ab[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        Ab[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        Ab[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
    };
    auto fint = [&](const int j, uint32_t (&Ab)[16]) {   // release the W slot, patch this lane's escapes of k-block j
      __syncwarp();
      if (lane == 0) mbar_arrive(s2u(&wempty[(j / GW) % WS]));
      while ((myrec & 0xFFu) == (uint32_t)j) {
        const int e = (myrec >> 13) & 31;
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
        for (int r = 0; r < 16; r++)
          if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
        const uint32_t nx = myrec >> 26;
        myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      }
    };
    if (KBc > 0) {
      ldw(0);
      mbar_wait(s2u(recbar), 0);
      const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
      myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
      dect(AT[0]);
      fint(0, AT[0]);
      if constexpr (XE) mbar_wait(s2u(&xfull[0]), 0);
    }
    if (warp == 0) WQG_TS(1)
#pragma unroll 1
    for (int j0 = 0; j0 < KBc; j0 += DPT) {
#pragma unroll
      for (int u = 0; u < DPT; u++) {
        const int j = j0 + u;
        if (j < KBc) {
          const int xs = j % XS;
          if constexpr (!XE) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
          const uint64_t d0 = make_desc(xring + xs * XT + q * 8192);
          wg_fence();
          if constexpr (!(ABL & 1)) {
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) wgmma64(acc, AT[u] + 4 * s4, d0 + 2 * s4);
          } else {
            asm volatile("" :: "r"(AT[u][0]), "r"(AT[u][3]), "r"(AT[u][7]), "r"(AT[u][11]), "r"(AT[u][15]));
          }
          wg_commit();
          const bool nx = j + 1 < KBc;
          if (nx) {
            ldw(j + 1);
            if constexpr (XE) mbar_wait(s2u(&xfull[(j + 1) % XS]), ((j + 1) / XS) & 1);
          }
          wg_wait<DPT - 1>();
          if (j >= DPT - 1 && t == 0) mbar_arrive(s2u(&xempty[(j - DPT + 1) % XS]));   // group j - DPT + 1 retired
          if (nx) { dect(AT[(u + 1) % DPT]); fint(j + 1, AT[(u + 1) % DPT]); }
        }
      }
    }
  } else {
  if (q < KBc) {
    ldw(q);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    dec();
    fin(q);
    if constexpr (XE) mbar_wait(s2u(&xfull[q % XS]), (q / XS) & 1);
  }
  if (warp == 0) WQG_TS(1)
#pragma unroll 1
  for (int j = q; j < KBc; j += KQ) {
    const int xs = j % XS;
    if constexpr (!XE) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
    const uint64_t d0 = make_desc(xring + xs * XT);
    wg_fence();
    if constexpr (!(ABL & 1)) {
      wgmma128(acc, A + 0, d0 + 0);
      wgmma128(acc, A + 4, d0 + 2);
      if constexpr (SC) wg_commit();
      wgmma128(acc, A + 8, d0 + 4);
      wgmma128(acc, A + 12, d0 + 6);
    } else {
      asm volatile("" :: "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(A[4]), "r"(A[5]), "r"(A[6]), "r"(A[7]));
      asm volatile("" :: "r"(A[8]), "r"(A[9]), "r"(A[10]), "r"(A[11]), "r"(A[12]), "r"(A[13]), "r"(A[14]), "r"(A[15]));
      if constexpr (SC) wg_commit();
    }
    wg_commit();
    const bool nx = j + KQ < KBc;
    if (nx) {
      ldw(j + KQ);
      if constexpr (XE) mbar_wait(s2u(&xfull[(j + KQ) % XS]), ((j + KQ) / XS) & 1);
    }
    if constexpr (SC) {
      wg_wait<1>();
      if (nx) dec(0, 2);
    }
    wg_wait<0>();
    if (t == 0) mbar_arrive(s2u(&xempty[xs]));   // this warpgroup's group of k-block j retired
    if (nx) {
      if constexpr (SC) dec(2, 4); else dec();
      fin(j + KQ);
    }
  }
  }   // K-phase loop
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  WQG_TS(2)
  if (p.dbg && tid == 3 * 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 16 + 10] = t_; }   // last warpgroup's loop end
  // ---------------- K-split reduction ----------------
  {
    uint32_t b2, tid2;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b2));
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid2));
    epi_impl<KQ, WS, XS, CL, S, ABL>(acc, (int)b2, (int)tid2, p, omap, smem);
  }
}

template <int KQ, int WS, int XS, int CL, int S, int ABL>
DEV void epi_impl(float (&acc)[64], const int b, const int tid, const Params& p, const CUtensorMap& omap, unsigned char* smem) {
  using GG = Geo<KQ, WS, XS, (ABL & 4096) ? 4 * PIECE : 0, 1 << ((ABL >> 13) & 3), (ABL & 65536) ? 1 : 0>;
  constexpr int NCT = GG::NCT;
  constexpr bool ODD = (S & 1) && CL == 2;
  constexpr int NP = S / 2;
  constexpr int NWR = CL == 2 ? NP - 1 + (S & 1) : S - 1;
  const uint32_t sb = s2u(smem);
  uint64_t* rbar = (uint64_t*)(smem + GG::OFF_BAR) + 2 * XS + 2 * WS + 1;
  uint64_t* epbar = rbar + 4;
  uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
  int rt, ks;
  if constexpr (ODD) {
    if (b < p.RT * (S - 1)) { rt = b / (S - 1); ks = b % (S - 1); }
    else { rt = b - p.RT * (S - 1); ks = S - 1; }
  } else {
    rt = b / S; ks = b % S;
  }
  const bool single = CL == 1 || (ODD && ks == S - 1);
  const bool owner = CL == 2 ? (ks < 2) : (ks == 0);
  const int c = single ? 0 : (ks & 1);                                // rank in the pair
  const int warp = tid >> 5, lane = tid & 31;
  const int q = warp / NCW, sw = warp % NCW, h = sw >> 2, w4 = sw & 3, wg = warp >> 2, t = tid & 127;
  if constexpr (ABL & 16) {   // diagnostic: no reduction, every CTA stores its own partial of piece (h, 2c + q)
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
  } else if constexpr (CL == 2 && (ABL & 4096)) {
    // EXE: the partner pushes into a dedicated buffer, so only this CTA's loops must be over (local step aliases the rings)
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");                 // (start) partner barriers initialized
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
  } else if constexpr (CL == 2) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");                 // (start) partner barriers initialized
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");       // my rings are free (every loop done)
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else {
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");               // every warpgroup's loop is done
  }
  WQG_TS(7)
  uint32_t myrank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(myrank));
  const uint32_t recv = sb;   // [4 warpgroups][3 slots][4 chunks][128 threads][16 B]
  // this thread's sums of its owned pieces, compacted into acc[0..15] (pair: u = 2c + q; single: u = q) and
  // acc[16..31] (single: u = q + 2), with compile-time indices only (runtime indexing would put acc in local memory)
  const int u0 = (ABL & 65536) ? 2 * q + (single ? 0 : c) : (single ? q : 2 * c + q);
  float* const v0 = acc;
  float* const v1 = acc + 16;
  if constexpr (!(ABL & 16) && (ABL & 65536)) {
    // TS: warpgroup (q, h) holds the pair-half partial of tokens 64 q .. 64 q + 63 = pieces 2q (acc[0..15]) and 2q + 1
    // (acc[16..31]); it owns piece 2q + c and sends the other to the partner's warpgroup wg (dedicated buffer): no phase sum
    if (!single) {
      const uint32_t rslot = sb + GG::OFF_DED + (uint32_t)(wg * PIECE);
      if constexpr (ABL & 32768) {   // RB: stage in this warpgroup's (consumed) slot 1, one bulk DSMEM copy
        const uint32_t stg1 = recv + (uint32_t)((wg * 3 + 1) * PIECE);
#pragma unroll
        for (int k = 0; k < 4; k++)
          asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(stg1 + (uint32_t)(k * 2048 + t * 16)),
                       "f"(c ? acc[4 * k] : acc[16 + 4 * k]), "f"(c ? acc[4 * k + 1] : acc[16 + 4 * k + 1]),
                       "f"(c ? acc[4 * k + 2] : acc[16 + 4 * k + 2]), "f"(c ? acc[4 * k + 3] : acc[16 + 4 * k + 3]) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
        if (t == 0) {
          asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(mapa(rslot, myrank ^ 1u)), "r"(stg1), "r"(PIECE), "r"(mapa(s2u(&rbar[wg]), myrank ^ 1u)) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      } else {
        const uint32_t dst = mapa(rslot + (uint32_t)(t * 16), myrank ^ 1u), bar = mapa(s2u(&rbar[wg]), myrank ^ 1u);
#pragma unroll
        for (int k = 0; k < 4; k++)
          st_async4(dst + k * 2048, c ? acc[4 * k] : acc[16 + 4 * k], c ? acc[4 * k + 1] : acc[16 + 4 * k + 1],
                    c ? acc[4 * k + 2] : acc[16 + 4 * k + 2], c ? acc[4 * k + 3] : acc[16 + 4 * k + 3], bar);
      }
      if (c) {
#pragma unroll
        for (int i = 0; i < 16; i++) acc[i] = acc[16 + i];
      }
      WQG_TS(8)
      mbar_wait_cl(s2u(&rbar[wg]), 0);
      WQG_TS(9)
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 r = lds128f(rslot + (uint32_t)(k * 2048 + t * 16));
        acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
      }
    }
  } else if constexpr (!(ABL & 16) && (ABL & 2048)) {
    // EXD (2048): two steps. (1) local: warpgroup (q, h) hands its pieces u with (u & 1) == 1 - q to warpgroup (1 - q, h)
    // (slot 0: own token half u >> 1 == c, slot 1: the partner's half), named barrier per row half; (2) the phase sum of
    // the partner's piece 2 (1 - c) + q goes to partner warpgroup (q, h) (slot 2, 8 KB): 32 KB of DSMEM per CTA.
    // Singles (no partner) stop after step (1): pieces q and q + 2.
#pragma unroll
    for (int u = 0; u < 4; u++) {
      if ((u & 1) == q) continue;
      const int sl = (u >> 1) == c ? 0 : 1;
      const uint32_t dl = recv + (uint32_t)(((((1 - q) * NWG + h) * 3 + sl) * 4) * 2048 + t * 16);
#pragma unroll
      for (int k = 0; k < 4; k++)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dl + k * 2048), "f"(acc[16 * u + 4 * k]), "f"(acc[16 * u + 4 * k + 1]), "f"(acc[16 * u + 4 * k + 2]), "f"(acc[16 * u + 4 * k + 3]) : "memory");
    }
    asm volatile("bar.sync %0, 256;" :: "r"(6 + h) : "memory");
    // acc[0..15] = own-half piece 2c + q (phase sum), acc[16..31] = partner-half piece 2 (1 - c) + q (phase sum)
#pragma unroll
    for (int u = 0; u < 4; u++) {
      if ((u & 1) != q) continue;
      const int sl = (u >> 1) == c ? 0 : 1;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 r = lds128f(recv + (uint32_t)(((wg * 3 + sl) * 4 + k) * 2048 + t * 16));
        const float a0 = acc[16 * u + 4 * k] + r.x, a1 = acc[16 * u + 4 * k + 1] + r.y, a2 = acc[16 * u + 4 * k + 2] + r.z, a3 = acc[16 * u + 4 * k + 3] + r.w;
        if (sl == 0) { acc[4 * k] = a0; acc[4 * k + 1] = a1; acc[4 * k + 2] = a2; acc[4 * k + 3] = a3; }
        else { acc[16 + 4 * k] = a0; acc[16 + 4 * k + 1] = a1; acc[16 + 4 * k + 2] = a2; acc[16 + 4 * k + 3] = a3; }
      }
    }
    WQG_TS(8)
    if (!single) {
      // remote slot: EXE a dedicated buffer [4 warpgroups][PIECE], else slot 2 of the (aliased) receive area
      const uint32_t rslot = (ABL & 4096) ? sb + GG::OFF_DED + (uint32_t)(wg * PIECE) : recv + (uint32_t)((wg * 3 + 2) * PIECE);
      if constexpr (ABL & 32768) {
        // RB: stage the piece in this warpgroup's slot 1 (its local-step data is consumed), one 8 KB bulk DSMEM copy
        // (bulk copies moved ~2.7x more bytes per us than element-wise st.async in the H100 timelines)
        const uint32_t stg1 = recv + (uint32_t)((wg * 3 + 1) * PIECE);
        asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");   // every thread read slot 1
#pragma unroll
        for (int k = 0; k < 4; k++)
          asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(stg1 + (uint32_t)(k * 2048 + t * 16)), "f"(acc[16 + 4 * k]), "f"(acc[16 + 4 * k + 1]), "f"(acc[16 + 4 * k + 2]), "f"(acc[16 + 4 * k + 3]) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
        if (t == 0) {
          asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(mapa(rslot, myrank ^ 1u)), "r"(stg1), "r"(PIECE), "r"(mapa(s2u(&rbar[wg]), myrank ^ 1u)) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      } else {
        const uint32_t dst = mapa(rslot + (uint32_t)(t * 16), myrank ^ 1u), bar = mapa(s2u(&rbar[wg]), myrank ^ 1u);
#pragma unroll
        for (int k = 0; k < 4; k++) st_async4(dst + k * 2048, acc[16 + 4 * k], acc[16 + 4 * k + 1], acc[16 + 4 * k + 2], acc[16 + 4 * k + 3], bar);
      }
      mbar_wait_cl(s2u(&rbar[wg]), 0);
      WQG_TS(9)
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 r = lds128f(rslot + (uint32_t)(k * 2048 + t * 16));
        acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
      }
    }
  } else if constexpr (!(ABL & 16)) {
    if (!single) {
      constexpr bool LOC = ABL & (512 | 1024), BLK = ABL & 1024;
      // EXC: the two remote pieces are staged in this CTA's smem past the receive area, then one bulk DSMEM copy each
      const uint32_t stage = sb + GG::RECV + (uint32_t)(wg * 2 * PIECE);
#pragma unroll
      for (int u = 0; u < 4; u++) {
        if (u == u0) continue;
        const int co = u >> 1, qo = u & 1;
        const int s = (c != co ? 2 : 0) + (q != qo ? 1 : 0) - 1;
        const uint32_t dl = recv + (uint32_t)((((qo * NWG + h) * 3 + s) * 4) * 2048 + t * 16);
        if (LOC && c == co) {   // local owner (other phase, same row half): plain stores + one arrive
#pragma unroll
          for (int k = 0; k < 4; k++)
            asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dl + k * 2048), "f"(acc[16 * u + 4 * k]), "f"(acc[16 * u + 4 * k + 1]), "f"(acc[16 * u + 4 * k + 2]), "f"(acc[16 * u + 4 * k + 3]) : "memory");
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(&rbar[qo * NWG + h])) : "memory");
          continue;
        }
        if (BLK) {   // stage piece (slot (u & 1) of this warpgroup's staging) for the bulk copy below
#pragma unroll
          for (int k = 0; k < 4; k++)
            asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(stage + (uint32_t)((u & 1) * PIECE + k * 2048 + t * 16)), "f"(acc[16 * u + 4 * k]), "f"(acc[16 * u + 4 * k + 1]), "f"(acc[16 * u + 4 * k + 2]), "f"(acc[16 * u + 4 * k + 3]) : "memory");
          continue;
        }
        const uint32_t trank = myrank ^ (uint32_t)(c != co ? 1 : 0);
        const uint32_t dst = mapa(dl, trank), bar = mapa(s2u(&rbar[qo * NWG + h]), trank);
#pragma unroll
        for (int k = 0; k < 4; k++) st_async4(dst + k * 2048, acc[16 * u + 4 * k], acc[16 * u + 4 * k + 1], acc[16 * u + 4 * k + 2], acc[16 * u + 4 * k + 3], bar);
      }
      if constexpr (BLK) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
        if (t == 0) {
#pragma unroll
          for (int qo = 0; qo < 2; qo++) {   // remote owners (1 - c, qo, h): pieces u = 2 (1 - c) + qo
            const int s = 2 + (q != qo ? 1 : 0) - 1;
            const uint32_t dl = recv + (uint32_t)(((qo * NWG + h) * 3 + s) * PIECE);
            const uint32_t trank = myrank ^ 1u;
            asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(mapa(dl, trank)), "r"(stage + (uint32_t)(qo * PIECE)), "r"(PIECE), "r"(mapa(s2u(&rbar[qo * NWG + h]), trank)) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
      }
      WQG_TS(8)
#pragma unroll
      for (int u = 1; u < 4; u++)
        if (u == u0) {
#pragma unroll
          for (int i = 0; i < 16; i++) acc[i] = acc[16 * u + i];
        }
      mbar_wait_cl(s2u(&rbar[wg]), 0);
      WQG_TS(9)
#pragma unroll
      for (int s = 0; s < 3; s++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const float4 r = lds128f(recv + (uint32_t)(((wg * 3 + s) * 4 + k) * 2048 + t * 16));
          acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
        }
    } else {
      // single: pieces u = 1 - q, 3 - q go to warpgroup (1 - q, h) of this CTA (its slots (u >> 1))
#pragma unroll
      for (int uu = 0; uu < 2; uu++) {
#pragma unroll
        for (int qq = 0; qq < 2; qq++) {
          if (qq != q) continue;
          const int u = (1 - qq) + 2 * uu;
          const uint32_t dl = recv + (uint32_t)(((((1 - qq) * NWG + h) * 3 + uu) * 4) * 2048 + t * 16);
          if constexpr (ABL & (512 | 1024)) {
#pragma unroll
            for (int k = 0; k < 4; k++)
              asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dl + k * 2048), "f"(acc[16 * u + 4 * k]), "f"(acc[16 * u + 4 * k + 1]), "f"(acc[16 * u + 4 * k + 2]), "f"(acc[16 * u + 4 * k + 3]) : "memory");
          } else {
            const uint32_t dst = mapa(dl, myrank), bar = mapa(s2u(&rbar[(1 - qq) * NWG + h]), myrank);
#pragma unroll
            for (int k = 0; k < 4; k++) st_async4(dst + k * 2048, acc[16 * u + 4 * k], acc[16 * u + 4 * k + 1], acc[16 * u + 4 * k + 2], acc[16 * u + 4 * k + 3], bar);
          }
        }
      }
      if constexpr (ABL & (512 | 1024)) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(&rbar[(1 - q) * NWG + h])) : "memory");
      if (q) {
#pragma unroll
        for (int i = 0; i < 16; i++) { acc[i] = acc[16 + i]; acc[16 + i] = acc[48 + i]; }
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) acc[16 + i] = acc[32 + i];
      }
      mbar_wait_cl(s2u(&rbar[wg]), 0);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 r0 = lds128f(recv + (uint32_t)(((wg * 3 + 0) * 4 + k) * 2048 + t * 16));
        const float4 r1 = lds128f(recv + (uint32_t)(((wg * 3 + 1) * 4 + k) * 2048 + t * 16));
        acc[4 * k] += r0.x; acc[4 * k + 1] += r0.y; acc[4 * k + 2] += r0.z; acc[4 * k + 3] += r0.w;
        acc[16 + 4 * k] += r1.x; acc[16 + 4 * k + 1] += r1.y; acc[16 + 4 * k + 2] += r1.z; acc[16 + 4 * k + 3] += r1.w;
      }
    }
  } else {
#pragma unroll
    for (int u = 1; u < 4; u++)
      if (u == u0) {
#pragma unroll
        for (int i = 0; i < 16; i++) acc[i] = acc[16 * u + i];
      }
  }
  WQG_TS(3)
  // global step (S > 2). Units: cluster pairs 0 .. NP - 1, then the single (odd S); every unit holds all 8 piece sums.
  // Piece (h, u) is owned by unit 0 (default) or, with option 256 (DO), by unit (u + h) % NU, so the staging reads /
  // writes spread over every CTA of the row tile. Non-owner units store their FP32 piece sum into staging slot
  // (unit - owner + NU) % NU - 1 and bump the piece counter (release); the owner waits for count >= epoch * NWR (acquire),
  // adds the NWR staged sums (FP32) and converts once to BF16.
  constexpr int NWR_ = NWR;
  constexpr int NU = CL == 2 ? NP + (S & 1) : S;
  const int unit = CL == 2 ? (single ? NP : ks / 2) : ks;
  const int npc = (single && !(ABL & 16)) ? 2 : 1;
  bool ownp[2], anyw = false, anyo = false;
  int slot[2];
#pragma unroll
  for (int pi = 0; pi < 2; pi++) {
    const int u = (single ? ((ABL & 65536) ? 2 * q + pi : q + 2 * pi) : u0);
    const int ow = (ABL & 256) ? (u + h) % NU : 0;
    ownp[pi] = (ABL & 16) || NWR_ == 0 || unit == ow;
    slot[pi] = (unit - ow + NU) % NU - 1;
    if (pi < npc) { anyw |= !ownp[pi]; anyo |= ownp[pi]; }
  }
  if (anyw) {
#pragma unroll
    for (int pi = 0; pi < 2; pi++) {
      if (pi < npc && !ownp[pi]) {
        const int u = (single ? ((ABL & 65536) ? 2 * q + pi : q + 2 * pi) : u0), pc = h * 4 + u;
        const float* v = pi ? v1 : v0;
        float* dst = p.stg + ((size_t)(rt * NWR + slot[pi]) * 8 + pc) * 2048 + t * 4;
#pragma unroll
        for (int k = 0; k < 4; k++) stg4(dst + k * 512, v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
      }
    }
    __threadfence();
    asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
    if (t == 0) {
#pragma unroll
      for (int pi = 0; pi < 2; pi++)
        if (pi < npc && !ownp[pi]) {
          const int u = (single ? ((ABL & 65536) ? 2 * q + pi : q + 2 * pi) : u0);
          asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p.cnt + (size_t)(rt * 8 + h * 4 + u) * 32) : "memory");
        }
    }
  }
  if (!anyo) {
    if ((ABL & 1024) && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    WQG_TS(4)
    return;
  }
  if (NWR_ > 0 && !(ABL & 16)) {
    // owner: thread 0 waits for the piece counters, then pulls the NWR staged sums of each owned piece with bulk copies
    // into this warpgroup's (consumed) receive slots (no registers held while they fly); everyone adds them from smem
    static_assert(NWR <= 3, "wqg: at most 3 staged sums per owned piece");
    if (t == 0) {
      mbar_wait(s2u(epbar), 0);
      const unsigned target = lds32(s2u(epw)) * (unsigned)NWR;
      int nb = 0;
#pragma unroll 1
      for (int pi = 0; pi < npc; pi++) {
        if (!ownp[pi]) continue;
        const int u = (single ? ((ABL & 65536) ? 2 * q + pi : q + 2 * pi) : u0);
        const unsigned* cp = p.cnt + (size_t)(rt * 8 + h * 4 + u) * 32;
        // poll in inline asm (a C++ loop with __trap() made ptxas serialize the main loop's wgmma, C7512);
        // trap after ~2^26 polls so a broken protocol fails loudly instead of hanging
        asm volatile("{ .reg .u32 v, n; .reg .pred P, Q; mov.u32 n, 0;\n"
                     "W_%=: ld.acquire.gpu.global.u32 v, [%0]; sub.s32 v, v, %1; setp.ge.s32 P, v, 0; @P bra D_%=;\n"
                     "add.u32 n, n, 1; setp.gt.u32 Q, n, 67108864; @Q trap; bra W_%=;\n"
                     "D_%=: }" :: "l"(cp), "r"(target) : "memory");
        nb += NWR;
      }
      asm volatile("fence.proxy.async.global;" ::: "memory");   // acquired generic-proxy data, read by the async proxy
      mbar_expect_tx(s2u(&rbar[wg]), (uint32_t)nb * PIECE);
      int sl = 0;
#pragma unroll 1
      for (int pi = 0; pi < npc; pi++) {
        if (!ownp[pi]) continue;
        const int pc = h * 4 + ((single ? ((ABL & 65536) ? 2 * q + pi : q + 2 * pi) : u0));
        for (int w2 = 0; w2 < NWR; w2++, sl++)
          bulk_g2s(recv + (uint32_t)((wg * 3 + sl) * PIECE), p.stg + ((size_t)(rt * NWR + w2) * 8 + pc) * 2048, PIECE, s2u(&rbar[wg]));
      }
    }
    mbar_wait(s2u(&rbar[wg]), 1);
    int sl = 0;
#pragma unroll
    for (int pi = 0; pi < 2; pi++) {
      if (pi < npc && ownp[pi]) {
        float* v = pi ? v1 : v0;
#pragma unroll
        for (int w2 = 0; w2 < NWR; w2++, sl++)
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const float4 r = lds128f(recv + (uint32_t)(((wg * 3 + sl) * 4 + k) * 2048 + t * 16));
            v[4 * k] += r.x; v[4 * k + 1] += r.y; v[4 * k + 2] += r.z; v[4 * k + 3] += r.w;
          }
      }
    }
  }
  WQG_TS(4)
  // BF16 conversion (once, from the FP32 sum) into a [32 tokens][64 rows] tile in this warpgroup's receive slot
  // (consumed), then one TMA store per piece (tokens >= m clipped by the tensor map)
  asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
  const int g = lane >> 2, cc = lane & 3;
  const bool odd = g & 1;
#pragma unroll
  for (int pi = 0; pi < 2; pi++) {
    if (pi < npc && ownp[pi]) {
      const int u = (single ? ((ABL & 65536) ? 2 * q + pi : q + 2 * pi) : u0);
      const float* v = pi ? v1 : v0;
      uint32_t* tile = (uint32_t*)(smem + (wg * 3 + pi) * PIECE);
      const int rp = 8 * w4 + (g >> 1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
        const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[4 * i] : v[4 * i + 1], 4);
        const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[4 * i + 2] : v[4 * i + 3], 4);
        const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[4 * i + 1]) : __floats2bfloat162_rn(v[4 * i], x0);
        const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[4 * i + 3]) : __floats2bfloat162_rn(v[4 * i + 2], x2);
        if constexpr (ABL & 32) {   // DS: straight to global (rows 2 rp, 2 rp + 1 / + 8 of token 32 u + tk)
          const int tok = 32 * u + tk;
          if (tok < p.m) {
            uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
            o[0] = *(const uint32_t*)&lo;
            o[4] = *(const uint32_t*)&hi;
          }
        } else {
          tile[tk * 32 + rp] = *(const uint32_t*)&lo;
          tile[tk * 32 + rp + 4] = *(const uint32_t*)&hi;
        }
      }
      if constexpr (ABL & 32) continue;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(32 * u), "r"(s2u(tile)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores (and EXC copies) read out
  WQG_TS(6)
}
}  // namespace wqg

#ifndef WQG_LIST   // (KQ, WS, XS, CL, S, ABL)
#define WQG_LIST(X) X(2, 8, 6, 2, 2, 0) X(2, 8, 6, 2, 4, 0) X(2, 8, 6, 2, 7, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wq_stream(wg_units(units, 2), KB, S) uint8; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wq(.., 2, S, .., 2)
// stg: fp32 >= RT * NWR * 8 * 2048; sync: int32 >= G + RT * 8 * 32 (zeroed once; tick | counters)
void wqg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor stg, torch::Tensor sync,
             int64_t KB, int64_t base, int64_t KQ, int64_t WS, int64_t XS, int64_t CL, int64_t S, torch::Tensor dbg, int64_t abl,
             torch::Tensor kbs) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqg: m <= 128");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqg: shape");
  const int RT = N / 128;
  const int G = RT * (int)S;
  TORCH_CHECK(CL == 1 || CL == 2, "wqg: CL");
  TORCH_CHECK(CL == 1 || (S % 2 == 0) || (RT % 2 == 0), "wqg: odd S needs an even row-tile count");
  const int NWR = CL == 2 ? (int)(S / 2 - 1 + (S & 1)) : (int)(S - 1);
  TORCH_CHECK(stg.numel() >= (int64_t)RT * NWR * 8 * 2048, "wqg: staging buffer");
  TORCH_CHECK(sync.numel() >= (int64_t)G + (int64_t)RT * 8 * 32, "wqg: sync buffer");
  wqg::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.stg = (float*)stg.data_ptr();
  p.tick = (unsigned*)sync.data_ptr();
  p.cnt = (unsigned*)sync.data_ptr() + G;
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.out = (__nv_bfloat16*)out.data_ptr();
  TORCH_CHECK(S >= 1 && S <= 15, "wqg: S <= 15");
  // K rank boundaries: kbs (cpu int64, S + 1 entries) for an uneven split, else (r KB) / S
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqg: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqg: kbs must span [0, KB]");
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 2, "wqg: each rank needs >= 2 k-blocks");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 128 ? ((m + 7) & ~7) : 128;   // x rows per tile: ceil8(m) (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqg_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqg: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 32};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqg_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqg: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQGL(kq, ws, xs, cl, s, ab)                                                                                  \
  if (KQ == kq && WS == ws && XS == xs && CL == cl && S == s && abl == ab) {                                        \
    using GG = wqg::Geo<kq, ws, xs, ((ab) & 4096) ? 4 * wqg::PIECE : 0, 1 << (((ab) >> 13) & 3), ((ab) & 65536) ? 1 : 0>; \
    auto kf = wqg::kern<kq, ws, xs, cl, s, ab>;                                                                       \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqg::RA<kq * 8>::THREADS); cfg.dynamicSmemBytes = GG::SMEM;          \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl;                                      \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = cl > 1 ? 1 : 0;                                                                    \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wqg launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQG_LIST(WQGL)
  TORCH_CHECK(false, "wqg: no instantiation KQ=", KQ, " WS=", WS, " XS=", XS, " CL=", CL, " S=", S, " abl=", abl);
}
