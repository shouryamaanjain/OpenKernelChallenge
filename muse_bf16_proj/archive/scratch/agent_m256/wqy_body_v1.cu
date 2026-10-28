// wqy (agent_m256, Oct 28 2026): 128 < m <= 256 GEMM on the 12-bit compressed BF16 weights (natural-k units:
// compress_nat + wg_units(units, 2), stream order per K rank: scratch/agent_m128/wqg_host.py wqg_stream), wgmma
// m64n256k16 with A = decoded weights in registers, B = x tile (TMA, 128B swizzle, all 256 tokens; rows past m are
// stale and only feed tokens >= m, which are never stored). Derived from src/wqx_body.cu (agent_m128b, m = 128).
// CTA = 128 weight rows x all 256 tokens over one of S K ranges (S = 1, or S = 2 on a cluster pair). 2 consumer
// warpgroups (64 rows each, 128 FP32 accumulators per thread) at 240 registers + 1 producer warpgroup (24).
// Loop (per consumer warpgroup, DP = 2): issue group j on A[j & 1], then wait<1> (group j - 1 retired), decode k-block
// j + 1 (raw unit loaded one k-block earlier) into A[(j + 1) & 1], patch its escapes, release its W slot and load k-block
// j + 2's raw unit. x / W "full" barriers of the next chunks are probed with a non-blocking test_wait right after the
// fence (only a failed probe waits later).
// S = 2 epilogue: CTA c (cluster rank) owns tokens 128c .. 128c + 127; every consumer thread sends the 64 accumulators of
// the other token half to the same thread of the partner (st.async, 16 B each, mbarrier complete_tx; 64 KB per CTA),
// adds the partner's 64 FP32 values to its own, converts once to BF16 (stmatrix.trans into a 128B-swizzled [128 tokens]
// [64 rows] tile) and the warpgroup TMA-stores it. No partial is ever summed in BF16.
// AL (ABL 65536): the 64 KB receive area aliases the x ring (no dedicated buffer, so deeper rings fit): every consumer
// warp of the pair signals "loop done" on both CTAs' fbar (count 16) and the sends wait for it.
// ABL (diagnostics, inexact): 1 no wgmma, 2 no x data, 4 fake decode input (no LDS), 8 no W data, 16 no K-split
// reduction (own half stored), 32 NOWAIT (no consumer barrier waits / arrives, producers load nothing), 64 no decode
// ALU, 256 no escape patch. Exact options: 2048 no early test_wait probes, 65536 AL, 262144 CH = 2 (2 k-blocks per ring
// slot), 524288 BK (bulk DSMEM exchange via a staged copy in the own x ring), 8388608 STAG (W chunk 0 first, the rest of the initial ring after it lands). 1048576 WATCH (diagnostic stamps).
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

namespace wqy {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_arrive_cl(uint32_t cbar) {   // arrive (release, cluster scope) on a barrier given by a shared::cluster address
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(cbar) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV uint32_t mbar_test(uint32_t bar, uint32_t phase) {   // non-blocking probe: 1 if the phase with this parity completed
  uint32_t r;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r;
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {   // acquire at cluster scope (data / arrivals from the partner CTA)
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
DEV void sts128f(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEV void bulk_s2s(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {   // own smem -> partner smem (DSMEM)
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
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
DEV void wgmma256(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// x tile: 256 tokens x 64 k BF16 (32 KB); receive area per consumer warpgroup: 128 threads x 64 FP32 (32 KB);
// output tile per warpgroup: 128 tokens x 64 rows BF16 (16 KB)
constexpr int NCW = 8, WB = NCW * 1536, XT = 256 * 128, RH = 128 * 64 * 4, OT = 128 * 128;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqg_stream(wg_units(units, 2), starts))
  const uint32_t* esc;           // plan_wqx: [RT * S * 8][44]
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
};

template <int WS, int XS, int CH, bool AL>
struct Geo {   // CH = k-blocks per ring slot (x and W); AL: receive area aliases the x ring
  static constexpr int XR = XS * XT * CH, WR = WS * WB * CH;
  static constexpr int RECS = NCW * 176;   // per consumer warp: 32 linked records, 8 first-index words, 2 mask words, 2 pad
  static constexpr int RECV = AL ? 0 : 2 * RH;
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 2 + 2;     // x full/empty, W full/empty, records, receive x2, fbar, sdone
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(!AL || XR >= 2 * RH + 2 * OT, "AL: receive area (64 KB) + output tiles (32 KB) live in the x ring");
  static_assert(XR >= 4 * OT, "S = 1 / no-reduction tiles (64 KB) live in the x ring");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 384, RCONS = 240;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  constexpr int CH = (ABL & 262144) ? 2 : 1;
  constexpr bool AL = ABL & 65536;
  using GG = Geo<WS, XS, CH, AL>;
  constexpr bool WATCH = ABL & 1048576;
  constexpr bool STAG = ABL & 8388608;
  constexpr int DBGW = WATCH ? 160 : 16;
  constexpr bool NOW = ABL & 32;
  constexpr bool RED = S == 2 && !(ABL & 16);
  // BK (ABL 524288): bulk DSMEM exchange: the non-owned half is staged in the own x ring (st.shared), one 32 KB
  // cp.async.bulk smem -> partner smem per warpgroup; the partner confirms receipt on sdone before this CTA may exit
  constexpr bool BK = ABL & 524288;
  static_assert(!(BK && AL), "BK stages in the x ring: dedicated receive buffer only");
  static_assert(!BK || XS * CH * XT >= 2 * RH + 2 * OT, "BK: staging (64 KB) + output tiles (32 KB) in the x ring");
  static_assert(S == 1 || S == 2, "wqy: S = 1 or 2");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
  const uint32_t recv = AL ? xring : sb + GG::OFF_RECV;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [2] one per consumer warpgroup (the partner's half of its tile)
  uint64_t* fbar = rbar + 2;      // AL: all 16 consumer warps of the pair finished their loops (x rings free)
  uint64_t* sdone = fbar + 1;     // BK: the partner received both bulk copies (count 2)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQY_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
  if (tid == 0) {
    WQY_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
  }
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const int NCH = KBc / CH;                       // ring slots (chunks) of this CTA
  const size_t wstride = (size_t)p.RT * S * WB * CH;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * CH;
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
    mbar_expect_tx(bar, p.xtb * CH);
#pragma unroll
    for (int u = 0; u < CH; u++) tma_2d(xring + (slot * CH + u) * XT, &xmap, (kb0 + c * CH + u) * 64, 0, bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 44), GG::RECS, s2u(recbar));
    if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < NCH; c++) wload(c);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);
  }
  if (tid == 0) {
    // receive barriers: the partner's 32 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      mbar_init(s2u(&rbar[i]), 1);
      mbar_expect_tx(s2u(&rbar[i]), RED ? RH : 0);
    }
    mbar_init(s2u(fbar), 16);
    mbar_init(s2u(sdone), 2);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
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
      } else if (xprod) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload(c);
        }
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
  float acc[128];
#pragma unroll
  for (int i = 0; i < 128; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 176;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;   // em: warp-uniform mask of local k-blocks with escapes
  uint32_t A0[16], A1[16];
  uint4 wr[3];
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_unit = [&](const uint32_t slot, const int sub, const int j) {   // k-block j = sub-th of the chunk in slot
    if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  // decode the raw unit in wr into Ab (4 slices of 16 k)
  auto dec = [&](uint32_t (&Ab)[16]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) {
      const uint32_t lg = s_ == 0 ? wr[0].x : s_ == 1 ? wr[0].y : s_ == 2 ? wr[0].z : wr[0].w;
      const uint32_t lg8 = s_ == 0 ? wr[1].x : s_ == 1 ? wr[1].y : s_ == 2 ? wr[1].z : wr[1].w;
      const uint32_t cw = s_ == 0 ? wr[2].x : s_ == 1 ? wr[2].y : s_ == 2 ? wr[2].z : wr[2].w;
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
  // patch this lane's escapes of k-block j into Ab. Records (scratch/agent_m128b/wqx_host.py plan_wqx):
  // n | same << 8 | elem << 13 | hb << 18 | next << 26 (same = the lane's next record has the same n)
  auto patch = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (!(ABL & 256)) {
      const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
      if ((em & 1u) && (myrec & 0xFFu) == (uint32_t)j) {
        uint32_t more;
        do {
          const int e = (myrec >> 13) & 31;
          const uint32_t hb = (myrec >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int r = 0; r < 16; r++)
            if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          more = (myrec >> 8) & 1u;
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
    }
  };
  constexpr bool EP = !(ABL & 2048) && !NOW;
  Ring xc = {0, 0};          // x chunk of the current k-block
  Ring xr = {0, 0};          // next x chunk to release
  Ring wrl = {0, 0};         // next W chunk to release
  Ring wl = {0, 0};          // W chunk of the next k-block to load (LDS)
  uint32_t xok = 0, wok = 0; // early probes: x of the next chunk, W of the chunk loaded at the end of this step
  // one k-block j (sub-index par = j % CH of its chunk, a literal at both call sites): group j on Ac, then decode k-block
  // j + 1 (raw unit in wr) into An, patch it, release its W chunk if complete, load k-block j + 2's raw unit
  auto step = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc;
        adv(x, XS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[wl.s]), wl.ph);
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma256(acc, Ac + 0, d0 + 0);
        wgmma256(acc, Ac + 4, d0 + 2);
        wgmma256(acc, Ac + 8, d0 + 4);
        wgmma256(acc, Ac + 12, d0 + 6);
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
        if (cfirst && !NOW && !(EP && wok)) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
        lds_unit(wl.s, par, j + 2);
        if (clast) adv(wl, WS);
      }
    }
  };
  if (KBc > 0) {
    // prologue: k-block 0 decoded into A0, k-block 1's raw unit loaded
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_unit(wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    dec(A0);
    patch(0, A0);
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
  if (tid == 0) WQY_TS(1)
#define WQY_CK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_; }
  WQY_CK(8)
  // two k-blocks per iteration, unconditionally (KBc even, checked on the host): a conditional second step made NVVM
  // carry the accumulators across the back-edge as integer registers, which ptxas answers by serializing every wgmma
#pragma unroll 1
  for (int j0 = 0; j0 < KBc; j0 += 2) {
    step(j0, A0, A1, 0);
    step(j0 + 1, A1, A0, 1 % CH);
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 128; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQY_TS(2)
  WQY_CK(9)
  if (tid == 128) WQY_TS(7)
#ifdef WQY_ECLK
  // epilogue stage clocks of thread 0 (dbg[10..15] as cycle deltas): 10 cluster wait (+ AL wait), 11 sends, 12 receive
  // wait, 13 adds, 14 BF16 tile + bar, 15 TMA store issue + read wait
  long long ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ecl) :: "memory");
#define ECK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK(k)
#endif
  // ---------------- epilogue ----------------
  // BF16 tile [128 tokens][64 rows] (128B swizzle) of token half hf (acc[64 hf ..]) by stmatrix.trans: one rounding of
  // the FP32 sum. Lane l addresses stored row r_ (token 8 (2k + (q >> 1)) + r_) of matrix q (rows 16 w4 + 8 (q & 1) ..)
  auto tile_bf16 = [&](const uint32_t tile, const int hf) {
    const int q = lane >> 3, r_ = lane & 7;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float* v = acc + 64 * hf + 8 * k;
      const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
      const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
      const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
                      "r"(*(const uint32_t*)&m3) : "memory");
    }
  };
  auto tile_store = [&](const uint32_t tile, const int hf) {   // after the warpgroup's fence + bar.sync
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(128 * hf), "r"(tile) : "memory");
  };
  if constexpr (RED) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's barriers are initialized
    if constexpr (AL) {
      // this warp's wgmma are done: tell both CTAs; send only once all 16 consumer warps of the pair are done
      __syncwarp();
      if (lane == 0) { mbar_arrive_cl(mapa(s2u(fbar), c)); mbar_arrive_cl(mapa(s2u(fbar), c ^ 1u)); }
      mbar_wait_cl(s2u(fbar), 0);
    }
    ECK(10)
    const uint32_t myrecv = recv + (uint32_t)(h * RH);
    if constexpr (BK) {
      asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups are done with the x ring
      const uint32_t stg = xring + (uint32_t)(h * RH) + (uint32_t)(t * 16);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 16; k++) sts128f(stg + k * 2048, acc[64 + 4 * k], acc[65 + 4 * k], acc[66 + 4 * k], acc[67 + 4 * k]);
      } else {
#pragma unroll
        for (int k = 0; k < 16; k++) sts128f(stg + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k]);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
      if (t == 0) bulk_s2s(mapa(myrecv, c ^ 1u), xring + (uint32_t)(h * RH), RH, mapa(s2u(&rbar[h]), c ^ 1u));
    } else {
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[h]), c ^ 1u);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 16; k++) st_async4(dst + k * 2048, acc[64 + 4 * k], acc[65 + 4 * k], acc[66 + 4 * k], acc[67 + 4 * k], bar);
      } else {
#pragma unroll
        for (int k = 0; k < 16; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], bar);
      }
    }
    ECK(11)
    if (tid == 0) WQY_TS(3)
    mbar_wait_cl(s2u(&rbar[h]), 0);
    if (BK && t == 0) mbar_arrive_cl(mapa(s2u(sdone), c ^ 1u));   // the partner's copy into this CTA is complete
    ECK(12)
    if (tid == 0) WQY_TS(4)
    if (c == 0) {
#pragma unroll
      for (int k = 0; k < 16; k++) {
        const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
        acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
      }
    } else {
#pragma unroll
      for (int k = 0; k < 16; k++) {
        const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
        acc[64 + 4 * k] += r.x; acc[65 + 4 * k] += r.y; acc[66 + 4 * k] += r.z; acc[67 + 4 * k] += r.w;
      }
    }
    ECK(13)
    uint32_t tile;
    if constexpr (AL || BK) tile = xring + 2 * RH + h * OT;    // x ring past the receive / staging area
    else {                                                // own receive half, once every thread read its slots
      asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
      tile = myrecv;
    }
    if (c == 0) tile_bf16(tile, 0); else tile_bf16(tile, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
    ECK(14)
    if (t == 0) { tile_store(tile, (int)c); asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
  } else {
    // S = 1 (or the no-reduction diagnostic): both consumer warpgroups are done with the x ring, tiles go there
    asm volatile("bar.sync 1, 256;" ::: "memory");
    const uint32_t tile = xring + (uint32_t)(h * 2 * OT);
    if constexpr (S == 1) {
      tile_bf16(tile, 0);
      tile_bf16(tile + OT, 1);
    } else {
      uint32_t c;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
      if (c == 0) tile_bf16(tile, 0); else tile_bf16(tile, 1);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
    if (t == 0) {
      if constexpr (S == 1) { tile_store(tile, 0); tile_store(tile + OT, 1); }
      else { uint32_t c; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c)); tile_store(tile, (int)c); }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
  if (BK && t == 0) mbar_wait_cl(s2u(sdone), 0);   // the staged half was copied out (the partner received it)
  ECK(15)
  if (tid == 0) WQY_TS(6)
}
}  // namespace wqy

#ifndef WQY_LIST   // (WS, XS, S, ABL)
#define WQY_LIST(X) X(5, 3, 2, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqy_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqg_stream(wg_units(units, 2), starts) uint8; x [m, K] bf16 (m <= 256); out [m, N] bf16; esc: plan_wqx
void wqy_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 256, "wqy: m <= 256");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqy: shape");
  const int RT = N / 128;
  const int G = RT * (int)S;
  wqy::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  TORCH_CHECK(S == 1 || S == 2, "wqy: S = 1 or 2");
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqy: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqy: kbs must span [0, KB]");
  const int CHh = (abl & 262144) ? 2 : 1;
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 2 && (p.kb[r + 1] - p.kb[r]) % (2 * CHh) == 0,
                                          "wqy: each rank needs an even k-block count (multiple of 2 CH)");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 256 ? ((m + 7) & ~7) : 256;   // x rows per tile: ceil8(m) (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqy_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqy: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 128};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqy_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqy: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQYL(ws, xs, s, ab)                                                                                            \
  if (WS == ws && XS == xs && S == s && abl == ab) {                                                                  \
    using GG = wqy::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 65536) != 0>;                                          \
    auto kf = wqy::kern<ws, xs, s, ab>;                                                                               \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqy::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = s;                                       \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wqy launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQY_LIST(WQYL)
  TORCH_CHECK(false, "wqy: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}
