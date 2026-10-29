#define WQQ_LIST(X) X(8, 6, 128, 0) X(8, 6, 128, 4096) X(8, 6, 128, 10)
// wqq (agent_m256, Oct 29 2026): split-K GEMM on the 12-bit compressed BF16 weights for shapes whose row count tiles
// badly (qkv: N = 2304 = 18 x 128): CTA = 128 weight rows (2 consumer warpgroups x 64 rows, A = decoded units from
// registers, wgmma m64nNTk16 with NT = 128 or 256 tokens, B = x tile by TMA, 128B swizzle) over one of S K ranges of
// its row tile (G = RT x S CTAs, plain launch, no clusters: qkv m <= 128 uses S = 7 -> 126 CTAs). Loop as wqy (LF:
// raw units double-buffered, the LDS of k-block j + 2 right after the commit of group j; odd k-block counts end with a
// peeled single step). Units / stream order / escape records: scratch/agent_m256/wqy_host.py (wqy_orders, wqy_stream2,
// plan_wqy2).
// Split-K reduction (global, FP32): the NT / 8 n-blocks of the tile are split into S token chunks; rank r owns chunk r
// (n-blocks [o0(r), o1(r))). Every CTA writes its non-owned n-blocks (FP32, from registers) to a staging buffer, then
// sums the owned n-blocks of the S - 1 partners into its own accumulators (one FP32 sum per element, partners in rank
// order), converts once to BF16 and TMA-stores its chunk (stmatrix.trans per n-block, box 64 rows x 8 tokens). No
// partial is ever summed in BF16.
// Protocols: PLAIN (default): st.global data, CTA barrier, thread 0 fence.acq_rel.gpu + red.release on the row tile's
// arrival counter (monotonic; the target is S x (call index + 1), derived from the value the fetch-add returned), poll
// with ld.acquire. LL (ABL 4096): every staged FP32 travels as an 8 B word {data, call epoch} (no fence / counter; the
// reader re-loads 16 B until both epochs match; epoch = per-CTA call tick + 1, all CTAs of a call agree).
// Both need all S CTAs of a row tile co-resident (1 CTA / SM, G <= #SMs): each CTA spins (bounded: __trap after ~2^31
// polls) for its partners.
// ABL (diagnostics, inexact): 1 no wgmma, 2 no x data, 4 fake decode input, 8 no W data, 16 no reduction (each CTA
// stores its own partial's chunk), 32 NOWAIT, 64 no decode ALU, 256 no escape patch. Exact: 2048 no early probes,
// 4096 LL, 8388608 STAG. dbg rows (32 words): 0 start, 1 first, 2 loop end (wg0), 3 staged, 4 synced, 5 smid, 6 end,
// 7 loop end (wg1), 8 / 9 clock64 at first / loop end, 16..21 WQQ_ECLK stage clocks.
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

namespace wqq {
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
DEV uint32_t mbar_test(uint32_t bar, uint32_t phase) {
  uint32_t r;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r;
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
DEV void stg4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEV float4 ldg4(const float* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEV void stg4cg(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEV float4 ldg4cg(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEV void wgmma256(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
constexpr int NCW = 8, WB = NCW * 1536;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqy_host.wqy_stream2)
  const uint32_t* esc;           // wqy_host.plan_wqy2: [RT * S * 8][44]
  long long* dbg;                // timelines [G][32] (optional)
  float* stg;                    // staging: PLAIN [RT][S][NB][2 h][128 t][4], LL [..][8] (data, epoch pairs)
  unsigned* cnt;                 // PLAIN: per row tile arrival counter [RT] (monotonic, zeroed once)
  unsigned* tick;                // LL: per-CTA call counter [G] (monotonic, zeroed once; staging zeroed once)
  int m, N, KB, RT, S;
  uint32_t base4, xtb;
  int km[16], nm[16];            // rank r: k-blocks [km[r], km[r] + nm[r])
};

template <int WS, int XS, int NT>
struct Geo {
  static constexpr int XT = NT * 128;                         // x tile: NT tokens x 64 k BF16
  static constexpr int XR = XS * XT, WR = WS * WB;
  static constexpr int RECS = NCW * 176;
  static constexpr int OFF_W = XR, OFF_REC = XR + WR, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1;            // x full/empty, W full/empty, records
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8 + 16;
  static_assert(XR >= 2 * (NT / 8) * 1024, "output tiles (8 tokens x 64 rows x 2 warpgroups per n-block) in the x ring");
  static_assert(SMEM <= 232448, "shared memory");
};

constexpr int THREADS = 384, RCONS = 240;
template <int V> using IC = std::integral_constant<int, V>;

template <int WS, int XS, int NT, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<WS, XS, NT>;
  constexpr int XT = GG::XT, NA = NT / 2, NB = NT / 8;   // accumulators per thread, n-blocks per tile
  constexpr bool STAG = ABL & 8388608;
  constexpr bool LL = ABL & 4096;
  constexpr bool NOW = ABL & 32;
  constexpr bool RED = !(ABL & 16);
  constexpr int DBGW = 32;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint32_t* epw = (uint32_t*)(recbar + 1);   // LL: this call's epoch (written by warp 10 at kernel start)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int S = p.S;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int KBc = p.nm[ks], km0 = p.km[ks];
#define WQQ_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
#define WQQ_CK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_; }
  if (tid == 0) {
    WQQ_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
  }
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const size_t wstride = (size_t)p.RT * S * WB;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB;
  uint64_t pol = 0;
  auto wload = [&](const int c) {
    const int slot = c % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB, wsrc + (size_t)c * wstride, WB, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int c) {
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, p.xtb);
    tma_2d(xring + slot * XT, &xmap, (km0 + c) * 64, 0, bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 44), GG::RECS, s2u(recbar));
    if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < KBc; c++) wload(c);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (!NOW) for (int c = 0; c < XS && c < KBc; c++) xload(c);
  }
  if (LL && RED && warp == NCW + 2 && lane == 0) {
    // call epoch: this CTA's call count + 1 (every call runs every CTA once: all CTAs agree)
    const unsigned ep = atomicAdd(p.tick + b, 1u) + 1u;
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s2u(epw)), "r"(ep) : "memory");
  }
  __syncthreads();
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (!NOW) {
      if (wprod) {
        if constexpr (STAG) {
          mbar_wait(s2u(&wfull[0]), 0);
          for (int c = 1; c < WS && c < KBc; c++) wload(c);
        }
        for (int c = WS; c < KBc; c++) {
          mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
          wload(c);
        }
      } else if (xprod) {
        for (int c = XS; c < KBc; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload(c);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 176;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;
  uint32_t A0[16], A1[16];
  uint4 wq2[2][3];
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + slot * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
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
  Ring xc = {0, 0}, xr = {0, 0}, wrl = {0, 0}, wl = {0, 0};
  uint32_t xok = 0, wok = 0;
  auto step = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int sp) {
    if (!NOW && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    if (j + 2 < KBc && !NOW && !wok) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    wg_fence();
    if constexpr (EP) {
      Ring x = xc, w = wl;
      adv(x, XS); adv(w, WS);
      xok = mbar_test(s2u(&xfull[x.s]), x.ph);
      wok = mbar_test(s2u(&wfull[w.s]), w.ph);
    }
    {
      const uint64_t d0 = make_desc(xring + xc.s * XT);
      if constexpr (ABL & 1) {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      } else if constexpr (NT == 256) {
        wgmma256(acc, Ac + 0, d0 + 0); wgmma256(acc, Ac + 4, d0 + 2); wgmma256(acc, Ac + 8, d0 + 4); wgmma256(acc, Ac + 12, d0 + 6);
      } else {
        wgmma128(acc, Ac + 0, d0 + 0); wgmma128(acc, Ac + 4, d0 + 2); wgmma128(acc, Ac + 8, d0 + 4); wgmma128(acc, Ac + 12, d0 + 6);
      }
    }
    wg_commit();
    lds_into(wq2[sp], wl.s, j + 2);
    adv(wl, WS);
    wg_wait<1>();
    adv(xc, XS);
    if (j > 0) {
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    decw(An, wq2[1 - sp]);
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
  };
  if (KBc > 0) {
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[0], wl.s, 0);
    adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    decw(A0, wq2[0]);
    patch(0, A0);
    if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
    adv(wrl, WS);
    if (KBc > 1) {
      if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_into(wq2[1], wl.s, 1);
      adv(wl, WS);
    }
  }
  if (tid == 0) WQQ_TS(1)
  WQQ_CK(8)
  const int KBe = KBc & ~1;
#pragma unroll 1
  for (int j0 = 0; j0 < KBe; j0 += 2) {
    step(j0, A0, A1, 0);
    step(j0 + 1, A1, A0, 1);
  }
  if (KBc & 1) step(KBe, A0, A1, 0);   // odd count: one more step (outside the loop: no conditional back-edge)
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NA; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQQ_TS(2)
  WQQ_CK(9)
  if (tid == 128) WQQ_TS(7)
  // ---------------- split-K reduction + store ----------------
#ifdef WQQ_ECLK
  long long ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ecl) :: "memory");
#define ECK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK(k)
#endif
  // token chunks: rank r owns n-blocks [o0(r), o1(r)) (NB = q S + rm: the first rm ranks get q + 1)
  const int q = NB / S, rm = NB % S;
  auto o0f = [&](const int r) { return r * q + (r < rm ? r : rm); };
  const int o0 = RED ? o0f(ks) : 0, o1 = RED ? o0f(ks + 1) : NB;
  if constexpr (RED) {
    constexpr int W = LL ? 8 : 4;                       // staged floats per (n-block, thread)
    float* tbase = p.stg + (size_t)rt * S * NB * 256 * W;
    float* mine = tbase + (size_t)ks * NB * 256 * W + (size_t)(h * 128 + t) * W;
    uint32_t ep = 0;
    if constexpr (LL) ep = lds32(s2u(epw));
    const float epf = __uint_as_float(ep);
#pragma unroll
    for (int i = 0; i < NB; i++) {
      if (i >= o0 && i < o1) continue;
      float* d = mine + (size_t)i * 256 * W;
      if constexpr (LL) {
        stg4cg(d, acc[4 * i], epf, acc[4 * i + 1], epf);
        stg4cg(d + 4, acc[4 * i + 2], epf, acc[4 * i + 3], epf);
      } else {
        stg4(d, acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
      }
    }
    ECK(16)
    if (tid == 0) WQQ_TS(3)
    if constexpr (!LL) {
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        unsigned old;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.cnt + rt) : "memory");
        const unsigned target = (old / (unsigned)S + 1u) * (unsigned)S;
        unsigned v = old + 1u;
        long long spins = 0;
        while ((int)(v - target) < 0) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.cnt + rt) : "memory");
          if (++spins > (1ll << 31)) __trap();
        }
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
    }
    ECK(17)
    if (tid == 0) WQQ_TS(4)
    // owned n-blocks: add the partners' partials in rank order (fixed order: deterministic)
    for (int s = 0; s < S; s++) {
      if (s == ks) continue;
      const float* src = tbase + (size_t)s * NB * 256 * W + (size_t)(h * 128 + t) * W;
#pragma unroll
      for (int i = 0; i < NB; i++) {
        if (i < o0 || i >= o1) continue;
        const float* qp = src + (size_t)i * 256 * W;
        if constexpr (LL) {
          float4 a, c;
          long long spins = 0;
          do { a = ldg4cg(qp); if (++spins > (1ll << 31)) __trap(); } while (__float_as_uint(a.y) != ep || __float_as_uint(a.w) != ep);
          do { c = ldg4cg(qp + 4); if (++spins > (1ll << 31)) __trap(); } while (__float_as_uint(c.y) != ep || __float_as_uint(c.w) != ep);
          acc[4 * i] += a.x; acc[4 * i + 1] += a.z; acc[4 * i + 2] += c.x; acc[4 * i + 3] += c.z;
        } else {
          const float4 a = ldg4(qp);
          acc[4 * i] += a.x; acc[4 * i + 1] += a.y; acc[4 * i + 2] += a.z; acc[4 * i + 3] += a.w;
        }
      }
    }
    ECK(18)
  }
  // BF16 tiles of the owned n-blocks: per n-block an [8 tokens][64 rows] 128B-swizzled 1 KB tile per warpgroup
  // (stmatrix.x2.trans: matrix q = rows 16 w4 + 8 q .., lane l < 16 addresses stored row l & 7), x ring (all loops done)
  asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups are done with the x ring
  const uint32_t tbuf = xring + (uint32_t)(h * NB * 1024);
#pragma unroll
  for (int i = 0; i < NB; i++) {
    if (i < o0 || i >= o1) continue;
    const __nv_bfloat162 m0 = __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]);
    const __nv_bfloat162 m1 = __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]);
    const int r_ = lane & 7, qm = (lane >> 3) & 1;
    const int chunk = 2 * w4 + qm;
    const uint32_t a = tbuf + (uint32_t)(i * 1024 + r_ * 128 + ((chunk ^ r_) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
  ECK(19)
  if (t == 0) {
    for (int i = o0; i < o1; i++)
      if (8 * i < p.m)
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(8 * i), "r"(tbuf + (uint32_t)(i * 1024)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  ECK(20)
  if (tid == 0) WQQ_TS(6)
}
}  // namespace wqq

#ifndef WQQ_LIST   // (WS, XS, NT, ABL)
#define WQQ_LIST(X) X(8, 6, 128, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqq_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqy_stream2(..) uint8; x [m, K] bf16 (m <= NT); out [m, N] bf16; esc: plan_wqy2(..); rk: int64 CPU [S, 4] (main
// start, main count, 0, 0) per K rank; stg: float32 staging >= RT S (NT / 8) 256 W; cnt: int32 [RT] zeroed once;
// tick: int32 [G] zeroed once (LL; staging zeroed once as well)
void wqq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t NT, torch::Tensor dbg, int64_t abl, torch::Tensor rk, torch::Tensor stg,
             torch::Tensor cnt, torch::Tensor tick) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(NT == 128 || NT == 256, "wqq: NT = 128 or 256");
  TORCH_CHECK(m >= 1 && m <= NT, "wqq: m <= NT");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqq: shape");
  const int S = (int)rk.size(0);
  TORCH_CHECK(S >= 1 && S <= 16 && rk.numel() == 4 * S && rk.device().is_cpu() && rk.dtype() == torch::kInt64, "wqq: rk [S, 4]");
  const int RT = N / 128, G = RT * S;
  wqq::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.stg = (float*)stg.data_ptr();
  p.cnt = (unsigned*)cnt.data_ptr();
  p.tick = (unsigned*)tick.data_ptr();
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT; p.S = S;
  const bool ll = abl & 4096;
  TORCH_CHECK(stg.numel() >= (int64_t)RT * S * (NT / 8) * 256 * (ll ? 8 : 4), "wqq: staging too small");
  TORCH_CHECK(cnt.numel() >= RT && tick.numel() >= G, "wqq: counters");
  const int64_t* r = rk.data_ptr<int64_t>();
  int tot = 0;
  for (int i = 0; i < 16; i++) { p.km[i] = 0; p.nm[i] = 0; }
  for (int i = 0; i < S; i++) {
    p.km[i] = (int)r[4 * i]; p.nm[i] = (int)r[4 * i + 1];
    TORCH_CHECK(r[4 * i + 3] == 0 && p.nm[i] >= 2 && p.nm[i] <= 64 && p.km[i] == tot, "wqq: contiguous ranks of >= 2 k-blocks");
    tot += p.nm[i];
  }
  TORCH_CHECK(tot == KB, "wqq: ranks must cover all k-blocks");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < NT ? ((m + 7) & ~7) : (int)NT;   // stale rows past m feed only unstored tokens
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult rr = wqq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "wqq: x tensor map failed ", (int)rr);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 8};
    cuuint32_t estr[2] = {1, 1};
    CUresult rr = wqq_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "wqq: out tensor map failed ", (int)rr);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQQL(ws, xs, nt, ab)                                                                                           \
  if (WS == ws && XS == xs && NT == nt && abl == ab) {                                                                \
    using GG = wqq::Geo<ws, xs, nt>;                                                                                  \
    auto kf = wqq::kern<ws, xs, nt, ab>;                                                                              \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    kf<<<G, wqq::THREADS, GG::SMEM, st>>>(xmap, p, omap);                                                             \
    cudaError_t e = cudaGetLastError();                                                                               \
    TORCH_CHECK(e == cudaSuccess, "wqq launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQQ_LIST(WQQL)
  TORCH_CHECK(false, "wqq: no instantiation WS=", WS, " XS=", XS, " NT=", NT, " abl=", abl);
}
