// wqkn (Oct 31): wqkt (src/wqkt.cu: 64-row CTAs, two K-phase consumer warpgroups instantiated per warpgroup, TMA x and
// W rings with compile-time slots, early probes, uniform escape test, FP32 phase merge, S = 1 or a cluster pair S = 2)
// with the token tile NT in {16, 32, 64, 128} as a template parameter: wgmma m64nNTk16 (NT / 2 accumulators), x tiles
// of NT token rows, NT-sized merge / exchange / store tiles. The host takes the smallest NT >= m.
// ABL: exact options 4096 XPF (x rows prefetched into L2 at kernel start), 128 EVN (per-lane escape test), 2048 no early
// x probe; diagnostics 1 no wgmma, 2 no x data, 8 no W data, 16 WWRAP, 64 no decode, 256 no patch, 512 KT.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>
#include <utility>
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

namespace wqkn {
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

DEV uint4 ldg128(const void* a) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}

template <int NT> DEV void wgmmaN(float* d, const uint32_t* a, uint64_t db);
template <> DEV void wgmmaN<16>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <> DEV void wgmmaN<32>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <> DEV void wgmmaN<64>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <> DEV void wgmmaN<128>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
constexpr int R = 64, WB = 4 * 1536, CHB = 2 * WB;
constexpr int THREADS = 384, RCONS = 240, RECW = 176;   // 8 consumer warps x 176 B of escape records

struct Params {
  const uint8_t* w;              // per K rank: [NCH][RT * S][CHB] (wqg_stream(wg_units(units, 1), starts, GW = 2))
  const uint32_t* esc;           // escape records [RT * S * 8][44] (plan_wqkn)
  long long* dbg;                // timelines [G][DBGW] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[3];                     // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
  const __nv_bfloat16* x;        // XPF: x rows prefetched into L2 at kernel start
  int K;
};

constexpr int gcd_c(int a, int b) { return b == 0 ? a : gcd_c(b, a % b); }
template <typename F, int... Is> DEV void unroll_seq(std::integer_sequence<int, Is...>, F&& f) { (f(std::integral_constant<int, Is>{}), ...); }

template <int XS, int WS, int NT>
struct Geo {
  static constexpr int XT = NT * 128, XCH = 2 * XT;
  static constexpr int OFF_W = ((XS * XCH + 1023) / 1024) * 1024, OFF_RECV = OFF_W + WS * CHB, OFF_REC = OFF_RECV + 16384, OFF_BAR = OFF_REC + 8 * RECW;
  static constexpr int NBAR = 2 * XS + 2 * WS + 2;   // x full / empty, W full / empty, records, receive
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(XS >= 2, "x ring >= 2 chunks (merge + store tiles live in it)");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int XS, int WS, int S, int ABL, int NT>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<XS, WS, NT>;
  constexpr int XT = GG::XT, XCH = GG::XCH;
  constexpr int HALF = NT / 4, NQ = NT / 16;   // accumulators per thread per token half; float4s of a half
  static_assert(NT == 16 || NT == 32 || NT == 64 || NT == 128, "wqkn: NT in {16, 32, 64, 128}");
  static_assert(S == 1 || S == 2, "wqkn: S = 1 or 2");
  constexpr bool XPF = ABL & 4096, KT = ABL & 512, EVN = ABL & 128;
  // U = lcm(XS, WS) unrolled steps: x slot (v % U) % XS and W slot (v % U) % WS are compile-time constants
  constexpr int U = (XS * WS) / gcd_c(XS, WS);
  static_assert(XS >= 2 && WS >= 3 && U % 2 == 0 && U <= 12, "wqkn: XS >= 2, WS >= 3, lcm(XS, WS) even and <= 12");
  static_assert(XS * XCH >= 2 * NT * 128 + 2 * ((NT * 64 + 1023) / 1024) * 1024, "wqkn: x ring too small for the merge + store tiles");
  // EP (default; ABL 2048 off): the x full barrier of chunk v + 1 is probed (test_wait) right after the fence of step v;
  // step v + 1 only waits if that probe failed (the probe's smem round trip rides in the wgmma issue)
  constexpr bool EP = !(ABL & 2048);
  constexpr int DBGW = KT ? 160 : 16;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recv = sb + GG::OFF_RECV, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0, NCH = KBc / 2;
#define WQKN_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
  if (tid == 0) {
    WQKN_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
  }
  const bool xprod = warp == 8 && lane == 0, wprod = warp == 9 && lane == 0;
  const size_t wstride = (size_t)p.RT * S * CHB;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * CHB;
  uint64_t pol = 0;
  auto wload = [&](const int c) {
    const int slot = c % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : CHB);
    // WWRAP (ABL 16, diagnostic): chunk c reads source chunk c % 4 of this CTA (distinct per CTA, L2-resident after the
    // first pass): the full smem traffic of the kernel without the DRAM stream (inexact)
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * CHB, wsrc + (size_t)((ABL & 16) ? (c & 3) : c) * wstride, CHB, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int c) {
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_expect_tx(bar, 0); return; }
    mbar_expect_tx(bar, p.xtb * 2);
    tma_2d(xring + slot * XCH, &xmap, (kb0 + 2 * c) * 64, 0, bar);
    tma_2d(xring + slot * XCH + XT, &xmap, (kb0 + 2 * c + 1) * 64, 0, bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), 8); }   // all 8 consumer warps release
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int c = 0; c < WS && c < NCH; c++) wload(c);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }   // both warpgroups read a chunk
    mbar_init(s2u(recbar), 1);
    mbar_init(s2u(rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    mbar_expect_tx(s2u(rbar), S == 2 ? NT * 128 : 0);   // the partner's 16 KB FP32 half (st.async, complete_tx)
    mbar_expect_tx(s2u(recbar), 8 * RECW);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * 8 * 44), 8 * RECW, s2u(recbar));
    if constexpr (XPF) {
      for (int r = b; r < p.m; r += (int)gridDim.x)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x + (size_t)r * p.K), "r"((uint32_t)(p.K * 2)) : "memory");
    }
    for (int c = 0; c < XS && c < NCH; c++) xload(c);
  }
  __syncthreads();
  if (S == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (xprod) {
      for (int c = XS; c < NCH; c++) {
        mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
        xload(c);
      }
    } else if (wprod) {
      for (int c = WS; c < NCH; c++) {
        mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
        wload(c);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  // the consumer code is instantiated per warpgroup (h a compile-time constant: x tile descriptors are uniform values,
  // no per-wgmma R2UR moves)
  auto consumer = [&](auto hc) {
  constexpr int h = decltype(hc)::value;
  const int w4 = warp & 3, t = tid & 127;
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * RECW;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;
  uint32_t A0[16], A1[16];
  uint4 q0[3], q1[3];
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + h * WB + w4 * 1536 + lane * 16;   // this lane's 16 B of sub-block h in a W slot
  auto lds3 = [&](uint4 (&q)[3], const int slot) {
    const uint32_t a = wlane + slot * CHB;
    q[0] = lds128(a); q[1] = lds128(a + 512); q[2] = lds128(a + 1024);
  };
  long long kt0 = 0;
  auto ktst = [&](const int v, const int k) {
    if constexpr (KT) {
      if (t == 0 && p.dbg && v >= 8 && v < 13) {
        long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory");
        p.dbg[b * DBGW + 16 + 32 * h + 6 * (v - 8) + k] = c_ - kt0;
      }
    }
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
  // escapes of local k-block j into Ab. Records (plan_wqkn): n | same << 8 | elem << 13 | hb << 18 | next << 26.
  // Default: the warp-uniform mask (words 40 / 41) holds one bit per patch call in call order (k-blocks h, h + 2, ..):
  // a shift and a vote, no divergent branch on the common path. EVN (ABL 128): mask indexed by the local k-block.
  auto patch = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (ABL & 256) return;
    bool hit;
    if constexpr (!EVN) {
      const bool any = em0 & 1u;
      em0 = (em0 >> 1) | (em1 << 31); em1 >>= 1;
      if (!__any_sync(0xffffffffu, any)) return;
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
#pragma unroll
        for (int r = 0; r < 16; r++)
          if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
        more = (myrec >> 8) & 1u;
        const uint32_t nx = myrec >> 26;
        myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      } while (more);
    }
  };
  const int NV = NCH;   // virtual k-blocks of this warpgroup: real local k-block 2 v + h (chunk v, sub-index h)
  // 4-step unrolled loop: x / W slot of chunk v = compile-time v % 4 (XS = WS = 4), xph = parity of the traversal
  uint32_t xph = 0, wph = 0, xok = 0, wok = 0;   // ring traversal parities of chunk v; probes for steps v + 1
  // step v (K = v % U): group v on Ac (x tile h of chunk v, x slot K % XS); LDS of chunk v + 2's raw unit into ql
  // (W wait after the issue unless probed at step v - 1); wait<1> (group v - 1 retired: x chunk v - 1 released, An
  // free); decode + patch of v + 1 (raw unit LDS'd at step v - 1) into An, W chunk v + 1 released.
  auto step = [&](auto kc, const int v, uint32_t (&Ac)[16], uint32_t (&An)[16], uint4 (&ql)[3], uint4 (&qd)[3]) {
    constexpr int K = decltype(kc)::value;
    constexpr int KX = K % XS, KW = K % WS;
    ktst(v, 0);
    if (!(EP && xok)) mbar_wait(s2u(&xfull[KX]), xph);
    wg_fence();
    const uint32_t wok_now = wok;
    if constexpr (EP) {
      xok = mbar_test(s2u(&xfull[(KX + 1) % XS]), KX + 1 >= XS ? (xph ^ 1u) : xph);
      wok = mbar_test(s2u(&wfull[(KW + 3) % WS]), KW + 3 >= WS ? (wph ^ 1u) : wph);   // W chunk v + 3 (used at v + 1)
    }
    {
      const uint64_t d0 = make_desc(xring + KX * XCH + h * XT);
      if constexpr (!(ABL & 1)) {
        wgmmaN<NT>(acc, Ac + 0, d0 + 0); wgmmaN<NT>(acc, Ac + 4, d0 + 2); wgmmaN<NT>(acc, Ac + 8, d0 + 4); wgmmaN<NT>(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    ktst(v, 1);
    if (v + 2 < NV && !(EP && wok_now)) mbar_wait(s2u(&wfull[(KW + 2) % WS]), KW + 2 >= WS ? (wph ^ 1u) : wph);
    lds3(ql, (KW + 2) % WS);                                   // past the end: re-reads a valid slot (unused)
    wg_wait<1>();
    ktst(v, 2);
    if (v > 0 && t == 0) mbar_arrive(s2u(&xempty[(KX + XS - 1) % XS]));
    if (v + 1 < NV) {
      decw(An, qd);
      if constexpr (KT) { asm volatile("" :: "r"(An[0]), "r"(An[15]) : "memory"); }
      ktst(v, 3);
      patch(2 * (v + 1) + h, An);
      ktst(v, 4);
      __syncwarp();
      if (lane == 0) mbar_arrive(s2u(&wempty[(KW + 1) % WS]));
    }
    if constexpr (KX == XS - 1) xph ^= 1u;
    if constexpr (KW == WS - 1) wph ^= 1u;
    ktst(v, 5);
  };
  if (NV > 0) {
    mbar_wait(s2u(&wfull[0]), 0);
    lds3(q0, 0);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    decw(A0, q0);
    patch(h, A0);
    __syncwarp();
    if (lane == 0) mbar_arrive(s2u(&wempty[0]));
    if (NV > 1) {
      mbar_wait(s2u(&wfull[1]), 0);
      lds3(q1, 1);
    }
  }
  if (tid == 0) WQKN_TS(1)
  long long lc0 = 0;
  if (tid == 0 && p.dbg) asm volatile("mov.u64 %0, %%clock64;" : "=l"(lc0) :: "memory");
  if constexpr (KT) { if (t == 0) asm volatile("mov.u64 %0, %%clock64;" : "=l"(kt0) :: "memory"); }
#pragma unroll 1
  for (int v0 = 0; v0 < NV; v0 += U) {
    unroll_seq(std::make_integer_sequence<int, U>{}, [&](auto kc) {
      constexpr int K = decltype(kc)::value;
      if (v0 + K < NV) {
        if constexpr (K % 2 == 0) step(kc, v0 + K, A0, A1, q0, q1);
        else step(kc, v0 + K, A1, A0, q1, q0);
      }
    });
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQKN_TS(2)
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 15] = c_ - lc0; }
  if (tid == 128) WQKN_TS(7)
  // ---------------- epilogue ----------------
  auto store_half = [&](const int hf, const uint32_t tile) {
    // BF16 (one rounding of the FP32 sum). Lanes g, g ^ 1 swap one value so that each holds a row pair (2 rp, 2 rp + 1)
    // of one token: a [64 tokens][64 rows] 128B-swizzled tile + one TMA store
    const int g = lane >> 2, cc = lane & 3;
    const bool odd = g & 1;
    const int rp = 8 * w4 + (g >> 1);
#pragma unroll
    for (int i = 0; i < NQ; i++) {
      const float* v = acc + HALF * hf + 4 * i;
      const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
      const uint32_t row = tile + (uint32_t)(tk * 128);
      const uint32_t a0 = row + (uint32_t)((((rp >> 2) ^ (tk & 7)) << 4) + ((rp & 3) << 2));
      const uint32_t a1 = row + (uint32_t)(((((rp + 4) >> 2) ^ (tk & 7)) << 4) + (((rp + 4) & 3) << 2));
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(a0), "r"(*(const uint32_t*)&lo) : "memory");
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1), "r"(*(const uint32_t*)&hi) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
    if (t == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(rt * R), "r"((NT / 2) * hf), "r"(tile) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  };
  // phase merge: warpgroup h keeps token half h and hands the other half of its partial to the sibling through the
  // consumed x ring ([k][t] float4 slots: region 1 - h written by h, read by 1 - h). H = h as a template constant
  // (acc must only be indexed by constants or it moves to local memory).
  auto epi = [&](auto hc) {
    constexpr int H = decltype(hc)::value;
    asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups are past their last wgmma reads of the x ring
    const uint32_t gb = xring + (uint32_t)((1 - H) * NT * 128) + (uint32_t)(t * 16);
#pragma unroll
    for (int k = 0; k < NQ; k++)
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(gb + k * 2048), "f"(acc[HALF * (1 - H) + 4 * k]),
                   "f"(acc[HALF * (1 - H) + 4 * k + 1]), "f"(acc[HALF * (1 - H) + 4 * k + 2]), "f"(acc[HALF * (1 - H) + 4 * k + 3]) : "memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");
    const uint32_t rb = xring + (uint32_t)(H * NT * 128) + (uint32_t)(t * 16);
#pragma unroll
    for (int k = 0; k < NQ; k++) {
      const float4 r = lds128f(rb + k * 2048);
      acc[HALF * H + 4 * k] += r.x; acc[HALF * H + 4 * k + 1] += r.y; acc[HALF * H + 4 * k + 2] += r.z; acc[HALF * H + 4 * k + 3] += r.w;
    }
    // store tiles behind the two merge regions (1024 B aligned: [NT / 2 tokens][64 rows] BF16, 128B swizzle)
    const uint32_t tile = xring + (uint32_t)(2 * NT * 128) + (uint32_t)(H * ((NT * 64 + 1023) / 1024) * 1024);
    if constexpr (S == 2) {
      // cluster pair (K halves): rank c owns token half c; warpgroup c receives the partner's half c, warpgroup 1 - c
      // sends its half 1 - c to the partner's warpgroup 1 - c
      uint32_t c;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barrier is initialized
      if ((uint32_t)H != c) {
        const uint32_t dst = mapa(recv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(rbar), c ^ 1u);
#pragma unroll
        for (int k = 0; k < NQ; k++)
          st_async4(dst + k * 2048, acc[HALF * H + 4 * k], acc[HALF * H + 4 * k + 1], acc[HALF * H + 4 * k + 2], acc[HALF * H + 4 * k + 3], bar);
      } else {
        mbar_wait_cl(s2u(rbar), 0);
#pragma unroll
        for (int k = 0; k < NQ; k++) {
          const float4 r = lds128f(recv + (uint32_t)(k * 2048 + t * 16));
          acc[HALF * H + 4 * k] += r.x; acc[HALF * H + 4 * k + 1] += r.y; acc[HALF * H + 4 * k + 2] += r.z; acc[HALF * H + 4 * k + 3] += r.w;
        }
        store_half(H, tile);
      }
    } else {
      store_half(H, tile);
    }
  };
  epi(std::integral_constant<int, h>{});
  if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA store read out of smem
  if constexpr (S == 2) {   // the sending warpgroup's CTA stays until the pair is done
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  if (tid == 0) WQKN_TS(6)
  };
  if (warp < 4) consumer(std::integral_constant<int, 0>{});
  else consumer(std::integral_constant<int, 1>{});
}
}  // namespace wqkn

#ifndef WQKN_LIST   // (XS, WS, S, ABL, NT)
#define WQKN_LIST(X) X(4, 4, 1, 4096, 32)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqkn_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqg_stream(wg_units(units, 1), starts, GW = 2) uint8; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wqkn
void wqkn_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
              int64_t XS, int64_t WS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqkn: m <= 128");
  const int NT = m <= 16 ? 16 : m <= 32 ? 32 : m <= 64 ? 64 : 128;
  TORCH_CHECK(N % wqkn::R == 0 && K == KB * 64, "wqkn: shape");
  TORCH_CHECK(S == 1 || S == 2, "wqkn: S = 1 or 2");
  const int RT = N / wqkn::R, G = RT * (int)S;
  wqkn::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.K = K;
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqkn: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 3; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqkn: kbs must span [0, KB]");
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 4 && (p.kb[r + 1] - p.kb[r]) % 4 == 0,
                                          "wqkn: each rank needs a k-block count that is a multiple of 4");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = (m + 7) & ~7;   // x rows per tile: ceil8(m) <= NT (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqkn_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqkn: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)(NT / 2)};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqkn_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqkn: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQKNL(xs, ws, s, ab, nt)                                                                                      \
  if (XS == xs && WS == ws && S == s && abl == ab && NT == nt) {                                                      \
    using GG = wqkn::Geo<xs, ws, nt>;                                                                                 \
    auto kf = wqkn::kern<xs, ws, s, ab, nt>;                                                                              \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqkn::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                       \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (s) >= 2 ? 2 : 1;                       \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wqkn launch failed: ", cudaGetErrorString(e));                                     \
    return;                                                                                                           \
  }
  WQKN_LIST(WQKNL)
  TORCH_CHECK(false, "wqkn: no instantiation XS=", XS, " WS=", WS, " S=", S, " abl=", abl, " NT=", NT);
}
