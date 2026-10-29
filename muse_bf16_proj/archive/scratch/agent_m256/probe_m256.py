# okc: problem=muse_bf16_proj
"""probe_m256 (agent_m256): m=256 unpooler / o with wqy (src/wqy_body.cu: 128-row x 256-token CTAs, 2 consumer
warpgroups x m64n256k16 with register-decoded 12-bit weights as the A operand, K split over cluster pairs with a 64 KB
st.async exchange) vs the pinned cuBLASLt configs and torch.mm, timed on the judge GPU, + the SM clock under a
tensor-only and a full load. kernel_fn is plain torch; everything else happens in prepare()."""
import os
import statistics
import time
import atexit
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]

class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


PRE = r"""#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
"""
CUDA_WQY = PRE + r"""#define WQY_LIST(X) X(5, 3, 2, 0) X(5, 3, 2, 5) X(5, 3, 2, 7) X(5, 3, 2, 10) X(5, 3, 2, 13) X(5, 3, 2, 16) X(5, 3, 2, 26) X(5, 3, 2, 4096) X(5, 3, 2, 8388608)
// wqy (agent_m256, Oct 28 2026): 128 < m <= 256 GEMM on the 12-bit compressed BF16 weights (natural-k units:
// compress_nat + wg_units(units, 2); W stream order per K rank built by scratch/agent_m256/wqy_host.py), wgmma
// m64n256k16 with A = decoded weights in registers, B = x tile (TMA, 128B swizzle, all 256 tokens; rows past m are
// zero / stale and only feed tokens >= m, which are never stored). Derived from src/wqx_body.cu (agent_m128b, m = 128).
// CTA = 128 weight rows x all 256 tokens over one K rank (S = 1, or S = 2 on a cluster pair). 2 consumer warpgroups
// (64 rows each, 128 FP32 accumulators per thread) at 240 registers + 1 producer warpgroup (24).
// Loop (per consumer warpgroup, LF as in wqx): step j issues group j on A[j & 1], right after the commit loads k-block
// j + 2's raw unit (double-buffered: wgmma.fence waits for in-flight register loads, so an LDS issued late in a step
// would stall the next fence), waits for group j - 1 (wait<1>), then decodes k-block j + 1 into A[(j + 1) & 1], patches
// its escapes and releases its W slot. The x / W "full" barriers of the next chunks are probed with test_wait right
// after the fence (only a failed probe waits at the next step).
// S = 2 epilogue: CTA c owns tokens 128c .. 128c + 127; each consumer thread sends the 64 accumulators of the other
// token half to the same thread of the partner (st.async, 16 B each, complete_tx on the partner's barrier; 64 KB per
// CTA), adds the partner's 64 FP32 values to its own, converts once to BF16 (stmatrix.trans into a 128B-swizzled
// [128 tokens][64 rows] tile in its receive area) and the warpgroup TMA-stores it. No partial is ever summed in BF16.
// AT (ABL 4096, asymmetric tail, S = 2): the x tile is loaded as two 128-token boxes, the OWN token half in rows
// 0..127, so acc[0..63] is always the owned half. Each rank runs a main range of k-blocks with m64n256 (both halves)
// and then a tail range with m64n128 on the owned half only (the tail range is the same for both ranks of a pair and
// is excluded from both main ranges): the non-owned half is final after the main range and is sent at the start of
// the tail, so the 64 KB DSMEM transfer overlaps the tail instead of following the loop.
// ABL (diagnostics, inexact): 1 no wgmma, 2 no x data, 4 fake decode input (no LDS), 8 no W data, 16 no K-split
// reduction (own half stored), 32 NOWAIT (no consumer barrier waits / arrives, producers load nothing), 64 no decode
// ALU, 256 no escape patch, 16384 NOCL (plain launch, no cluster attribute; with 16 only). Exact options: 2048 no early
// test_wait probes, 4096 AT, 8388608 STAG (W chunk 0 first, the rest of the initial ring after it lands); runtime rot
// (ROT: per-row-tile rotation of the main k-block range). 1048576 WATCH (chunk arrival stamps; dbg rows of 160).
// dbg row (DBGW = 32 words per CTA): 0 start, 1 first k-block, 2 loop end (wg 0), 3 sent, 4 received, 5 smid, 6 end,
// 7 loop end (wg 1), 8 clock64 at first, 9 clock64 at loop end, 10 tail start (globaltimer), 16..21 WQY_ECLK stages.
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

namespace wqy {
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
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// x tile: 256 tokens x 64 k BF16 (32 KB; AT: two 16 KB token halves); receive area per consumer warpgroup: 128 threads
// x 64 FP32 (32 KB); output tile per warpgroup: 128 tokens x 64 rows BF16 (16 KB)
constexpr int NCW = 8, WB = NCW * 1536, XT = 256 * 128, XH = 128 * 128, RH = 128 * 64 * 4, OT = 128 * 128;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqy_host.wqy_stream)
  const uint32_t* esc;           // wqy_host.plan_wqy: [RT * S * 8][44]
  long long* dbg;                // timelines [G][32] (optional; WATCH: [G][160])
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int km[4], nm[4], kt[4], nt[4]; // rank r: main k-blocks [km, km + nm) (m64n256), then tail [kt, kt + nt) (AT: m64n128)
  int rot;                        // ROT: row tile rt starts its main range at offset ((rt % rot) nm) / rot (wraps)
};

template <int WS, int XS, int S>
struct Geo {
  static constexpr int XR = XS * XT, WR = WS * WB;
  static constexpr int RECS = NCW * 176;   // per consumer warp: 32 linked records, 8 first-index words, 2 mask words, 2 pad
  static constexpr int RECV = S == 2 ? 2 * RH : 0;
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 2;          // x full/empty, W full/empty, records, receive x2
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(XR >= 4 * OT, "S = 1 / no-reduction tiles (64 KB) live in the x ring");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 384, RCONS = 240;
template <int V> using IC = std::integral_constant<int, V>;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<WS, XS, S>;
  constexpr bool WATCH = ABL & 1048576;
  constexpr bool STAG = ABL & 8388608;
  constexpr bool AT = ABL & 4096;
  constexpr int DBGW = WATCH ? 160 : 32;
  constexpr bool NOW = ABL & 32;
  constexpr bool RED = S == 2 && !(ABL & 16);
  static_assert(S == 1 || S == 2, "wqy: S = 1 or 2");
  static_assert(!AT || S == 2, "wqy: AT needs S = 2");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recv = sb + GG::OFF_RECV, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [2] one per consumer warpgroup (the partner's half of its tile)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;   // ks = cluster rank (cluster dims (S, 1, 1))
  const int KBm = p.nm[ks], KBc = KBm + p.nt[ks], km0 = p.km[ks], kt0 = p.kt[ks];
  // ROT: CTAs that would read the same x k-block at the same time (same rank, lockstep) start their main range at
  // different offsets, so concurrent sharers of an x line sit in different GPCs (consecutive clusters fill a GPC)
  const int koff = p.rot > 1 ? ((rt % p.rot) * KBm) / p.rot : 0;
#define WQY_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
#define WQY_CK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_; }
  if (tid == 0) {
    WQY_TS(0)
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
  auto xload = [&](const int c) {   // k-block c of this rank's order (main range, then tail range)
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    int kc = c + koff;
    if (kc >= KBm) kc -= KBm;
    const int kx = (c < KBm ? km0 + kc : kt0 + (c - KBm)) * 64;
    if constexpr (AT) {
      const bool both = c < KBm;
      mbar_expect_tx(bar, both ? 2 * XH : XH);
      tma_2d(xring + slot * XT, &xmap, kx, 128 * ks, bar);                     // own token half -> rows 0..127
      if (both) tma_2d(xring + slot * XT + XH, &xmap, kx, 128 * (1 - ks), bar);  // other half -> rows 128..255
    } else {
      mbar_expect_tx(bar, p.xtb);
      tma_2d(xring + slot * XT, &xmap, kx, 0, bar);
    }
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
  if (tid == 0) {
    // receive barriers: the partner's 32 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      mbar_init(s2u(&rbar[i]), 1);
      mbar_expect_tx(s2u(&rbar[i]), RED ? RH : 0);
    }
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
      } else if (WATCH && p.dbg && lane == 0 && (warp == NCW + 2 || warp == NCW + 3)) {
        const bool wx = warp == NCW + 2;   // warp 10: W chunks, warp 11: x chunks
        for (int c = 0; c < KBc && c < 64; c++) {
          const int n_ = wx ? WS : XS;
          mbar_wait(s2u(wx ? &wfull[c % n_] : &xfull[c % n_]), (uint32_t)((c / n_) & 1));
          long long t_;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
          p.dbg[b * DBGW + (wx ? 32 : 96) + c] = t_;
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
  uint4 wq2[2][3];                                   // raw units, double-buffered by k-block parity
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + slot * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  // decode the raw unit w into Ab (4 slices of 16 k)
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
  // patch this lane's escapes of local k-block j into Ab. Records (wqy_host.plan_wqy):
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
  // send the non-owned token half (AT: acc[64..127]; else rank 0 sends acc[64..127], rank 1 acc[0..63]) to the
  // partner's receive area [h][16 chunks][128 threads][16 B]
  auto send_half = [&]() {
    const uint32_t c = (uint32_t)ks;
    const uint32_t dst = mapa(recv + (uint32_t)(h * RH) + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[h]), c ^ 1u);
    if (AT || c == 0) {
#pragma unroll
      for (int k = 0; k < 16; k++) st_async4(dst + k * 2048, acc[64 + 4 * k], acc[65 + 4 * k], acc[66 + 4 * k], acc[67 + 4 * k], bar);
    } else {
#pragma unroll
      for (int k = 0; k < 16; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], bar);
    }
  };
  constexpr bool EP = !(ABL & 2048) && !NOW;
  Ring xc = {0, 0};          // x chunk of the current k-block
  Ring xr = {0, 0};          // next x chunk to release
  Ring wrl = {0, 0};         // next W chunk to release
  Ring wl = {0, 0};          // W chunk of k-block j + 2 (LDS target of step j)
  uint32_t xok = 0, wok = 0; // early probes: x chunk of k-block j + 1, W chunk of k-block j + 3
  // step j (sp = j & 1, literal at the call sites); NT = 256 (both token halves) or 128 (AT tail: own half, acc[0..63]);
  // SEND: send the non-owned half right after this step's wait<1> (the last m64n256 group retired)
  auto stepLF = [&](auto ntc, auto sendc, const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int sp) {
    constexpr int NT = decltype(ntc)::value;
    constexpr bool SEND = decltype(sendc)::value;
    if (!NOW && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    if (j + 2 < KBc && !NOW && !wok) mbar_wait(s2u(&wfull[wl.s]), wl.ph);   // chunk of k-block j + 2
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
        wgmma256(acc, Ac + 0, d0 + 0);
        wgmma256(acc, Ac + 4, d0 + 2);
        wgmma256(acc, Ac + 8, d0 + 4);
        wgmma256(acc, Ac + 12, d0 + 6);
      } else {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      }
    }
    wg_commit();
    // raw unit of k-block j + 2 right after the issue; unconditional (past the end it re-reads a valid slot, unused)
    lds_into(wq2[sp], wl.s, j + 2);
    adv(wl, WS);
    // group j - 1 retired (An free). SEND drains the pipeline: ptxas serializes every wgmma (C7514) if the accumulators
    // of the m64n256 groups are read while any wgmma is in flight
    if constexpr (SEND) wg_wait<0>(); else wg_wait<1>();
    if constexpr (SEND) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");          // the partner's barriers are initialized
      if (tid == 0) WQY_TS(10)
      send_half();
      if (tid == 0) WQY_TS(3)
    }
    adv(xc, XS);
    if (j > 0) {                                                           // k-block j - 1 closed its x chunk
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    decw(An, wq2[1 - sp]);                                                 // k-block j + 1 (loaded at step j - 1)
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
  };
  if (KBc > 0) {
    // prologue: k-block 0 decoded into A0 (raw via wq2[0]), k-block 1's raw unit in wq2[1]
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
  if (tid == 0) WQY_TS(1)
  WQY_CK(8)
  // two k-blocks per iteration, unconditionally (even counts, checked on the host): a conditional second step made NVVM
  // carry the accumulators across the back-edge as integer registers, which ptxas answers by serializing every wgmma
#pragma unroll 1
  for (int j0 = 0; j0 < KBm; j0 += 2) {
    stepLF(IC<256>(), std::false_type(), j0, A0, A1, 0);
    stepLF(IC<256>(), std::false_type(), j0 + 1, A1, A0, 1);
  }
  bool sent = false;
  if constexpr (AT && RED) {
    if (KBc > KBm) {   // tail: the first step sends the (final) non-owned half, then m64n128 on the own half
      stepLF(IC<128>(), std::true_type(), KBm, A0, A1, 0);
      stepLF(IC<128>(), std::false_type(), KBm + 1, A1, A0, 1);
#pragma unroll 1
      for (int j0 = KBm + 2; j0 < KBc; j0 += 2) {
        stepLF(IC<128>(), std::false_type(), j0, A0, A1, 0);
        stepLF(IC<128>(), std::false_type(), j0 + 1, A1, A0, 1);
      }
      sent = true;
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 128; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQY_TS(2)
  WQY_CK(9)
  if (tid == 128) WQY_TS(7)
  // ---------------- epilogue ----------------
#ifdef WQY_ECLK
  // epilogue stage clocks of thread 0 (dbg[16..21] as cycle deltas): 16 cluster wait, 17 sends, 18 receive wait,
  // 19 adds, 20 BF16 tile + bar, 21 TMA store issue + read wait
  long long ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ecl) :: "memory");
#define ECK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK(k)
#endif
  // BF16 tile [128 tokens][64 rows] (128B swizzle) of the accumulator half hf (acc[64 hf ..]) by stmatrix.trans: one
  // rounding of the FP32 sum. Lane l addresses stored row r_ (token 8 (2k + (q >> 1)) + r_) of matrix q (rows 16 w4 +
  // 8 (q & 1) ..)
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
  auto tile_store = [&](const uint32_t tile, const int tokhalf) {   // after the warpgroup's fence + bar.sync
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(128 * tokhalf), "r"(tile) : "memory");
  };
  if constexpr (RED) {
    if (!sent) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's barriers are initialized
      ECK(16)
      send_half();
      ECK(17)
      if (tid == 0) WQY_TS(3)
    }
    mbar_wait_cl(s2u(&rbar[h]), 0);
    ECK(18)
    if (tid == 0) WQY_TS(4)
    const uint32_t myrecv = recv + (uint32_t)(h * RH);
    const bool own0 = AT || ks == 0;   // the owned half sits in acc[0..63]
    if (own0) {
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
    ECK(19)
    asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");   // every thread read its slots: the tile may overwrite them
    if (own0) tile_bf16(myrecv, 0); else tile_bf16(myrecv, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
    ECK(20)
    if (t == 0) { tile_store(myrecv, ks); asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
  } else {
    // S = 1 (or the no-reduction diagnostic): both consumer warpgroups are done with the x ring, tiles go there
    asm volatile("bar.sync 1, 256;" ::: "memory");
    const uint32_t tile = xring + (uint32_t)(h * 2 * OT);
    if constexpr (S == 1) {
      tile_bf16(tile, 0);
      tile_bf16(tile + OT, 1);
    } else {
      if (AT || ks == 0) tile_bf16(tile, 0); else tile_bf16(tile, 1);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
    if (t == 0) {
      if constexpr (S == 1) { tile_store(tile, 0); tile_store(tile + OT, 1); }
      else tile_store(tile, ks);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
  ECK(21)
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

// w: wqy_stream(..) uint8; x [m, K] bf16 (m <= 256); out [m, N] bf16; esc: plan_wqy(..); rk: int64 CPU [S, 4] =
// (main start, main count, tail start, tail count) per K rank
void wqy_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor rk, int64_t rot) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 256, "wqy: m <= 256");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqy: shape");
  TORCH_CHECK(S == 1 || S == 2, "wqy: S = 1 or 2");
  const bool at = abl & 4096;
  TORCH_CHECK(!at || (S == 2 && m > 128), "wqy: AT needs S = 2 and m > 128");
  const int RT = N / 128;
  const int G = RT * (int)S;
  wqy::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  TORCH_CHECK(rk.numel() == 4 * S && rk.device().is_cpu() && rk.dtype() == torch::kInt64, "wqy: rk [S, 4] int64 CPU");
  const int64_t* r = rk.data_ptr<int64_t>();
  for (int i = 0; i < 4; i++) { p.km[i] = 0; p.nm[i] = 0; p.kt[i] = 0; p.nt[i] = 0; }
  for (int i = 0; i < S; i++) {
    p.km[i] = (int)r[4 * i]; p.nm[i] = (int)r[4 * i + 1]; p.kt[i] = (int)r[4 * i + 2]; p.nt[i] = (int)r[4 * i + 3];
    TORCH_CHECK(p.nm[i] % 2 == 0 && p.nt[i] % 2 == 0 && p.nm[i] + p.nt[i] >= 2, "wqy: even k-block counts per rank");
    TORCH_CHECK(at || p.nt[i] == 0, "wqy: a tail range needs AT");
    TORCH_CHECK(p.km[i] >= 0 && p.km[i] + p.nm[i] <= KB && p.kt[i] >= 0 && p.kt[i] + p.nt[i] <= KB, "wqy: ranges");
  }
  p.base4 = (uint32_t)base * 0x01010101u;
  p.rot = (int)rot;
  // NOCL (ABL 16384, diagnostics without the K-split reduction only): plain launch without a cluster attribute
  const bool nocl = abl & 16384;
  TORCH_CHECK(!nocl || S == 1 || (abl & 16), "wqy: NOCL needs S = 1 or the no-reduction diagnostic");
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    // x rows per box: AT: 128 (two token halves; rows past m are zero-filled), else ceil8(m) (stale rows feed only
    // unstored tokens)
    const int rb = at ? 128 : (m < 256 ? ((m + 7) & ~7) : 256);
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult rr = wqy_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "wqy: x tensor map failed ", (int)rr);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 128};
    cuuint32_t estr[2] = {1, 1};
    CUresult rr = wqy_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "wqy: out tensor map failed ", (int)rr);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQYL(ws, xs, s, ab)                                                                                            \
  if (WS == ws && XS == xs && S == s && abl == ab) {                                                                  \
    using GG = wqy::Geo<ws, xs, s>;                                                                                   \
    auto kf = wqy::kern<ws, xs, s, ab>;                                                                               \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqy::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at_[1];                                                                                       \
    at_[0].id = cudaLaunchAttributeClusterDimension; at_[0].val.clusterDim.x = s;                                     \
    at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1;                                                         \
    cfg.attrs = at_; cfg.numAttrs = (s > 1 && !nocl) ? 1 : 0;                                                         \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wqy launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQY_LIST(WQYL)
  TORCH_CHECK(false, "wqy: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}
"""
CUDA_LTS = PRE + r"""// cuBLASLt with explicitly configured algorithms: out[m, n] = x[m, k] @ W^T, BF16 in, FP32 accumulate, BF16 out.
// Four operand layouts (the weights can be repacked in prepare()):
//   0: column-major, A = W as stored [n, k] with op T, B = x^T          (cuBLAS's own choice)
//   1: column-major, A = W^T packed [k, n] (op N),      B = x^T
//   2: row-major,    A = x [m, k],        B = W as stored [n, k] with op T
//   3: row-major,    A = x [m, k],        B = W^T packed [k, n]
// A config is the 9 cublasLtMatmulAlgoConfigAttributes (algo id, tile, split-K, reduction, swizzle, custom option,
// stages, inner shape, cluster shape). lts_enum lists the configs cublasLtMatmulAlgoCheck accepts for a shape (all
// algorithm ids x tiles x stages, algo ids with many tiles also x cluster shapes); lts_expand adds split-K / swizzle /
// custom-option / cluster variants of given configs; lts_run runs one config.
#include <cublasLt.h>
#include <map>
#include <set>
#include <tuple>
#include <vector>
#include <array>

namespace lts {
static cublasLtHandle_t handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
  return h;
}
struct Desc {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
};
// descriptors are cached per (m, n, k, layout): creation stays out of the timed calls
static Desc& desc(int m, int n, int k, int layout) {
  static std::map<std::tuple<int, int, int, int>, Desc> cache;
  auto key = std::make_tuple(m, n, k, layout);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  Desc d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const bool row = layout >= 2, packed = layout & 1;
  cublasOperation_t ta, tb;
  if (!row) {
    ta = packed ? CUBLAS_OP_N : CUBLAS_OP_T; tb = CUBLAS_OP_N;
    if (packed) cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, n, k, n);   // W^T [k][n] = col-major n x k, ld n
    else cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, k);          // W [n][k] = col-major k x n, ld k
    cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&d.d, CUDA_R_16BF, n, m, n);
  } else {
    ta = CUBLAS_OP_N; tb = packed ? CUBLAS_OP_N : CUBLAS_OP_T;
    cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, m, k, k);
    if (packed) cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, n, n);
    else cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, n, k, k);
    cublasLtMatrixLayoutCreate(&d.d, CUDA_R_16BF, m, n, n);
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    for (auto l : {d.a, d.b, d.d}) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
  }
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cache[key] = d;
  return cache[key];
}
using Cfg = std::array<int64_t, 9>;
static bool set_attr(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {
  if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
static Cfg get_cfg(const cublasLtMatmulAlgo_t& a) {
  Cfg c{};
  for (int i = 0; i < 9; i++) {
    size_t w = 0;
    if (i >= 7) { uint16_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); c[i] = v; }
    else { uint32_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); c[i] = v; }
  }
  return c;
}
static std::vector<uint32_t> caps(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> v(bytes / 4);
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, v.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS) return {0};
  return v;
}
static uint32_t cap1(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  uint32_t v = 0; size_t w = 0; cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &w); return v;
}
static bool make_algo(const Cfg& c, cublasLtMatmulAlgo_t& a) {
  if (cublasLtMatmulAlgoInit(handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             (int)c[0], &a) != CUBLAS_STATUS_SUCCESS) return false;
  for (int i = 1; i < 9; i++) if (!set_attr(a, i, c[i]) && c[i] != 0) return false;
  return true;
}
// FP32 accumulation only, no TF32, split-K only with an FP32 (compute type) reduction; returns workspace or -1
static int64_t check(Desc& d, const cublasLtMatmulAlgo_t& a, int64_t wsmax) {
  const Cfg c = get_cfg(a);
  if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
  uint64_t flags = 0; size_t w = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags), &w) != CUBLAS_STATUS_SUCCESS) return -1;
  if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) return -1;
  if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return -1;
  cublasLtMatmulHeuristicResult_t r{};
  if (cublasLtMatmulAlgoCheck(handle(), d.op, d.a, d.b, d.d, d.d, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
  if (r.state != CUBLAS_STATUS_SUCCESS || (int64_t)r.workspaceSize > wsmax) return -1;
  return (int64_t)r.workspaceSize;
}
static torch::Tensor pack(const std::vector<Cfg>& cs, const std::vector<int64_t>& wss) {
  auto t = torch::zeros({(int64_t)cs.size(), 10}, torch::kInt64);
  for (size_t i = 0; i < cs.size(); i++) { for (int j = 0; j < 9; j++) t[i][j] = cs[i][j]; t[i][9] = wss[i]; }
  return t;
}
}  // namespace lts

// all accepted configs: heuristics + every algo id x tile x stages (+ cluster shapes when the algo has many tiles)
torch::Tensor lts_enum(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t clusters) {
  auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout);
  std::set<lts::Cfg> seen;
  std::vector<lts::Cfg> out; std::vector<int64_t> wss;
  auto add = [&](const cublasLtMatmulAlgo_t& a) {
    const lts::Cfg c = lts::get_cfg(a);
    if (seen.count(c)) return;
    seen.insert(c);
    const int64_t ws = lts::check(d, a, wsmax);
    if (ws >= 0) { out.push_back(c); wss.push_back(ws); }
  };
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t wsb = (uint64_t)wsmax;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
  cublasLtMatmulHeuristicResult_t res[128]; int got = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lts::handle(), d.op, d.a, d.b, d.d, d.d, pref, 128, res, &got) == CUBLAS_STATUS_SUCCESS)
    for (int i = 0; i < got; i++) if (res[i].state == CUBLAS_STATUS_SUCCESS) add(res[i].algo);
  cublasLtMatmulPreferenceDestroy(pref);
  int ids[256]; int nid = 0;
  cublasLtMatmulAlgoGetIds(lts::handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 256, ids, &nid);
  for (int i = 0; i < nid; i++) {
    cublasLtMatmulAlgo_t a{};
    if (cublasLtMatmulAlgoInit(lts::handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
    const auto tiles = lts::caps(a, CUBLASLT_ALGO_CAP_TILE_IDS), stages = lts::caps(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
    for (auto t : tiles) for (auto s : stages) {
      auto b = a;
      if (!lts::set_attr(b, 1, t) || !lts::set_attr(b, 6, s)) continue;
      add(b);
      if (clusters && tiles.size() > 100)
        for (int cl : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) { auto c = b; if (lts::set_attr(c, 8, cl)) add(c); }
    }
  }
  return lts::pack(out, wss);
}

// variants of the given configs: split-K (FP32 reduction), swizzle, custom option, cluster shape
torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs) {
  auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout);
  std::set<lts::Cfg> seen;
  std::vector<lts::Cfg> out; std::vector<int64_t> wss;
  auto add = [&](const cublasLtMatmulAlgo_t& a) {
    const lts::Cfg c = lts::get_cfg(a);
    if (seen.count(c)) return;
    seen.insert(c);
    const int64_t ws = lts::check(d, a, wsmax);
    if (ws >= 0) { out.push_back(c); wss.push_back(ws); }
  };
  auto cc = cfgs.cpu();
  for (int64_t r = 0; r < cc.size(0); r++) {
    lts::Cfg c; for (int j = 0; j < 9; j++) c[j] = cc[r][j].item<int64_t>();
    cublasLtMatmulAlgo_t a{};
    if (!lts::make_algo(c, a)) continue;
    add(a);
    if (lts::cap1(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) && (lts::cap1(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))
      for (int sk : {2, 3, 4, 6, 8}) { auto b = a; if (lts::set_attr(b, 2, sk) && lts::set_attr(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b); }
    const int nsw = (int)lts::cap1(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT), ncu = (int)lts::cap1(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
    for (int sw = 0; sw <= nsw; sw++) for (int cu = 0; cu <= ncu && cu < 16; cu++)
      for (int cl : {-1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
        auto b = a;
        if (!lts::set_attr(b, 4, sw) || !lts::set_attr(b, 5, cu)) continue;
        if (cl >= 0 && !lts::set_attr(b, 8, cl)) continue;
        add(b);
      }
  }
  return lts::pack(out, wss);
}

// w: [n, k] for layouts 0 / 2, [k, n] for layouts 1 / 3; returns the cublasStatus
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout) {
  const int m = x.size(0), k = x.size(1), n = out.size(1);
  auto& d = lts::desc(m, n, k, (int)layout);
  // algo objects are cached per config row (the 9 values) so the call costs no AlgoInit
  static std::map<lts::Cfg, cublasLtMatmulAlgo_t> algos;
  lts::Cfg c; auto cc = cfg.data_ptr<int64_t>();
  for (int j = 0; j < 9; j++) c[j] = cc[j];
  auto it = algos.find(c);
  if (it == algos.end()) {
    cublasLtMatmulAlgo_t a{};
    if (!lts::make_algo(c, a)) return -1;
    it = algos.emplace(c, a).first;
  }
  const float alpha = 1.f, beta = 0.f;
  const bool row = layout >= 2;
  const void* A = row ? x.data_ptr() : w.data_ptr();
  const void* B = row ? w.data_ptr() : x.data_ptr();
  return (int64_t)cublasLtMatmul(lts::handle(), d.op, &alpha, A, d.a, B, d.b, &beta, out.data_ptr(), d.d, out.data_ptr(), d.d,
                                 &it->second, ws.data_ptr(), (size_t)cc[9], at::cuda::getCurrentCUDAStream());
}

int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }
"""
CPP_WQY = r"""void wqy_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor rk, int64_t rot);
"""
CPP_LTS = r"""int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
"""
CANDS = {'unpooler': [('wqy', (5, 3, 2, 0, 0, 1)), ('wqy', (5, 3, 2, 0, 0, 8)), ('wqy', (5, 3, 2, 4096, 2, 1)), ('wqy', (5, 3, 2, 8388608, 0, 1)), ('wqy', (5, 3, 2, 10, 0, 1)), ('wqy', (5, 3, 2, 5, 0, 1)), ('wqy', (5, 3, 2, 13, 0, 1)), ('wqy', (5, 3, 2, 7, 0, 1)), ('wqy', (5, 3, 2, 16, 0, 1)), ('wqy', (5, 3, 2, 26, 0, 1)), ('wqy', (5, 3, 2, 13, 0, 8)), ('lt', (1, (66, 20, 1, 0, 0, 0, 35, 0, 2))), ('lt', (0, (66, 20, 1, 0, 0, 5, 35, 0, 2))), ('mm', ())], 'o': [('wqy', (5, 3, 2, 0, 0, 1)), ('wqy', (5, 3, 2, 16, 0, 1)), ('wqy', (5, 3, 2, 10, 0, 1)), ('lt', (1, (66, 21, 1, 0, 0, 4, 35, 0, 2))), ('mm', ())]}
DIAG = 1065343
TLC = {'unpooler': [(5, 3, 2, 0, 0, 1), (5, 3, 2, 10, 0, 1), (5, 3, 2, 0, 0, 8), (5, 3, 2, 16, 0, 1), (5, 3, 2, 5, 0, 1), (5, 3, 2, 4096, 2, 1)], 'o': [(5, 3, 2, 0, 0, 1)]}
NEAR = [('unpooler', 200, [(5, 3, 2, 0, 0, 1), (5, 3, 2, 4096, 2, 1)]), ('o', 129, [(5, 3, 2, 0, 0, 1)])]

_OUT = []
atexit.register(lambda: print("\n".join(["[M256-END]"] + _OUT), flush=True))


def _p(line, keep=True):
    if keep:
        _OUT.append(line)
    print(line, flush=True)


_KNAT = None


def _d9(units):
    """d9 code layout (all kernels build with -DD9_LAYOUT): in code byte j of a 32-bit word, offset(row g) bits 0-2,
    sign(row g + 8 of byte j - 1) bit 3, offset(row g + 8) bits 4-6, sign(row g) bit 7 (see HG2 in the kernels)."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


# host side of src/r8.cu: 8-row-strip units (two k-blocks per unit) and per-warp escape records


def _knat(dev):
    """k (0..63) held by lane column c, byte b of a unit in the natural layout: 16(b>>2) + 2c + (b&1) + 8((b>>1)&1)."""
    c = torch.arange(4).view(4, 1)
    b = torch.arange(16).view(1, 16)
    return (16 * (b >> 2) + 2 * c + (b & 1) + 8 * ((b >> 1) & 1)).to(dev)


def compress_nat(w: torch.Tensor):
    """w [N, K] bf16 -> natural-layout units uint8 [S, KB, 1536], base, escapes (rows, cols, high byte)."""
    N, K = w.shape
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    kn = _knat(w.device)
    lbk = lb.view(S, 16, KB, 64)[:, :, :, kn]          # [S, 16, KB, 4, 16]
    ck = code.view(S, 16, KB, 64)[:, :, :, kn]
    p0 = lbk[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lbk[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (ck[:, 0:8] | (ck[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    # verify: decode (natural) + patch == input
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    def hbf(cd):
        return ((cd >> 3) << 7) | ((cd & 7) + base)
    vg = (hbf(t[:, :, 2] & 15) << 8) | t[:, :, 0]
    vg8 = (hbf(t[:, :, 2] >> 4) << 8) | t[:, :, 1]
    v = torch.stack([vg, vg8], dim=2)                   # [S, KB, 2, 8, 4, 16]
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(S, 16, KB, 4, 16)
    dec = torch.empty((S, 16, KB, 64), dtype=torch.int32, device=w.device)
    dec[:, :, :, kn] = v
    dec = dec.view(N, K)
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "natural compression is not lossless"
    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)


def wg_units(units, NWG):
    """[S, KB, 1536] -> [S / (4 NWG), KB, 4 NWG, 1536] (a warpgroup's strips interleaved per k-block)."""
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()


def wqy_starts(KB, S, skew=0):
    """K rank boundaries [S + 1] for wqy: equal split into S ranks (each an even k-block count), optional skew moves
    k-blocks from the later ranks to the earlier ones (pairs: none for now)."""
    assert skew == 0, "wqy: skew not supported yet"
    st = [(r * KB) // S for r in range(S + 1)]
    for r in range(S):
        assert (st[r + 1] - st[r]) % 2 == 0, f"wqy: rank {r} has an odd k-block count"
    return st


def _nat_lane_elem(rows, cols):
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    return g * 4 + c, s * 8 + (p + 2 * hi8) * 2 + h


def wqy_ranks(KB, S, tail=0):
    """Per K rank (main start, main count, tail start, tail count). tail = d > 0 (AT, S = 2): rank 0 main [0, KB/2 - d),
    rank 1 main [KB/2 + d, KB), both tail [KB/2 - d, KB/2 + d) (m64n128 on the own token half)."""
    if tail == 0:
        st = wqy_starts(KB, S)
        return [(st[r], st[r + 1] - st[r], 0, 0) for r in range(S)]
    assert S == 2 and KB % 2 == 0
    h = KB // 2
    d = tail
    assert (h - d) % 2 == 0 and d % 1 == 0 and 2 * d % 2 == 0 and h - d >= 2
    return [(0, h - d, h - d, 2 * d), (h + d, h - d, h - d, 2 * d)]


def wqy_orders(KB, S, RT, tail=0, rot=1):
    """ranks (wqy_ranks) + per (row tile, rank) k-block orders: the main range rotated by ((rt % rot) nm) // rot
    (matches the kernel's ROT offset), then the tail range."""
    ranks = wqy_ranks(KB, S, tail)
    out = []
    for rt in range(RT):
        row = []
        for (a, n, c, m) in ranks:
            off = ((rt % rot) * n) // rot if rot > 1 else 0
            row.append([a + (j + off) % n for j in range(n)] + list(range(c, c + m)))
        out.append(row)
    return ranks, out


def wqy_stream2(un, orders):
    """wg_units [RG, KB, 8, 1536] -> stream order [KBmax, RG * S, 8 * 1536] for per-(row tile, rank) orders."""
    RG, KB = un.shape[0], un.shape[1]
    S = len(orders[0])
    WB = un.shape[2] * un.shape[3]
    u3 = un.reshape(RG, KB, WB)
    KBm = max(len(o) for row in orders for o in row)
    st_ = torch.zeros((KBm, RG * S, WB), dtype=un.dtype, device=un.device)
    for rt in range(RG):
        for r in range(S):
            o = orders[rt][r]
            st_[:len(o), rt * S + r] = u3[rt, torch.tensor(o, dtype=torch.long, device=un.device)]
    return st_.contiguous()


def plan_wqy2(S_strips, KB, orders, rows, cols, hb, NCW=8):
    """plan_wqy for per-(row tile, rank) orders: [RG * S * NCW warps, 44] int32."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    RG = len(orders)
    S = len(orders[0])
    LOC = torch.full((RG, S, KB), -1, dtype=torch.long)
    for rt in range(RG):
        for r in range(S):
            o = torch.tensor(orders[rt][r], dtype=torch.long)
            LOC[rt, r, o] = torch.arange(len(o))
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    lane, elem = _nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S
    gl, nl, ll, el, hl = [], [], [], [], []
    for r in range(S):
        n = LOC[rg, r, kb]
        sel = n >= 0
        gl.append((rg[sel] * S + r) * NCW + w[sel]); nl.append(n[sel]); ll.append(lane[sel]); el.append(elem[sel]); hl.append(hb[sel])
    gid, n, lane, elem, hb = torch.cat(gl), torch.cat(nl), torch.cat(ll), torch.cat(el), torch.cat(hl)
    return _records(G * NCW, gid, n, lane, elem, hb)


def _records(NW, gid, n, lane, elem, hb):
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=NW)
    assert int(counts.max()) <= 32, f"wqy: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 64, "wqy: local k-block index must be < 64 (escape mask)"
    start = torch.zeros(NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    same_l = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same_l, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    samek_sorted = torch.zeros_like(pos)
    samek_sorted[:-1] = (same_l & (n[o2][1:] == n[o2][:-1])).long()
    nxt = torch.full_like(pos, 63)
    samek = torch.zeros_like(pos)
    nxt[o2] = nxt_sorted
    samek[o2] = samek_sorted
    rec = n | (samek << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((NW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((NW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(NW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    km = torch.zeros(NW, dtype=torch.int64)
    if gid.numel():
        bits = torch.zeros((NW, 64), dtype=torch.bool)
        bits[gid, n] = True
        km = (bits.long() << torch.arange(64)).sum(dim=1)
    lo = km & 0xFFFFFFFF
    hi = (km >> 32) & 0xFFFFFFFF
    out = torch.cat([tab, fw, lo[:, None], hi[:, None], torch.zeros((NW, 2), dtype=torch.int64)], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()



def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _inputs(m, seed, outliers, dev, K):
    """reference.generate_input's distribution (normal / 1% channels x30, ~1/8 one-hot power-of-two probe rows)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, K), generator=g, device=dev)
    if outliers:
        idx = torch.randperm(K, generator=g, device=dev)[: max(1, K // 100)]
        x[:, idx] *= 30
    pr = torch.rand((m,), generator=g, device=dev) < 0.125
    if m >= 8:
        pr[torch.randint(m, (1,), generator=g, device=dev)] = True
    cols = torch.randint(K, (m,), generator=g, device=dev)
    sg = torch.randint(2, (m,), generator=g, device=dev) * 2 - 1
    pw = torch.randint(3, 8, (m,), generator=g, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (sg * 2.0 ** pw).float()[:, None])
    return torch.where(pr[:, None], spike, x).to(torch.bfloat16)


def _probe_x(w, m):
    """one-hot rows at the columns of the smallest |w| (where the 12-bit escapes live) and random columns."""
    K = w.shape[1]
    cols = (torch.argsort(w.float().abs().flatten())[:4 * m] % K).tolist()
    g = torch.Generator(device=w.device).manual_seed(7)
    x = torch.zeros((m, K), device=w.device)
    for i in range(m):
        c = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device=w.device))
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)


def _check(fn, w, m, dev):
    """bitwise probe rows (escape columns) + judge rule (rel L2 <= 1e-2, rows <= 5e-2 with the 0.1 floor, probe rows
    <= 1e-3), normal and outlier inputs, each replayed 3x."""
    xp = _probe_x(w, m)
    rp = (xp.double() @ w.double().t()).to(torch.bfloat16).double()
    out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=dev)
    for _ in range(3):
        out.fill_(float("nan")); fn(xp, out); torch.cuda.synchronize()
        d = float((out.double() - rp).abs().nan_to_num(1e30).max())
        if d != 0.0:
            return False, f"probe rows not exact (max |diff| {d:.2e})"
    worst = 0.0
    for sd, outl in ((11, False), (13, True)):
        x = _inputs(m, sd, outl, dev, w.shape[1])
        ref = x.double() @ w.double().t()
        for _ in range(3):
            out.fill_(float("nan")); fn(x, out); torch.cuda.synchronize()
            o = out.double()
            if not bool(torch.isfinite(o).all()):
                return False, "NaN/Inf"
            err = float((o - ref).norm() / ref.norm())
            rows = (o - ref).norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
            pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
            pe = float(((o[pr] - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1)).max()) if len(pr) else 0.0
            worst = max(worst, err)
            if not (err <= 1e-2 and float(rows.max()) <= 5e-2 and pe <= 1e-3):
                return False, f"err {err:.2e} row {float(rows.max()):.2e} probe {pe:.2e}"
    return True, f"exact, relL2 {worst:.2e}"


def _probe(weights, t_start):
    dev = weights["unpooler"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("wqy_probe_m256_v1", cpp_sources=CPP_WQY, cuda_sources=CUDA_WQY, functions=["wqy_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                      extra_ldflags=["-lcuda"], verbose=False)
    t1 = time.time()
    bx = load_inline("wqy_probe_lts_v1", cpp_sources=CPP_LTS, cuda_sources=CUDA_LTS, functions=["lts_run"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                     extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[M256] {torch.cuda.get_device_name(dev)} compiled wqy {t1 - t0:.0f}s lts {time.time() - t1:.0f}s")
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record()
                ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

    z = torch.zeros(1, device=dev)
    gfix = _graph(lambda: z.add_(1))
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    RR, RN = (1, 3) if os.environ.get("PROBE_FAST") else (7, 41)
    keep = []
    cache = {}

    def comp(layer):
        if layer not in cache:
            w = weights[layer].contiguous()
            cn = compress_nat(w)
            cache[layer] = (w, cn, wg_units(cn["units"], 2))
        return cache[layer]

    def wqy_runner(layer, c, dbg=None):
        WS, XS, S, ABL, TAIL, ROT = c
        w, cn, un = comp(layer)
        KB = cn["KB"]
        RT = w.shape[0] // 128
        key = (layer, S, TAIL, ROT)
        if key not in cache:
            ranks, orders = wqy_orders(KB, S, RT, TAIL, ROT)
            cache[key] = (wqy_stream2(un, orders), plan_wqy2(cn["S"], KB, orders, cn["rows"], cn["cols"], cn["hb"]).to(dev),
                          torch.tensor(ranks, dtype=torch.int64))
        ust, esc, rk = cache[key]
        d = nodbg if dbg is None else dbg
        return lambda x, out: ext.wqy_run(ust, x, out, esc, KB, cn["base"], WS, XS, S, d, ABL, rk, ROT)

    def runner(layer, kind, c):
        w = comp(layer)[0]
        if kind == "wqy":
            return wqy_runner(layer, c)
        if kind == "mm":
            return lambda x, out: torch.mm(x, w.t(), out=out)
        if kind == "lt":
            if ("wt", layer) not in cache:
                cache[("wt", layer)] = w.t().contiguous()
            wl = cache[("wt", layer)] if c[0] & 1 else w
            cfg = torch.tensor(list(c[1]) + [32 << 20], dtype=torch.int64)
            return lambda x, out: bx.lts_run(x, wl, out, cfg, lt_ws, c[0])
        raise ValueError(kind)

    for layer in CANDS:
        w = comp(layer)[0]
        n, K = w.shape
        named = []
        for kind, c in CANDS[layer]:
            diag = kind == "wqy" and (c[3] & DIAG) != 0
            nm = f"{kind}{c}" + (" DIAG" if diag else "")
            try:
                fn = runner(layer, kind, c)
                if kind == "wqy" and not diag:
                    ok, msg = _check(fn, w, 256, dev)
                else:
                    x = _inputs(256, 3, False, dev, K)
                    out = torch.empty((256, n), dtype=torch.bfloat16, device=dev)
                    fn(x, out); torch.cuda.synchronize()
                    if diag:
                        ok, msg = True, ""
                    else:
                        ref = x.double() @ w.double().t()
                        e = float((out.double() - ref).norm() / ref.norm())
                        ok, msg = e < 1e-2, f"relL2 {e:.1e}"
            except Exception as ex:
                ok, msg = False, str(ex)[:150]
            if not ok:
                _p(f"[M256] {layer} {nm} FAIL {msg}")
                continue
            x = _inputs(256, 3, False, dev, K)
            out = torch.empty((256, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            named.append((nm, msg, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, msg, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm, msg))
        _p(f"[M256] == {layer} m=256 (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} reps [min..max])")
        for t, a, b, nm, msg in sorted(rows):
            _p(f"[M256] {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg}")
        del named, gs
    # timelines (globaltimer per CTA; us from the first CTA start): min/median/max over CTAs, median of 9 replays; SM clock
    # = clock64 / globaltimer over the loop (thread 0 of each CTA)
    for layer in TLC:
        w = comp(layer)[0]
        n, K = w.shape
        for c in TLC[layer]:
            try:
                G = (n // 128) * c[2]
                DW = 32
                dbg = torch.zeros(G * DW, dtype=torch.int64, device=dev)
                f = wqy_runner(layer, c, dbg)
                x = _inputs(256, 3, False, dev, K)
                out = torch.empty((256, n), dtype=torch.bfloat16, device=dev)
                g = _graph(lambda: f(x, out))
                vals, clk, lck = [], [], []
                for _ in range(9):
                    dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                    a_ = dbg.view(G, DW).double()
                    t0_ = a_[:, 0].min()
                    vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
                    clk.append(float(((a_[:, 9] - a_[:, 8]) / (a_[:, 2] - a_[:, 1]).clamp(min=1)).median()))
                    lck.append(float((a_[:, 9] - a_[:, 8]).median()))
                v = torch.stack(vals).nanmedian(dim=0).values
                sms = len(set(int(s_) for s_ in dbg.view(G, DW)[:, 5].tolist()))
                names = {1: "first", 10: "tail", 2: "loop", 7: "wg1", 3: "sent", 4: "recvd", 6: "end"}

                def st3(k):
                    col = v[:, k]
                    col = col[~torch.isnan(col)]
                    return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
                _p(f"[M256] TL {layer} wqy{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 10, 2, 7, 3, 4, 6)))
                _p(f"[M256] CLK {layer} wqy{c}: SM clock over the loop {statistics.median(clk):.3f} GHz (median CTA, "
                   f"median of 9), loop {statistics.median(lck):.0f} clk")
                del g
            except Exception as ex:
                _p(f"[M256] TL {layer} wqy{c} failed: {str(ex)[:120]}")
    # off-bucket m (tokens past m are zero / stale and never stored)
    for layer, m, cfgs in NEAR:
        if time.time() - t_start > 330:
            break
        w = comp(layer)[0]
        n, K = w.shape
        nn = []
        for c in cfgs:
            fn = wqy_runner(layer, c)
            try:
                ok, msg = _check(fn, w, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:100]
            if not ok:
                _p(f"[M256] near {layer} m={m} wqy{c} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            nn.append((f"wqy{c}", _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        x = _inputs(m, 3, False, dev, K)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        keep.extend([x, out])
        nn.append(("mm", _graph(lambda x=x, out=out: torch.mm(x, w.t(), out=out))))
        gs = [g for _, g in nn] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(3)]
        _p(f"[M256] near {layer} m={m} (exact unless FAIL listed): " +
           " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(nn)))
        del nn, gs
    _p(f"[M256] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["choice"] = "probe_m256: plain torch kernel_fn"
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[M256] probe failed: {str(e)[:300]}")
    torch.cuda.synchronize()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
