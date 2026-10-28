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
// 131072 ST (stmatrix tile in an old W slot, S = 2). Diagnostics: 16384 no full-barrier waits /
// probes in the loop (empty arrives kept), 32768 (with NOWAIT) early probes issued but ignored.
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
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

constexpr int NCW = 8, WB = NCW * 1536, XT = 128 * 128, HALF = 16384;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqg_stream(wg_units(units, 2), starts))
  const uint32_t* esc;           // plan_wqg(.., KQ = 1): [RT * S * 8][40]
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
  __nv_bfloat16* out;            // [m, N] (DS: direct stores)
};

template <int WS, int XS>
struct Geo {
  static constexpr int XR = XS * XT, WR = WS * WB;
  static constexpr int RECS = NCW * 160;                       // per consumer warp: 32 linked records + 8 first-index words
  static constexpr int RECV = 2 * HALF;                        // [2 warpgroups][8 chunks][128 threads][16 B]; also the store tiles
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 2;          // x full/empty, W full/empty, records, receive x2
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 384, RCONS = 240;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<WS, XS>;
  static_assert(S == 1 || S == 2, "wqx: S = 1 or 2");
  constexpr bool NOW = ABL & 32;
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
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQX_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * 16 + (k)] = t_; }
  if (tid == 0) {
    WQX_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * 16 + 5] = sm_; }
  }
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const size_t wstride = (size_t)p.RT * S * WB;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB;
  uint64_t pol = 0;
  auto wload = [&](const int j) {
    const int slot = j % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB, wsrc + (size_t)j * wstride, WB, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int j) {
    const int slot = j % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, p.xtb);
    tma_2d(xring + slot * XT, &xmap, (kb0 + j) * 64, 0, bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 40), GG::RECS, s2u(recbar));
    if (!NOW) for (int j = 0; j < WS && j < KBc; j++) wload(j);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (!NOW) for (int j = 0; j < XS && j < KBc; j++) xload(j);
  }
  if (tid == 0) {
    // receive barriers: the partner's 16 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      mbar_init(s2u(&rbar[i]), 1);
      mbar_expect_tx(s2u(&rbar[i]), (S == 2 && !(ABL & 16)) ? HALF : 0);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (!NOW) {
      if (wprod) {
        for (int j = WS; j < KBc; j++) {
          mbar_wait(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
          wload(j);
        }
      } else if (xprod) {
        for (int j = XS; j < KBc; j++) {
          mbar_wait(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
          xload(j);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  // UB k-blocks per wgmma group (ABL 4096: UB = 2; KBc must then be even). Ring state is kept incrementally (slot,
  // phase) instead of j % XS arithmetic on the chain.
  constexpr int UB = (ABL & 4096) ? 2 : 1;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 160;
  uint32_t myrec = 0xFFFFFFFFu;
  uint32_t A0[UB][16], A1[UB][16];
  uint4 wr[UB][3];
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_unit = [&](uint4 (&w)[3], const uint32_t slot, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + slot * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  // decode slice s_ (16 k) of the raw unit w into Ab[4 s_ .. 4 s_ + 3]
  auto dsl = [&](uint32_t (&Ab)[16], const uint4 (&w)[3], const int s_) {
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
  };
  auto dec = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) dsl(Ab, w, s_);
  };
  auto apply = [&](uint32_t (&Ab)[16], const uint32_t rec) {   // one escape: exact high byte into its A element
    const int e = (rec >> 13) & 31;
    const uint32_t hb = (rec >> 18) & 0xFFu;
    const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
    const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
    for (int r = 0; r < 16; r++)
      if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
  };
  // patch this lane's escapes of the group starting at local k-block j0 into Ab[0 .. UB). Records
  // (scratch/agent_m128b/wqx_host.py plan_wqx(UB)): n | same << 8 | elem << 13 | hb << 18 | next << 26, same = the
  // lane's next record is in the same group; only then is the next record's LDS waited on here.
  auto patch = [&](const int j0, uint32_t (&Ab)[UB][16]) {
    if constexpr (!(ABL & 256)) {
      if ((myrec & 0xFFu) - (uint32_t)j0 < (uint32_t)UB) {
        uint32_t more;
        do {
          if constexpr (UB == 2) { if (myrec & 1u) apply(Ab[1], myrec); else apply(Ab[0], myrec); }
          else apply(Ab[0], myrec);
          more = (myrec >> 8) & 1u;
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
    }
  };
  constexpr bool NF = ABL & 16384;                            // diagnostic: no full waits / probes (arrives kept)
  constexpr bool EP = (!(ABL & 2048) && !NOW && !NF) || ((ABL & 32768) && NOW);
  Ring xc = {0, 0};          // x slot / phase of the current group's first k-block
  Ring xr = {0, 0};          // next x slot to release
  Ring wrl = {0, 0};         // next W slot to release
  Ring wl = {0, 0};          // next W slot to load (LDS)
  uint32_t xok = 0, wok = 0; // early probes: x of the next group, W of the group after
  // IL (ABL 8192): wait_group 0 right after the group's first wgmma (group j0 - UB retires before that wgmma can start
  // anyway), then decode the next group's slices between the remaining wgmma issues (a warp blocks on each issue until
  // its previous wgmma starts: the decode rides in that shadow)
  constexpr bool IL = ABL & 8192;
  auto issue_group = [&](uint32_t (&Ac)[UB][16], uint32_t (&An)[UB][16]) {
    Ring x = xc;
#pragma unroll
    for (int u = 0; u < UB; u++) {
      const uint64_t d0 = make_desc(xring + x.s * XT);
#pragma unroll
      for (int s_ = 0; s_ < 4; s_++) {
        if constexpr (!(ABL & 1)) wgmma128(acc, Ac[u] + 4 * s_, d0 + 2 * s_);
        else asm volatile("" :: "r"(Ac[u][4 * s_]), "r"(Ac[u][4 * s_ + 1]), "r"(Ac[u][4 * s_ + 2]), "r"(Ac[u][4 * s_ + 3]));
        if constexpr (IL) {
          if (u == 0 && s_ == 0) wg_wait<0>();
          dsl(An[u], wr[u], s_);
        }
      }
      adv(x, XS);
    }
  };
  // one group (k-blocks j0 .. j0 + UB - 1) on Ac; then decode the next group (raw units in wr) into An, patch it,
  // release its W slots and load the raw units of the group after
  auto step = [&](const int j0, uint32_t (&Ac)[UB][16], uint32_t (&An)[UB][16]) {
    if (!NOW && !NF && !xok) {
      Ring x = xc;
#pragma unroll
      for (int u = 0; u < UB; u++) { mbar_wait(s2u(&xfull[x.s]), x.ph); adv(x, XS); }
    }
    wg_fence();
    if constexpr (EP) {
      Ring x = xc;
#pragma unroll
      for (int u = 0; u < UB; u++) adv(x, XS);
      Ring w = wl;
      uint32_t a = 1, c = 1;
#pragma unroll
      for (int u = 0; u < UB; u++) {
        a &= mbar_test(s2u(&xfull[x.s]), x.ph); adv(x, XS);
        c &= mbar_test(s2u(&wfull[w.s]), w.ph); adv(w, WS);
      }
      xok = a; wok = c;
      if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
    }
    issue_group(Ac, An);
    wg_commit();
    if constexpr (!IL) wg_wait<1>();                                       // group j0 - UB retired (An free)
#pragma unroll
    for (int u = 0; u < UB; u++) adv(xc, XS);
    if (j0 > 0) {
#pragma unroll
      for (int u = 0; u < UB; u++) {
        if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
        adv(xr, XS);
      }
    }
    if constexpr (!IL) {
#pragma unroll
      for (int u = 0; u < UB; u++) dec(An[u], wr[u]);
    }
    if (j0 + UB < KBc) {
      patch(j0 + UB, An);
      if constexpr (!NOW) __syncwarp();
#pragma unroll
      for (int u = 0; u < UB; u++) {
        if (!NOW && lane == 0) mbar_arrive(s2u(&wempty[wrl.s]));
        adv(wrl, WS);
      }
      if (j0 + 2 * UB < KBc) {
        if (!NOW && !NF && !(EP && wok)) {
          Ring w = wl;
#pragma unroll
          for (int u = 0; u < UB; u++) { mbar_wait(s2u(&wfull[w.s]), w.ph); adv(w, WS); }
        }
#pragma unroll
        for (int u = 0; u < UB; u++) { lds_unit(wr[u], wl.s, j0 + 2 * UB + u); adv(wl, WS); }
      }
    }
  };
  if (KBc > 0) {
    // prologue: group 0 decoded into A0, group 1's raw units loaded
#pragma unroll
    for (int u = 0; u < UB; u++) {
      if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_unit(wr[u], wl.s, u);
      adv(wl, WS);
    }
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
#pragma unroll
    for (int u = 0; u < UB; u++) dec(A0[u], wr[u]);
    patch(0, A0);
    if constexpr (!NOW) __syncwarp();
#pragma unroll
    for (int u = 0; u < UB; u++) {
      if (!NOW && lane == 0) mbar_arrive(s2u(&wempty[wrl.s]));
      adv(wrl, WS);
    }
    if (UB < KBc) {
#pragma unroll
      for (int u = 0; u < UB; u++) {
        if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
        lds_unit(wr[u], wl.s, UB + u);
        adv(wl, WS);
      }
    }
  }
  if (tid == 0) WQX_TS(1)
  // two groups per iteration, unconditionally (KBc % (2 UB) == 0, checked on the host): a conditional second step made
  // NVVM carry the accumulators across the back-edge as integer registers (mov.b32 %f, %r after the fence), which
  // ptxas answers by serializing every wgmma (C7514)
#pragma unroll 1
  for (int j0 = 0; j0 < KBc; j0 += 2 * UB) {
    step(j0, A0, A1);
    step(j0 + UB, A1, A0);
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQX_TS(2)
  if (tid == 128) WQX_TS(7)
  // ---------------- epilogue ----------------
#ifdef WQX_ECLK
  // epilogue stage clocks of thread 0 (dbg[8..14] as cycle deltas): 8 cluster wait, 9 sends, 10 receive wait, 11 adds,
  // 12 bar + BF16 tile, 13 TMA store issue + read wait, 14 total
  long long ec0, ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ec0) :: "memory");
  ecl = ec0;
#define ECK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * 16 + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK(k)
#endif
  const uint32_t myrecv = recv + (uint32_t)(h * HALF);
  // DS (ABL 65536): BF16 row pairs straight from registers to global (no tile, no barrier, no TMA read wait)
  constexpr bool DS = ABL & 65536;
  // ST (ABL 131072): stmatrix.x4.trans writes the BF16 tile (4 instructions per thread) into the W slot of k-block
  // KBc - WS + h (its last use is long consumed: wait for its empty phase), so the receive slots need no barrier
  constexpr bool STM = ABL & 131072;
  static_assert(!STM || WS >= 2, "ST needs 2 W slots");
  auto store_stm = [&](const int hf) {
    const int jt = KBc - WS + h;                                   // k-block whose W slot holds this warpgroup's tile
    const uint32_t tslot = (uint32_t)(jt % WS);
    if (!NOW) mbar_wait(s2u(&wempty[tslot]), (uint32_t)((jt / WS) & 1));
    const uint32_t tile = wring + tslot * WB;
    const int q = lane >> 3, r_ = lane & 7;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float* v = acc + 32 * hf + 8 * k;
      const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
      // lane l addresses stored row r_ (token 8 (2k + (q >> 1)) + r_) of matrix q (rows 16 w4 + 8 (q & 1) ..)
      const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
      const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
                      "r"(*(const uint32_t*)&m3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    ECK(12)
    if (t == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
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
  if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
      ECK(8)
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[h]), c ^ 1u);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[32 + 4 * k], acc[33 + 4 * k], acc[34 + 4 * k], acc[35 + 4 * k], bar);
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], bar);
      }
      ECK(9)
      if (tid == 0) WQX_TS(3)
      mbar_wait_cl(s2u(&rbar[h]), 0);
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
  } else {
    store_half(0, myrecv);
    store_half(1, myrecv + 8192);
  }
  if (!DS && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
  ECK(13)
#ifdef WQX_ECLK
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * 16 + 14] = c_ - ec0; }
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
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs) {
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
  TORCH_CHECK(S == 1 || S == 2, "wqx: S = 1 or 2");
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqx: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqx: kbs must span [0, KB]");
  const int UBh = (abl & 4096) ? 2 : 1;
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 2 * UBh && (p.kb[r + 1] - p.kb[r]) % (2 * UBh) == 0,
                                          "wqx: each rank needs a multiple of 2 UB k-blocks");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap;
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
    using GG = wqx::Geo<ws, xs>;                                                                                      \
    auto kf = wqx::kern<ws, xs, s, ab>;                                                                               \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqx::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = s;                                       \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wqx launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQX_LIST(WQXL)
  TORCH_CHECK(false, "wqx: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}
