// mqx: m <= 128 GEMM on 12-bit d9 units with RS wgmma m64n128k16 (A = decoded W rows in registers, B = x tile in smem).
// CTA = 128 weight rows (8 strips of 16) x 128 tokens over one of S K ranges (S > 1: a cluster of S CTAs, rank r takes
// k-blocks [r KB / S, (r + 1) KB / S)). 4 consumer warpgroups: WG (h, p) = row half h (strips 4 h .. 4 h + 3; warp w of
// the WG decodes strip 4 h + w = rows 16 w .. 16 w + 15 of the WG's 64-row A tile) x K phase p (k-blocks kb_begin + p,
// + 2, ...). 1 producer warp: per k-block one 12 KB bulk copy of W ([tile][kb][8][1536], natural-k d9 units) and one
// 64 k x 128 token x tile (TMA, 128B swizzle) into ring slot (kb - kb_begin) % NS; the 2 WGs of the phase release it.
// Each WG: wait slot -> 3 LDS.128 -> d9 decode into the A fragments (+ exact escape patches) -> 4 wgmma -> wait 0.
// Epilogue: K-phase sum through smem (WG (h, 1) -> WG (h, 0)); S > 1: token-group reduce-scatter over the cluster (rank r
// owns token groups [16 r / S, 16 (r + 1) / S), group j = accumulators 4 j .. 4 j + 3) by st.async into receive slots in
// the ring area, after a second cluster barrier phase (every rank done with its ring). One BF16 rounding.
// ABL: 256 ESC (exact escape patches); diagnostics 1 no wgmma, 2 no x copies, 8 no W copies, 16 no stores.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace mqx {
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
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV void st_async4(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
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
DEV void wgmma_rs128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

struct Params {
  const uint8_t* w;        // [tiles][KB][8 strips][1536]
  __nv_bfloat16* out;      // [m, N]
  const uint32_t* esc;     // ESC: [tiles S][16 consumer warps][32] records
  long long* dbg;          // ABL 64: [CTAs][16 consumer warps][4] = first k-block, loop end, end, start (globaltimer)
  int m, N, KB;
  uint32_t base4;
};

constexpr int SLOT = 28672, WB = 12288, PSB = 65536, THREADS = 640;   // 4 consumer WGs + 1 producer WG (setmaxnreg split)

template <int S, int NS, int ABL>
__global__ void __launch_bounds__(THREADS, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p) {
  constexpr bool ESC = ABL & 256;
  constexpr int RING = NS * SLOT, OFF_CORR = RING, OFF_BAR = OFF_CORR + 16 * 32 * 4;
  constexpr int OWNG = (16 + S - 1) / S;
  static_assert(S == 1 || PSB + (S - 1) * 2 * OWNG * 128 * 16 <= RING, "mqx: ring too small for the receive slots");
  static_assert(PSB <= RING, "mqx: ring too small for the phase-sum staging");
  static_assert(NS % 2 == 0, "mqx: NS even (each slot serves one K phase; no parity aliasing)");
  extern __shared__ uint8_t smraw[];
  const uint32_t sb = (s2u(smraw) + 1023) & ~1023u;
  uint8_t* smp = smraw + (sb - s2u(smraw));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rank = S > 1 ? (int)cl_rank() : 0;
  const int tile = blockIdx.x / S;
  const int kb_begin = (rank * p.KB) / S, kb_end = ((rank + 1) * p.KB) / S;
  const int g0 = (16 * rank) / S, g1 = (16 * (rank + 1)) / S;
  const long long tstart = (ABL & 64) ? gtime() : 0;
  const uint32_t bar_full = sb + OFF_BAR, bar_empty = bar_full + NS * 8, bar_rcv = bar_empty + NS * 8, bar_rec = bar_rcv + 8;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(bar_full + i * 8, 1); mbar_init(bar_empty + i * 8, 2); }
    mbar_init(bar_rcv, 1);
    mbar_init(bar_rec, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (S > 1) mbar_expect_tx(bar_rcv, (uint32_t)((S - 1) * 2 * (g1 - g0) * 128 * 16));
  }
  __syncthreads();
  if (S > 1) cl_arrive();   // phase 1: barriers initialised (waited for after the main loop)
  if (warp >= 16) {         // producer warpgroup: one issuing thread, registers handed to the consumers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (warp == 16 && lane < 2) {   // lane p issues K phase p's k-blocks (the phases are not coupled through one issue order)
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
      uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      if (ESC && lane == 0) {
        mbar_expect_tx(bar_rec, 16 * 32 * 4);
        bulk_g2s(sb + OFF_CORR, p.esc + (size_t)blockIdx.x * 16 * 32, 16 * 32 * 4, bar_rec, pol);
      }
      constexpr uint32_t BYTES = ((ABL & 8) ? 0 : WB) + ((ABL & 2) ? 0 : 16384);
      for (int kb = kb_begin + lane; kb < kb_end; kb += 2) {
        const int s = kb - kb_begin, slot = s % NS;
        if (s >= NS) mbar_wait(bar_empty + slot * 8, ((s / NS) - 1) & 1);
        const uint32_t dst = sb + slot * SLOT, fb = bar_full + slot * 8;
        if (BYTES) mbar_expect_tx(fb, BYTES); else mbar_arrive(fb);
        if (!(ABL & 8)) bulk_g2s(dst, p.w + ((size_t)tile * p.KB + kb) * WB, WB, fb, pol);
        if (!(ABL & 2)) tma_2d(dst + WB, &xmap, kb * 64, 0, fb);
      }
    }
    return;   // exited threads do not take part in later cluster barrier phases
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");   // 640 x 96 launch; producer frees 72 x 128
  const int wgi = warp >> 2, w = warp & 3, h = wgi >> 1, ph = wgi & 1;
  const int t = threadIdx.x & 127;
  const uint32_t woff = (uint32_t)((4 * h + w) * 1536 + lane * 16);
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  uint32_t recv = 0xFFFFFFFFu, rnext = 0xFFFFFFFFu;
  int eidx = 0, it = 0;
  bool recw = ESC;
  long long tfirst = 0;
  long long cs[4] = {0, 0, 0, 0}, c0 = 0, c1 = 0;
  // software pipeline: the raw unit of k-block kb + 2 (this phase's next) is loaded while kb's wgmma group runs
  uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0, w2 = w0;
  {
    const int kb = kb_begin + ph;
    if (kb < kb_end) {
      const int s = kb - kb_begin, slot = s % NS;
      mbar_wait(bar_full + slot * 8, (s / NS) & 1);
      const uint32_t base = sb + slot * SLOT;
      w0 = lds128(base + woff); w1 = lds128(base + woff + 512); w2 = lds128(base + woff + 1024);
    }
  }
  for (int kb = kb_begin + ph; kb < kb_end; kb += 2, it++) {
    const int s = kb - kb_begin, slot = s % NS;
    const uint32_t base = sb + slot * SLOT;
    if ((ABL & 64) && it == 0) tfirst = gtime();
    if (ABL & 512) c0 = clock64();
    uint32_t a[4][4];
#pragma unroll
    for (int st = 0; st < 4; st++) {
      const uint32_t lg = (&w0.x)[st], lg8 = (&w1.x)[st], cw = (&w2.x)[st];
      const uint32_t hg = (cw & 0x87878787u) + p.base4;
      const uint32_t hg8 = (__funnelshift_r(cw, cw, 4) & 0x87878787u) + p.base4;
      a[st][0] = prmt(lg, hg, 0x5140); a[st][1] = prmt(lg8, hg8, 0x5140);
      a[st][2] = prmt(lg, hg, 0x7362); a[st][3] = prmt(lg8, hg8, 0x7362);
    }
    if (ESC) {
      if (recw) {   // this warp's records landed with the ring head (one bulk copy)
        recw = false;
        mbar_wait(bar_rec, 0);
        recv = *(const volatile uint32_t*)(smp + OFF_CORR + (warp * 32 + lane) * 4);
        rnext = __shfl_sync(0xffffffffu, recv, 0);
      }
      while ((rnext >> 24) == (uint32_t)it) {   // uniform; rare: patch this k-block's escaped high bytes
        // rec = it << 24 | idx << 16 (idx = st * 4 + reg) | half << 13 | lane << 8 | high byte
        const uint32_t idx = (rnext >> 16) & 15u, L = (rnext >> 8) & 31u, sh = ((rnext >> 13) & 1u) ? 24u : 8u;
        const uint32_t msk = (uint32_t)(lane == (int)L) * (0xFFu << sh), v = (rnext & 0xFFu) << sh;
        switch (idx) {
#define MQX_PC(I) case I: a[(I) >> 2][(I) & 3] = (a[(I) >> 2][(I) & 3] & ~msk) | (v & msk); break;
          MQX_PC(0) MQX_PC(1) MQX_PC(2) MQX_PC(3) MQX_PC(4) MQX_PC(5) MQX_PC(6) MQX_PC(7)
          MQX_PC(8) MQX_PC(9) MQX_PC(10) MQX_PC(11) MQX_PC(12) MQX_PC(13) MQX_PC(14) MQX_PC(15)
#undef MQX_PC
        }
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, recv, eidx & 31) : 0xFFFFFFFFu;
      }
    }
    if (ABL & 512) { c1 = clock64(); cs[1] += c1 - c0; c0 = c1; }
    if (!(ABL & 1)) {
      wg_fence();
#pragma unroll
      for (int st = 0; st < 4; st++) wgmma_rs128(acc, a[st], make_desc(base + WB + st * 32));
      wg_commit();
    } else {
#pragma unroll
      for (int st = 0; st < 4; st++) acc[st] += __int_as_float((a[st][0] ^ a[st][3]) & 0x3f00ffffu);
    }
    if (ABL & 512) { c1 = clock64(); cs[2] += c1 - c0; c0 = c1; }
    const int kn = kb + 2;   // prefetch this phase's next raw unit under the running group
    if (kn < kb_end) {
      const int sn = kn - kb_begin, slotn = sn % NS;
      mbar_wait(bar_full + slotn * 8, (sn / NS) & 1);
      const uint32_t basen = sb + slotn * SLOT;
      w0 = lds128(basen + woff); w1 = lds128(basen + woff + 512); w2 = lds128(basen + woff + 1024);
    }
    if (ABL & 512) { c1 = clock64(); cs[0] += c1 - c0; c0 = c1; }
    if (!(ABL & 1)) wg_wait<0>();
    if (ABL & 512) { c1 = clock64(); cs[3] += c1 - c0; c0 = c1; }
    if (t == 0) mbar_arrive(bar_empty + slot * 8);
  }
  // ---- epilogue ----
  if ((ABL & 512) && p.dbg && lane == 0) {
    long long* d = p.dbg + ((size_t)blockIdx.x * 16 + warp) * 4;
    d[0] = cs[0]; d[1] = cs[1]; d[2] = cs[2]; d[3] = cs[3];
  }
  const long long tloop = (ABL & 64) ? gtime() : 0;
  asm volatile("bar.sync 1, 512;" ::: "memory");   // every consumer is done with the ring
  float4* ps = (float4*)smp;                       // [h][16 groups][128 threads] float4 (conflict-free); later the send staging
  if (ph == 1) {
#pragma unroll
    for (int j = 0; j < 16; j++) ps[(h * 16 + j) * 128 + t] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
  long long es[5] = {0, 0, 0, 0, 0};
  if (ABL & 128) es[0] = gtime();
  if (S > 1) {
    cl_wait();     // phase 1 (barrier inits)
    cl_arrive();   // phase 2: this rank's ring area (receive slots) is free
  }
  constexpr int RVB = (S - 1) * 2 * OWNG * 2048;   // receive slots [src][h][og][128 t][16 B] at PSB
  constexpr int OSB = PSB + RVB;                   // BF16 output staging [own tokens][128 rows]
  static_assert(OSB + 128 * 128 * 2 / (S > 1 ? 4 : 1) <= RING || S == 1, "mqx: ring too small for the output staging");
  const int ntok = S > 1 ? 8 * (g1 - g0) : 128;    // tokens this rank stores
  __nv_bfloat16* ostage = (__nv_bfloat16*)(smp + (S > 1 ? OSB : PSB));
  if (ph == 0) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const float4 u = ps[(h * 16 + j) * 128 + t];
      acc[4 * j] += u.x; acc[4 * j + 1] += u.y; acc[4 * j + 2] += u.z; acc[4 * j + 3] += u.w;
    }
    if (S > 1) {   // send staging = the phase-sum slots themselves ([h][j][t]: an owner's groups are contiguous)
#pragma unroll
      for (int j = 0; j < 16; j++)
        if (j < g0 || j >= g1) ps[(h * 16 + j) * 128 + t] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 3, 256;" ::: "memory");
    }
  }
  if (S > 1) cl_wait();   // phase 2: every rank of the cluster is past its main loop (its receive slots are free)
  if (ABL & 128) es[1] = gtime();
  if (S > 1 && threadIdx.x == 0) {   // one bulk copy per (owner, row half): [og][128 t][16 B] slices
    for (int ow = 0; ow < S; ow++) {
      if (ow == rank) continue;
      const int og0 = (16 * ow) / S, og1 = (16 * (ow + 1)) / S, src = rank < ow ? rank : rank - 1;
      for (int hh = 0; hh < 2; hh++) {
        const uint32_t srcp = sb + (uint32_t)((hh * 16 + og0) * 2048);
        const uint32_t dst = mapa(sb + PSB + (uint32_t)(((src * 2 + hh) * OWNG) * 2048), ow);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "r"(srcp), "r"((uint32_t)((og1 - og0) * 2048)), "r"(mapa(bar_rcv, ow)) : "memory");
      }
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
  if (ABL & 128) es[2] = gtime();
  if ((ABL & 64) && p.dbg && lane == 0 && ph == 1) {
    long long* d = p.dbg + ((size_t)blockIdx.x * 16 + warp) * 4;
    d[0] = tfirst - tstart; d[1] = tloop - tstart; d[2] = gtime() - tstart; d[3] = tstart;
  }
  if (ph == 1) return;
  if (S > 1) mbar_wait_cl(bar_rcv, 0);
  if (ABL & 128) es[3] = gtime();
  // own token groups: own partial (registers) + the S - 1 received partials -> BF16 tile [token][128 rows] in smem
  const int rl0 = h * 64 + w * 16 + (lane >> 2), tq = 2 * (lane & 3);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    if (S > 1 && (j < g0 || j >= g1)) continue;
    float4 v = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
#pragma unroll
    for (int src = 0; src < S - 1; src++) {
      const float4 u = *(const float4*)(smp + PSB + (((src * 2 + h) * OWNG + (j - g0)) * 128 + t) * 16);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    const int tl = 8 * (j - (S > 1 ? g0 : 0)) + tq;
    ostage[tl * 128 + rl0] = __float2bfloat16_rn(v.x); ostage[(tl + 1) * 128 + rl0] = __float2bfloat16_rn(v.y);
    ostage[tl * 128 + rl0 + 8] = __float2bfloat16_rn(v.z); ostage[(tl + 1) * 128 + rl0 + 8] = __float2bfloat16_rn(v.w);
  }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  const int tok0 = S > 1 ? 8 * g0 : 0;
  for (int c = (h * 128 + t); c < ntok * 16; c += 256) {   // 16 B = 8 rows of one token
    const int tl = c >> 4, r8 = (c & 15) * 8;
    if (!(ABL & 16) && tok0 + tl < p.m)
      *(uint4*)(p.out + (size_t)(tok0 + tl) * p.N + tile * 128 + r8) = *(const uint4*)(ostage + tl * 128 + r8);
  }
  if (S > 1 && threadIdx.x == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // sources read before exit
  if ((ABL & 64) && p.dbg && lane == 0) {
    long long* d = p.dbg + ((size_t)blockIdx.x * 16 + warp) * 4;
    d[0] = tfirst - tstart; d[1] = tloop - tstart; d[2] = gtime() - tstart; d[3] = tstart;
  }
  if ((ABL & 128) && p.dbg && lane == 0 && h == 0 && w == 0) {   // warp 0: epilogue stamps into the slots of warps 4..5
    es[4] = gtime();
    long long* d = p.dbg + ((size_t)blockIdx.x * 16 + 4) * 4;
    d[0] = tloop - tstart; d[1] = es[0] - tstart; d[2] = es[1] - tstart; d[3] = es[2] - tstart;
    d[4] = es[3] - tstart; d[5] = es[4] - tstart; d[6] = tstart; d[7] = tfirst - tstart;
  }
}
}  // namespace mqx

static PFN_cuTensorMapEncodeTiled_v12000 mqx_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

#ifndef MQX_LIST
#define MQX_LIST(X) X(6, 6, 256)
#endif

void mqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t S, int64_t NS,
             int64_t abl, torch::Tensor esc, torch::Tensor dbg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128 && K == KB * 64 && N % 128 == 0 && KB >= 2 * S, "mqx: shape");
  TORCH_CHECK(!(abl & 256) || esc.numel() == (int64_t)(N / 128) * S * 16 * 32, "mqx: escape records");
  mqx::Params p;
  p.w = (const uint8_t*)w.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.esc = esc.numel() ? (const uint32_t*)esc.data_ptr() : nullptr;
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB;
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, 128};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = mqx_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "mqx: x tensor map failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
#define MQXL(ss, ns, ab)                                                                                \
  if (S == ss && NS == ns && abl == ab) {                                                               \
    constexpr int SMEM = 1024 + ns * mqx::SLOT + 16 * 32 * 4 + (2 * ns + 2) * 8;                         \
    auto kf = mqx::kern<ss, ns, ab>;                                                                    \
    static bool init = false;                                                                           \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); init = true; } \
    cudaLaunchConfig_t cfg = {};                                                                        \
    cfg.gridDim = dim3((N / 128) * ss); cfg.blockDim = dim3(mqx::THREADS); cfg.dynamicSmemBytes = SMEM;   \
    cfg.stream = st;                                                                                    \
    cudaLaunchAttribute at[1];                                                                          \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = ss;                        \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                             \
    cfg.attrs = at; cfg.numAttrs = ss > 1 ? 1 : 0;                                                      \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p);                                              \
    TORCH_CHECK(e == cudaSuccess, "mqx launch failed: ", cudaGetErrorString(e));                        \
    return;                                                                                             \
  }
  MQX_LIST(MQXL)
  TORCH_CHECK(false, "mqx: no instantiation");
}
