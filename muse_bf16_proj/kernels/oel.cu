// oel (Oct 29): "early / late" o projection for m <= 128 (N = 8192, K = 1024): out[m, N] = x W^T, BF16 in, FP32 accumulate.
// og (src/og.cu) is bound by per-SM ingress: each of its 128 CTAs (64 W rows over the whole K) reads 128 KB of W and all
// 256 KB of x. Here CTA pairs (cluster 2) split K: rank h keeps x's K half h (8 k-blocks, 128 KB) resident in shared
// memory and computes two 64-row W tiles over that half: first its early tile (pair c: rank 0 tile c, rank 1 tile c + 64),
// whose FP32 partial goes to the partner by DSMEM st.async while it computes its late tile (rank 0 tile c + 64, rank 1
// tile c); then it adds the partner's early partial (long landed) to its late tile and stores it. Per CTA: 128 KB x +
// 128 KB W + 32 KB partial in, one DSMEM transfer off the critical path, no global synchronization, exact (one FP32
// sum, one BF16 rounding). W packed as og WP = 1 (pack_w_og). abl: 1 skip the partner partial (inexact, timing only).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace oel {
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
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {   // acquire at cluster scope: data written by the partner CTA
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"((uint64_t)src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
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
DEV uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV void wgmma128(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}

template <int STG>
struct Geo {
  static constexpr int XT = 128 * 128;             // x tile: 128 tokens x 64 k bf16 (16 KB, 128B swizzle)
  static constexpr int XR = 8 * XT;                // the CTA's K half (8 k-blocks), resident
  static constexpr int WT = 64 * 128;              // W tile: 64 rows x 64 k (8 KB, pre-swizzled by pack_w_og)
  static constexpr int WR = STG * WT;
  static constexpr int RB = 128 * 64 * 4;          // the partner's early partial: [16 float4][128 threads]
  static constexpr int OUT = 128 * 128;            // bf16 output tile [128 tokens][64 rows], 128B swizzle
  static constexpr int OFF_W = XR, OFF_RB = XR + WR, OFF_OUT = OFF_RB + RB, OFF_BAR = OFF_OUT + OUT;
  static constexpr int NBAR = 2 * STG + 8 + 1;     // W full / empty, x full [8], receive
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static constexpr int THREADS = 128 + 64;         // one consumer warpgroup + producer warp + publisher warp (GX)
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG >= 2 && STG <= 16, "STG");
};

template <int STG, int ABL>
__global__ void __launch_bounds__(192, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap, const __nv_bfloat16* __restrict__ wpk,
     int xbytes, long long* __restrict__ dbg, float* __restrict__ ws, int* __restrict__ flag, int* __restrict__ tick) {
  using GG = Geo<STG>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* wfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* wempty = wfull + STG;
  uint64_t* xfull = wempty + STG;
  uint64_t* rbar = xfull + 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr bool GX = (ABL & 4) != 0;              // abl 4: plain launch, the early partial goes through global memory
  constexpr bool NOCL = (ABL & 6) != 0;            // abl 2: plain launch (no cluster, no exchange; timing only)
  const uint32_t rk = NOCL ? (blockIdx.x & 1u) : cta_rank();   // K half: rank 0 k-blocks 0..7, rank 1 k-blocks 8..15
  const int c = blockIdx.x >> 1, h = (int)rk;
  const int etile = rk == 0 ? c : c + 64, ltile = rk == 0 ? c + 64 : c;
  const bool tl = dbg != nullptr;
  long long t_start = 0;
  if (tl && tid == 0) t_start = gtime();
  if (warp == 4 && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    for (int s = 0; s < STG; s++) { mbar_init(s2u(&wfull[s]), 1); mbar_init(s2u(&wempty[s]), 1); }
    for (int j = 0; j < 8; j++) mbar_init(s2u(&xfull[j]), 1);
    mbar_init(s2u(rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(s2u(rbar), GG::RB);             // the partner's st.async bytes complete this phase
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    // first STG stages: x tile s + W tile s; then the remaining x tiles (needed soon, L2-hot after the first CTA)
    for (int s = 0; s < STG; s++) {
      if (s < 8) { mbar_expect_tx(s2u(&xfull[s]), xbytes); tma_2d(sb + s * GG::XT, &xmap, (h * 8 + s) * 64, 0, s2u(&xfull[s])); }
      const int tile = s < 8 ? etile : ltile, kb = h * 8 + (s & 7);
      mbar_expect_tx(s2u(&wfull[s]), GG::WT);
      bulk_g2s_h(sb + GG::OFF_W + s * GG::WT, wpk + ((size_t)tile * 16 + kb) * 4096, GG::WT, s2u(&wfull[s]), pol);
    }
    for (int s = STG; s < 8; s++) { mbar_expect_tx(s2u(&xfull[s]), xbytes); tma_2d(sb + s * GG::XT, &xmap, (h * 8 + s) * 64, 0, s2u(&xfull[s])); }
  }
  int ep = 0;                                      // GX: this call's epoch (per-CTA call counter + 1; pairs advance together)
  if (GX && (tid == 0 || tid == 160)) { asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(ep) : "l"(tick + blockIdx.x)); ep += 1; }
  if constexpr (NOCL) __syncthreads(); else cluster_sync();   // both CTAs' barriers exist before any st.async
  if (warp == 4) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int s = STG; s < 16; s++) {
        const int slot = s % STG;
        mbar_wait(s2u(&wempty[slot]), ((s / STG) - 1) & 1);
        const int tile = s < 8 ? etile : ltile, kb = h * 8 + (s & 7);
        mbar_expect_tx(s2u(&wfull[slot]), GG::WT);
        bulk_g2s_h(sb + GG::OFF_W + slot * GG::WT, wpk + ((size_t)tile * 16 + kb) * 4096, GG::WT, s2u(&wfull[slot]), pol);
      }
    }
  } else if (warp == 5) {
    // publisher (GX): after the consumers stored the early partial (bar 3), fence + flag, off their critical path; then
    // wait for the partner's flag and bulk-copy its partial into RB (the consumers wait on rbar after their late tile)
    if constexpr (GX) {
      named_sync(3, 160);
      if (lane == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(flag + blockIdx.x), "r"(ep) : "memory");
        const int pc = blockIdx.x ^ 1;
        int f = 0;
        while (true) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(f) : "l"(flag + pc) : "memory");
          if (f == ep) break;
          __nanosleep(64);
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");   // generic-proxy writes (other CTA) -> async-proxy read
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        bulk_g2s_h(sb + GG::OFF_RB, ws + (size_t)pc * 8192, GG::RB, s2u(rbar), pol);
      }
    }
  } else {
    const int ltid = tid;
    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; i++) acc[i] = 0.f;
#pragma unroll 1
    for (int s = 0; s < 16; s++) {
      const int slot = s % STG, j = s & 7;
      if (s < 8) mbar_wait(s2u(&xfull[j]), 0);
      mbar_wait(s2u(&wfull[slot]), (s / STG) & 1);
      const uint32_t wa = sb + GG::OFF_W + slot * GG::WT, xa = sb + j * GG::XT;
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma128(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), (j > 0 || k > 0) ? 1 : 0);
      wg_commit();
      wg_wait<1>();
      if (s > 0 && ltid == 0 && s - 1 + STG < 16) mbar_arrive(s2u(&wempty[(s - 1) % STG]));   // stage s - 1 retired
      if (s == 7 && GX) {   // publish the early partial: [cta][i][thread] float4, then the flag (release)
        wg_wait<0>();
#pragma unroll
        for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        if (tl && ltid == 0) dbg[(size_t)blockIdx.x * 8 + 1] = gtime();
        float* wsp = ws + (size_t)blockIdx.x * 8192 + ltid * 4;
#pragma unroll
        for (int i = 0; i < 16; i++)
          asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(wsp + i * 512), "f"(acc[4 * i]), "f"(acc[4 * i + 1]),
                       "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]) : "memory");
        asm volatile("bar.arrive 3, 160;" ::: "memory");   // the publisher warp fences and raises the flag
      }
      if (s == 7 && !NOCL) {
        // the early tile is complete: send its FP32 partial to the partner ([i][thread] float4 layout: conflict-free
        // reads there), off the critical path; then the late tile starts from zero (scale-d = 0 at j = 0, k = 0)
        wg_wait<0>();
#pragma unroll
        for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        if (tl && ltid == 0) dbg[(size_t)blockIdx.x * 8 + 1] = gtime();
        const uint32_t rrb = mapa(sb + GG::OFF_RB, rk ^ 1u), rrbar = mapa(s2u(rbar), rk ^ 1u);
#pragma unroll
        for (int i = 0; i < 16; i++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(rrb + (uint32_t)((i * 128 + ltid) * 16)), "f"(acc[4 * i]), "f"(acc[4 * i + 1]), "f"(acc[4 * i + 2]),
                          "f"(acc[4 * i + 3]), "r"(rrbar) : "memory");
      }
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    if (tl && ltid == 0) dbg[(size_t)blockIdx.x * 8 + 2] = gtime();
    if (GX || !(ABL & 3)) {
      if constexpr (GX) mbar_wait(s2u(rbar), 0); else mbar_wait_cl(s2u(rbar), 0);   // the partner's early partial
#pragma unroll
      for (int i = 0; i < 16; i++) {
        float4 v;
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "r"(sb + GG::OFF_RB + (uint32_t)((i * 128 + ltid) * 16)));
        acc[4 * i] += v.x; acc[4 * i + 1] += v.y; acc[4 * i + 2] += v.z; acc[4 * i + 3] += v.w;
      }
    }
    if (tl && ltid == 0) dbg[(size_t)blockIdx.x * 8 + 3] = gtime();
    // epilogue (og): acc[4 j + c] = W row 16 w + l / 4 + 8 (c >> 1), token 8 j + 2 (l % 4) + (c & 1); stmatrix.trans into
    // a bf16 tile [128 tokens][64 rows] (128B swizzle), one TMA store
    const int w4 = warp & 3, mi = lane >> 3, rh = mi & 1, tb = mi >> 1, i8 = lane & 7;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
      uint32_t p0, p1, p2, p3;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j + 0]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
      const int t = 8 * (j + tb) + i8;
      const uint32_t addr = sb + GG::OFF_OUT + t * 128 + (((2 * w4 + rh) ^ (t & 7)) << 4);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_sync(2, 128);
    if (ltid == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(ltile * 64), "r"(0), "r"(sb + GG::OFF_OUT) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      if (tl) { dbg[(size_t)blockIdx.x * 8] = t_start; dbg[(size_t)blockIdx.x * 8 + 4] = gtime(); }
      if constexpr (GX) asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(tick + blockIdx.x), "r"(ep) : "memory");
    }
  }
  if constexpr (!NOCL) cluster_sync();   // the partner has its partial before this CTA's smem goes away
}
}  // namespace oel

static PFN_cuTensorMapEncodeTiled_v12000 oel_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap oel_map(const void* ptr, int rows, int cols, int box_cols, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = oel_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

#ifndef OEL_LIST
#define OEL_LIST OELL(6, 0) OELL(6, 2) OELL(6, 4) OELL(5, 4) OELL(4, 4)
#endif

// w: pack_w_og(W) [128][16][64 x 64 swizzled] bf16; x: BF16 [m <= 128, 1024]; out: BF16 [m, 8192]; dbg: int64 [128 * 8] or empty
// GX (abl 4): ws FP32 [128 * 8192] scratch, flag / tick int32 [128] zero-initialized once and kept across calls
void oel_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t STG, int64_t abl, torch::Tensor dbg, torch::Tensor ws,
             torch::Tensor flag, torch::Tensor tick) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128 && K == 1024 && N == 8192, "oel: o shape, m <= 128");
  const int xrows = ((m + 7) / 8) * 8;             // box rows past m stay stale and feed only clipped output rows
  CUtensorMap xmap = oel_map(x.data_ptr(), m, K, 64, xrows);
  CUtensorMap omap = oel_map(out.data_ptr(), m, N, 64, 128);
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  TORCH_CHECK(!(abl & 4) || (ws.numel() >= 128 * 8192 && flag.numel() >= 128 && tick.numel() >= 128), "oel GX: ws / flag / tick");
  float* wsp = (abl & 4) ? (float*)ws.data_ptr() : nullptr;
  int* fp = (abl & 4) ? (int*)flag.data_ptr() : nullptr;
  int* tp = (abl & 4) ? (int*)tick.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define OELL(stg, ab)                                                                                                \
  if (STG == stg && abl == ab) {                                                                                     \
    using GG = oel::Geo<stg>;                                                                                        \
    auto kf = oel::kern<stg, ab>;                                                                                    \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t lc{};                                                                                         \
    lc.gridDim = dim3(128); lc.blockDim = dim3(GG::THREADS); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;         \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                              \
    lc.attrs = at; lc.numAttrs = (ab & 6) ? 0 : 1;                                                                   \
    cudaLaunchKernelEx(&lc, kf, xmap, omap, (const __nv_bfloat16*)w.data_ptr(), xrows * 128, dp, wsp, fp, tp);       \
    cudaError_t e = cudaGetLastError();                                                                              \
    TORCH_CHECK(e == cudaSuccess, "oel launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  OEL_LIST
  TORCH_CHECK(false, "oel: no instantiation STG=", STG, " abl=", abl);
}
