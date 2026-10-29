# okc: problem=muse_bf16_proj
"""probe_oel: o m=128 "early/late" kernel (src/oel.cu: CTA pairs split K, x half resident, early tile's partial to the
partner) vs og / lt on the H200, incl. a plain-launch no-exchange diagnostic (cluster-launch ingest effect).
kernel_fn is plain torch; everything happens in prepare()."""
import os, statistics, time, atexit
from typing import TypedDict
import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor

class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


PRE = "#include <c10/cuda/CUDAStream.h>\nnamespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }\n"
CU = PRE + r"""// oel (Oct 29): "early / late" o projection for m <= 128 (N = 8192, K = 1024): out[m, N] = x W^T, BF16 in, FP32 accumulate.
// og (src/og.cu) is bound by per-SM ingress: each of its 128 CTAs (64 W rows over the whole K) reads 128 KB of W and all
// 256 KB of x. Here CTA pairs (cluster 2) split K: rank h keeps x's K half h (8 k-blocks, 128 KB) resident in shared
// memory and computes two 64-row W tiles over that half: first its early tile (pair c: rank 0 tile c, rank 1 tile c + 64),
// whose FP32 partial goes to the partner by DSMEM st.async while it computes its late tile (rank 0 tile c + 64, rank 1
// tile c); then it adds the partner's early partial (long landed) to its late tile and stores it. Per CTA: 128 KB x +
// 128 KB W + 32 KB partial in, one DSMEM transfer off the critical path, no global synchronization, exact (one FP32
// sum, one BF16 rounding). W packed as og WP = 1 (pack_w_og). abl: 1 skip the partner partial (inexact, timing only).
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
  static constexpr int THREADS = 128 + 32;         // one consumer warpgroup + one producer warp
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG >= 2 && STG <= 16, "STG");
};

template <int STG, int ABL>
__global__ void __launch_bounds__(160, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap, const __nv_bfloat16* __restrict__ wpk,
     int xbytes, long long* __restrict__ dbg) {
  using GG = Geo<STG>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* wfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* wempty = wfull + STG;
  uint64_t* xfull = wempty + STG;
  uint64_t* rbar = xfull + 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr bool NOCL = (ABL & 2) != 0;            // abl 2: plain launch (no cluster, no exchange; timing only)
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
    if (!(ABL & 3)) {
      mbar_wait_cl(s2u(rbar), 0);                  // the partner's early partial (sent mid-kernel)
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
#define OEL_LIST OELL(6, 0) OELL(4, 0) OELL(5, 0) OELL(6, 1) OELL(6, 2)
#endif

// w: pack_w_og(W) [128][16][64 x 64 swizzled] bf16; x: BF16 [m <= 128, 1024]; out: BF16 [m, 8192]; dbg: int64 [128 * 8] or empty
void oel_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t STG, int64_t abl, torch::Tensor dbg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128 && K == 1024 && N == 8192, "oel: o shape, m <= 128");
  const int xrows = ((m + 7) / 8) * 8;             // box rows past m stay stale and feed only clipped output rows
  CUtensorMap xmap = oel_map(x.data_ptr(), m, K, 64, xrows);
  CUtensorMap omap = oel_map(out.data_ptr(), m, N, 64, 128);
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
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
    lc.attrs = at; lc.numAttrs = (ab & 2) ? 0 : 1;                                                                   \
    cudaLaunchKernelEx(&lc, kf, xmap, omap, (const __nv_bfloat16*)w.data_ptr(), xrows * 128, dp);                    \
    cudaError_t e = cudaGetLastError();                                                                              \
    TORCH_CHECK(e == cudaSuccess, "oel launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  OEL_LIST
  TORCH_CHECK(false, "oel: no instantiation STG=", STG, " abl=", abl);
}

// og (from scratch/agent_o, Oct 27): swap-AB SS-wgmma GEMM for the o projection: CTA = 64 weight rows x NT tokens over
// the whole K (no split-K), producer warp + STG-stage ring (W tile + x tile, 128B swizzle; WP=1: W pre-swizzled k-block
// tiles from prepare(), one 8 KB bulk copy per stage), bf16 epilogue via stmatrix.trans + TMA store. Needs m <= NT.
#ifndef OG_LIST
#define OG_LIST OGL(128, 1, 1, 8, 1, 0, 1, 1) OGL(128, 1, 1, 8, 0, 0, 1, 1) OGL(128, 1, 1, 9, 1, 0, 1, 1) OGL(256, 1, 1, 5, 1, 0, 1, 1)
#endif
// og: swap-AB SS-wgmma GEMM for the o projection (N = 8192, K = 1024): out[m, N] = x W^T, BF16 in, FP32 accumulate.
// CTA = MW x 64 weight rows (wgmma A, M = 64) x NT tokens (wgmma B) over the whole K: no split-K, no cross-CTA reduction.
// Consumer warpgroups = MW row blocks x NWG token blocks (TN = NT / NWG tokens each) x KQ k-phases (phase q takes
// k-blocks s = q mod KQ; phases 1.. add their partials into phase 0 through shared memory at the end). One producer
// warp issues a ring of STG stages (W tile + x tile, 128B swizzle; STG == KB issues everything at t = 0). W through a
// 2D tensor map (WP = 0) or prepacked per CTA in k-block order, pre-swizzled, one 8 KB bulk copy per stage (WP = 1).
// x box = ceil8(m) rows when m < NT (no TMA zero-fill path). Epilogue: stmatrix.trans into a bf16 tile [NT][64] (128B
// swizzle), one TMA store per row block (rows >= m clipped). Scalar bf16 epilogue stores made ptxas serialize the ring
// loop's wgmma (C7514): keep the epilogue in packed bf16x2 / stmatrix form. CL = 2 multicasts x halves across a CTA
// pair (exact, but slower on H100); MW = 2 (128-row CTAs) also slower. Tested configs: MW = CL = 1.
// abl (compile-time ablations): 1 all CTAs load CTA 0's W (L2-hot), 2 no wgmma, 4 no store, 8 no epilogue,
// 32 wait for store completion, 64 shuffle epilogue instead of stmatrix. Timeline stamps with -DOG_TL.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace og {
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
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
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
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DEV void mbar_arrive_remote(uint32_t bar, uint32_t rank) {
  uint32_t rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
}
DEV uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifdef OG_TL
#define TLON 1
#else
#define TLON 0
#endif
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// generated by gen_wg.py
template <int N> DEV void wgmma_ss(float* d, uint64_t da, uint64_t db, int acc);
template <> DEV void wgmma_ss<16>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<48>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(acc));
}


template <int NT, int NWG, int KQ, int STG, int KB, int MW = 1>
struct Geo {
  static constexpr int TN = NT / NWG;                 // tokens per consumer warpgroup
  static constexpr int NCW = MW * NWG * KQ;           // consumer warpgroups
  static constexpr int THREADS = NCW * 128 + 32;      // + one producer warp
  static constexpr int WT = MW * 64 * 128;            // W tile: MW x 64 rows x 64 k
  static constexpr int XT = NT * 128;                 // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int OUT = MW * NT * 128;           // bf16 output tiles [MW][NT][64], 128B swizzle
  static constexpr int RED = (KQ - 1) * MW * NT * 64 * 4;  // fp32 partials of phases 1 .. KQ-1 (aliases the ring)
  static constexpr int A0 = RING > RED ? RING : RED;
  static constexpr bool SEP = 1024 + A0 + OUT + 2 * STG * 8 + 64 <= 232448;   // output tile after the ring
  static constexpr int OUT0 = SEP ? A0 : RED;         // else it aliases the ring after the partials
  static constexpr int BODY = SEP ? A0 + OUT : (RING > RED + OUT ? RING : RED + OUT);
  static constexpr int SMEM = 1024 + BODY + 2 * STG * 8 + 64;
  static_assert(TN % 16 == 0 && TN <= 256 && NT <= 256, "NT");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG <= KB && KB % KQ == 0, "STG");
};

template <int NT, int NWG, int KQ, int STG, int KB, int WP, int abl, int MW, int CL>
__global__ void __launch_bounds__(Geo<NT, NWG, KQ, STG, KB, MW>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
     const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes) {
  using GG = Geo<NT, NWG, KQ, STG, KB, MW>;
  constexpr int TN = GG::TN;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, r0 = cta * 64 * MW, lc = (abl & 1) ? 0 : cta, lr0 = lc * 64 * MW, ty = blockIdx.y, t0 = ty * NT;
  constexpr int PW = GG::NCW * 4;
  long long t_start = 0;
  if (TLON && dbg && tid == 0) t_start = gtime();
  if (warp == PW && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (!WP) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int s = 0; s < STG; s++) { mbar_init(s2u(&full[s]), 1); if (STG < KB) mbar_init(s2u(&empty[s]), MW * NWG * CL); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    // the first STG stages need no empty wait: issue them before the CTA barrier (with CL > 1 only the own W
    // tiles: the x halves are multicast into the partner, whose barriers must be initialised first)
    for (int s = 0; s < STG; s++) {
      const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE;
      mbar_expect_tx(bar, GG::WT + xbytes);
      if (WP) {
#pragma unroll
        for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
      } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
      if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
    }
  }
  if (CL > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp == PW && lane == 0) {
      const uint32_t rk = cta_rank();
      for (int s = 0; s < STG; s++) {
        const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE + GG::WT + rk * (xbytes / CL);
        tma_2d_mc(dst, &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
      }
    }
  } else {
    __syncthreads();
  }
  if (warp == PW) {
    if (STG < KB && lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int s = STG; s < KB; s++) {
        const int slot = s % STG;
        mbar_wait(s2u(&empty[slot]), ((s / STG) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
        mbar_expect_tx(bar, GG::WT + xbytes);
        if (WP) {
#pragma unroll
          for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
        } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
        if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
        else {
          const uint32_t rk = cta_rank();
          tma_2d_mc(dst + GG::WT + rk * (xbytes / CL), &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
        }
      }
    }
    return;
  }
  const int wg = warp >> 2, kq = wg / (NWG * MW), tq = (wg % (NWG * MW)) / MW, mw = wg % MW, ltid = tid & 127;
  float acc[TN / 2];
#pragma unroll
  for (int i = 0; i < TN / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int it = 0; it < KB / KQ; it++) {
    const int s = it * KQ + kq;
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    if (TLON && dbg && ltid == 0 && wg < 3) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 2 + wg * 16 + s % 16] = gtime();
    const uint32_t wa = sb + slot * GG::STAGE + mw * 8192, xa = sb + slot * GG::STAGE + GG::WT + tq * TN * 128;
    wg_fence();
    if (!(abl & 2)) {
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma_ss<TN>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), 1);
    }
    wg_commit();
    if (STG < KB) {
      wg_wait<1>();
      if (it > 0 && ltid == 0 && s - KQ < KB - STG) {
        const uint32_t eb = s2u(&empty[(s - KQ) % STG]);
        if (CL == 1) mbar_arrive(eb);
        else {
#pragma unroll
          for (int r = 0; r < CL; r++) mbar_arrive_remote(eb, r);
        }
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (TLON && dbg && ltid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 50 + wg] = gtime();
  if (KQ > 1) {
    named_sync(1, GG::NCW * 128);           // every warpgroup is done reading the ring
    float* red = (float*)smem;
    if (kq > 0) {
      float* p = red + ((size_t)(((kq - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
      for (int i = 0; i < TN / 2; i++) p[i * 128] = acc[i];
    }
    named_sync(1, GG::NCW * 128);
    if (kq > 0) return;
#pragma unroll
    for (int q = 1; q < KQ; q++) {
      const float* p = red + ((size_t)(((q - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
      for (int i = 0; i < TN / 2; i++) acc[i] += p[i * 128];
    }
  } else if (!GG::SEP) {
    named_sync(1, GG::NCW * 128);           // the output tile aliases the ring
  }
  // acc[4 j + c]: W row 16 w + l / 4 + 8 (c >> 1) of the tile, token tq TN + 8 j + 2 (l % 4) + (c & 1). Lanes l and l ^ 4
  // hold adjacent rows: swap one value so each lane packs two adjacent rows of one token into a bf16x2 store (scalar
  // bf16 stores of the accumulators make ptxas serialize the main loop's wgmma). Tile [NT][64], 128B swizzle.
  if (abl & 8) return;
  unsigned char* ot = smem + GG::OUT0 + mw * NT * 128;
  const int w4 = warp & 3, g = lane >> 2, odd = g & 1;
  if (abl & 64) {
#pragma unroll
  for (int j = 0; j < TN / 8; j++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float a0 = acc[4 * j + 2 * h], a1 = acc[4 * j + 2 * h + 1];      // row r, tokens t, t + 1
      const float rcv = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
      const float lo = odd ? rcv : a0, hi = odd ? a1 : rcv;                 // rows (r & ~1, r | 1)
      const int t = tq * TN + 8 * j + 2 * (lane & 3) + odd, r = 16 * w4 + (g & ~1) + 8 * h;
      uint32_t pk;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(hi), "f"(lo));
      *(uint32_t*)(ot + t * 128 + ((((r >> 3) ^ (t & 7)) << 4) | ((r & 7) << 1))) = pk;
    }
  }
  } else {
    // stmatrix .trans: matrices (rows 0-7 | 8-15 of the warp's 16 W rows) x (token blocks j, j + 1); lane l gives the
    // address of stored row (token) l & 7 of matrix l >> 3: 8 W rows = one 16 B chunk of the swizzled tile row
    const int mi = lane >> 3, rh = mi & 1, tb = mi >> 1, i8 = lane & 7;
#pragma unroll
    for (int j = 0; j < TN / 8; j += 2) {
      uint32_t p0, p1, p2, p3;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j + 0]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
      const int t = tq * TN + 8 * (j + tb) + i8;
      const uint32_t addr = s2u(ot) + t * 128 + (((2 * w4 + rh) ^ (t & 7)) << 4);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_sync(2, MW * NWG * 128);
  if (TLON && dbg && tid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 60] = gtime();
  if (tid == 0 && !(abl & 4)) {
#pragma unroll
    for (int q = 0; q < MW; q++)
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(r0 + 64 * q), "r"(t0), "r"(sb + GG::OUT0 + q * NT * 128) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    if (abl & 32) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    else asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (TLON && dbg) { dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64] = t_start; dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 1] = gtime(); }
  }
}
}  // namespace og

static PFN_cuTensorMapEncodeTiled_v12000 og_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap og_map(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool swz) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = og_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// w: BF16 [N, K] row-major (WP = 0) or packed [N / 64][KB][64 x 64 swizzled] (WP = 1); x: BF16 [m, K]; out: BF16 [m, N]
// m <= NT (one token tile); dbg: int64 [N / 64, 64] timestamps or an empty tensor
void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP,
            torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % (64 * MW) == 0 && K % 64 == 0 && (m <= NT || (MW > 1 && m % NT == 0)), "og: shape");
  // x box: ceil8(m) rows when m < NT (rows past the box stay stale and only feed output rows the store clips;
  // a box reaching past m makes TMA zero-fill, a slow path)
  const int xrows = m >= NT ? (int)NT : ((m + 7) / 8) * 8;
  TORCH_CHECK(CL == 1 || xrows == NT, "og: CL > 1 needs m == NT");
  CUtensorMap xmap = og_map(x.data_ptr(), m, K, 64, xrows / (int)CL, true);
  CUtensorMap wmap = WP ? xmap : og_map(w.data_ptr(), N, K, 64, 64 * (int)MW, true);
  CUtensorMap omap = og_map(out.data_ptr(), m, N, 64, (int)NT, true);
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define OGL(nt, nwg, kq, stg, wp, ab, mw, cl)                                                                                  \
  if (NT == nt && NWG == nwg && KQ == kq && STG == stg && WP == wp && abl == ab && MW == mw && CL == cl && K == 1024) {                                  \
    using GG = og::Geo<nt, nwg, kq, stg, 16, mw>;                                                                       \
    auto kf = og::kern<nt, nwg, kq, stg, 16, wp, ab, mw, cl>;                                                                   \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    cudaLaunchConfig_t lc{};                                                                                        \
    lc.gridDim = dim3(N / (64 * mw), (m + nt - 1) / nt); lc.blockDim = dim3(GG::THREADS); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaLaunchKernelEx(&lc, kf, xmap, wmap, omap, (const __nv_bfloat16*)w.data_ptr(), dp, xrows * 128);             \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "og launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  OG_LIST
  TORCH_CHECK(false, "og: no instantiation NT=", NT, " NWG=", NWG, " KQ=", KQ, " STG=", STG, " WP=", WP);
}

// cuBLASLt with explicitly configured algorithms: out[m, n] = x[m, k] @ W^T, BF16 in, FP32 accumulate, BF16 out.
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
CPP = ("void oel_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t STG, int64_t abl, torch::Tensor dbg);\n"
       "void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);\n"
       "int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);\n")
_OUT = []
atexit.register(lambda: print("\n".join(["[OE-END]"] + _OUT), flush=True))


def _p(s):
    _OUT.append(s); print(s, flush=True)


def _graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(); return g


def pack_w_og(w):
    N, K = w.shape
    KB = K // 64
    t = w.contiguous().view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()


def _probe(W, dev):
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("probe_oel_v1", cpp_sources=CPP, cuda_sources=CU, functions=["oel_run", "og_run", "lts_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[OE] {torch.cuda.get_device_name(dev)} compiled {time.time() - t0:.0f}s")
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    w = W["o"].contiguous()
    wpk = pack_w_og(w)
    wt = w.t().contiguous()
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    gen = torch.Generator(device=dev).manual_seed(5)
    for m in (128, 100):
        x = torch.randn((m, 1024), generator=gen, device=dev).to(torch.bfloat16)
        rf = (x.double() @ w.double().t())
        cfg = torch.tensor([66, 18, 1, 0, 0, 4, 35, 0, 2, 32 << 20], dtype=torch.int64)
        cands = [("oel STG6 (cluster pair, exact)", lambda o: ext.oel_run(wpk, x, o, 6, 0, nodbg)),
                 ("oel STG5 (cluster pair, exact)", lambda o: ext.oel_run(wpk, x, o, 5, 0, nodbg)),
                 ("oel STG4 (cluster pair, exact)", lambda o: ext.oel_run(wpk, x, o, 4, 0, nodbg)),
                 ("oel STG6 cluster no-exchange (diag)", lambda o: ext.oel_run(wpk, x, o, 6, 1, nodbg)),
                 ("oel STG6 PLAIN no-exchange (diag)", lambda o: ext.oel_run(wpk, x, o, 6, 2, nodbg)),
                 ("og (128,1,1,8,WP1)", lambda o: ext.og_run(wpk, x, o, 128, 1, 1, 8, 1, nodbg, 0, 1, 1)),
                 ("lt (1,(66,18,..))", lambda o: ext.lts_run(x, wt, o, cfg, lt_ws, 1))]
        gs, names, keep = [], [], []
        for nm, f in cands:
            o = torch.empty((m, 8192), dtype=torch.bfloat16, device=dev)
            try:
                f(o); torch.cuda.synchronize()
                e = float((o.double() - rf).norm() / rf.norm())
                names.append(f"{nm} relL2 {e:.1e}"); keep.append(o)
                gs.append(_graph(lambda f=f, o=o: f(o)))
            except Exception as ex:
                _p(f"[OE] m={m} {nm} FAIL {str(ex)[:120]}")
        gs.append(gfix)
        tg(gs, 5)
        res = [tg(gs, 41) for _ in range(7)]
        rows = []
        for i, nm in enumerate(names):
            v = sorted(r[i] - r[-1] for r in res)
            rows.append((v[3], v[0], v[-1], nm))
        for t, a, b, nm in sorted(rows):
            _p(f"[OE] m={m} {t:6.2f} [{a:.2f}..{b:.2f}] {nm}")
        dbg = torch.zeros(128 * 8, dtype=torch.int64, device=dev)
        o = torch.empty((m, 8192), dtype=torch.bfloat16, device=dev)
        for ab, nm in ((0, "cluster exact"), (2, "plain no-exch")):
            g = _graph(lambda ab=ab: ext.oel_run(wpk, x, o, 6, ab, dbg))
            vals = []
            for _ in range(9):
                dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                d = dbg.view(128, 8).double(); t0_ = d[:, 0].min()
                vals.append(torch.where(d > 0, (d - t0_) / 1e3, torch.full_like(d, float("nan"))))
            v = torch.stack(vals).nanmedian(dim=0).values
            q = lambda k: f"{float(v[:, k].nanmedian()):.2f}/{float(v[:, k].max()):.2f}"
            _p(f"[OE] m={m} TL oel STG6 {nm} (median/max): early {q(1)} | late {q(2)} | +partner {q(3)} | end {q(4)}")


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(weights, dev)
    except Exception as e:
        _p(f"[OE] failed {str(e)[:300]}")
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
