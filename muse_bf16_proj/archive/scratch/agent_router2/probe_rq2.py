# okc: problem=muse_bf16_proj
"""probe_rq (agent_router2): router m = 1 / 8 / 16 / 32 kernels (current picks vs src/rq.cu) timed on the judge GPU.
kernel_fn is plain torch; everything else happens in prepare()."""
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


CUDA_SRC = r"""#define RQ_F32_LIST X(32, 1) X(16, 2)
#define RQ_Z1_LIST X(16, 1) X(16, 3) X(16, 2) X(8, 2)
#define RQ_ZC_LIST X(1, 16, 8, 4, 4224, 1, 3) X(1, 16, 8, 4, 128, 1, 3) X(1, 16, 8, 4, 16512, 1, 3) X(1, 16, 8, 4, 20608, 1, 3) X(1, 8, 16, 4, 128, 1, 2) X(1, 8, 16, 4, 16512, 1, 2) X(1, 16, 8, 4, 640, 1, 3) X(1, 16, 8, 4, 1664, 1, 3) X(1, 16, 8, 4, 33408, 1, 3) X(1, 16, 8, 4, 34432, 1, 3) X(2, 16, 8, 4, 136, 1, 3) X(2, 16, 8, 4, 16520, 1, 3) X(2, 16, 8, 4, 16512, 1, 3) X(2, 16, 8, 4, 2176, 1, 3) X(4, 16, 8, 8, 2432, 1, 3) X(4, 16, 8, 8, 16768, 1, 3)
#define RQ_ZS_LIST 
#define RRT_LIST RRTX(1, 16, 8, 1, 0) RRTX(2, 16, 8, 4, 9)
#define RRZ_LIST RRZW(4, 16, 8, 8, 425, 1)
#define SP_LIST(X) X(4, 0, 8)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

// Router for m <= 8 in FP32 (weights as given): CTA = 4 rows x half of K; a cluster pair covers both halves and
// reduces over distributed shared memory. Warp w covers k in [h*K/2 + w*256, +256); lane covers 8 consecutive k
// of all 4 rows (two 16-B loads per row) and the matching x of every token.
namespace rt14 {
__device__ __forceinline__ float4 ldg_f4(const float* p) {
  float4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
template <int M>
__global__ void __launch_bounds__(512, 1) kern(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int K) {
  __shared__ float part[16][4 * M];
  __shared__ float recv[4 * M];
  __shared__ __align__(8) uint64_t cbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rank = blockIdx.x & 1, r0 = (blockIdx.x >> 1) * 4;
  const int k0 = rank * (K / 2) + warp * 256 + lane * 8;
  float4 wv[4][2];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const float* wp = w + (size_t)(r0 + r) * K + k0;
    wv[r][0] = ldg_f4(wp); wv[r][1] = ldg_f4(wp + 4);
  }
  uint4 xv[M];
#pragma unroll
  for (int t = 0; t < M; t++) xv[t] = ldg_u4(x + (size_t)t * K + k0);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(1));
    // rank 0 receives 4M floats from rank 1 by st.async (complete_tx on this barrier)
    if (rank == 0) asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(16 * M) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[4 * M];
#pragma unroll
  for (int t = 0; t < M; t++) {
    const float xf[8] = {__uint_as_float(xv[t].x << 16), __uint_as_float(xv[t].x & 0xffff0000u),
                         __uint_as_float(xv[t].y << 16), __uint_as_float(xv[t].y & 0xffff0000u),
                         __uint_as_float(xv[t].z << 16), __uint_as_float(xv[t].z & 0xffff0000u),
                         __uint_as_float(xv[t].w << 16), __uint_as_float(xv[t].w & 0xffff0000u)};
#pragma unroll
    for (int r = 0; r < 4; r++) {
      float a = xf[0] * wv[r][0].x;
      a = fmaf(xf[1], wv[r][0].y, a); a = fmaf(xf[2], wv[r][0].z, a); a = fmaf(xf[3], wv[r][0].w, a);
      a = fmaf(xf[4], wv[r][1].x, a); a = fmaf(xf[5], wv[r][1].y, a); a = fmaf(xf[6], wv[r][1].z, a); a = fmaf(xf[7], wv[r][1].w, a);
      acc[t * 4 + r] = a;
    }
  }
  // warp reduction of 4M values over 32 lanes
#pragma unroll
  for (int i = 0; i < 4 * M; i++) {
    float v = acc[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    acc[i] = v;
  }
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < 4 * M; i++) part[warp][i] = acc[i];
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (threadIdx.x < 4 * M) {
    float v = 0.f;
#pragma unroll
    for (int ww = 0; ww < 16; ww++) v += part[ww][threadIdx.x];
    if (rank == 1) {
      // push straight into rank 0's receive slot; the bytes complete rank 0's barrier (no cluster-scope release fence)
      uint32_t rrecv, rbar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rrecv) : "r"((uint32_t)__cvta_generic_to_shared(&recv[threadIdx.x])), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rrecv), "r"(__float_as_uint(v)), "r"(rbar) : "memory");
    } else {
      asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }"
                   :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0) : "memory");
      v += recv[threadIdx.x];
      const int t = threadIdx.x >> 2, r = threadIdx.x & 3;
      out[(size_t)t * 256 + r0 + r] = v;
    }
  }
}
}  // namespace rt14

void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)(N / 4 * 2)); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0; lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  const float* wp = w.data_ptr<float>();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  float* op = out.data_ptr<float>();
  switch (m) {
    case 1: cudaLaunchKernelEx(&lc, rt14::kern<1>, wp, xp, op, K); break;
    case 2: cudaLaunchKernelEx(&lc, rt14::kern<2>, wp, xp, op, K); break;
    case 3: cudaLaunchKernelEx(&lc, rt14::kern<3>, wp, xp, op, K); break;
    case 4: cudaLaunchKernelEx(&lc, rt14::kern<4>, wp, xp, op, K); break;
    case 5: cudaLaunchKernelEx(&lc, rt14::kern<5>, wp, xp, op, K); break;
    case 6: cudaLaunchKernelEx(&lc, rt14::kern<6>, wp, xp, op, K); break;
    case 7: cudaLaunchKernelEx(&lc, rt14::kern<7>, wp, xp, op, K); break;
    default: cudaLaunchKernelEx(&lc, rt14::kern<8>, wp, xp, op, K); break;
  }
}

// agent_router: baseline copy of rd::rrt (src/rd.cu snapshot Oct 27 03:13) for side-by-side timing.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace rtr {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}
// rrt: the router at m <= 16 as rrb, plus: a warp's hi and lo units sit in one contiguous block (w = [CTA][warp][NU]
// [2048]), hi and lo run as two independent MMA chains, and the cluster sum is split over P owner ranks (rank o owns
// outputs [o OWN, (o + 1) OWN)), so no single CTA receives and adds all S - 1 partials.
// rrt options (template OPT; rrt_run takes them in bits 8+ of its P argument; all default off):
//   1  no order point after the loads
//   2  hi / lo MMAs interleaved per k16 step (the two independent accumulator chains issued alternately)
//   4  rank-major unit order: CTA (strip, rank) reads unit block (rank * strips + strip) WK + warp, the public
//      routertail's order (host: rrt units permuted rank-major, see scratch/smallm_cmp/rrt_units)
//   8  public-style epilogue: partials stored, CTA barrier, cluster wait, then every rank (owners too, into their own
//      shared memory) pushes its part to the owner with st.async; owners wait for all S parts and add them
template <int MT, int S, int WK, int P, int OPT = 0>
__global__ void __launch_bounds__(WK * 32) rrt(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K) {
  constexpr int KU = 128 / S / WK;
  constexpr int NU = 2 * KU;
  constexpr int NI = MT * 32;          // float4 outputs of a strip
  constexpr int OWN = NI / P;          // float4 outputs per owner rank
  static_assert(NI % P == 0 && P <= S, "owners");
  constexpr bool RNOOP = OPT & 1, RIL = OPT & 2, RRM = OPT & 4, REPI = (OPT & 8) && S > 1;
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1 (REPI: S)][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  // plane-major units (rrt_planes): register quad j of every lane is one contiguous 512 B plane, so each load
  // instruction of the warp reads 512 contiguous bytes (lane-contiguous 64 B made every sector come from L2 twice)
  const uint8_t* wl = RRM ? w + ((((size_t)rank * (gridDim.x / S) + strip) * WK + warp) * NU) * 2048 + lane * 16
                          : w + ((size_t)(blockIdx.x * WK + warp) * NU) * 2048 + lane * 16;
  uint4 wv[NU][4];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + n * 2048;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024); wv[n][3] = ldw(p + 1536);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  if constexpr (!RNOOP) order_point(m);
  if (S > 1) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
  if constexpr (RIL) {
#pragma unroll
    for (int j = 0; j < KU; j++) {
      const uint32_t ah[16] = {wv[2 * j][0].x, wv[2 * j][0].y, wv[2 * j][0].z, wv[2 * j][0].w, wv[2 * j][1].x, wv[2 * j][1].y,
                               wv[2 * j][1].z, wv[2 * j][1].w, wv[2 * j][2].x, wv[2 * j][2].y, wv[2 * j][2].z, wv[2 * j][2].w,
                               wv[2 * j][3].x, wv[2 * j][3].y, wv[2 * j][3].z, wv[2 * j][3].w};
      const uint32_t al[16] = {wv[2 * j + 1][0].x, wv[2 * j + 1][0].y, wv[2 * j + 1][0].z, wv[2 * j + 1][0].w,
                               wv[2 * j + 1][1].x, wv[2 * j + 1][1].y, wv[2 * j + 1][1].z, wv[2 * j + 1][1].w,
                               wv[2 * j + 1][2].x, wv[2 * j + 1][2].y, wv[2 * j + 1][2].z, wv[2 * j + 1][2].w,
                               wv[2 * j + 1][3].x, wv[2 * j + 1][3].y, wv[2 * j + 1][3].z, wv[2 * j + 1][3].w};
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[j][i][0], x1 = xv[j][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int st = 0; st < 4; st++) {
          mma16816(acc[0][i], ah + 4 * st, xb[2 * st], xb[2 * st + 1]);
          mma16816(acc[1][i], al + 4 * st, xb[2 * st], xb[2 * st + 1]);
        }
      }
    }
  } else {
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,
                            wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[n & 1][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++)
    r4[(warp * MT + i) * 32 + lane] = make_float4(acc[0][i][0] + acc[1][i][0], acc[0][i][1] + acc[1][i][1],
                                                  acc[0][i][2] + acc[1][i][2], acc[0][i][3] + acc[1][i][3]);
  if constexpr (REPI) {
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    float4* recv = r4 + WK * NI;     // [S][OWN]: slot = sender rank
    if (threadIdx.x < NI) {
      const int idx = threadIdx.x;
      float4 v = r4[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int o = idx / OWN;
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
    }
    if (rank < P && threadIdx.x < OWN) {
      mbar_wait_cl(rbar_s, 0);
      float4 v = recv[threadIdx.x];
#pragma unroll
      for (int q = 1; q < S; q++) { const float4 u = recv[q * OWN + threadIdx.x]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int idx = rank * OWN + threadIdx.x;
      const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
      if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
      if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
    }
    return;
  }
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const int o = idx / OWN;
    if (S > 1 && rank != o) {
      const int sidx = rank < o ? rank : rank - 1;   // sender slot on the owner: 0 .. S - 2
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}
}  // namespace rtr

// w = [16 CS WK][2 KU][2048] plane-major hi / lo units; P = owners | OPT << 8
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
#define RRTX(mt, cs, wk, pp, opt)                                                                                    \
  if (MT == mt && CS == cs && WK == wk && P == ((pp) | ((opt) << 8))) {                                              \
    auto kf = rtr::rrt<mt, cs, wk, pp, opt>;                                                                         \
    const int smem = (wk * mt * 32 + (cs - (((opt) & 8) ? 0 : 1)) * (mt * 32 / pp)) * 16;                           \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K);                                                                            \
    TORCH_CHECK(e == cudaSuccess, "rrt launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  RRT_LIST
  TORCH_CHECK(false, "rrt: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P);
}

// rrz (from scratch/agent_router, Oct 27): register-direct router (rd::rrt structure) on lossless escape-free 13-bit
// hi / lo units (pack_z13 in prepare()).
#ifndef RRZ_LIST
#define RRZ_LIST RRZW(2, 16, 8, 4, 128, 1) RRZW(2, 16, 8, 4, 160, 1) RRZW(4, 16, 8, 8, 425, 1)
#endif
// agent_router rrz: rd::rrt (register-direct router, one-shot loads, cluster K split, owner-distributed DSMEM sum) on
// 13-bit lossless hi / lo units instead of uncompressed BF16: per lane and unit 32 low bytes (exponent LSB + mantissa,
// verbatim), 32 nibbles (exponent >> 1 minus a per-matrix base; the 16-value window covers every hi / lo value of the
// router, so there are no escapes; prepare() rejects the candidate otherwise; in lo, nibble 0 codes an exact zero)
// and 32 sign bits. 1664 B per unit
// (BF16: 2048 B), 6.8 MB for the whole router instead of 8.4 MB.
// Per warp block (KU k-blocks, NU = 2 KU units, unit n = 2 j + h, h = 0 hi / 1 lo): NU x [3 planes x 32 lanes x 16 B]
// (plane 0: low bytes 0-15, 1: low bytes 16-31, 2: nibble bytes), then the sign words [32 lanes][NU] u32.
// Lane decode of 4 weights (A elements 4i..4i+3): HB = (nibbles & 0x0F0F0F0F) + base4 + (signs << (7 - i) & 0x80808080),
// then two PRMT with the low bytes give the two A registers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace arz {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint2 ldw2(const void* p) {
  uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}
DEV void push4(uint32_t loc, uint32_t rbar_s, int o, float4 v) {
  uint32_t dst, bar;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
DEV void add4(float4& v, const float4 u) { v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
// 13-bit unit (lane part) -> the 16 A registers of mma m16n8k16 (perm layout, as bf16_units). ZC (the lo matrix): nibble
// 0 is an exact zero (high byte = sign only; its low byte is 0) and nibbles 1..15 are exponent >> 1 = base + nibble,
// decoded branch-free: per byte (nibble != 0) * base.
template <int ZC>   // 0: plain window; 1: lo zero code, multiply form; 2: lo zero code, PRMT sign-replicated byte mask
DEV void z13_decode(uint32_t* a, const uint4 p0, const uint4 p1, const uint4 p2, const uint32_t G, const uint32_t B4) {
  const uint32_t L[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  const uint32_t Nn[4] = {p2.x, p2.y, p2.z, p2.w};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint32_t nb = ((i & 1) ? (Nn[i >> 1] >> 4) : Nn[i >> 1]) & 0x0F0F0F0Fu;
    const uint32_t sg = (G << (7 - i)) & 0x80808080u;
    uint32_t hb;
    if constexpr (ZC == 1) hb = nb + (((nb + 0x7F7F7F7Fu) & 0x80808080u) >> 7) * (B4 & 0xFFu) + sg;
    else if constexpr (ZC == 2) hb = ((nb + B4) & prmt(nb + 0x7F7F7F7Fu, 0u, 0xBA98u)) | sg;   // 0xFF per nonzero nibble byte
    else hb = nb + B4 + sg;
    a[2 * i] = prmt(L[i], hb, 0x5140);
    a[2 * i + 1] = prmt(L[i], hb, 0x7362);
  }
}

// WR > 1: a CTA holds WR strips (warp = wk WR + sr) whose warps of one k-range load the same x through L1
// OPT bits 4-5: launch-bounds min blocks per SM - 1 (keeps several CTAs per SM, so 16-CTA clusters co-reside);
// OPT 64 / 128: the lo units carry the zero code (multiply / PRMT-mask decode); otherwise no zero (z13_split re-split)
template <int MT, int S, int WK, int P, int OPT, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32, ((OPT >> 4) & 3) + 1) rrz(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K, uint32_t b4h, uint32_t b4l) {
  constexpr int KU = 128 / S / WK;     // k-blocks per warp
  constexpr int NU = 2 * KU;           // units per warp
  constexpr int NI = WR * MT * 32;     // float4 outputs of a CTA
  constexpr int OWN = NI / P;
  static_assert(NI % P == 0 && P <= S && KU * S * WK == 128 && (NU == 2 || NU == 4), "shape");
  constexpr bool NOOP = OPT & 1, REPI = (OPT & 8) && S > 1;
  constexpr int LZC = (OPT & 64) ? 1 : (OPT & 128) ? 2 : 0;   // lo zero code (pack_z13(.., lo_zero_code=True))
  constexpr int NH = (OPT & 256) ? 1 : 2;   // OPT 256: hi and lo into one accumulator chain (16 fewer registers at MT 4)
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1 (REPI: S)][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int wk = warp / WR, sr = warp % WR;
  const int grp = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + wk) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint8_t* wb = w + (size_t)((blockIdx.x * WK + wk) * WR + sr) * (NU * 1664);
  uint4 wv[NU][3];
  uint32_t sg[NU];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wb + n * 1536 + lane * 16;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
  if constexpr (NU == 2) {
    const uint2 s2 = ldw2(wb + NU * 1536 + lane * 8); sg[0] = s2.x; sg[1] = s2.y;
  } else {
    const uint4 s4 = ldw(wb + NU * 1536 + lane * 16); sg[0] = s4.x; sg[1] = s4.y; sg[2 % NU] = s4.z; sg[3 % NU] = s4.w;
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  if constexpr (!NOOP) order_point(m);
  if (S > 1) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[NH][MT][4];
#pragma unroll
  for (int h = 0; h < NH; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    uint32_t a[16];
    if (n & 1) z13_decode<LZC>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4l);
    else z13_decode<0>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4h);
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[NH == 2 ? (n & 1) : 0][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++)
  {
    float4 v = make_float4(acc[0][i][0], acc[0][i][1], acc[0][i][2], acc[0][i][3]);
    if constexpr (NH == 2) add4(v, make_float4(acc[NH - 1][i][0], acc[NH - 1][i][1], acc[NH - 1][i][2], acc[NH - 1][i][3]));
    r4[wk * NI + (sr * MT + i) * 32 + lane] = v;
  }
  auto store = [&](int idx, float4 v) {
    const int ln = idx & 31, i = (idx >> 5) % MT, s_ = (idx >> 5) / MT;
    const int tok = 8 * i + 2 * (ln & 3), row = (grp * WR + s_) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  };
  if constexpr (REPI) {
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    float4* recv = r4 + WK * NI;     // [S][OWN]: slot = sender rank
    for (int idx = threadIdx.x; idx < NI; idx += WR * WK * 32) {
      float4 v = r4[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
      push4((uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN), rbar_s, idx / OWN, v);
    }
    if (rank < P) {
      for (int t = threadIdx.x; t < OWN; t += WR * WK * 32) {
        mbar_wait_cl(rbar_s, 0);
        float4 v = recv[t];
#pragma unroll
        for (int q = 1; q < S; q++) add4(v, recv[q * OWN + t]);
        store(rank * OWN + t, v);
      }
    }
    return;
  }
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WR * WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
    const int o = idx / OWN;
    if (S > 1 && rank != o) {
      const int sidx = rank < o ? rank : rank - 1;   // sender slot on the owner: 0 .. S - 2
      push4((uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN), rbar_s, o, v);
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) add4(v, r4[WK * NI + q * OWN + idx % OWN]);
    }
    store(idx, v);
  }
}
}  // namespace arz

// w = rrz units [16 / WR strip groups][CS][WK][WR][NU 1664 B] (pack_z13(.., WR)); base_hi / base_lo: the exponent >> 1 window bases; P = owners | OPT << 8
void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4h = (uint32_t)base_hi * 0x01010101u, b4l = (uint32_t)base_lo * 0x01010101u;
#define RRZW(mt, cs, wk, pp, opt, wr)                                                                                    \
  if (MT == mt && CS == cs && WK == wk && P == ((pp) | ((opt) << 8)) && WR == wr) {                                              \
    auto kf = arz::rrz<mt, cs, wk, pp, opt, wr>;                                                                         \
    constexpr int NI = wr * mt * 32;                                                                                      \
    const int smem = (wk * NI + (cs - (((opt) & 8) ? 0 : 1)) * (NI / pp)) * 16;                                     \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                        \
                 cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }        \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 / wr * cs)); lc.blockDim = dim3(wr * wk * 32); lc.dynamicSmemBytes = smem;                 \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K, b4h, b4l);                                                                  \
    if (e != cudaSuccess) { cudaGetLastError(); TORCH_CHECK(false, "rrz launch: ", cudaGetErrorString(e)); }        \
    return;                                                                                                          \
  }
#define RRZX(mt, cs, wk, pp, opt) RRZW(mt, cs, wk, pp, opt, 1)
  RRZ_LIST
  TORCH_CHECK(false, "rrz: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P);
}

// rtc2: router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]).
// rtc with a leaner pipeline: one warpgroup per CTA and no producer warp (thread 0 refills a stage right after the
// wgmma group that read it retired, so no empty barriers), the hi and lo tiles of a k-block in one TMA box (packed W
// [4 expert tiles][128 k-blocks][hi 64 rows | lo 64 rows][64 k]), and the cluster's K partials summed in fragment
// order: float4 slot v (= j * 128 + thread) is owned by rank v / OWN; every rank pushes the slots it does not own
// (st.async v4 on the owner's mbarrier) and adds the CS - 1 it receives for its own. Grid: token tiles x 4 expert tiles
// x CS (cluster along K). A = 64 experts of W (hi, lo), B = NT tokens of x: SS wgmma m64nNTk16.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtc2 {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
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
// D[64 x NT] += A[64 x 16] (smem) * B[16 x NT] (smem), fp32 accumulate, bf16 inputs, both K-major
template <int NT> DEV void wgmma_ss(float* d, uint64_t a, uint64_t b);
template <> DEV void wgmma_ss<16>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                 "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                 "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(a), "l"(b));
}

template <int NT, int CS, int STG>
struct Geo {
  static constexpr int KBC = 128 / CS;                 // k-blocks per CTA
  static constexpr int WT = 128 * 128;                 // hi + lo tile of one k-block: 128 rows x 64 k bf16
  static constexpr int XT = NT * 128;                  // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int NV = NT / 8 * 128;              // float4 slots of a CTA's partial tile
  static constexpr int OWN = NV / CS;                  // slots each rank owns
  static constexpr int RECV = CS * OWN * 16;           // [source rank][OWN] float4 (own slot included)
  static constexpr int SMEM = 1024 + RING + RECV + (STG + 1) * 8 + 64;
  static_assert(NV % CS == 0, "ownership split");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int NT, int CS, int STG>
__global__ void __launch_bounds__(128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, float* __restrict__ out, int m) {
  using GG = Geo<NT, CS, STG>;
  constexpr int KBC = GG::KBC, OWN = GG::OWN;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem), recv = sb + GG::RING;
  uint64_t* full = (uint64_t*)(smem + GG::RING + GG::RECV);
  uint64_t* rbar = full + STG;
  const int tid = threadIdx.x;
  const int ks = blockIdx.x % CS, tile = blockIdx.x / CS;   // ks == %cluster_ctarank (cluster = CS consecutive CTAs)
  const int et = tile % 4, t0 = (tile / 4) * NT, kb0 = ks * KBC;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(dst, &wmap, 0, (et * 128 + kb0 + s) * 128, bar);
    tma_2d(dst + GG::WT, &xmap, (kb0 + s) * 64, t0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int i = 0; i < STG; i++) mbar_init(s2u(&full[i]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KBC; s++) issue(s);
    mbar_init(s2u(rbar), 1);
    mbar_expect_tx(s2u(rbar), (CS - 1) * OWN * 16);   // the other ranks' pushes into my slots
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // every rank's receive barrier is set up
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < KBC; s++) {
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    const uint32_t ha = sb + slot * GG::STAGE, la = ha + 64 * 128, xa = ha + GG::WT;
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; k++) {
      wgmma_ss<NT>(acc, make_desc(ha + k * 32), make_desc(xa + k * 32));
      wgmma_ss<NT>(acc, make_desc(la + k * 32), make_desc(xa + k * 32));
    }
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    if (tid == 0 && s > 0 && s - 1 + STG < KBC) issue(s - 1 + STG);   // the group of k-block s - 1 retired
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NT / 8; j++) {
    const int v = j * 128 + tid, o = v / OWN;
    const uint32_t loc = recv + (uint32_t)((ks * OWN + v % OWN) * 16);   // slot of this rank in owner o's buffer
    if (o == ks) {
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(loc), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
    } else {
      uint32_t dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(bar) : "memory");
    }
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");      // this rank's own slots are in place
  mbar_wait_cl(s2u(rbar), 0);                          // and every other rank's
  const float4* rv = (const float4*)(smem + GG::RING);
  for (int t = tid; t < OWN; t += 128) {
    float4 a = rv[t];
#pragma unroll
    for (int r = 1; r < CS; r++) { const float4 b = rv[r * OWN + t]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
    // slot v = ks OWN + t holds acc[4 j .. 4 j + 3] of thread src: experts e, e + 8 x tokens tk, tk + 1
    const int v = ks * OWN + t, j = v / 128, src = v % 128, w = src >> 5, l = src & 31;
    const int e = et * 64 + 16 * w + (l >> 2), tk = t0 + 8 * j + 2 * (l & 3);
    if (tk < m) { out[(size_t)tk * 256 + e] = a.x; out[(size_t)tk * 256 + e + 8] = a.z; }
    if (tk + 1 < m) { out[(size_t)(tk + 1) * 256 + e] = a.y; out[(size_t)(tk + 1) * 256 + e + 8] = a.w; }
  }
  // no closing cluster barrier: a rank's receive barrier completes only after every push into it has landed, and the
  // pushes it sent were complete_tx-accounted at their owners, so every rank may exit right after its own sums
}
}  // namespace rtc2

static PFN_cuTensorMapEncodeTiled_v12000 rtc2_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtc2_map(const void* ptr, int64_t rows, int K, int box_rows, int promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtc2_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 promo == 64 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// wp: packed BF16 [4][128][128][64] (hi rows 0-63, lo rows 64-127 of each expert tile and k-block); x: BF16 [m, 8192];
// out: FP32 [m, 256]
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 8192 && wp.numel() == (int64_t)256 * 8192 * 2, "rtc2: router shape");
  CUtensorMap xmap = rtc2_map(x.data_ptr(), m, K, (int)NT, (int)PROMO);
  CUtensorMap wmap = rtc2_map(wp.data_ptr(), (int64_t)4 * 128 * 128, 64, 128, (int)PROMO);
  auto st = at::cuda::getCurrentCUDAStream();
#define RTC2L(nt, cs, stg)                                                                                         \
  if (NT == nt && CS == cs && STG == stg) {                                                                         \
    using GG = rtc2::Geo<nt, cs, stg>;                                                                              \
    auto kf = rtc2::kern<nt, cs, stg>;                                                                              \
    static bool init = false;                                                                                       \
    if (!init) {                                                                                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                              \
      cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                                  \
      init = true;                                                                                                  \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)(((m + nt - 1) / nt) * 4 * cs)); lc.blockDim = dim3(128);                          \
    lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;                                                                 \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, out.data_ptr<float>(), m);                              \
    TORCH_CHECK(e == cudaSuccess, "rtc2 launch: ", cudaGetErrorString(e));                                          \
    return;                                                                                                         \
  }
  RTC2L(32, 16, 4) RTC2L(32, 16, 8)
  TORCH_CHECK(false, "rtc2: no instantiation NT=", NT, " CS=", CS, " STG=", STG);
}

// rq (agent_router2, Oct 27): small-m router kernels (x BF16 [m, 8192], W FP32 [256, 8192], out FP32 [m, 256]).
//   f32k  m = 1: FP32 weights as given; a CTA owns RPC whole rows (all of K), so there is no cluster and no cross-CTA
//         reduction; lane (warp w, lane l) covers KL = 8192 / (32 NW) consecutive k of each of its rows; W repacked
//         [256 / RPC][RPC][KL / 4][NW][32] float4 so every warp-load reads 512 contiguous bytes (pack_f32 in host code).
//   z1k   m = 1: the same CTA = row structure on the lossless 13-bit hi / lo format (low byte verbatim, exponent >> 1
//         minus a per-matrix base as a nibble, sign bit; lo nibble 0 = exact zero), FMA path, FP32 accumulation of
//         x hi + x lo (pack_z1 in host code).
//   zck   m <= 8 MT: rrz (src/rrz.cu: register-direct mma.sync on the 13-bit hi / lo units of pack_z13, cluster K split,
//         owner-distributed DSMEM sum) with explicit launch-bounds min blocks per SM (MINB), so every cluster of the
//         grid is co-resident in one wave, plus probe ablations.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>

namespace rq {
#define RQDEV __device__ __forceinline__
RQDEV float4 ldwf(const void* p) {
  float4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
RQDEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RQDEV uint2 ldw2(const void* p) {
  uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
RQDEV uint32_t ldw1(const void* p) {
  uint32_t v; asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
RQDEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RQDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
RQDEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
RQDEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
RQDEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
RQDEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
// spin with test_wait (no suspend) instead of try_wait
RQDEV void mbar_spin_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __noinline__ void never() { asm volatile("trap;"); }
// never taken; ends the basic block so the loads above issue where written
RQDEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}
RQDEV void push4(uint32_t loc, uint32_t rbar_s, int o, float4 v) {
  uint32_t dst, bar;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
RQDEV void add4(float4& v, const float4 u) { v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
RQDEV float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }          // element 0 of a bf16 pair as fp32
RQDEV float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }  // element 1

// high bytes of 4 weights: nibbles nb (bytes <= 15) + base, sign bits sg (bit 7 of each byte). ZC: nibble 0 = exact
// zero (high byte = sign only; the packer stores its low byte as 0).
template <int ZC>
RQDEV uint32_t hbyte(uint32_t nb, uint32_t B4, uint32_t sg) {
  if constexpr (ZC) return ((nb + B4) & prmt(nb + 0x7F7F7F7Fu, 0u, 0xBA98u)) | sg;
  else return nb + B4 + sg;
}

// ---------------------------------------------------------------------------------------------------------------------
// f32k: m = 1 (M tokens, M <= 2), FP32 W, CTA = RPC rows x all of K
template <int NW, int RPC, int M>
__global__ void __launch_bounds__(NW * 32) f32k(const float4* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                 float* __restrict__ out) {
  constexpr int KL = 8192 / (32 * NW);   // consecutive k per lane
  constexpr int U = KL / 4;              // float4 per lane and row
  constexpr int XU = KL / 8;             // 16-byte x loads per lane and token
  __shared__ float red[NW][RPC * M];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float4* wp = w + (size_t)blockIdx.x * (RPC * U * NW * 32) + warp * 32 + lane;
  float4 wv[RPC][U];
#pragma unroll
  for (int r = 0; r < RPC; r++)
#pragma unroll
    for (int u = 0; u < U; u++) wv[r][u] = ldwf(wp + (r * U + u) * (NW * 32));
  uint4 xv[M][XU];
#pragma unroll
  for (int t = 0; t < M; t++)
#pragma unroll
    for (int j = 0; j < XU; j++) xv[t][j] = ldx(x + (size_t)t * 8192 + (warp * 32 + lane) * KL + 8 * j);
  float acc[RPC * M][2];
#pragma unroll
  for (int i = 0; i < RPC * M; i++) acc[i][0] = acc[i][1] = 0.f;
#pragma unroll
  for (int t = 0; t < M; t++)
#pragma unroll
    for (int j = 0; j < XU; j++) {
      const uint32_t xw[4] = {xv[t][j].x, xv[t][j].y, xv[t][j].z, xv[t][j].w};
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const float x0 = bf_lo(xw[h]), x1 = bf_hi(xw[h]);   // k = 8 j + 2 h, + 1
#pragma unroll
        for (int r = 0; r < RPC; r++) {
          const float4 q = wv[r][2 * j + (h >> 1)];
          acc[t * RPC + r][0] = fmaf(x0, (h & 1) ? q.z : q.x, acc[t * RPC + r][0]);
          acc[t * RPC + r][1] = fmaf(x1, (h & 1) ? q.w : q.y, acc[t * RPC + r][1]);
        }
      }
    }
#pragma unroll
  for (int i = 0; i < RPC * M; i++) {
    float v = acc[i][0] + acc[i][1];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[warp][i] = v;
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int i = 0; i < RPC * M; i++) {
      float v = lane < NW ? red[lane][i] : 0.f;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) out[(size_t)(i / RPC) * 256 + blockIdx.x * RPC + (i % RPC)] = v;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// z1k: m = 1, 13-bit hi / lo, CTA = one row x all of K (NW warps), lane (w, l) covers KL = 8192 / (32 NW) consecutive k.
// Row block (26 KB): KL / 16 low-byte planes of hi, then of lo ([NW 32 lanes][16 B] each: word q of a lane = weights
// 4q..4q+3 of its run), then the nibble plane(s) (KL = 16: one plane, words 0-1 hi, 2-3 lo; KL = 32: a hi plane and a lo
// plane; nibble word r byte b = nib(4 (2r) + b) | nib(4 (2r + 1) + b) << 4), then the sign words (KL = 16: one word,
// bit 8b + q hi, bit 8b + 4 + q lo; KL = 32: two words (hi, lo), bit 8b + q) of weight 4q + b.
// HZC bit 0: hi zero code; bit 1: ordered loads (signs, x, nibbles, L hi, L lo) and the hi pass before the lo pass, so
// the hi half is computed while the lo planes are still arriving
template <int NW, int HZC>
__global__ void __launch_bounds__(NW * 32) z1k(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                float* __restrict__ out, uint32_t b4h, uint32_t b4l) {
  constexpr int KL = 8192 / (32 * NW);
  static_assert(KL == 16 || KL == 32, "z1k: KL");
  constexpr int NL = KL / 16;              // low-byte planes per matrix
  constexpr int PL = NW * 32 * 16;         // plane bytes
  constexpr int NQ = KL / 4;               // 4-weight groups per lane
  __shared__ float red[NW];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, ln = warp * 32 + lane;
  const uint8_t* rb = w + (size_t)blockIdx.x * (KL == 16 ? 3 * PL + NW * 32 * 4 : 6 * PL + NW * 32 * 8) + ln * 16;
  uint4 L[2][NL], Nn[NL];   // KL 16: Nn[0] = hi words 0-1, lo words 2-3; KL 32: Nn[0] hi, Nn[1] lo
  uint32_t S[NL];
  constexpr bool ORD = HZC & 2;
  uint4 xv[KL / 8];
  auto load_s = [&]() {
    const uint8_t* sp = w + (size_t)blockIdx.x * (KL == 16 ? 3 * PL + NW * 32 * 4 : 6 * PL + NW * 32 * 8) + (2 * NL + NL) * PL;
    if constexpr (NL == 1) S[0] = ldw1(sp + ln * 4);
    else { const uint2 s2 = ldw2(sp + ln * 8); S[0] = s2.x; S[NL - 1] = s2.y; }
  };
  auto load_x = [&]() {
#pragma unroll
    for (int j = 0; j < KL / 8; j++) xv[j] = ldx(x + ln * KL + 8 * j);
  };
  if constexpr (ORD) {
    load_s(); load_x();
#pragma unroll
    for (int p = 0; p < NL; p++) Nn[p] = ldw(rb + (2 * NL + p) * PL);
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int p = 0; p < NL; p++) L[h][p] = ldw(rb + (h * NL + p) * PL);
  } else {
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int p = 0; p < NL; p++) L[h][p] = ldw(rb + (h * NL + p) * PL);
#pragma unroll
    for (int p = 0; p < NL; p++) Nn[p] = ldw(rb + (2 * NL + p) * PL);
    load_s(); load_x();
  }
  if constexpr (ORD) order_point(KL);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int hq = 0; hq < 2 * NQ; hq++) {
    const int q = ORD ? hq % NQ : hq >> 1, h = ORD ? hq / NQ : hq & 1;
    if (ORD && hq == NQ) order_point(KL);   // the hi pass ends before the first wait on the lo planes
    const uint32_t xa = (&xv[q >> 1].x)[2 * (q & 1)], xb = (&xv[q >> 1].x)[2 * (q & 1) + 1];   // x pairs (4q, 4q+1), (4q+2, 4q+3)
    {
      const uint32_t Lw = (&L[h][q >> 2].x)[q & 3];
      uint32_t Nw, sg;
      if constexpr (NL == 1) {
        Nw = (&Nn[0].x)[2 * h + (q >> 1)];
        sg = (S[0] << (7 - q - 4 * h)) & 0x80808080u;
      } else {
        Nw = (&Nn[h].x)[q >> 1];
        sg = (S[h] << (7 - q)) & 0x80808080u;
      }
      const uint32_t nb = (Nw >> (4 * (q & 1))) & 0x0F0F0F0Fu;
      const uint32_t hb = h ? hbyte<1>(nb, b4l, sg) : hbyte<HZC & 1>(nb, b4h, sg);
      const uint32_t p0 = prmt(Lw, hb, 0x5140), p1 = prmt(Lw, hb, 0x7362);
      acc[2 * h] = fmaf(bf_lo(xa), bf_lo(p0), acc[2 * h]);
      acc[2 * h + 1] = fmaf(bf_hi(xa), bf_hi(p0), acc[2 * h + 1]);
      acc[2 * h] = fmaf(bf_lo(xb), bf_lo(p1), acc[2 * h]);
      acc[2 * h + 1] = fmaf(bf_hi(xb), bf_hi(p1), acc[2 * h + 1]);
    }
  }
  float v = (acc[0] + acc[1]) + (acc[2] + acc[3]);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = lane < NW ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) out[blockIdx.x] = s;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// zck: rrz with MINB and probe options. OPT bits: 1 no order point; 8 public-style epilogue (REPI); 64 / 128 lo zero
// code (multiply / PRMT-mask decode; pack_z13(.., lo_zero_code=True)); 256 hi and lo in one accumulator chain;
// 512 (probe) no cluster sum: every CTA stores its own partial (wrong output, timing only); 1024 (probe) no decode / mma
// (loaded words xor-folded into the accumulators; wrong output); 2048 x loads issued before the weight loads;
// 4096 owners spin with test_wait instead of try_wait; 16384 signs first (sign words, x, then the units in order, an order
// point after each unit's MMAs, so a unit is computed while the next one arrives); 32768 (probe, with 512 only) launch
// without the cluster attribute.
template <int ZC>
RQDEV void z13_decode(uint32_t* a, const uint4 p0, const uint4 p1, const uint4 p2, const uint32_t G, const uint32_t B4) {
  const uint32_t L[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  const uint32_t Nn[4] = {p2.x, p2.y, p2.z, p2.w};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint32_t nb = ((i & 1) ? (Nn[i >> 1] >> 4) : Nn[i >> 1]) & 0x0F0F0F0Fu;
    const uint32_t sg = (G << (7 - i)) & 0x80808080u;
    uint32_t hb;
    if constexpr (ZC == 1) hb = nb + (((nb + 0x7F7F7F7Fu) & 0x80808080u) >> 7) * (B4 & 0xFFu) + sg;
    else if constexpr (ZC == 2) hb = ((nb + B4) & prmt(nb + 0x7F7F7F7Fu, 0u, 0xBA98u)) | sg;
    else hb = nb + B4 + sg;
    a[2 * i] = prmt(L[i], hb, 0x5140);
    a[2 * i + 1] = prmt(L[i], hb, 0x7362);
  }
}

template <int MT, int S, int WK, int P, int OPT, int WR, int MINB>
__global__ void __launch_bounds__(WR * WK * 32, MINB) zck(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                         float* __restrict__ out, int m, int N, int K, uint32_t b4h, uint32_t b4l) {
  constexpr int KU = 128 / S / WK;     // k-blocks per warp
  constexpr int NU = 2 * KU;           // units per warp
  constexpr int NI = WR * MT * 32;     // float4 outputs of a CTA
  constexpr int OWN = NI / P;
  static_assert(NI % P == 0 && P <= S && KU * S * WK == 128 && (NU == 2 || NU == 4), "shape");
  constexpr bool NOOP = OPT & 1, REPI = (OPT & 8) && S > 1;
  constexpr int LZC = (OPT & 64) ? 1 : (OPT & 128) ? 2 : 0;
  constexpr int NH = (OPT & 256) ? 1 : 2;
  constexpr bool NORED = OPT & 512, NOMMA = OPT & 1024, XFIRST = OPT & 2048, SPIN = OPT & 4096, SFIRST = OPT & 16384;
  constexpr bool CLU = S > 1 && !NORED;
  static_assert(!(OPT & 32768) || NORED, "a launch without clusters needs the no-cluster-sum ablation");
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1 (REPI: S)][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int wk = warp / WR, sr = warp % WR;
  const int grp = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + wk) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint8_t* wb = w + (size_t)((blockIdx.x * WK + wk) * WR + sr) * (NU * 1664);
  uint4 wv[NU][3];
  uint32_t sg[NU];
  uint4 xv[KU][MT][2];
  auto load_x = [&]() {
#pragma unroll
    for (int j = 0; j < KU; j++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
        xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
      }
  };
  auto load_sg = [&]() {
    if constexpr (NU == 2) {
      const uint2 s2 = ldw2(wb + NU * 1536 + lane * 8); sg[0] = s2.x; sg[1] = s2.y;
    } else {
      const uint4 s4 = ldw(wb + NU * 1536 + lane * 16); sg[0] = s4.x; sg[1] = s4.y; sg[2 % NU] = s4.z; sg[3 % NU] = s4.w;
    }
  };
  if constexpr (SFIRST) { load_sg(); load_x(); }
  else if constexpr (XFIRST) load_x();
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wb + n * 1536 + lane * 16;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
  if constexpr (!SFIRST) load_sg();
  if constexpr (!XFIRST && !SFIRST) load_x();
  if constexpr (!NOOP) order_point(m);
  if constexpr (CLU) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[NH][MT][4];
#pragma unroll
  for (int h = 0; h < NH; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
  if constexpr (NOMMA) {
#pragma unroll
    for (int n = 0; n < NU; n++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint32_t v = wv[n][0].x ^ wv[n][0].y ^ wv[n][0].z ^ wv[n][0].w ^ wv[n][1].x ^ wv[n][1].y ^ wv[n][1].z ^ wv[n][1].w ^
                           wv[n][2].x ^ wv[n][2].y ^ wv[n][2].z ^ wv[n][2].w ^ sg[n] ^ xv[n >> 1][i][0].x ^ xv[n >> 1][i][1].w;
        acc[0][i][n & 3] += __uint_as_float(v & 0x3FFFFFFFu);
      }
  } else {
#pragma unroll
    for (int n = 0; n < NU; n++) {
      uint32_t a[16];
      if (n & 1) z13_decode<LZC>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4l);
      else z13_decode<0>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4h);
#pragma unroll
      for (int st = 0; st < 4; st++)
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
          const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
          mma16816(acc[NH == 2 ? (n & 1) : 0][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
        }
      if constexpr (SFIRST) if (n + 1 < NU) order_point(m);   // unit n's work stays ahead of the wait on unit n + 1
    }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++) {
    float4 v = make_float4(acc[0][i][0], acc[0][i][1], acc[0][i][2], acc[0][i][3]);
    if constexpr (NH == 2) add4(v, make_float4(acc[NH - 1][i][0], acc[NH - 1][i][1], acc[NH - 1][i][2], acc[NH - 1][i][3]));
    r4[wk * NI + (sr * MT + i) * 32 + lane] = v;
  }
  auto store = [&](int idx, float4 v) {
    const int ln = idx & 31, i = (idx >> 5) % MT, s_ = (idx >> 5) / MT;
    const int tok = 8 * i + 2 * (ln & 3), row = (grp * WR + s_) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  };
  auto wait = [&]() { if constexpr (SPIN) mbar_spin_cl(rbar_s, 0); else mbar_wait_cl(rbar_s, 0); };
  if constexpr (REPI && CLU) {
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    float4* recv = r4 + WK * NI;     // [S][OWN]: slot = sender rank
    for (int idx = threadIdx.x; idx < NI; idx += WR * WK * 32) {
      float4 v = r4[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
      push4((uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN), rbar_s, idx / OWN, v);
    }
    if (rank < P) {
      for (int t = threadIdx.x; t < OWN; t += WR * WK * 32) {
        wait();
        float4 v = recv[t];
#pragma unroll
        for (int q = 1; q < S; q++) add4(v, recv[q * OWN + t]);
        store(rank * OWN + t, v);
      }
    }
    return;
  }
  if constexpr (CLU) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WR * WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
    if constexpr (CLU) {
      const int o = idx / OWN;
      if (rank != o) {
        const int sidx = rank < o ? rank : rank - 1;   // sender slot on the owner: 0 .. S - 2
        push4((uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN), rbar_s, o, v);
        continue;
      }
      wait();
#pragma unroll
      for (int q = 0; q < S - 1; q++) add4(v, r4[WK * NI + q * OWN + idx % OWN]);
    }
    store(idx, v);
  }
}
// ---------------------------------------------------------------------------------------------------------------------
// zsk: swapped operands on 8-row strips (A = x: 16 tokens x k16, B = W^T: k16 x 8 rows), so 32 strips x S K-ranks
// give 128 CTAs at a cluster of only S = 4. Lane (g, c) of a warp holds rows g (hi and lo) of its strip at the 16
// consecutive k [64 kb + 16 c, + 16) of each of its KU k-blocks, coded like z1k's KL = 16 lane runs (L hi, L lo,
// nibble words hi 0-1 / lo 2-3, one sign word: bit 8b + q hi, 8b + 4 + q lo), and the matching x runs of tokens
// 16 i + g (+ 8): B fragment of k16 step s = (W[g][16c + 4s + 0..1], W[g][16c + 4s + 2..3]), A = x at the same k.
// Warp block: KU x [3 planes x 32 lanes x 16 B], then [32 lanes][KU] sign words (pack_zs). MH = valid 8-token halves
// (1: m <= 8, 2: m <= 16, 4: m <= 32 with MT = 2). Output fragment: c0, c1 = (token 16i + g, rows 2c, 2c + 1),
// c2, c3 = token 16i + g + 8. OPT: 8 REPI, 512 no cluster sum (probe), 4096 spin wait, 8192 hi zero code.
template <int MT, int MH, int S, int WK, int P, int OPT, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB) zsk(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int m, int N, int K, uint32_t b4h, uint32_t b4l) {
  constexpr int KU = 128 / S / WK;
  constexpr int NI = MT * 32;          // float4 outputs of a CTA
  constexpr int OWN = NI / P;
  static_assert(NI % P == 0 && P <= S && KU * S * WK == 128 && (KU == 1 || KU == 2 || KU == 4), "shape");
  static_assert(MH <= 2 * MT, "halves");
  constexpr bool REPI = (OPT & 8) && S > 1, NORED = OPT & 512, SPIN = OPT & 4096;
  constexpr int HZC = (OPT & 8192) ? 1 : 0;
  constexpr bool CLU = S > 1 && !NORED;
  extern __shared__ __align__(16) float red[];
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint8_t* wb = w + (size_t)(blockIdx.x * WK + warp) * (KU * 1664);
  uint4 wv[KU][3];
  uint32_t sg[KU];
#pragma unroll
  for (int n = 0; n < KU; n++) {
    const uint8_t* p = wb + n * 1536 + lane * 16;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
  if constexpr (KU == 1) sg[0] = ldw1(wb + 1536 + lane * 4);
  else if constexpr (KU == 2) { const uint2 s2 = ldw2(wb + 2 * 1536 + lane * 8); sg[0] = s2.x; sg[KU - 1] = s2.y; }
  else { const uint4 s4 = ldw(wb + 4 * 1536 + lane * 16); sg[0] = s4.x; sg[1 % KU] = s4.y; sg[2 % KU] = s4.z; sg[3 % KU] = s4.w; }
  uint4 xv[KU][2 * MT][2];
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int hf = 0; hf < 2 * MT; hf++) {
      if (hf < MH) {
        const __nv_bfloat16* q = x + (size_t)min(8 * hf + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
        xv[j][hf][0] = ldx(q); xv[j][hf][1] = ldx(q + 8);
      } else {
        xv[j][hf][0] = xv[j][hf][1] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  order_point(m);
  if constexpr (CLU) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
#pragma unroll
  for (int n = 0; n < KU; n++) {
    const uint32_t Lw[2][4] = {{wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w}, {wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w}};
    const uint32_t Nw[4] = {wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w};
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const uint32_t nb = (Nw[2 * h + (s >> 1)] >> (4 * (s & 1))) & 0x0F0F0F0Fu;
        const uint32_t sgw = (sg[n] << (7 - s - 4 * h)) & 0x80808080u;
        const uint32_t hb = h ? hbyte<1>(nb, b4l, sgw) : hbyte<HZC>(nb, b4h, sgw);
        const uint32_t b0 = prmt(Lw[h][s], hb, 0x5140), b1 = prmt(Lw[h][s], hb, 0x7362);
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint32_t* xa = &xv[n][2 * i][0].x;       // token 16 i + g: words 2s, 2s + 1 of its run
          const uint32_t* xb = &xv[n][2 * i + 1][0].x;   // token 16 i + g + 8
          const uint32_t a[4] = {xa[2 * s], xb[2 * s], xa[2 * s + 1], xb[2 * s + 1]};
          mma16816(acc[h][i], a, b0, b1);
        }
      }
    }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++)
    r4[warp * NI + i * 32 + lane] = make_float4(acc[0][i][0] + acc[1][i][0], acc[0][i][1] + acc[1][i][1],
                                                acc[0][i][2] + acc[1][i][2], acc[0][i][3] + acc[1][i][3]);
  auto store = [&](int idx, float4 v) {
    const int ln = idx & 31, i = idx >> 5;
    const int tok = 16 * i + (ln >> 2), row = strip * 8 + 2 * (ln & 3);
    if (tok < m) *(float2*)(out + (size_t)tok * N + row) = make_float2(v.x, v.y);
    if (tok + 8 < m) *(float2*)(out + (size_t)(tok + 8) * N + row) = make_float2(v.z, v.w);
  };
  auto wait = [&]() { if constexpr (SPIN) mbar_spin_cl(rbar_s, 0); else mbar_wait_cl(rbar_s, 0); };
  if constexpr (REPI && CLU) {
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    float4* recv = r4 + WK * NI;
    for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
      float4 v = r4[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
      push4((uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN), rbar_s, idx / OWN, v);
    }
    if (rank < P) {
      for (int t = threadIdx.x; t < OWN; t += WK * 32) {
        wait();
        float4 v = recv[t];
#pragma unroll
        for (int q = 1; q < S; q++) add4(v, recv[q * OWN + t]);
        store(rank * OWN + t, v);
      }
    }
    return;
  }
  if constexpr (CLU) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
    if constexpr (CLU) {
      const int o = idx / OWN;
      if (rank != o) {
        const int sidx = rank < o ? rank : rank - 1;
        push4((uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN), rbar_s, o, v);
        continue;
      }
      wait();
#pragma unroll
      for (int q = 0; q < S - 1; q++) add4(v, r4[WK * NI + q * OWN + idx % OWN]);
    }
    store(idx, v);
  }
}
}  // namespace rq

// ---------------------------------------------------------------------------------------------------------------------
// host launchers. Instantiation lists (override with -D...):
#ifndef RQ_F32_LIST
#define RQ_F32_LIST X(32, 1) X(16, 2)
#endif
#ifndef RQ_Z1_LIST
#define RQ_Z1_LIST X(16, 1)
#endif
#ifndef RQ_ZC_LIST   // (MT, S, WK, P, OPT, WR, MINB)
#define RQ_ZC_LIST X(1, 16, 8, 4, 4224, 1, 3) X(1, 8, 16, 4, 128, 1, 2) X(1, 16, 8, 4, 128, 1, 3) X(2, 16, 8, 4, 136, 1, 3) \
  X(2, 16, 8, 4, 2176, 1, 3) X(4, 16, 8, 8, 2432, 1, 3)
#endif

// w: pack_f32(W, NW, RPC); x: BF16 [m <= 2, 8192]; out: FP32 [m, 256]
void rq_f32_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t RPC) {
  const int m = x.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
#define X(nw, rpc)                                                                                                   \
  if (NW == nw && RPC == rpc) {                                                                                     \
    if (m == 1) rq::f32k<nw, rpc, 1><<<256 / rpc, nw * 32, 0, st>>>((const float4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>()); \
    else rq::f32k<nw, rpc, 2><<<256 / rpc, nw * 32, 0, st>>>((const float4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>()); \
    return;                                                                                                         \
  }
  TORCH_CHECK(m <= 2, "rq_f32: m <= 2");
  RQ_F32_LIST
#undef X
  TORCH_CHECK(false, "rq_f32: no instantiation NW=", NW, " RPC=", RPC);
}

// w: pack_z1(hi, lo, NW); base_hi / base_lo: exponent >> 1 window bases; HZC: hi zero code as well
void rq_z1_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t HZC, int64_t base_hi, int64_t base_lo) {
  TORCH_CHECK(x.size(0) == 1, "rq_z1: m == 1");
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4h = (uint32_t)base_hi * 0x01010101u, b4l = (uint32_t)base_lo * 0x01010101u;
#define X(nw, hzc)                                                                                                   \
  if (NW == nw && HZC == hzc) {                                                                                     \
    rq::z1k<nw, hzc><<<256, nw * 32, 0, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), b4h, b4l); \
    return;                                                                                                         \
  }
  RQ_Z1_LIST
#undef X
  TORCH_CHECK(false, "rq_z1: no instantiation NW=", NW, " HZC=", HZC);
}

// w: pack_z13(hi, lo, CS, WK, WR, lo_zero_code) units; grid 16 / WR x CS CTAs in clusters of CS
void rq_zc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t OPT,
               int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4h = (uint32_t)base_hi * 0x01010101u, b4l = (uint32_t)base_lo * 0x01010101u;
#define X(mt, cs, wk, pp, opt, wr, minb)                                                                             \
  if (MT == mt && CS == cs && WK == wk && P == pp && OPT == opt && WR == wr && MINB == minb) {                       \
    auto kf = rq::zck<mt, cs, wk, pp, opt, wr, minb>;                                                               \
    constexpr int NI = wr * mt * 32;                                                                                  \
    const int smem = (wk * NI + (cs - (((opt) & 8) ? 0 : 1)) * (NI / pp)) * 16;                                      \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                        \
                 cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }        \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 / wr * cs)); lc.blockDim = dim3(wr * wk * 32); lc.dynamicSmemBytes = smem;      \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = ((opt) & 32768) ? 0 : 1;                                                            \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K, b4h, b4l);                                                                  \
    if (e != cudaSuccess) { cudaGetLastError(); TORCH_CHECK(false, "rq_zc launch: ", cudaGetErrorString(e)); }      \
    return;                                                                                                          \
  }
  RQ_ZC_LIST
#undef X
  TORCH_CHECK(false, "rq_zc: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P, " OPT=", OPT, " WR=", WR, " MINB=", MINB);
}

#ifndef RQ_ZS_LIST   // (MT, MH, S, WK, P, OPT, MINB)
#define RQ_ZS_LIST
#endif
// w: pack_zs(hi, lo, CS, WK) units; grid 32 x CS CTAs in clusters of CS
void rq_zs_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t MH, int64_t CS, int64_t WK, int64_t P,
               int64_t OPT, int64_t MINB, int64_t base_hi, int64_t base_lo) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m <= 8 * MH, "rq_zs: m > 8 MH");
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4h = (uint32_t)base_hi * 0x01010101u, b4l = (uint32_t)base_lo * 0x01010101u;
#define X(mt, mh, cs, wk, pp, opt, minb)                                                                             \
  if (MT == mt && MH == mh && CS == cs && WK == wk && P == pp && OPT == opt && MINB == minb) {                       \
    auto kf = rq::zsk<mt, mh, cs, wk, pp, opt, minb>;                                                               \
    constexpr int NI = mt * 32;                                                                                      \
    const int smem = (wk * NI + (cs - (((opt) & 8) ? 0 : 1)) * (NI / pp)) * 16;                                      \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                        \
                 cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }        \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(32 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem;                \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = cs > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K, b4h, b4l);                                                                  \
    if (e != cudaSuccess) { cudaGetLastError(); TORCH_CHECK(false, "rq_zs launch: ", cudaGetErrorString(e)); }      \
    return;                                                                                                          \
  }
  RQ_ZS_LIST
#undef X
  TORCH_CHECK(false, "rq_zs: no instantiation MT=", MT, " MH=", MH, " CS=", CS, " WK=", WK, " P=", P, " OPT=", OPT, " MINB=", MINB);
}

// {registers per thread, local (spill) bytes, max active clusters (zc / zs) or CTAs per SM (f32 / z1)[, CTAs per SM]}
std::vector<int64_t> rq_info(int64_t kind, int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f, int64_t g) {
  cudaFuncAttributes fa;
  if (kind == 0) {   // f32: a = NW, b = RPC
#define X(nw, rpc)                                                                                                   \
    if (a == nw && b == rpc) {                                                                                      \
      auto kf = rq::f32k<nw, rpc, 1>; cudaFuncGetAttributes(&fa, kf); int nb = 0;                                    \
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kf, nw * 32, 0);                                            \
      return {fa.numRegs, (int64_t)fa.localSizeBytes, nb};                                                           \
    }
    RQ_F32_LIST
#undef X
  } else if (kind == 1) {   // z1: a = NW, b = HZC
#define X(nw, hzc)                                                                                                   \
    if (a == nw && b == hzc) {                                                                                      \
      auto kf = rq::z1k<nw, hzc>; cudaFuncGetAttributes(&fa, kf); int nb = 0;                                       \
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kf, nw * 32, 0);                                            \
      return {fa.numRegs, (int64_t)fa.localSizeBytes, nb};                                                           \
    }
    RQ_Z1_LIST
#undef X
  } else if (kind == 2) {   // zc: a..g = MT, CS, WK, P, OPT, WR, MINB
#define X(mt, cs, wk, pp, opt, wr, minb)                                                                             \
    if (a == mt && b == cs && c == wk && d == pp && e == opt && f == wr && g == minb) {                              \
      auto kf = rq::zck<mt, cs, wk, pp, opt, wr, minb>; cudaFuncGetAttributes(&fa, kf);                              \
      constexpr int NI = wr * mt * 32;                                                                                \
      const int smem = (wk * NI + (cs - (((opt) & 8) ? 0 : 1)) * (NI / pp)) * 16;                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                                   \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                   \
      cudaLaunchConfig_t lc = {};                                                                                    \
      lc.gridDim = dim3((unsigned)(16 / wr * cs)); lc.blockDim = dim3(wr * wk * 32); lc.dynamicSmemBytes = smem;    \
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                     \
      at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                          \
      lc.attrs = at; lc.numAttrs = 1;                                                                                \
      int n = 0; cudaError_t er = cudaOccupancyMaxActiveClusters(&n, (void*)kf, &lc);                               \
      int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kf, wr * wk * 32, smem);                       \
      return {fa.numRegs, (int64_t)fa.localSizeBytes, er == cudaSuccess ? n : -(int)er, nb};                         \
    }
    RQ_ZC_LIST
#undef X
  } else if (kind == 3) {   // zs: a..g = MT, MH, CS, WK, P, OPT, MINB
#define X(mt, mh, cs, wk, pp, opt, minb)                                                                             \
    if (a == mt && b == mh && c == cs && d == wk && e == pp && f == opt && g == minb) {                              \
      auto kf = rq::zsk<mt, mh, cs, wk, pp, opt, minb>; cudaFuncGetAttributes(&fa, kf);                              \
      constexpr int NI = mt * 32;                                                                                     \
      const int smem = (wk * NI + (cs - (((opt) & 8) ? 0 : 1)) * (NI / pp)) * 16;                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                                   \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                   \
      cudaLaunchConfig_t lc = {};                                                                                    \
      lc.gridDim = dim3((unsigned)(32 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem;              \
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                     \
      at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                          \
      lc.attrs = at; lc.numAttrs = 1;                                                                                \
      int n = 0; cudaError_t er = cudaOccupancyMaxActiveClusters(&n, (void*)kf, &lc);                               \
      int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kf, wk * 32, smem);                            \
      return {fa.numRegs, (int64_t)fa.localSizeBytes, er == cudaSuccess ? n : -(int)er, nb};                         \
    }
    RQ_ZS_LIST
#undef X
  }
  return {-1, -1, -1};
}

// Stream probe kernels: what a small memory-bound kernel costs on this GPU, piece by piece.
// sp_k<U, MODE>: every warp issues U 16-byte loads per lane at t = 0 (512 B per warp-load, warp-loads of consecutive
// warps adjacent), xors them, and one lane writes one word. MODE bits add the pieces our kernels have:
//   1 records first: each warp loads a 4 B record word first and the data addresses depend on it
//   2 CTA reduction: every warp writes a float to shared memory, bar.sync, warp 0 sums and writes
//   4 cluster barrier at the end (barrier.cluster arrive + wait); launched as clusters of CL
//   8 DSMEM push: after the CTA reduction, rank != 0 st.async 16 B into rank 0's buffer (mbarrier complete_tx), rank 0
//     waits for CL - 1 pushes (launched as clusters of CL)
//   16 bulk: instead of LDG, thread 0 issues U * NW bulk copies of 512 B into shared memory (one mbarrier), all wait
//   32 big shared memory: the launch asks for 160 KB of dynamic shared memory (unused) and the max-shared carveout, so
//      the SM must reconfigure L1 / shared memory after a kernel with a small carve-out
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

namespace sp {
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

template <int U, int MODE, int NW>
__global__ void __launch_bounds__(NW * 32) kern(const uint4* __restrict__ w, const uint32_t* __restrict__ rec,
                                                 uint32_t* __restrict__ out, int nwarps_total, int CL) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gw = blockIdx.x * NW + warp;
  __shared__ float red[NW];
  __shared__ __align__(16) float recv[16 * 4];
  __shared__ __align__(8) uint64_t bar;
  extern __shared__ __align__(128) unsigned char dsm[];
  uint32_t x = 0;
  if constexpr (MODE & 8) {
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&bar)));
      if (blockIdx.x % CL == 0)
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&bar)), "r"((CL - 1) * 16) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if constexpr (MODE & 16) {
    // bulk copies: thread 0 issues every chunk of this CTA at t = 0 into dynamic shared memory
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&bar)));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      const uint32_t bytes = U * NW * 512;
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&bar)), "r"(bytes) : "memory");
      const unsigned char* src = (const unsigned char*)w + (size_t)blockIdx.x * bytes;
      for (int c = 0; c < U * NW; c++)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 512, [%2];"
                     :: "r"(s2u(dsm) + c * 512), "l"(src + c * 512), "r"(s2u(&bar)) : "memory");
    }
    __syncthreads();
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(s2u(&bar)) : "memory");
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint4 v = *(const uint4*)(dsm + (u * NW + warp) * 512 + lane * 16);
      x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  } else {
    size_t off = 0;
    if constexpr (MODE & 1) {
      uint32_t r;
      asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(rec + gw));
      off = r;   // 0 at run time; the data loads must wait for it
    }
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint4* p = w + off + ((size_t)u * nwarps_total + gw) * 32 + lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p));
    }
#pragma unroll
    for (int u = 0; u < U; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (int o = 16; o; o >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, o);
  if constexpr (MODE & 2) {
    if (lane == 0) red[warp] = __int_as_float(x & 0x3FFFFFFF);
    __syncthreads();
    if (warp == 0) {
      float s = lane < NW ? red[lane] : 0.f;
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      x = __float_as_int(s);
    }
  }
  if constexpr (MODE & 8) {
    if (blockIdx.x % CL != 0) {
      if (threadIdx.x == 0) {
        uint32_t dst, rb;
        const int rank = blockIdx.x % CL;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(dst) : "r"(s2u(&recv[4 * (rank - 1)])));
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(s2u(&bar)));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(__int_as_float(x)), "f"(1.f), "f"(2.f), "f"(3.f), "r"(rb) : "memory");
      }
    } else {
      if (threadIdx.x == 0) {
        asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(s2u(&bar)) : "memory");
        for (int r = 0; r < CL - 1; r++) x ^= __float_as_int(recv[4 * r]);
      }
    }
  }
  if constexpr (MODE & 4) {
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  if (lane == 0) out[gw] = x;
}
}  // namespace sp

#ifndef SP_LIST
#define SP_LIST(X) X(4, 0, 8)
#endif

void sp_run(torch::Tensor w, torch::Tensor rec, torch::Tensor out, int64_t U, int64_t MODE, int64_t NW, int64_t ctas, int64_t CL) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int nw = (int)(ctas * NW);
#define SPX(u, mode, nwp)                                                                                        \
  if (U == u && MODE == mode && NW == nwp) {                                                                    \
    auto kf = sp::kern<u, mode, nwp>;                                                                           \
    const int dyn = (mode & 16) ? u * nwp * 512 : ((mode & 32) ? 160 * 1024 : 0);                               \
    static bool init = false;                                                                                   \
    if (!init) {                                                                                                \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn > 48 * 1024 ? dyn : 48 * 1024); \
      if (mode & 32) cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100);             \
      init = true;                                                                                              \
    }                                                                                                           \
    cudaLaunchConfig_t cfg = {};                                                                                \
    cfg.gridDim = dim3(ctas); cfg.blockDim = dim3(nwp * 32); cfg.dynamicSmemBytes = dyn; cfg.stream = st;       \
    cudaLaunchAttribute at[1];                                                                                  \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CL;                                \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                     \
    cfg.attrs = at; cfg.numAttrs = CL > 1 ? 1 : 0;                                                              \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, (const uint4*)w.data_ptr(), (const uint32_t*)rec.data_ptr(),  \
                                       (uint32_t*)out.data_ptr(), nw, (int)CL);                                 \
    TORCH_CHECK(e == cudaSuccess, "sp launch: ", cudaGetErrorString(e));                                        \
    return;                                                                                                     \
  }
  SP_LIST(SPX)
  TORCH_CHECK(false, "sp: no instantiation U=", U, " MODE=", MODE, " NW=", NW);
}

// Ring probes: continuous streaming of a CTA's contiguous region (as our GEMV kernels do), nothing else.
// rp_tma<S, R>: one producer thread streams NCH chunks of S bytes through an R-slot shared-memory ring (bulk copies,
// full / empty mbarriers); NC consumer warps wait for each chunk, read one word per lane and release it.
// rp_ldg<D, NW>: every warp streams its share of the CTA's region (its own contiguous span) with D 16-byte loads per lane
// in flight (a register ring, fully unrolled), xoring the data.
"""
CPP_SRC = r"""
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rq_f32_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t RPC);
void rq_z1_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t HZC, int64_t base_hi, int64_t base_lo);
void rq_zc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rq_zs_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t MH, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t MINB, int64_t base_hi, int64_t base_lo);
std::vector<int64_t> rq_info(int64_t kind, int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f, int64_t g);
void sp_run(torch::Tensor w, torch::Tensor rec, torch::Tensor out, int64_t U, int64_t MODE, int64_t NW, int64_t ctas, int64_t CL);
"""
CANDS = {1: [('rt14', ()), ('f32', (32, 1)), ('f32', (16, 2)), ('z1', (16, 1)), ('z1', (16, 3)), ('z1', (16, 2)), ('z1', (8, 2))], 8: [('rrt', (1, 16, 8, 1, 0)), ('zc', (1, 16, 8, 4, 4224, 1, 3)), ('zc', (1, 16, 8, 4, 128, 1, 3)), ('zc', (1, 16, 8, 4, 16512, 1, 3)), ('zc', (1, 16, 8, 4, 20608, 1, 3)), ('zc', (1, 8, 16, 4, 128, 1, 2)), ('zc', (1, 8, 16, 4, 16512, 1, 2)), ('zc', (1, 16, 8, 4, 640, 1, 3)), ('zc', (1, 16, 8, 4, 1664, 1, 3)), ('zc', (1, 16, 8, 4, 33408, 1, 3)), ('zc', (1, 16, 8, 4, 34432, 1, 3))], 16: [('rrt', (2, 16, 8, 4, 9)), ('zc', (2, 16, 8, 4, 136, 1, 3)), ('zc', (2, 16, 8, 4, 16520, 1, 3)), ('zc', (2, 16, 8, 4, 16512, 1, 3)), ('zc', (2, 16, 8, 4, 2176, 1, 3))], 32: [('rtc2', (32, 16, 4, 64)), ('rrz', (4, 16, 8, 8, 425, 1)), ('zc', (4, 16, 8, 8, 2432, 1, 3)), ('zc', (4, 16, 8, 8, 16768, 1, 3))]}
SP = [('6.8M', 416, 8, 4, 0, 1), ('8.4M', 512, 8, 4, 0, 1)]

# ---- host packing (scratch/agent_router2/rq_host.py) ----
# agent_router2: host-side packing for src/rq.cu (pure torch; no compilation). The probe inlines this file.
import torch


def perm_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's 16 A registers) for the perm layout (as sub_v82)."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e


# ---------------------------------------------------------------------------------------------------------------------
# f32k: W FP32 [256, 8192] -> [256 / RPC][RPC][U][NW][32][4] (lane (w, l) covers k = (32 w + l) KL + 4 u + e)
def pack_f32(w, NW, RPC):
    KL = 8192 // (32 * NW)
    U = KL // 4
    return w.contiguous().view(256 // RPC, RPC, NW, 32, U, 4).permute(0, 1, 4, 2, 3, 5).contiguous()


# ---------------------------------------------------------------------------------------------------------------------
# 13-bit fields of a BF16 matrix: low byte, nibble (exponent >> 1 minus base; zero_code: nibble 0 = exact +-0), sign
def _fields(t, zero_code):
    u = t.contiguous().view(torch.int16).int() & 0xFFFF
    E = (u >> 8) & 0x7F
    nz = (u & 0x7FFF) != 0
    if not zero_code and not bool(nz.all()):
        raise ValueError("13-bit: exact zero in a matrix without the zero code")
    En = E[nz]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError(f"13-bit: exponent range [{int(En.min())}, {int(En.max())}] wider than the window")
    nib = torch.where(nz, E - base, torch.zeros_like(E))
    return u & 0xFF, nib, (u >> 15) & 1, base


def pack_z1(hi, lo, NW, hzc=False):
    """z1k layout: per row [L hi planes][L lo planes][nibble planes][sign words] (see src/rq.cu). Returns (uint8 [256,
    26624] on hi's device, base_hi, base_lo)."""
    KL = 8192 // (32 * NW)
    assert KL in (16, 32)
    NL, NLN = KL // 16, NW * 32
    Lh, Nh, Sh, bh = _fields(hi, hzc)
    Ll, Nl, Sl, bl = _fields(lo, True)

    def lpl(L):   # [256, 8192] -> [256, NL, NLN, 16] bytes
        return L.view(256, NLN, NL, 16).permute(0, 2, 1, 3)

    def nbytes(N):   # -> [256, NLN, KL / 2] bytes: word r byte b = nib(8r + b) | nib(8r + 4 + b) << 4
        N = N.view(256, NLN, KL // 8, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(256, NLN, KL // 2)

    def sword(S, off):   # bit 8b + q + off = sign of weight 4q + b of the lane's run
        S = S.view(256, NLN, KL // 4, 4).long()
        q = torch.arange(KL // 4, device=S.device).view(1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(2, 3))   # [256, NLN] int64

    parts = [lpl(Lh).reshape(256, -1), lpl(Ll).reshape(256, -1)]
    if NL == 1:
        parts.append(torch.cat([nbytes(Nh), nbytes(Nl)], dim=2).reshape(256, -1))
        sw = sword(Sh, 0) | sword(Sl, 4)
        sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=2).reshape(256, -1)
    else:
        parts += [nbytes(Nh).reshape(256, -1), nbytes(Nl).reshape(256, -1)]
        sh, sl = sword(Sh, 0), sword(Sl, 0)
        sbytes = torch.stack([(s_ >> (8 * i)) & 0xFF for s_ in (sh, sl) for i in range(4)], dim=2).view(256, NLN, 2, 4)
        sbytes = sbytes.reshape(256, -1)
    blk = torch.cat([p_.to(torch.int32) for p_ in parts] + [sbytes.to(torch.int32)], dim=1).to(torch.uint8)
    assert blk.shape[1] == 26624, blk.shape
    return blk.contiguous(), bh, bl


def unpack_z1(blk, NW, bh, bl, hzc=False):
    """Emulates z1k's decode (same bit operations) -> (hi u16 bits, lo u16 bits) [256, 8192] int32, for the lossless check."""
    KL = 8192 // (32 * NW)
    NL, NLN, PL = KL // 16, NW * 32, NW * 32 * 16
    b = blk.to(torch.int64)
    outs = []
    for h in range(2):
        L = b[:, h * NL * PL:(h + 1) * NL * PL].view(256, NL, NLN, 16).permute(0, 2, 1, 3).reshape(256, NLN, KL)
        if NL == 1:
            nbp = b[:, 2 * PL:3 * PL].view(256, NLN, 16)[:, :, 8 * h:8 * h + 8]
            sw = b[:, 3 * PL:].view(256, NLN, 4)
            sw = sw[..., 0] | (sw[..., 1] << 8) | (sw[..., 2] << 16) | (sw[..., 3] << 24)
            off = 4 * h
        else:
            nbp = b[:, (4 + h) * PL:(5 + h) * PL].view(256, NLN, 16)
            sw = b[:, 6 * PL:].view(256, NLN, 2, 4)[:, :, h]
            sw = sw[..., 0] | (sw[..., 1] << 8) | (sw[..., 2] << 16) | (sw[..., 3] << 24)
            off = 0
        j = torch.arange(KL, device=b.device)
        q, bb = j // 4, j % 4
        r, s = q // 2, q % 2
        nib = (nbp[:, :, 4 * r + bb] >> (4 * s)) & 0xF               # [256, NLN, KL]
        sg = (sw.unsqueeze(-1) >> (8 * bb + q + off)) & 1
        base = bh if h == 0 else bl
        zc = (h == 1) or hzc
        hb = torch.where((nib == 0) & torch.tensor(zc, device=b.device), torch.zeros_like(nib), nib + base) | (sg << 7)
        outs.append(((hb << 8) | L).reshape(256, 8192).int())
    return outs


def pack_zs(hi, lo, CS, WK, hzc=False):
    """zsk units: CTA (strip of 8 rows, rank) -> warp wk -> its KU k-blocks kb = (rank WK + wk) KU + j; per k-block a
    1536 B unit [L hi | L lo | nibbles] (32 lanes x 16 B each; lane 4g + c = row g, k in [64 kb + 16 c, + 16)), then the
    warp's [32 lanes][KU] sign words. Returns (uint8 [32 CS WK, KU 1664], base_hi, base_lo)."""
    KU = 128 // CS // WK
    Lh, Nh, Sh, bh = _fields(hi, hzc)
    Ll, Nl, Sl, bl = _fields(lo, True)

    def lanes(t):   # [256, 8192] -> [32 strips, 128 kb, 32 lanes, 16]
        return t.view(32, 8, 128, 4, 16).permute(0, 2, 1, 3, 4).reshape(32, 128, 32, 16)

    def nbytes(N):   # [32, 128, 32, 16] -> [.., 8] bytes: word r byte b = nib(8r + b) | nib(8r + 4 + b) << 4
        N = N.view(32, 128, 32, 2, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(32, 128, 32, 8)

    def sword(S, off):
        S = S.view(32, 128, 32, 4, 4).long()
        q = torch.arange(4, device=S.device).view(1, 1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(3, 4))   # [32, 128, 32]
    Lh, Ll, Nh, Nl, Sh, Sl = lanes(Lh), lanes(Ll), lanes(Nh), lanes(Nl), lanes(Sh), lanes(Sl)
    unit = torch.stack([Lh, Ll, torch.cat([nbytes(Nh), nbytes(Nl)], dim=3)], dim=2)          # [32, 128, 3, 32, 16]
    sw = sword(Sh, 0) | sword(Sl, 4)                                                         # [32, 128, 32]
    unit = unit.view(32, CS, WK, KU, 1536).to(torch.int32)
    sw = sw.view(32, CS, WK, KU, 32).permute(0, 1, 2, 4, 3)                                  # [.., lane, KU]
    sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(32, CS, WK, KU * 128)
    blk = torch.cat([unit.reshape(32, CS, WK, KU * 1536), sbytes.to(torch.int32)], dim=3).to(torch.uint8)
    return blk.reshape(32 * CS * WK, KU * 1664).contiguous(), bh, bl


# ---------------------------------------------------------------------------------------------------------------------
# zck / rrz units (copy of sub_v82 pack_z13): [16 / WR, CS, WK, WR] x [NU * 1664]
def _z13_lanes(t):
    N, K = t.shape
    rr = torch.arange(N).repeat_interleave(K)
    cc = torch.arange(K).repeat(N)
    ln, el = perm_lane_elem(rr, cc)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int32)
    u[rr // 16, cc // 64, ln, el] = t.contiguous().view(torch.int16).cpu().flatten().int() & 0xFFFF
    return u


def _z13_planes(u, zero_code):
    E = (u >> 8) & 0x7F
    nzm = (u & 0x7FFF) != 0
    if not zero_code and not bool(nzm.all()):
        raise ValueError("z13: exact zero outside a zero-coded matrix")
    En = E[nzm]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError("z13: exponent range wider than the window")
    L = (u & 0xFF).to(torch.uint8)
    S = ((u >> 15) & 1).long()
    nib = torch.where(nzm, E - base, torch.zeros_like(E)).long()
    li = (8 * torch.arange(4).view(4, 1) + torch.arange(4).view(1, 4)).flatten()
    Nb = (nib[..., li] | (nib[..., li + 4] << 4)).to(torch.uint8)
    ii = torch.arange(8).view(8, 1)
    bb = torch.arange(4).view(1, 4)
    G = (S[..., (4 * ii + bb).flatten()] << (8 * bb + ii).flatten()).sum(-1)
    G = torch.where(G >= 2 ** 31, G - 2 ** 32, G).to(torch.int32)
    return L, Nb, G, base


_Z13 = {}


def pack_z13(hi, lo, CS, WK, WR=1, lo_zero_code=True):
    key = (hi.data_ptr(), lo.data_ptr(), lo_zero_code)
    if key not in _Z13:
        _Z13[key] = [_z13_planes(_z13_lanes(hi), False), _z13_planes(_z13_lanes(lo), lo_zero_code)]
    parts = _Z13[key]
    KU = 128 // CS // WK
    NU = 2 * KU
    L = torch.stack([p[0] for p in parts], dim=2)
    Nb = torch.stack([p[1] for p in parts], dim=2)
    G = torch.stack([p[2] for p in parts], dim=2)
    L = L.view(16, CS, WK, KU, 2, 32, 2, 16).permute(0, 1, 2, 3, 4, 6, 5, 7)
    Nb = Nb.view(16, CS, WK, KU, 2, 1, 32, 16)
    units = torch.cat([L, Nb], dim=5).reshape(16 * CS * WK, NU * 1536)
    sg = G.view(16, CS, WK, KU, 2, 32).permute(0, 1, 2, 5, 3, 4).reshape(16 * CS * WK, 32 * NU).contiguous()
    blk = torch.cat([units, sg.view(torch.uint8)], dim=1)
    blk = blk.view(16 // WR, WR, CS, WK, NU * 1664).permute(0, 2, 3, 1, 4).reshape(16 * CS * WK, NU * 1664).contiguous()
    return blk.to(hi.device), parts[0][3], parts[1][3]


# ---------------------------------------------------------------------------------------------------------------------
# reference kernels' packing (for side-by-side timing): rrt plane-major BF16 units, rtc2 packed tiles
def bf16_units(wb):
    N, K = wb.shape
    rr_ = torch.arange(N).repeat_interleave(K)
    cc_ = torch.arange(K).repeat(N)
    ln_, el_ = perm_lane_elem(rr_, cc_)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int16)
    u[rr_ // 16, cc_ // 64, ln_, el_] = wb.contiguous().view(torch.int16).cpu().flatten()
    return u.view(torch.uint8).view(N // 16, K // 64, 2048)


def rrt_units(hi, lo, CS, WK):
    KU = 128 // CS // WK
    b = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048)
    return b.view(16, CS, WK, 2 * KU, 32, 4, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(16 * CS * WK, 2 * KU, 2048).contiguous().to(hi.device)


def rtc2_pack(hi, lo):
    return torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64)

# ---- probe ----
_OUT = []
atexit.register(lambda: print("\n".join(["[RQ-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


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


def _inputs(m, seed, outliers, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, 8192), generator=g, device=dev)
    if outliers:
        idx = torch.randperm(8192, generator=g, device=dev)[:81]
        x[:, idx] *= 30
    pr = torch.rand((m,), generator=g, device=dev) < 0.125
    if m >= 8:
        pr[torch.randint(m, (1,), generator=g, device=dev)] = True
    cols = torch.randint(8192, (m,), generator=g, device=dev)
    sg = torch.randint(2, (m,), generator=g, device=dev) * 2 - 1
    pw = torch.randint(3, 8, (m,), generator=g, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (sg * 2.0 ** pw).float()[:, None])
    return torch.where(pr[:, None], spike, x).to(torch.bfloat16)


def _check(fn, m, w, hi, lo, fp32, dev):
    """FP64 rel L2 < 2e-5 (normal and outlier inputs), every row < 1e-4, probe rows < 1e-3, and all-one-hot inputs
    bitwise equal to fp32 2^p (hi + lo) (or 2^p w for an FP32 kernel)."""
    worst = 0.0
    for sd in (7, 11):
        for outl in (False, True):
            x = _inputs(m, sd, outl, dev)
            out = torch.full((m, 256), float("nan"), device=dev)
            fn(x, out)
            torch.cuda.synchronize()
            ref = x.double() @ w.double().t()
            err = float((out.double() - ref).norm() / ref.norm())
            rows = (out.double() - ref).norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
            worst = max(worst, err)
            if not (err < 2e-5 and float(rows.max()) < 1e-4):
                return False, f"err {err:.2e} row {float(rows.max()):.2e}"
    g = torch.Generator(device=dev).manual_seed(9)
    cols = torch.randint(8192, (m,), generator=g, device=dev)
    vals = ((torch.randint(2, (m,), generator=g, device=dev) * 2 - 1) * 2.0 ** torch.randint(3, 8, (m,), generator=g, device=dev)).float()
    xo = torch.zeros((m, 8192), device=dev)
    xo[torch.arange(m, device=dev), cols] = vals
    out = torch.full((m, 256), float("nan"), device=dev)
    fn(xo.to(torch.bfloat16), out)
    torch.cuda.synchronize()
    exp = vals[:, None] * (w if fp32 else (hi.float() + lo.float()))[:, cols].t()
    if not bool(torch.equal(out, exp)):
        return False, f"one-hot not exact ({int((out != exp).sum())} mismatches)"
    return True, f"err {worst:.1e}"


def _probe(dev, w, hi, lo, t_start):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("rq_probe_v2", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["rt14_run", "rrt_run", "rrz_run", "rtc2_run", "rq_f32_run", "rq_z1_run", "rq_zc_run", "rq_zs_run", "rq_info", "sp_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    _p(f"[RQ] {torch.cuda.get_device_name(dev)} compiled {time.time() - t0:.0f}s")
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def tg(gs, reps=41):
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
    # stream floors (in-run calibration)
    Wsp = torch.zeros(64 << 20, dtype=torch.uint8, device=dev)
    rec = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    osp = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    gsp = [_graph(lambda c=c: ext.sp_run(Wsp, rec, osp, c[3], c[4], c[2], c[1], c[5])) for c in SP]
    res = [tg(gsp + [gfix]) for _ in range(5)]
    tf = statistics.median(r[-1] for r in res)
    for i, c in enumerate(SP):
        _p(f"[RQ] SP {c[0]} ctas={c[1]} NW={c[2]} U={c[3]} mode={c[4]} CL={c[5]} t={statistics.median(r[i] - r[-1] for r in res):.2f}")
    _p(f"[RQ] gfix {tf:.2f}")
    del gsp
    # cluster co-residency on this GPU
    for kind, c in [kc for m_ in CANDS for kc in CANDS[m_]]:
        if kind in ("zc", "zs"):
            inf = list(ext.rq_info(2 if kind == "zc" else 3, *c))
            _p(f"[RQ] info {kind}{c}: regs {inf[0]} spill {inf[1]} maxclusters {inf[2]} ctas/SM {inf[3]} (needs {16 // c[5] if kind == 'zc' else 32})")
        elif kind in ("f32", "z1"):
            inf = list(ext.rq_info(0 if kind == "f32" else 1, c[0], c[1], 0, 0, 0, 0, 0))
            _p(f"[RQ] info {kind}{c}: regs {inf[0]} spill {inf[1]} ctas/SM {inf[2]}")
    pk = {}

    def P(key, fn):
        if key not in pk:
            pk[key] = fn()
        return pk[key]

    def runner(kind, c, m):
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        if kind == "rt14":
            return lambda x, out: ext.rt14_run(w, x, out)
        if kind == "f32":
            return lambda x, out: ext.rq_f32_run(P(("f32", c), lambda: pack_f32(w, c[0], c[1])), x, out, c[0], c[1])
        if kind == "z1":
            def f(x, out):
                blk, bh, bl = P(("z1", c[0], c[1] & 1), lambda: pack_z1(hi, lo, c[0], bool(c[1] & 1)))
                ext.rq_z1_run(blk, x, out, c[0], c[1], bh, bl)
            return f
        if kind == "rrt":
            return lambda x, out: ext.rrt_run(P(("rrt", c[1], c[2]), lambda: rrt_units(hi, lo, c[1], c[2])), x, out, c[0], c[1], c[2], c[3] | (c[4] << 8))
        if kind == "rrz":
            def f(x, out):
                u, bh, bl = P(("z13", c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                ext.rrz_run(u, x, out, c[0], c[1], c[2], c[3] | (c[4] << 8), bh, bl, c[5])
            return f
        if kind == "rtc2":
            return lambda x, out: ext.rtc2_run(P("rtc2", lambda: rtc2_pack(hi, lo)), x, out, c[0], c[1], c[2], c[3])
        if kind == "zc":
            def f(x, out):
                u, bh, bl = P(("z13", c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                ext.rq_zc_run(u, x, out, *c, bh, bl)
            return f
        if kind == "zs":
            def f(x, out):
                u, bh, bl = P(("zs", c[2], c[3]), lambda: pack_zs(hi, lo, c[2], c[3]))
                ext.rq_zs_run(u, x, out, *c, bh, bl)
            return f
        raise ValueError(kind)

    abl = lambda kind, c: kind == "zc" and (c[4] & 1536) != 0   # ablations: wrong outputs by design, timed only
    for m in (1, 8, 16, 32):
        if time.time() - t_start > 230:
            _p(f"[RQ] m={m} skipped (time)")
            continue
        named, keep = [], []
        for kind, c in CANDS[m]:
            nm = f"{kind}{c}"
            try:
                fn = runner(kind, c, m)
                if abl(kind, c):
                    xx = _inputs(m, 3, False, dev); oo = torch.empty((m, 256), device=dev); fn(xx, oo); torch.cuda.synchronize()
                    ok, msg = True, "ablation"
                else:
                    ok, msg = _check(fn, m, w, hi, lo, kind in ("rt14", "f32"), dev)
            except Exception as e:
                ok, msg = False, str(e)[:120]
            if not ok:
                _p(f"[RQ] m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep += [x, out]
            named.append((nm + (" ABL" if abl(kind, c) else ""), _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs) for _ in range(9)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm))
        _p(f"[RQ] == m={m} (gfix {tf:.2f}; t = graph - gfix, median of 9 rounds x 41 [min..max])")
        for t, a, b, nm in sorted(rows):
            _p(f"[RQ] m={m} {t:5.2f} [{a:5.2f}..{b:5.2f}] {nm}")
        del named, gs
    _p(f"[RQ] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    dev = weights["qkv_gate"].device
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(dev, r, hi, lo, t_start)
    except Exception as e:
        _p(f"[RQ] probe failed: {str(e)[:300]}")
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
