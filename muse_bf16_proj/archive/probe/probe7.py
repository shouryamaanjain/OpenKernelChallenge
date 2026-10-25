# okc: problem=muse_bf16_proj
"""Probe run 7 (check only): H200 per-SM streaming bandwidth, cluster occupancy, and sk13 partitions
for every layer at m = 1 and 8. kernel_fn is the plain cuBLAS computation (correct, unoptimized)."""

import os
import statistics
import time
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


SK_SRC = r"""// Skinny kernel (m <= 8) on 12-bit losslessly compressed BF16 weights.
// A unit is 16 rows x 64 k (1536 B: low bytes of rows 0-7, rows 8-15, then 4-bit codes; "perm" k order: lane
// (g, c) holds k 16c..16c+15 of rows g and g+8). One CTA (16 warps) per SM. Warp w of a CTA handles units
// w, w+16, w+32, ... of the CTA's contiguous unit range, U at a time: it issues the batch's x and weight loads,
// then decodes each unit into mma.sync A fragments (x is the B operand, read straight from global memory).
// Escapes (values outside the 16-octave window of the 4-bit code) get their true high byte patched into the
// decoded registers from per-warp records, so the products use the exact weights.
// WHOLE mode: CTA c owns strips [c*spc, (c+1)*spc). Per-warp partial sums go to shared-memory slots and are
// summed once at the end. CLUSTER mode (router): a cluster of CL CTAs splits one strip's k-blocks; ranks push
// their sums into rank 0's shared memory (DSMEM) and rank 0 writes the strip.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sk13 {
__device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int NW = 16, RS = 20, SEGF = 8 * RS;

// KB = k-blocks per strip (power of two, 1 << kbs). spc: strips per CTA (WHOLE). ROUTER: k-block kb holds hi (even)
// or lo (odd) of x k-block kb >> 1, each with its own exponent base.
template <int U, int MAXSEG, bool ROUTER, int CL, bool SEGB>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
     const uint32_t* __restrict__ esc, int m, int spc, int kbs, int K, int N, uint32_t base4, uint32_t base4b,
     long long* dbg) {
  // Requirements (checked on the host): units per CTA = nb * 16 * U; SEGB: KB == 16 and spc == U (one batch, unit u of
  // a warp is in segment u); otherwise 16 * U divides KB, so a batch never straddles two strips.
  __shared__ float slots[NW][MAXSEG][SEGF];
  __shared__ __align__(16) float sums[8][MAXSEG * 16];
  __shared__ float recv[CL > 1 ? CL : 1][8][16];
  __shared__ __align__(8) uint64_t cbar;
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int beg = CL > 1 ? (c / CL) * KB + (c % CL) * (KB / CL) : (c * spc) << kbs;
  const int cntu = CL > 1 ? KB / CL : spc << kbs;
  const uint32_t* er = esc + ((size_t)c * NW + warp) * 64;
  const uint32_t rec0 = ldg_u32(er + lane), rec1 = ldg_u32(er + 32 + lane);
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xrow = x + (size_t)(g < m ? g : m - 1) * K + cc * 16;
  const uint8_t* wl = w + (size_t)(beg + warp) * 1536 + lane * 16;
  const int kb0 = (beg + warp) & (KB - 1);
  long long tsv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define TSTAMP(k) if (dbg) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tsv[k])); }
  TSTAMP(0)
  const int strip0 = beg >> kbs;
  float* myslot = &slots[warp][0][0];
  float acc[SEGB ? U : 1][4];
#pragma unroll
  for (int u = 0; u < (SEGB ? U : 1); u++) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
  int cur = 0;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  uint32_t rnext = 0xFFFFFFFFu;
  int eidx = 0;
  const int nb = cntu / (NW * U);
  for (int j = 0; j < nb; j++) {
    uint4 wb[U][3], xb[U][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int kb = (kb0 + NW * (U * j + u)) & (KB - 1);
      const __nv_bfloat16* xp = xrow + (ROUTER ? (kb >> 1) : kb) * 64;
      xb[u][0] = ldg_x(xp); xb[u][1] = ldg_x(xp + 8);
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint8_t* p = wl + (size_t)(NW * (U * j + u)) * 1536;
      wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
    }
    if (j == 0) {
      TSTAMP(1)
      if (CL > 1 && threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(CL - 1));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    if (!SEGB && MAXSEG > 1) {
      const int seg = (warp + NW * U * j) >> kbs;
      if (seg != cur) {
        float* sl = myslot + cur * SEGF;
        sl[o0] = acc[0][0]; sl[o1] = acc[0][1]; sl[o0 + 8] = acc[0][2]; sl[o1 + 8] = acc[0][3];
        acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
        cur = seg;
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      uint32_t b4 = base4;
      if (ROUTER) b4 = ((kb0 + NW * (U * j + u)) & 1) ? base4b : base4;
      uint32_t a[16];
      const uint32_t lg[4] = {wb[u][0].x, wb[u][0].y, wb[u][0].z, wb[u][0].w};
      const uint32_t lg8[4] = {wb[u][1].x, wb[u][1].y, wb[u][1].z, wb[u][1].w};
      const uint32_t cw[4] = {wb[u][2].x, wb[u][2].y, wb[u][2].z, wb[u][2].w};
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
        const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
        a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
      const uint32_t n = (uint32_t)(U * j + u);
      if ((rnext & 0xFFu) == n) {
        do {
          if (lane == (int)((rnext >> 8) & 31)) {
            const int e = (rnext >> 13) & 31;
            const uint32_t hb = rnext >> 18;
            const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
            const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
            for (int q = 0; q < 16; q++)
              if ((e >> 1) == q) a[q] = (a[q] & msk) | val;
          }
          eidx++;
          rnext = __shfl_sync(0xffffffffu, eidx < 32 ? rec0 : rec1, eidx & 31);
        } while ((rnext & 0xFFu) == n);
      }
      const uint32_t xw[8] = {xb[u][0].x, xb[u][0].y, xb[u][0].z, xb[u][0].w, xb[u][1].x, xb[u][1].y, xb[u][1].z, xb[u][1].w};
      float* ac = acc[SEGB ? u : 0];
#pragma unroll
      for (int s = 0; s < 4; s++) mma16816(ac, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
      if (j == 0 && u == 0) TSTAMP(2)
    }
  }
  TSTAMP(3)
  const int nseg = CL > 1 ? 1 : spc;
#pragma unroll
  for (int u = 0; u < (SEGB ? U : 1); u++) {
    float* sl = myslot + (SEGB ? u : cur) * SEGF;
    sl[o0] = acc[u][0]; sl[o1] = acc[u][1]; sl[o0 + 8] = acc[u][2]; sl[o1 + 8] = acc[u][3];
  }
  __syncthreads();
  TSTAMP(4)
  // each output (seg, t, r) is summed by a quad: lane q of the quad adds slots q, q+4, q+8, q+12
  const int mo = m * 16, nout = nseg * mo;
  const int q4 = threadIdx.x & 3;
  for (int ob = threadIdx.x >> 2; ob < nout; ob += 128) {
    const int sg = ob / mo, rem = ob - sg * mo, t = rem >> 4, r = rem & 15;
    float v = slots[q4][sg][t * RS + r] + slots[q4 + 4][sg][t * RS + r] + slots[q4 + 8][sg][t * RS + r] + slots[q4 + 12][sg][t * RS + r];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if (q4 == 0) sums[t][sg * 16 + r] = v;
  }
  TSTAMP(6)
  __syncthreads();
  TSTAMP(7)
  if (CL <= 1) {
    // vector stores: a token's outputs are nseg*16 contiguous columns starting at strip0*16
    const int cpt = nseg * 16 / (ROUTER ? 4 : 8);      // 16-B chunks per token
    for (int o = threadIdx.x; o < m * cpt; o += 512) {
      const int t = o / cpt, ch = o - t * cpt;
      if (ROUTER) {
        *(float4*)((float*)out + (size_t)t * N + strip0 * 16 + ch * 4) = *(const float4*)&sums[t][ch * 4];
      } else {
        const float* sv = &sums[t][ch * 8];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(sv[0], sv[1]), p1 = __floats2bfloat162_rn(sv[2], sv[3]);
        __nv_bfloat162 p2 = __floats2bfloat162_rn(sv[4], sv[5]), p3 = __floats2bfloat162_rn(sv[6], sv[7]);
        uint4 pk = make_uint4(*(uint32_t*)&p0, *(uint32_t*)&p1, *(uint32_t*)&p2, *(uint32_t*)&p3);
        *(uint4*)((__nv_bfloat16*)out + (size_t)t * N + strip0 * 16 + ch * 8) = pk;
      }
    }
  }
  TSTAMP(5)
  if (CL > 1) {
    const int part = c % CL;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp == 0) {
      if (part != 0) {
        const uint32_t lrecv = (uint32_t)__cvta_generic_to_shared(&recv[part][0][0]);
        uint32_t rrecv, rbar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rrecv) : "r"(lrecv), "r"(0));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0));
        for (int o = lane; o < mo; o += 32)
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rrecv + o * 4), "f"(sums[o >> 4][o & 15]) : "memory");
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rbar) : "memory");
      } else {
        asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0) : "memory");
        for (int o = lane; o < mo; o += 32) {
          const int t = o >> 4, r = o & 15;
          float v = sums[t][r];
#pragma unroll
          for (int q = 1; q < CL; q++) v += recv[q][t][r];
          if (ROUTER) ((float*)out)[(size_t)t * N + strip0 * 16 + r] = v;
          else ((__nv_bfloat16*)out)[(size_t)t * N + strip0 * 16 + r] = __float2bfloat16(v);
        }
      }
      TSTAMP(6)
    }
  }
  if (dbg && lane == 0) {
#pragma unroll
    for (int k = 0; k < 8; k++) dbg[((size_t)c * 16 + warp) * 8 + k] = tsv[k];
  }
}
}  // namespace sk13

void sk13_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t router, int64_t clus, torch::Tensor dbg) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
  const int sp = (int)spc;
#define SK13(u, ms, ro, cl, sb)                                                                                    \
  if (U == u && maxseg == ms && router == ro && clus == cl && segb == sb) {                                                  \
    auto kf = sk13::kern<u, ms, ro, cl, sb>;                                                                       \
    if (cl > 1) {                                                                                              \
      cudaLaunchConfig_t lc = {};                                                                              \
      lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0; lc.stream = st;        \
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                               \
      at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                    \
      lc.attrs = at; lc.numAttrs = 1;                                                                          \
      cudaLaunchKernelEx(&lc, kf, wp, xp, out.data_ptr(), ep, m, sp, kbs, K, N, b4, b4b, dp);                  \
    } else {                                                                                                   \
      kf<<<(int)G, 512, 0, st>>>(wp, xp, out.data_ptr(), ep, m, sp, kbs, K, N, b4, b4b, dp);                     \
    }                                                                                                          \
    return;                                                                                                    \
  }
  const int segb = (KB == 16) ? 1 : 0;
  SK13(4, 1, false, 0, 0) SK13(4, 2, false, 0, 0) SK13(2, 2, false, 0, 0) SK13(4, 4, false, 0, 1) SK13(2, 2, false, 0, 1)
  SK13(4, 1, true, 4, 0) SK13(4, 1, true, 8, 0) SK13(4, 1, true, 2, 0) SK13(2, 1, true, 4, 0) SK13(2, 1, true, 8, 0)
  SK13(2, 1, false, 0, 0) SK13(2, 1, false, 2, 0) SK13(4, 1, false, 2, 0)
  TORCH_CHECK(false, "sk13: no instantiation for U=", U, " maxseg=", maxseg, " router=", router, " cluster=", clus);
}
"""
BK_SRC = r"""// Build-up from the fast minimal kernel (F) toward production features, each behind a flag.
// FL bit 1: 8-token slots (all lanes write 4 values; final sum over (seg, tok, row) for tok < m)
// FL bit 2: zero slots at start (own slot, no barrier)
// FL bit 4: dynamic batches (smem atomic), strided units like F
// FL bit 8: escapes: warp 0 loads its CTA's escape records (lane-parallel) at start, x values after
//           the first batch, applies them into its slot at the end (smem atomics)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace b3 {
__device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
__device__ __forceinline__ float bf16bits(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ void mma_unit(float* acc, const uint4* w0, uint4 x0, uint4 x1, uint32_t base4) {
  const uint32_t lg[4] = {w0[0].x, w0[0].y, w0[0].z, w0[0].w}, lg8[4] = {w0[1].x, w0[1].y, w0[1].z, w0[1].w}, cw[4] = {w0[2].x, w0[2].y, w0[2].z, w0[2].w};
  const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t hg = (cw[s] & 0x07070707u) + base4 + ((cw[s] & 0x08080808u) << 4);
    const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + base4 + (cw[s] & 0x80808080u);
    uint32_t a[4] = {prmt(lg[s], hg, 0x5140), prmt(lg8[s], hg8, 0x5140), prmt(lg[s], hg, 0x7362), prmt(lg8[s], hg8, 0x7362)};
    mma16816(acc, a, xw[2 * s], xw[2 * s + 1]);
  }
}
constexpr int NW = 16, RS = 20, SEGF = 8 * RS, MAXSEG = 4;
template <int U, int FL>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* out,
                                              const uint2* __restrict__ esc, int emax, int m, int S, int KB, int kbs, int K, int N, uint32_t base4) {
  __shared__ float slots[NW][MAXSEG][SEGF];
  __shared__ int next_batch;
  const int G = gridDim.x, c = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int q = S / G, R = S % G;
  const int s0 = c * q + min(c, R), ns = q + (c < R);
  const int beg = s0 << kbs, cnt = ns << kbs;
  const int g = lane >> 2, cc = lane & 3;
  const int tok = g < m ? g : m - 1;
  const __nv_bfloat16* xrow = x + (size_t)tok * K + cc * 16;
  float* myslot = &slots[warp][0][0];
  float acc[4] = {0, 0, 0, 0};
  int cur = -1;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  auto flush = [&](int seg) {
    if (FL & 1) {
      if (cur >= 0) { float* sl = myslot + cur * SEGF; sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3]; }
      for (int z = cur + 1; z < seg; z++) { float* sl = myslot + z * SEGF; sl[o0] = 0.f; sl[o1] = 0.f; sl[o0 + 8] = 0.f; sl[o1 + 8] = 0.f; }
    } else {
      if (cur >= 0 && cc == 0) { myslot[cur * SEGF + g] = acc[0]; myslot[cur * SEGF + g + 8] = acc[2]; }
      for (int z = cur + 1; z < seg; z++) if (cc == 0) { myslot[z * SEGF + g] = 0.f; myslot[z * SEGF + g + 8] = 0.f; }
    }
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
    cur = seg;
  };
  // escapes (warp 0): records lane-parallel
  uint2 er = make_uint2(0xffffffffu, 0u);
  if ((FL & 8) && warp == 0 && lane < emax) er = esc[(size_t)c * emax + lane];
  float exv[8];
  bool exl = false;
  const int nbatch = (cnt + U * NW - 1) / (U * NW) * NW;  // strided batches like F
  int b = warp;
  if ((FL & 2)) { for (int i = lane; i < MAXSEG * SEGF; i += 32) myslot[i] = 0.f; }
  if ((FL & 4) && threadIdx.x == 0) next_batch = NW;
  if (FL & 4) __syncthreads();
  while (b < nbatch) {
    const int i0 = (b / NW) * NW * U + (b % NW);
    uint4 wb[U][3], xb[U][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = i0 + u * NW;
      if (i < cnt) {
        const uint8_t* p = w + (size_t)(beg + i) * 1536 + lane * 16;
        wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
        int kb = (beg + i) & (KB - 1);
        xb[u][0] = ldg_x(xrow + kb * 64); xb[u][1] = ldg_x(xrow + kb * 64 + 8);
      }
    }
    int nb;
    if (FL & 4) { if (lane == 0) nb = atomicAdd(&next_batch, 1); nb = __shfl_sync(0xffffffffu, nb, 0); }
    else nb = b + NW;
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = i0 + u * NW;
      if (i < cnt) {
        int seg = i >> kbs;
        if (seg != cur) flush(seg);
        mma_unit(acc, wb[u], xb[u][0], xb[u][1], base4);
      }
    }
    if ((FL & 8) && !exl) {
      const int col = int(er.x >> 16);
#pragma unroll
      for (int t = 0; t < 8; t++) exv[t] = (er.x != 0xffffffffu && t < m) ? __bfloat162float(x[(size_t)t * K + col]) : 0.f;
      exl = true;
    }
    b = nb;
  }
  int nseg = cnt >> kbs;
  flush(nseg);
  if (FL & 8) {
    if (!exl) {
      const int col = int(er.x >> 16);
#pragma unroll
      for (int t = 0; t < 8; t++) exv[t] = (er.x != 0xffffffffu && t < m) ? __bfloat162float(x[(size_t)t * K + col]) : 0.f;
    }
    if (er.x != 0xffffffffu) {
      const int row = int(er.x & 0xFF), sg = int((er.x >> 8) & 0xFF);
      const float wv = bf16bits(er.y & 0xFFFF), vv = bf16bits(er.y >> 16);
#pragma unroll
      for (int t = 0; t < 8; t++) if (t < m) atomicAdd(&myslot[sg * SEGF + t * RS + row], exv[t] * wv - exv[t] * vv);
    }
  }
  __syncthreads();
  const int nout = nseg * m * 16;
  for (int o = threadIdx.x; o < nout; o += 512) {
    int sg = o / (m * 16), rem = o - sg * m * 16, t = rem >> 4, r = rem & 15;
    float v = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) v += slots[ww][sg][((FL & 1) ? t * RS : 0) + r];
    out[(size_t)t * N + ((beg >> kbs) + sg) * 16 + r] = __float2bfloat16(v);
  }
}
}  // namespace b3
void build3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t emax, int64_t S, int64_t KB, int64_t base, int64_t U, int64_t fl) {
  auto st = at::cuda::getCurrentCUDAStream();
  int kbs = 31 - __builtin_clz((int)KB);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  const uint2* ep = (const uint2*)esc.data_ptr();
  uint32_t b4 = (uint32_t)base * 0x01010101u;
  int m = x.size(0), K = KB * 64, N = out.size(1);
#define B3(u, f) if (U == u && fl == f) { b3::kern<u, f><<<132, 512, 0, st>>>(wp, xp, op, ep, (int)emax, m, S, KB, kbs, K, N, b4); return; }
  B3(2, 0) B3(2, 1) B3(2, 3) B3(2, 7) B3(2, 15) B3(2, 9) B3(4, 0) B3(4, 1) B3(4, 9) B3(4, 15)
  TORCH_CHECK(false, "bad build3 config");
}
"""
BW_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldgq(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__global__ void __launch_bounds__(512, 1) bwk(const uint8_t* __restrict__ src, int per, uint32_t* out) {
  const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint8_t* base = src + (size_t)c * per * 1536 + lane * 16;
  uint32_t acc = 0;
  for (int i0 = w; i0 < per; i0 += 64) {
    uint4 v[4][3];
#pragma unroll
    for (int u = 0; u < 4; u++) { int i = i0 + u * 16; if (i < per) { const uint8_t* p = base + (size_t)i * 1536; v[u][0] = ldgq(p); v[u][1] = ldgq(p + 512); v[u][2] = ldgq(p + 1024); } }
#pragma unroll
    for (int u = 0; u < 4; u++) { int i = i0 + u * 16; if (i < per) acc ^= v[u][0].x ^ v[u][0].y ^ v[u][0].z ^ v[u][0].w ^ v[u][1].x ^ v[u][1].y ^ v[u][1].z ^ v[u][1].w ^ v[u][2].x ^ v[u][2].y ^ v[u][2].z ^ v[u][2].w; }
  }
  if (acc == 0x12345678u) out[0] = acc;
}
void bw_run(torch::Tensor src, int64_t n, int64_t per, torch::Tensor out) {
  bwk<<<(int)n, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)src.data_ptr(), (int)per, (uint32_t*)out.data_ptr());
}
// cluster occupancy for the sk13 router kernel shape (512 threads, static smem)
__global__ void __launch_bounds__(512, 1) dummyk(float* p) { __shared__ float s[11000]; s[threadIdx.x] = 1.f; __syncthreads(); if (p) p[threadIdx.x] = s[threadIdx.x ^ 1]; }
int64_t clusters(int64_t cl) {
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(132 * 4); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (cl > 8) cudaFuncSetAttribute(dummyk, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  int n = -1;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, dummyk, &lc);
  if (e != cudaSuccess) return -100 - (int)e;
  return n;
}
"""

# ----------------------------------------------------------------------------------------------
# Compression


def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S, KB, 1536] (perm layout), base, escapes (rows, cols, true high byte)."""
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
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
    lb5 = lb.view(S, 16, KB, 4, 16)
    c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    # verify: decoded main values, with escapes patched, equal the input
    dec = decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=units, base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)


def decode_units(units, base, N, K):
    S, KB = N // 16, K // 64
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    lbg, lbg8, cw = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    cg, cg8 = cw & 15, cw >> 4

    def hb(code):
        return ((code >> 3) << 7) | ((code & 7) + base)

    vg = (hb(cg) << 8) | lbg
    vg8 = (hb(cg8) << 8) | lbg8
    v = torch.stack([vg, vg8], dim=2)
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(N, K)
    return v.to(torch.int16).view(torch.bfloat16)


def perm_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 in the lane's 16 decoded registers) for the perm layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e


# ----------------------------------------------------------------------------------------------
# Skinny plans (m <= 8)

NWARP = 16


def cta_begins(T, KB, G, split, cl=0):
    if cl > 1:
        return [(c // cl) * KB + (c % cl) * (KB // cl) for c in range(G)] + [T]
    if split:
        return [(c * T) // G for c in range(G + 1)]
    S = T // KB
    q, R = divmod(S, G)
    b, s0 = [], 0
    for c in range(G):
        b.append(s0 * KB)
        s0 += q + (1 if c < R else 0)
    b.append(s0 * KB)
    return b


def skinny_plan(T, KB, G, split, units_of_esc, lane, elem, hb, cl=0):
    """Per-(CTA, warp) escape records [G, 16, 64] uint32: seq | lane << 8 | elem << 13 | hb << 18."""
    begs = torch.tensor(cta_begins(T, KB, G, split, cl), dtype=torch.int64)
    u, lane, elem, hb = units_of_esc.cpu(), lane.cpu(), elem.cpu(), hb.cpu()
    c = torch.searchsorted(begs, u, right=True) - 1
    i = u - begs[c]
    wv = i % NWARP
    n = i // NWARP
    assert int(n.max()) < 255 if n.numel() else True
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    key = (c * NWARP + wv) * 4096 + n
    order = torch.argsort(key)
    rec, grp = rec[order], (c * NWARP + wv)[order]
    counts = torch.bincount(grp, minlength=G * NWARP)
    assert int(counts.max()) <= 63, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NWARP + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[grp]
    tab = torch.full((G * NWARP, 64), 0xFFFFFFFF, dtype=torch.int64)
    tab[grp, pos] = rec
    tab = torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32)
    return tab




_FL = None


def _flush():
    global _FL
    if _FL is None:
        _FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    _FL.sum()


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


def _time(graphs, reps=30):
    ev = [[] for _ in graphs]
    for r in range(reps):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            _flush()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def prepare(weights: Weights):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    print("GPU", torch.cuda.get_device_name(dev), G, flush=True)
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
    esk = load_inline("probe7_sk", cpp_sources="void sk13_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc, int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t router, int64_t clus, torch::Tensor dbg);",
                      cuda_sources=SK_SRC, functions=["sk13_run"], extra_cuda_cflags=flags)
    ebk = load_inline("probe7_bk", cpp_sources="void build3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t emax, int64_t S, int64_t KB, int64_t base, int64_t U, int64_t fl);",
                      cuda_sources=BK_SRC, functions=["build3_run"], extra_cuda_cflags=flags)
    ebw = load_inline("probe7_bw", cpp_sources="void bw_run(torch::Tensor src, int64_t n, int64_t per, torch::Tensor out); int64_t clusters(int64_t cl);",
                      cuda_sources=BW_SRC, functions=["bw_run", "clusters"], extra_cuda_cflags=flags)
    print(f"compiled {time.time() - t0:.0f}s", flush=True)
    print("max active clusters (512 thr, 44 KB):", {cl: ebw.clusters(cl) for cl in (1, 2, 4, 8, 16)}, flush=True)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    src = torch.randint(0, 255, (132 * 512 * 1536,), dtype=torch.uint8, device=dev)
    cfgs = []
    for per in (32, 64, 128, 256):
        for n in (64, 96, 128, 132):
            cfgs.append((f"bw n{n} per{per} ({n * per * 1.536e-3:.1f}MB)", lambda n=n, per=per: ebw.bw_run(src, n, per, sink)))
    gs = [_graph(f) for _, f in cfgs] + [gfix]
    ts = _time(gs)
    fixed = ts[-1]
    print(f"fixed {fixed:.2f}", flush=True)
    for (nm, _), t in zip(cfgs, ts[:-1]):
        mb = float(nm.split("(")[1].split("MB")[0])
        print(f"{nm}: {t - fixed:.2f} us  {mb / (t - fixed):.2f} TB/s", flush=True)
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)
    for name in ["pooler", "qkv_gate", "o", "unpooler", "router"]:
        if name == "router":
            r = weights["router"]
            hi = r.to(torch.bfloat16)
            lo = (r - hi.float()).to(torch.bfloat16)
            ch, cl_ = compress_bf16(hi), compress_bf16(lo)
            S, KB = ch["S"], ch["KB"]
            units = torch.stack([ch["units"], cl_["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
            rows = torch.cat([ch["rows"], cl_["rows"]]); cols = torch.cat([ch["cols"], cl_["cols"]]); hb = torch.cat([ch["hb"], cl_["hb"]])
            part = torch.cat([torch.zeros_like(ch["rows"]), torch.ones_like(cl_["rows"])])
            lane, elem = perm_lane_elem(rows, cols)
            uidx = (rows // 16) * (2 * KB) + (cols // 64) * 2 + part
            K, N, KBr, base, baseb = 8192, 256, 2 * KB, ch["base"], cl_["base"]
            variants = [("cl4 U4", 64, 4, 4), ("cl8 U2", 128, 2, 8), ("cl2 U4", 32, 4, 2)]
            outs = lambda m: torch.empty((m, N), dtype=torch.float32, device=dev)
            run = lambda e, xin, o_, U, Gl, cl: esk.sk13_run(units, xin, o_, e, KBr, 1, base, baseb, Gl, U, 1, 1, cl, dbg)
            escs = {}
            for nm, Gl, U, cl in variants:
                escs[nm] = skinny_plan(S * KBr, KBr, Gl, 0, uidx, lane, elem, hb, cl).to(dev)
        else:
            comp = compress_bf16(weights[name])
            S, KB, K, N = comp["S"], comp["KB"], comp["K"], comp["N"]
            if name == "unpooler":
                S, N = 64, 1024
            keep = comp["rows"] < S * 16
            rows, cols, hb = comp["rows"][keep], comp["cols"][keep], comp["hb"][keep]
            lane, elem = perm_lane_elem(rows, cols)
            uidx = (rows // 16) * KB + cols // 64
            units, KBr, base, baseb = comp["units"], KB, comp["base"], comp["base"]
            variants = {"pooler": [("G128 U4", 128, 4, 0), ("G128 U2", 128, 2, 0)],
                        "qkv_gate": [("G72 U4", 72, 4, 0), ("G72 U2", 72, 2, 0)],
                        "o": [("G128 U4", 128, 4, 0)],
                        "unpooler": [("G64 U4", 64, 4, 0), ("cl2 U2", 128, 2, 2)]}[name]
            outs = lambda m: torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            run = lambda e, xin, o_, U, Gl, cl: esk.sk13_run(units, xin, o_, e, KBr, (S // Gl) if cl == 0 else 1, base, baseb, Gl, U, (S // Gl) if cl == 0 else 1, 0, cl, dbg)
            escs = {}
            for nm, Gl, U, cl in variants:
                escs[nm] = skinny_plan(S * KBr, KBr, Gl, 0, uidx, lane, elem, hb, cl).to(dev)
        for m in (1, 8):
            xin = torch.randn(m, K, device=dev).to(torch.bfloat16)
            o_ = outs(m)
            cfgs = []
            for nm, Gl, U, cl in variants:
                cfgs.append((nm, lambda e=escs[nm], U=U, Gl=Gl, cl=cl: run(e, xin, o_, U, Gl, cl)))
            if name == "pooler":
                pl = {"esc": torch.full((G, 8, 2), -1, dtype=torch.int32, device=dev), "emax": 1}
                cfgs.append(("F_u4_fl1", lambda: ebk.build3_run(units, xin, o_, pl["esc"], 1, S, KB, base, 4, 1)))
                cfgs.append(("F_u2_fl1", lambda: ebk.build3_run(units, xin, o_, pl["esc"], 1, S, KB, base, 2, 1)))
            if name == "router":
                wr = weights["router"]
                cfgs.append(("fp32 F.linear", lambda: torch.nn.functional.linear(xin.float(), wr)))
            else:
                wl = weights[name][:N]
                cfgs.append(("cublas", lambda: torch.mm(xin, wl.t())))
            # correctness of the sk13 variants vs fp64
            ref = (xin.double() @ (weights[name][:N].double().t() if name != "router" else weights["router"].double().t()))
            for nm, f in cfgs[:len(variants)]:
                f(); torch.cuda.synchronize()
                err = float((o_.double() - ref).norm() / ref.norm())
                if err > (2e-5 if name == "router" else 5e-3):
                    print(f"  !! {name} m={m} {nm} err {err:.2e}", flush=True)
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            print(f"m={m} {name:8s} | " + " | ".join(f"{n_} {t - ts[-1]:.2f}" for (n_, _), t in zip(cfgs, ts[:-1])), flush=True)
    print(f"probe done {time.time() - t0:.0f}s", flush=True)
    st2 = {name: w.contiguous() for name, w in weights.items()}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st2["router_hi_t"] = hi.t().contiguous()
    st2["router_lo_t"] = lo.t().contiguous()
    return st2


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
