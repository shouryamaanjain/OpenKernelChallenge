# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v12).

Weights are stored at 12 bits per BF16 value, losslessly: the low byte verbatim (exponent LSB + 7 mantissa
bits) and a 4-bit code for the high byte (sign + exponent >> 1), which covers 8 consecutive values of
exponent >> 1 per sign (16 octaves). Values outside that window (about 1 in 7000) are escapes: the kernel
patches their true high byte into the decoded mma fragment from a per-warp record list, so every product
uses the exact BF16 weight. The router's FP32 weights run as a BF16 hi + lo pair (each compressed the same
way) with FP32 accumulation, interleaved as extra k-blocks of one GEMV.

m <= 8: sk14 skinny kernel and rt14 FP32 router (see the CUDA source). Larger m: cuBLAS for now.
"""

import os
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


CUDA_SRC = r"""
// Skinny kernel (m <= 8) on 12-bit losslessly compressed BF16 weights.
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

namespace sk14 {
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
template <int U, int MAXSEG, bool ROUTER, int CL, bool SEGB, int ABL = 0>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
     const uint32_t* __restrict__ esc, int m, int spc, int kbs, int K, int N, uint32_t base4, uint32_t base4b,
     long long* dbg) {
  // Requirements (checked on the host): units per CTA = nb * 16 * U; SEGB: KB == 16 and spc == U (one batch, unit u of
  // a warp is in segment u); otherwise 16 * U divides KB, so a batch never straddles two strips.
  __shared__ __align__(16) float slots[NW][MAXSEG][SEGF];
  __shared__ __align__(16) float sums[8][MAXSEG * 16];
  __shared__ float recv[CL > 1 ? CL : 1][8][16];
  __shared__ __align__(8) uint64_t cbar;
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int beg = CL > 1 ? (c / CL) * KB + (c % CL) * (KB / CL) : (c * spc) << kbs;
  const int cntu = CL > 1 ? KB / CL : spc << kbs;
  const uint32_t* er = esc + ((size_t)c * NW + warp) * 64;
  const uint32_t rec0 = ldg_u32(er + lane), rec1 = ldg_u32(er + 32 + lane);  // record word0 / word1 (low byte)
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
      if (ABL & 2) { xb[u][0] = make_uint4(kb, 0, 0, 0); xb[u][1] = make_uint4(0, kb, 0, 0); }
      else { xb[u][0] = ldg_x(xp); xb[u][1] = ldg_x(xp + 8); }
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
        if (ABL & 4) { a[4 * s] = lg[s]; a[4 * s + 1] = lg8[s]; a[4 * s + 2] = cw[s]; a[4 * s + 3] = lg[s] ^ cw[s]; continue; }
        const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
        const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
        a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
      const uint32_t xw[8] = {xb[u][0].x, xb[u][0].y, xb[u][0].z, xb[u][0].w, xb[u][1].x, xb[u][1].y, xb[u][1].z, xb[u][1].w};
      float* ac = acc[SEGB ? u : 0];
#pragma unroll
      for (int s = 0; s < 4; s++) mma16816(ac, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
      if (j == 0 && u == 0) TSTAMP(2)
    }
    // escapes in this batch: exact corrections acc += w*x - v*x (two mma with one nonzero A element)
    if (!(ABL & 1)) {
      while ((rnext & 0xFFu) < (uint32_t)(U * (j + 1))) {
        const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx);
        const int uu = (int)(r0 & 0xFFu) - U * j;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
        const uint32_t hb = (r0 >> 18) & 0xFFu;
        uint32_t bb4 = base4;
        if (ROUTER) bb4 = ((kb0 + NW * (U * j + uu)) & 1) ? base4b : base4;
        const uint32_t wv = (hb << 8) | (lbv & 0xFFu);
        const uint32_t nv = ((((hb & 0x80u) | (bb4 & 0x7Fu)) << 8) | (lbv & 0xFFu)) ^ 0x8000u;
        uint32_t b0 = 0, b1 = 0;
#pragma unroll
        for (int u2 = 0; u2 < U; u2++) {
          const uint32_t xw2[8] = {xb[u2][0].x, xb[u2][0].y, xb[u2][0].z, xb[u2][0].w, xb[u2][1].x, xb[u2][1].y, xb[u2][1].z, xb[u2][1].w};
#pragma unroll
          for (int s2 = 0; s2 < 4; s2++)
            if (u2 == uu && s2 == sq) { b0 = xw2[2 * s2]; b1 = xw2[2 * s2 + 1]; }
        }
        uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 4; q2++)
            if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
        }
        float tmp[4] = {0.f, 0.f, 0.f, 0.f};
        mma16816(tmp, aw[0], aw[1], aw[2], aw[3], b0, b1);
        mma16816(tmp, av[0], av[1], av[2], av[3], b0, b1);
#pragma unroll
        for (int u2 = 0; u2 < (SEGB ? U : 1); u2++)
          if (!SEGB || u2 == uu) { acc[u2][0] += tmp[0]; acc[u2][1] += tmp[1]; acc[u2][2] += tmp[2]; acc[u2][3] += tmp[3]; }
        eidx++;
        rnext = __shfl_sync(0xffffffffu, rec0, eidx & 31);
        if (eidx >= 32) rnext = 0xFFFFFFFFu;
      }
    }
  }
  TSTAMP(3)
  if (ABL & 8) {
    if (warp == 0) ((float*)slots)[lane] = acc[0][0] + acc[0][1] + acc[0][2] + acc[0][3];
    __syncthreads();
    if (threadIdx.x < 8) ((__nv_bfloat16*)out)[strip0 * 16 + threadIdx.x] = __float2bfloat16(((float*)slots)[threadIdx.x]);
    return;
  }
  const int nseg = CL > 1 ? 1 : spc;
#pragma unroll
  for (int u = 0; u < (SEGB ? U : 1); u++) {
    float* sl = myslot + (SEGB ? u : cur) * SEGF;
    sl[o0] = acc[u][0]; sl[o1] = acc[u][1]; sl[o0 + 8] = acc[u][2]; sl[o1 + 8] = acc[u][3];
  }
  __syncthreads();
  TSTAMP(4)
  // thread handles 4 consecutive rows (seg, t, r0..r0+3): 16 LDS.128 over the warp slots, then writes them out
  const int mo4 = m * 4, nout4 = nseg * mo4;
  for (int ob = threadIdx.x; ob < nout4; ob += 512) {
    const int sg = ob / mo4, rem = ob - sg * mo4, t = rem >> 2, r0 = (rem & 3) * 4;
    float4 v = *(const float4*)&slots[0][sg][t * RS + r0];
#pragma unroll
    for (int ww = 1; ww < NW; ww++) {
      const float4 v2 = *(const float4*)&slots[ww][sg][t * RS + r0];
      v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w;
    }
    if (CL > 1) {
      *(float4*)&sums[t][r0] = v;
    } else if (ROUTER) {
      *(float4*)((float*)out + (size_t)t * N + (strip0 + sg) * 16 + r0) = v;
    } else {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + (strip0 + sg) * 16 + r0) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
    }
  }
  TSTAMP(5)
  if (CL > 1) {
    const int part = c % CL, mo = m * 16;
    __syncthreads();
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
}  // namespace sk14

void sk14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t router, int64_t clus, torch::Tensor dbg, int64_t abl) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
  const int sp = (int)spc;
#define SK14A(u, ms, ro, cl, sb, ab)                                                                                    \
  if (U == u && maxseg == ms && router == ro && clus == cl && segb == sb && abl == ab) {                                                  \
    auto kf = sk14::kern<u, ms, ro, cl, sb, ab>;                                                                       \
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
#define SK14(u, ms, ro, cl, sb) SK14A(u, ms, ro, cl, sb, 0)
#ifdef SK_ABL
  SK14A(4, 1, false, 0, 0, 1) SK14A(4, 1, false, 0, 0, 2) SK14A(4, 1, false, 0, 0, 4) SK14A(4, 1, false, 0, 0, 8) SK14A(4, 1, false, 0, 0, 15) SK14A(4, 1, false, 0, 0, 16) SK14A(4, 1, false, 0, 0, 24)
  SK14A(4, 2, false, 0, 0, 1) SK14A(4, 2, false, 0, 0, 2) SK14A(4, 2, false, 0, 0, 4) SK14A(4, 2, false, 0, 0, 8) SK14A(4, 2, false, 0, 0, 15) SK14A(4, 2, false, 0, 0, 16) SK14A(4, 2, false, 0, 0, 24)
#endif
  SK14(4, 1, false, 0, 0) SK14(4, 2, false, 0, 0) SK14(2, 2, false, 0, 0) SK14(4, 4, false, 0, 1) SK14(2, 2, false, 0, 1)
  SK14(4, 1, true, 4, 0) SK14(4, 1, true, 8, 0) SK14(4, 1, true, 2, 0) SK14(2, 1, true, 4, 0) SK14(2, 1, true, 8, 0)
  SK14(2, 1, false, 0, 0) SK14(2, 1, false, 2, 0) SK14(4, 1, false, 2, 0)
  TORCH_CHECK(false, "sk14: no instantiation for U=", U, " maxseg=", maxseg, " router=", router, " cluster=", clus);
}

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
      uint32_t rrecv, rbar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rrecv) : "r"((uint32_t)__cvta_generic_to_shared(&recv[threadIdx.x])), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rrecv), "f"(v) : "memory");
      asm volatile("bar.sync 1, %0;" :: "r"(((4 * M + 31) / 32) * 32) : "memory");
      if (threadIdx.x == 0) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0));
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rbar) : "memory");
      }
    } else {
      asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }"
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

// Skinny kernel (m <= 8), cp.async ring version. Same data layout and partition as sk14 (whole strips per CTA,
// warp w handles units w, w+16, ... of its CTA). Each warp keeps R units in flight: every lane cp.async's its own
// 48 B of the 12-bit unit and its own 32 B of x into slot n % R of the warp's ring, so memory traffic never waits
// for decode/mma. Escapes: exact correction mma per escape (+w*x, -v*x) right after the unit's mma.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sk15 {
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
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
constexpr int SLOT = 1536 + 1024;   // per warp: unit planes (3 x 512 B) + x fragments (32 lanes x 32 B)

// dynamic smem: [NW][R][SLOT] ring, then slots[NW][MAXSEG][SEGF] floats
template <int R, int MAXSEG, bool ROUTER, int ABL = 0>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
     const uint32_t* __restrict__ esc, int m, int spc, int kbs, int K, int N, uint32_t base4, uint32_t base4b) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int beg = (c * spc) << kbs;
  const int cntu = spc << kbs;
  const int nu = cntu / NW;                         // units of this warp
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xrow = x + (size_t)(g < m ? g : m - 1) * K + cc * 16;
  const uint8_t* wl = w + (size_t)(beg + warp) * 1536 + lane * 16;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * (R * SLOT);
  float* slots = (float*)(smem + NW * R * SLOT);
  float* myslot = slots + warp * (MAXSEG * SEGF);
  const uint32_t recs = (uint32_t)__cvta_generic_to_shared(smem) + NW * R * SLOT + NW * MAXSEG * SEGF * 4 + warp * 512;
  auto issue = [&](int n) {
    const uint32_t sb = ring + (n % R) * SLOT;
    const uint8_t* p = wl + (size_t)(NW * n) * 1536;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
    const int kb = (warp + NW * n) & (KB - 1);
    const __nv_bfloat16* xp = xrow + (ROUTER ? (kb >> 1) : kb) * 64;
    if (!(ABL & 2) && g < m) { cp16(sb + 1536 + lane * 32, xp); cp16(sb + 1536 + lane * 32 + 16, xp + 8); }
  };
  const int xl = ((g < m ? g : m - 1) * 4 + cc) * 32;   // x fragment of this lane's token, copied by lane (min(g, m-1), cc)
  if (!(ABL & 1)) cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  int cur = 0;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  for (int n = 0; n < nu; n++) {
    cp_wait<R - 1>();
    __syncwarp();
    if (!(ABL & 1) && n == 0) {
      rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    const uint32_t sb = ring + (n % R) * SLOT;
    const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
    const uint4 x0 = lds128(sb + 1536 + xl), x1 = lds128(sb + 1536 + xl + 16);
    const int kb = (warp + NW * n) & (KB - 1);
    if (!(ABL & 4) && MAXSEG > 1) {
      const int seg = (warp + NW * n) >> kbs;
      if (seg != cur) {
        float* sl = myslot + cur * SEGF;
        sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        cur = seg;
      }
    }
    uint32_t b4 = base4;
    if (ROUTER) b4 = (kb & 1) ? base4b : base4;
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
      const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
      a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float* ac = acc;
#pragma unroll
    for (int s = 0; s < 4; s++) mma16816(ac, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
    // escapes of this unit: exact correction (+w*x - v*x)
    while (!(ABL & 1) && (rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
      const uint32_t hb = (r0 >> 18) & 0xFFu;
      const uint32_t wv = (hb << 8) | lbv;
      const uint32_t nv = ((((hb & 0x80u) | (b4 & 0x7Fu)) << 8) | lbv) ^ 0x8000u;
      uint32_t b0 = 0, b1 = 0;
#pragma unroll
      for (int s2 = 0; s2 < 4; s2++)
        if (s2 == sq) { b0 = xw[2 * s2]; b1 = xw[2 * s2 + 1]; }
      uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++)
          if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
      }
      if (!(ABL & 16)) {
        mma16816(ac, aw[0], aw[1], aw[2], aw[3], b0, b1);
        mma16816(ac, av[0], av[1], av[2], av[3], b0, b1);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  }
  const int nseg = spc;
  if (ABL & 8) {
    if (lane == 0) ((float*)out)[c * 16 + warp] = acc[0] + acc[1] + acc[2] + acc[3];
    return;
  }
  {
    float* sl = myslot + cur * SEGF;
    sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
  }
  __syncthreads();
  const int strip0 = beg >> kbs;
  const int mo4 = m * 4, nout4 = nseg * mo4;
  for (int ob = threadIdx.x; ob < nout4; ob += 512) {
    const int sg = ob / mo4, rem = ob - sg * mo4, t = rem >> 2, r0 = (rem & 3) * 4;
    float4 v = *(const float4*)&slots[(0 * MAXSEG + sg) * SEGF + t * RS + r0];
#pragma unroll
    for (int ww = 1; ww < NW; ww++) {
      const float4 v2 = *(const float4*)&slots[(ww * MAXSEG + sg) * SEGF + t * RS + r0];
      v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w;
    }
    if (ROUTER) {
      *(float4*)((float*)out + (size_t)t * N + (strip0 + sg) * 16 + r0) = v;
    } else {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + (strip0 + sg) * 16 + r0) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
    }
  }
}
}  // namespace sk15

void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK15A(r, ms, ro, ab)                                                                                       \
  if (R == r && maxseg == ms && router == ro && abl == ab) {                                                               \
    auto kf = sk15::kern<r, ms, ro, ab>;                                                                          \
    const int smem = sk15::NW * r * sk15::SLOT + sk15::NW * ms * sk15::SEGF * 4 + sk15::NW * 512;                             \
    static bool init = false;                                                                                 \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }  \
    kf<<<(int)G, 512, smem, st>>>(wp, xp, out.data_ptr(), ep, m, (int)spc, kbs, K, N, b4, b4b);              \
    return;                                                                                                   \
  }
#define SK15(r, ms, ro) SK15A(r, ms, ro, 0)
#ifdef SK_ABL
  SK15A(3, 2, false, 1) SK15A(3, 2, false, 2) SK15A(3, 2, false, 4) SK15A(3, 2, false, 8) SK15A(3, 2, false, 15) SK15A(3, 2, false, 3) SK15A(3, 2, false, 16) SK15A(3, 2, false, 18)
#endif
  SK15(3, 1, false) SK15(4, 1, false) SK15(5, 1, false) SK15(6, 1, false)
  SK15(3, 2, false) SK15(4, 2, false) SK15(5, 2, false) SK15(6, 2, false)
  SK15(3, 4, false) SK15(4, 4, false) SK15(5, 4, false)
  TORCH_CHECK(false, "sk15: no instantiation for R=", R, " maxseg=", maxseg, " router=", router);
}

"""

CPP_SRC = """
void sk14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t router, int64_t clus, torch::Tensor dbg, int64_t abl);
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ext = load_inline("muse_proj_v15", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["sk14_run", "rt14_run", "sk15_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DSK_ABL"] if os.environ.get("SK_ABL") else []), verbose=False)
    return _ext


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
    elb = lb[rows, cols].long()
    # verify: decoded main values, with escapes patched, equal the input
    dec = decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=units, base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)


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


def skinny_plan(T, KB, G, split, units_of_esc, lane, elem, hb, cl=0, lb=None):
    """Per-(CTA, warp) escape records [G, 16, 2, 32] uint32: word0 = seq | lane << 8 | elem << 13 | hb << 18,
    word1 = low byte; sorted by seq."""
    begs = torch.tensor(cta_begins(T, KB, G, split, cl), dtype=torch.int64)
    u, lane, elem, hb, lb = units_of_esc.cpu(), lane.cpu(), elem.cpu(), hb.cpu(), lb.cpu()
    c = torch.searchsorted(begs, u, right=True) - 1
    i = u - begs[c]
    wv = i % NWARP
    n = i // NWARP
    assert int(n.max()) < 255 if n.numel() else True
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    key = (c * NWARP + wv) * 4096 + n
    order = torch.argsort(key)
    rec, grp, lbs = rec[order], (c * NWARP + wv)[order], lb[order]
    counts = torch.bincount(grp, minlength=G * NWARP)
    assert int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NWARP + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[grp]
    tab = torch.full((G * NWARP, 2, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[grp, 0, pos] = rec
    tab[grp, 1, pos] = lbs
    tab = torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32)
    return tab


LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler"]
# layer -> (split, maxseg, U, G, cluster); G = 0: all SMs. Cluster mode: G = strips * cluster.
SKCFG = {"qkv_gate": (0, 2, 4, 72, 0), "o": (0, 4, 4, 128, 0), "pooler": (0, 2, 4, 128, 0), "unpooler": (0, 1, 4, 64, 0),
         "router": (0, 1, 4, 64, 4)}
SKV = int(os.environ.get("SKV", "15"))
SK15ABL = int(os.environ.get("SK15ABL", "0"))
SK15R = {"qkv_gate": 4, "o": 4, "pooler": 4, "unpooler": 4}
for _k in list(SK15R):
    if os.environ.get("R15_" + _k):
        SK15R[_k] = int(os.environ["R15_" + _k])
for _k in list(SKCFG):
    _e = os.environ.get("SK_" + _k)
    if _e:
        SKCFG[_k] = tuple(int(v) for v in _e.split(","))


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    st = {"G": G, "sk": {}}
    st["ws"] = torch.zeros(512 * 8 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    st["dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    for name in LAYER_NAMES:
        w = weights[name]
        comp = compress_bf16(w)
        S, KB = comp["S"], comp["KB"]
        if name == "unpooler":
            S = 64  # m <= 8: the first 1024 rows
        split, maxseg, U, Gl, cl = SKCFG[name]
        Gl = Gl or G
        T = S * KB
        keep = comp["rows"] < S * 16
        rows, cols, hb = comp["rows"][keep], comp["cols"][keep], comp["hb"][keep]
        lane, elem = perm_lane_elem(rows, cols)
        uidx = (rows // 16) * KB + cols // 64
        esc = skinny_plan(T, KB, Gl, split, uidx, lane, elem, hb, cl, comp["lb"][keep]).to(dev)
        assert (S % Gl == 0) and S // Gl <= maxseg, (name, S, Gl)
        e15 = torch.zeros((Gl * 16, 32, 4), dtype=torch.int32, device=dev)
        e15[:, :, 0] = esc.view(Gl * 16, 2, 32)[:, 0, :]
        e15[:, :, 1] = esc.view(Gl * 16, 2, 32)[:, 1, :]
        st["sk"][name] = dict(units=comp["units"], esc=esc, esc15=e15.contiguous(), T=T, KB=KB, base=comp["base"], baseb=comp["base"],
                              spc=S // Gl, maxseg=maxseg, U=U, router=0, G=Gl, cl=cl)
        st[name] = w.contiguous()
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    ch, cl = compress_bf16(hi), compress_bf16(lo)
    S, KB = ch["S"], ch["KB"]
    units = torch.stack([ch["units"], cl["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    rows = torch.cat([ch["rows"], cl["rows"]])
    cols = torch.cat([ch["cols"], cl["cols"]])
    hb = torch.cat([ch["hb"], cl["hb"]])
    lbr = torch.cat([ch["lb"], cl["lb"]])
    part = torch.cat([torch.zeros_like(ch["rows"]), torch.ones_like(cl["rows"])])
    lane, elem = perm_lane_elem(rows, cols)
    uidx = (rows // 16) * (2 * KB) + (cols // 64) * 2 + part
    split, maxseg, U, Gl, clu = SKCFG["router"]
    Gl = Gl or G
    esc = skinny_plan(S * 2 * KB, 2 * KB, Gl, split, uidx, lane, elem, hb, clu, lbr).to(dev)
    st["sk"]["router"] = dict(units=units, esc=esc, T=S * 2 * KB, KB=2 * KB, base=ch["base"], baseb=cl["base"],
                              spc=1, maxseg=maxseg, U=U, router=1, G=Gl, cl=clu)
    st["router"] = r
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    _get_ext()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    if m <= 8 and layer == "router" and os.environ.get("RT14", "1") == "1":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rt14_run(st["router"], x, out)
        return out
    if m <= 8 and SKV == 15:
        p = st["sk"][layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().sk15_run(p["units"], x, out, p["esc15"], p["KB"], p["spc"], p["base"], p["baseb"],
                            p["G"], SK15R.get(layer, 4), p["maxseg"], 0, SK15ABL)
        return out
    if m <= 8:
        p = st["sk"][layer]
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _get_ext().sk14_run(p["units"], x, out, p["esc"], p["KB"], p["spc"], p["base"], p["baseb"],
                            p["G"], p["U"], p["maxseg"], p["router"], p["cl"], st["dbg"], 0)
        return out
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
