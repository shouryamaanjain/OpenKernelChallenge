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

// Medium-m kernel (9 <= m <= 32) on 12-bit compressed BF16 weights (perm k layout, as the skinny kernels).
// CTA = 16 consumer warps + 1 producer warp. A CTA owns SPC strips (16 rows each) and a K range (all of K, or
// one half when CL = 2: a cluster pair splits K and reduces over distributed shared memory).
// Warp w handles strip w % SPC and k-blocks w / SPC, w / SPC + 16 / SPC, ... of the CTA's K range; its units stream
// through a per-warp cp.async ring (each lane copies its own 48 B). x tiles (MT tokens x 64 k, 128B swizzle) come
// through a CTA ring filled by TMA from the producer warp; slot kb is released by the SPC warps that use it.
// mma.sync m16n8k16: A = decoded weights, B = x fragments (lane (g, c) reads x[8i + g][16c .. 16c + 15]).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace mk {
#define DEV __device__ __forceinline__
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void mbar_wait_acq(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

constexpr int NCW = 16;                  // consumer warps
constexpr int XS = 16;                   // x ring slots

struct Params {
  const uint8_t* w;        // units [S][KB][1536]
  const uint32_t* esc;     // [G][16 warps][32 lanes][4]: word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte
  void* out;               // [m][N]
  int m, N, KB, KBc;       // KBc: k-blocks per CTA
  uint32_t base4, base4b;
};

// smem layout: x ring [XS][MT*128] (1024-aligned) | W rings [16][R][1536] | records [16][512] | red [16][16][MT+4] floats | bars
template <int MT, int SPC, int CL, int R>
struct Geo {
  static constexpr int XT = MT * 128;
  static constexpr int XB = XS * XT;
  static constexpr int WB = NCW * R * 1536;
  static constexpr int RB = NCW * 512;
  static constexpr int RED = NCW * 16 * (MT + 4) * 4;
  static constexpr int SUMS = SPC * 16 * MT * 4;
  static constexpr int SMEM = 1024 + XB + WB + RB + RED + SUMS + 2 * XS * 8 + 64;
};

template <int MT, int SPC, int CL, int R, bool F32OUT, bool RT>
__global__ void __launch_bounds__((NCW + 1) * 32, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p) {
  using GG = Geo<MT, SPC, CL, R>;
  extern __shared__ unsigned char smem_raw[];
  unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t xring = sbase, wring = sbase + GG::XB, recs = wring + GG::WB;
  float* red = (float*)(smem + GG::XB + GG::WB + GG::RB);
  float* sums = (float*)(smem + GG::XB + GG::WB + GG::RB + GG::RED);
  uint64_t* full = (uint64_t*)(smem + GG::XB + GG::WB + GG::RB + GG::RED + GG::SUMS);
  uint64_t* empty = full + XS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = blockIdx.x, grp = c / CL, kp = c % CL;
  const int KBc = p.KBc, kb0 = kp * KBc;
  constexpr int KSTEP = NCW / SPC;       // k-block stride of a warp
  if (threadIdx.x == 0) {
    for (int i = 0; i < XS; i++) { mbar_init((uint32_t)__cvta_generic_to_shared(&full[i]), 1); mbar_init((uint32_t)__cvta_generic_to_shared(&empty[i]), SPC); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == NCW) {
    // producer: x tiles for k-blocks 0 .. KBc-1 of this CTA
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
      const int nx = RT ? KBc / 2 : KBc, kx0 = RT ? kb0 / 2 : kb0;
      for (int kb = 0; kb < nx; kb++) {
        const int slot = kb % XS;
        if (kb >= XS) mbar_wait((uint32_t)__cvta_generic_to_shared(&empty[slot]), ((kb / XS) - 1) & 1);
        const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&full[slot]);
        mbar_expect_tx(bar, MT * 128);
        tma_2d(xring + slot * GG::XT, &xmap, (kx0 + kb) * 64, 0, bar);
      }
    }
  } else {
  const int s = warp % SPC, kq = warp / SPC;
  const int nu = KBc / KSTEP;            // units of this warp (router: pairs hi/lo of x k-blocks kq + KSTEP*j)
  const int g = lane >> 2, cc = lane & 3;
  const uint8_t* wl = p.w + ((size_t)(grp * SPC + s) * p.KB + kb0 + (RT ? 0 : kq)) * 1536 + lane * 16;
  const uint32_t ring = wring + warp * (R * 1536);
  const uint32_t myrec = recs + warp * 512;
  cp16(myrec + lane * 16, p.esc + (((size_t)c * NCW + warp) * 32 + lane) * 4);
  auto issue = [&](int n) {
    const uint32_t sb = ring + (n % R) * 1536;
    const uint8_t* q = RT ? (wl + (size_t)(2 * KSTEP * (n >> 1) + (n & 1) + 2 * kq) * 1536) : (wl + (size_t)(KSTEP * n) * 1536);
    cp16(sb + lane * 16, q); cp16(sb + 512 + lane * 16, q + 512); cp16(sb + 1024 + lane * 16, q + 1024);
  };
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  float acc[MT / 8][4];
#pragma unroll
  for (int i = 0; i < MT / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  // x fragment offsets inside a tile (128B swizzle): row 8i + g, 16-B chunks (2c)^g and (2c+1)^g
  const uint32_t xo0 = g * 128 + (((2 * cc) ^ g) << 4), xo1 = g * 128 + (((2 * cc + 1) ^ g) << 4);
  uint32_t xw[MT / 8][8];
  for (int n = 0; n < nu; n++) {
    const int kb = RT ? (kq + KSTEP * (n >> 1)) : (kq + KSTEP * n);   // x k-block (local)
    const int slot = kb % XS;
    const bool loadx = !RT || !(n & 1);
    cp_wait<R - 1>();
    if (n == 0) {
      __syncwarp();
      rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    const uint32_t sb = ring + (n % R) * 1536;
    const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
    if (loadx) {
      mbar_wait((uint32_t)__cvta_generic_to_shared(&full[slot]), (kb / XS) & 1);
      const uint32_t xt = xring + slot * GG::XT;
#pragma unroll
      for (int i = 0; i < MT / 8; i++) {
        const uint4 a = lds128(xt + i * 1024 + xo0), b = lds128(xt + i * 1024 + xo1);
        xw[i][0] = a.x; xw[i][1] = a.y; xw[i][2] = a.z; xw[i][3] = a.w; xw[i][4] = b.x; xw[i][5] = b.y; xw[i][6] = b.z; xw[i][7] = b.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive((uint32_t)__cvta_generic_to_shared(&empty[slot]));
    }
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
    const uint32_t b4 = (RT && (n & 1)) ? p.base4b : p.base4;
#pragma unroll
    for (int st = 0; st < 4; st++) {
      const uint32_t hg = (cw[st] & 0x07070707u) + b4 + ((cw[st] & 0x08080808u) << 4);
      const uint32_t hg8 = ((cw[st] >> 4) & 0x07070707u) + b4 + (cw[st] & 0x80808080u);
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT / 8; i++) mma16816(acc[i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[i][2 * st], xw[i][2 * st + 1]);
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
      const uint32_t hb = (r0 >> 18) & 0xFFu;
      const uint32_t wv = (hb << 8) | lbv;
      const uint32_t nv = ((((hb & 0x80u) | (b4 & 0x7Fu)) << 8) | lbv) ^ 0x8000u;
      uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++)
          if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
      }
#pragma unroll
      for (int i = 0; i < MT / 8; i++) {
        uint32_t b0 = 0, b1 = 0;
#pragma unroll
        for (int s2 = 0; s2 < 4; s2++)
          if (s2 == sq) { b0 = xw[i][2 * s2]; b1 = xw[i][2 * s2 + 1]; }
        mma16816(acc[i], aw[0], aw[1], aw[2], aw[3], b0, b1);
        mma16816(acc[i], av[0], av[1], av[2], av[3], b0, b1);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  }
  // reduce the KSTEP warps of each strip: red[warp][row][t]
  constexpr int RS = MT + 4;
  float* rw = red + warp * 16 * RS;
#pragma unroll
  for (int i = 0; i < MT / 8; i++) {
    const int t = 8 * i + 2 * cc;
    rw[g * RS + t] = acc[i][0]; rw[g * RS + t + 1] = acc[i][1];
    rw[(g + 8) * RS + t] = acc[i][2]; rw[(g + 8) * RS + t + 1] = acc[i][3];
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  for (int o = threadIdx.x; o < SPC * 16 * MT; o += NCW * 32) {
    const int t = o / (SPC * 16), rr = o % 16, ss = (o / 16) % SPC;
    float v = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < KSTEP; k2++) v += red[((k2 * SPC + ss) * 16 + rr) * RS + t];
    if (CL == 1) {
      if (t < p.m) {
        const size_t oi = (size_t)t * p.N + (grp * SPC + ss) * 16 + rr;
        if (F32OUT) ((float*)p.out)[oi] = v;
        else ((__nv_bfloat16*)p.out)[oi] = __float2bfloat16(v);
      }
    } else {
      sums[o] = v;
    }
  }
  }  // consumers
  if (CL >= 2) {
    // cluster: rank 0 adds the other ranks' strip sums (DSMEM) and writes the strips
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (kp == 0 && warp < NCW) {
      uint32_t remote[CL];
      const uint32_t lsum = (uint32_t)__cvta_generic_to_shared(sums);
#pragma unroll
      for (int q = 1; q < CL; q++) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote[q]) : "r"(lsum), "r"(q));
      for (int o = threadIdx.x; o < SPC * 16 * MT; o += NCW * 32) {
        float v = sums[o];
#pragma unroll
        for (int q = 1; q < CL; q++) {
          float v2;
          asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v2) : "r"(remote[q] + o * 4) : "memory");
          v += v2;
        }
        const int t = o / (SPC * 16), rr = o % 16, ss = (o / 16) % SPC;
        if (t < p.m) {
          const size_t oi = (size_t)t * p.N + (grp * SPC + ss) * 16 + rr;
          if (F32OUT) ((float*)p.out)[oi] = v;
          else ((__nv_bfloat16*)p.out)[oi] = __float2bfloat16(v);
        }
      }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}
}  // namespace mk

static PFN_cuTensorMapEncodeTiled_v12000 mk_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  mk::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = out.data_ptr();
  p.m = m; p.N = N; p.KB = (int)KB; p.KBc = (int)(KB / CL);
  p.base4 = (uint32_t)base * 0x01010101u;
  p.base4b = (uint32_t)baseb * 0x01010101u;
  const int G = (int)(S / SPC * CL);
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)MT};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = mk_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
  const bool f32 = out.scalar_type() == torch::kFloat32;
#define MKL(mt, spc, cl, rr)                                                                                         \
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router) {                                                    \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    auto kf = f32 ? mk::kern<mt, spc, cl, rr, true, false> : mk::kern<mt, spc, cl, rr, false, false>;                \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
#define MKR(mt, spc, cl, rr)                                                                                         \
  if (MT == mt && SPC == spc && CL == cl && R == rr && router) {                                                     \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    auto kf = mk::kern<mt, spc, cl, rr, true, true>;                                                                 \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
  MKR(16, 1, 4, 3) MKR(32, 1, 4, 3) MKR(16, 1, 2, 3) MKR(32, 1, 2, 3) MKR(16, 2, 4, 3) MKR(32, 2, 4, 3)
  MKL(16, 2, 1, 3) MKL(16, 4, 1, 3) MKL(16, 4, 2, 3) MKL(16, 8, 2, 3) MKL(16, 2, 2, 3) MKL(16, 8, 1, 3)
  MKL(32, 2, 1, 3) MKL(32, 4, 1, 3) MKL(32, 4, 2, 3) MKL(32, 8, 2, 3) MKL(32, 2, 2, 3) MKL(32, 8, 1, 3)
  TORCH_CHECK(false, "mk: no instantiation MT=", MT, " SPC=", SPC, " CL=", CL, " R=", R);
}

// Skinny/medium kernel for m <= 32 on 12-bit compressed BF16 weights (perm k layout).
// CTA c owns strips [c*SPC, (c+1)*SPC) (whole K). Warp w owns k-blocks w, w+16, w+32, ... and processes, for each of
// them, the SPC units of that k-block (one per strip): the x fragment of the k-block is loaded once and reused for the
// SPC strips. Everything a warp needs streams through its own cp.async rings (each lane copies the bytes it will
// read): weight units (ring of R) and x fragments (ring of XR k-blocks), so warps never wait on each other.
// mma.sync m16n8k16: A = decoded weights (16 rows), B = x fragments (8 tokens per n-tile), MT/8 n-tiles.
// Escapes: exact correction mma (+w*x, -v*x) per escape, from per-warp records copied with the first group.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sk16 {
#define DEV __device__ __forceinline__
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int NW = 16;

template <int MT, int SPC, int R, int XR>
struct Geo {
  static constexpr int NT = MT / 8;                       // n-tiles
  static constexpr int XSL = NT * 1024;                   // x slot: [n-tile][lane][32 B]
  static constexpr int WARP = R * 1536 + XR * XSL + 512;  // + records
  static constexpr int RS = MT + 4;                       // red row stride (floats)
  static constexpr int RED = NW * SPC * 16 * RS * 4;                       // aliases the rings after the main loop
  static constexpr int SMEM = (NW * WARP > RED) ? NW * WARP : RED;
};

// esc: [G][16][32][4] int32 records (word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte), seq = unit index
// n = j * SPC + s of the warp. ROUTER: k-block kb holds hi (even) / lo (odd) of x k-block kb >> 1.
template <int MT, int SPC, int R, int XR, bool ROUTER>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out, const uint32_t* __restrict__ esc,
     int m, int kbs, int K, int N, uint32_t base4, uint32_t base4b) {
  using GG = Geo<MT, SPC, R, XR>;
  constexpr int NT = GG::NT;
  extern __shared__ __align__(16) unsigned char smem[];
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int nj = KB / NW;                     // k-blocks of this warp
  const int nu = nj * SPC;
  const int g = lane >> 2, cc = lane & 3;
  const uint32_t wbase = (uint32_t)__cvta_generic_to_shared(smem) + warp * GG::WARP;
  const uint32_t wring = wbase, xring = wbase + R * 1536, recs = wbase + R * 1536 + XR * GG::XSL;
  float* red = (float*)smem;
  const uint8_t* wl = w + ((size_t)(c * SPC) * KB + warp) * 1536 + lane * 16;   // unit (strip c*SPC, kb = warp)
  cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
  auto issue = [&](int n) {
    const int j = n / SPC, s = n - j * SPC;
    const uint32_t sb = wring + (n % R) * 1536;
    const uint8_t* q = wl + ((size_t)s * KB + NW * j) * 1536;
    cp16(sb + lane * 16, q); cp16(sb + 512 + lane * 16, q + 512); cp16(sb + 1024 + lane * 16, q + 1024);
    if (s == 0) {
      const int kb = warp + NW * j;
      const int xk = ROUTER ? (kb >> 1) : kb;
      const uint32_t xs = xring + (j % XR) * GG::XSL + lane * 32;
#pragma unroll
      for (int i = 0; i < NT; i++) {
        const int t = 8 * i + g;
        if (t < m) {
          const __nv_bfloat16* xp = x + (size_t)t * K + xk * 64 + cc * 16;
          cp16(xs + i * 1024, xp); cp16(xs + i * 1024 + 16, xp + 8);
        }
      }
    }
  };
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  float acc[SPC][NT][4];
#pragma unroll
  for (int s = 0; s < SPC; s++)
#pragma unroll
    for (int i = 0; i < NT; i++) acc[s][i][0] = acc[s][i][1] = acc[s][i][2] = acc[s][i][3] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  for (int j = 0; j < nj; j++) {
    uint32_t xw[NT][8];
#pragma unroll
    for (int s = 0; s < SPC; s++) {
      const int n = j * SPC + s;
      cp_wait<R - 1>();
      if (n == 0) {
        rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4);
        rnext = __shfl_sync(0xffffffffu, rec0, 0);
      }
      if (s == 0) {
        const uint32_t xs = xring + (j % XR) * GG::XSL + lane * 32;
#pragma unroll
        for (int i = 0; i < NT; i++) {
          const uint4 a = lds128(xs + i * 1024), b = lds128(xs + i * 1024 + 16);
          xw[i][0] = a.x; xw[i][1] = a.y; xw[i][2] = a.z; xw[i][3] = a.w; xw[i][4] = b.x; xw[i][5] = b.y; xw[i][6] = b.z; xw[i][7] = b.w;
        }
      }
      const uint32_t sb = wring + (n % R) * 1536;
      const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
      uint32_t b4 = base4;
      if (ROUTER) b4 = ((warp + NW * j) & 1) ? base4b : base4;
      uint32_t a[16];
      const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
      for (int st = 0; st < 4; st++) {
        const uint32_t hg = (cw[st] & 0x07070707u) + b4 + ((cw[st] & 0x08080808u) << 4);
        const uint32_t hg8 = ((cw[st] >> 4) & 0x07070707u) + b4 + (cw[st] & 0x80808080u);
        a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
#pragma unroll
      for (int st = 0; st < 4; st++)
#pragma unroll
        for (int i = 0; i < NT; i++) mma16816(acc[s][i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[i][2 * st], xw[i][2 * st + 1]);
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
        const uint32_t hb = (r0 >> 18) & 0xFFu;
        const uint32_t wv = (hb << 8) | lbv;
        const uint32_t nv = ((((hb & 0x80u) | (b4 & 0x7Fu)) << 8) | lbv) ^ 0x8000u;
        uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 4; q2++)
            if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
        }
#pragma unroll
        for (int i = 0; i < NT; i++) {
          uint32_t b0 = 0, b1 = 0;
#pragma unroll
          for (int s2 = 0; s2 < 4; s2++)
            if (s2 == sq) { b0 = xw[i][2 * s2]; b1 = xw[i][2 * s2 + 1]; }
          mma16816(acc[s][i], aw[0], aw[1], aw[2], aw[3], b0, b1);
          mma16816(acc[s][i], av[0], av[1], av[2], av[3], b0, b1);
        }
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
      }
      __syncwarp();
      if (n + R < nu) issue(n + R);
      cp_commit();
    }
  }
  // per-warp partials -> red[warp][s][row][t] (red aliases the rings: wait for every warp to finish its loop)
  constexpr int RS = GG::RS;
  __syncthreads();
#pragma unroll
  for (int s = 0; s < SPC; s++) {
    float* rw = red + (warp * SPC + s) * 16 * RS;
#pragma unroll
    for (int i = 0; i < NT; i++) {
      const int t = 8 * i + 2 * cc;
      *(float2*)&rw[g * RS + t] = make_float2(acc[s][i][0], acc[s][i][1]);
      *(float2*)&rw[(g + 8) * RS + t] = make_float2(acc[s][i][2], acc[s][i][3]);
    }
  }
  __syncthreads();
  // out[t][strip*16 + r] for t < m: thread o -> (t, column pair) ; sum over the 16 warps
  const int ncol = SPC * 16;
  for (int o = threadIdx.x; o < m * (ncol / 2); o += 512) {
    const int t = o / (ncol / 2), cp2 = (o - t * (ncol / 2)) * 2;
    const int s = cp2 >> 4, r = cp2 & 15;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) {
      const float* rw = red + (ww * SPC + s) * 16 * RS;
      v0 += rw[r * RS + t]; v1 += rw[(r + 1) * RS + t];
    }
    const size_t oi = (size_t)t * N + c * ncol + cp2;
    if (ROUTER) *(float2*)((float*)out + oi) = make_float2(v0, v1);
    else *(__nv_bfloat162*)((__nv_bfloat16*)out + oi) = __floats2bfloat162_rn(v0, v1);
  }
}
}  // namespace sk16

void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int G = N / 16 / (int)SPC;
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK16(mt, spc, r, xr, ro)                                                                           \
  if (MT == mt && SPC == spc && R == r && router == ro) {                                                  \
    using GG = sk16::Geo<mt, spc, r, xr>;                                                                  \
    auto kf = sk16::kern<mt, spc, r, xr, ro>;                                                              \
    static bool init = false;                                                                              \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; } \
    kf<<<G, 512, GG::SMEM, st>>>(wp, xp, out.data_ptr(), ep, m, kbs, K, N, b4, b4b);                       \
    return;                                                                                                \
  }
  SK16(8, 1, 4, 5, false) SK16(8, 2, 4, 3, false) SK16(8, 4, 4, 2, false) SK16(8, 2, 3, 2, false) SK16(8, 1, 3, 4, false)
  SK16(16, 1, 3, 4, false) SK16(16, 2, 4, 3, false) SK16(16, 4, 4, 2, false) SK16(16, 2, 3, 2, false)
  SK16(32, 1, 2, 2, false) SK16(32, 2, 3, 2, false) SK16(32, 4, 4, 1, false)
  TORCH_CHECK(false, "sk16: no instantiation for MT=", MT, " SPC=", SPC, " R=", R, " router=", router);
}

"""

CPP_SRC = """
void sk14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t router, int64_t clus, torch::Tensor dbg, int64_t abl);
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);
void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router);
void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ext = load_inline("muse_proj_v16b", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["sk14_run", "rt14_run", "sk15_run", "mk_run", "sk16_run"],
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


def mk_plan(S, KB, SPC, CL, rows, cols, hb, lb, part=None):
    """Escape records for the mk kernel: [G * 16 warps, 32 lanes, 4] int32 (word0, word1, 0, 0) sorted by seq.
    Router (part given): KB counts hi/lo k-blocks (kb' = 2 * kx + part)."""
    rows, cols, hb, lb = rows.cpu(), cols.cpu(), hb.cpu(), lb.cpu()
    KBc = KB // CL
    KSTEP = 16 // SPC
    strip = rows // 16
    grp, s = strip // SPC, strip % SPC
    if part is None:
        kb = cols // 64
        kp, kbl = kb // KBc, kb % KBc
        w = (kbl % KSTEP) * SPC + s
        n = kbl // KSTEP
    else:
        kbp = (cols // 64) * 2 + part.cpu()
        kp, kbl = kbp // KBc, kbp % KBc
        kxl, h = kbl // 2, kbl % 2
        w = (kxl % KSTEP) * SPC + s
        n = (kxl // KSTEP) * 2 + h
    cta = grp * CL + kp
    lane, elem = perm_lane_elem(rows, cols)
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    G = S // SPC * CL
    grp_id = cta * 16 + w
    order = torch.argsort(grp_id * 4096 + n)
    rec, gid, lbs = rec[order], grp_id[order], lb[order]
    counts = torch.bincount(gid, minlength=G * 16)
    assert int(counts.max()) <= 32, f"mk: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * 16 + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * 16, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def sk16_plan(S, KB, SPC, rows, cols, hb, lb):
    """Escape records for sk16: [G * 16 warps, 32 lanes, 4] int32 (word0, word1, 0, 0) sorted by seq."""
    rows, cols, hb, lb = rows.cpu(), cols.cpu(), hb.cpu(), lb.cpu()
    keep = rows < S * 16
    rows, cols, hb, lb = rows[keep], cols[keep], hb[keep], lb[keep]
    strip, kb = rows // 16, cols // 64
    cta, s = strip // SPC, strip % SPC
    w = kb % 16
    n = (kb // 16) * SPC + s
    lane, elem = perm_lane_elem(rows, cols)
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    G = S // SPC
    gid = cta * 16 + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid, lbs = rec[order], gid[order], lb[order]
    counts = torch.bincount(gid, minlength=G * 16)
    assert int(counts.max()) <= 32, f"sk16: too many escapes for one warp: {int(counts.max())}"
    assert int(n.max()) < 255 if n.numel() else True
    start = torch.zeros(G * 16 + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * 16, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler"]
MKRCFG = tuple(int(v) for v in os.environ.get("MKR", "1,4").split(","))
# layer -> (SPC, CL) for the mk kernel (9 <= m <= 32)
MKCFG = {"qkv_gate": (4, 2), "o": (4, 1), "pooler": (4, 2), "unpooler": (8, 2)}
for _k in list(MKCFG):
    _e = os.environ.get("MK_" + _k)
    if _e:
        MKCFG[_k] = tuple(int(v) for v in _e.split(","))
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
    st = {"G": G, "sk": {}, "mk": {}}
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
        SPC, CL = MKCFG[name]
        Sf = comp["S"]
        st["mk"][name] = dict(units=comp["units"], KB=KB, S=Sf, base=comp["base"], SPC=SPC, CL=CL,
                              esc=mk_plan(Sf, KB, SPC, CL, comp["rows"], comp["cols"], comp["hb"], comp["lb"]).to(dev))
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
    RSPC, RCL = MKRCFG
    st["mkr"] = dict(units=units, KB=2 * KB, S=S, base=ch["base"], baseb=cl["base"], SPC=RSPC, CL=RCL,
                     esc=mk_plan(S, 2 * KB, RSPC, RCL, rows, cols, hb, lbr, part=part).to(dev))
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
    if 8 < m <= 32 and layer != "router" and os.environ.get("MKOFF") is None:
        p = st["mk"][layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().mk_run(p["units"], x, out, p["esc"], p["KB"], p["S"], p["base"], 16 if m <= 16 else 32, p["SPC"], p["CL"], 3, p["base"], 0)
        return out
    if 8 < m <= 32 and layer == "router" and os.environ.get("MKROFF") is None:
        p = st["mkr"]
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().mk_run(p["units"], x, out, p["esc"], p["KB"], p["S"], p["base"], 16 if m <= 16 else 32, p["SPC"], p["CL"], 3, p["baseb"], 1)
        return out
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
