# okc: problem=muse_bf16_proj
"""Probe run 3 (check only): H200 L2 bandwidth, cluster occupancy, v10 (m <= 8) and v11 (m 9..32) timings.
kernel_fn is the plain cuBLAS computation (correct, unoptimized)."""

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


CPP11_SRC = """
void skinny11(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t emax, int64_t N,
              int64_t base, int64_t S, int64_t G, int64_t cfg, torch::Tensor dbg);
"""

CPP_SRC = """
void skinny10(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor nparts,
              torch::Tensor esc, int64_t emax, torch::Tensor sesc_off, torch::Tensor sesc, int64_t N, int64_t base,
              int64_t S, int64_t scheme, int64_t G, int64_t U);
void router10(torch::Tensor w, torch::Tensor x, torch::Tensor out);
"""


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace s10 {

constexpr int NW = 16;
constexpr int NT = NW * 32;
constexpr int UNIT = 1536;
constexpr int RS = 20;      // [tok][RS] row stride inside a slot
constexpr int SEGF = 8 * RS;
constexpr int MAXSEG = 4;
constexpr int EPW = 8;      // escapes per warp (prefetched)

struct Params {
  const uint8_t* w;
  const __nv_bfloat16* x;
  __nv_bfloat16* out;
  float* ws;            // [S][32][16] split sums (self-cleaning)
  int* cnt;             // [S] arrival counters (self-cleaning)
  const int* nparts;    // [S]
  const uint2* esc;     // [G][emax] owned-segment escapes {row | seg << 8 | col << 16, wbits | vbits << 16}
  int emax;
  const int* sesc_off;  // [S + 1] escapes of split strips, applied by the last arriver
  const uint2* sesc;    // {row_in_strip | col << 16, wbits | vbits << 16}
  int m, N, K, KB, kbs;
  uint32_t base4;
  int S;
};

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
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf16bits(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void dsmem_st(float* local_addr, uint32_t rank, float v) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(local_addr), ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(v) : "memory");
}

// One 16x64 unit: lane (g, c) holds rows g, g+8 at physical k = 16c + [0, 16). mma k16 step s uses
// physical 16c + 4s + {0,1,2,3} for logical {2c, 2c+1, 2c+8, 2c+9} (the same map for x).
// Two accumulator chains (even / odd steps) halve the dependent mma chain.
__device__ __forceinline__ void unit_mma(float (&a0)[4], float (&a1)[4], const uint4 (&wv)[3], uint4 x0, uint4 x1,
                                         uint32_t base4) {
  const uint32_t lg[4] = {wv[0].x, wv[0].y, wv[0].z, wv[0].w};
  const uint32_t lg8[4] = {wv[1].x, wv[1].y, wv[1].z, wv[1].w};
  const uint32_t cw[4] = {wv[2].x, wv[2].y, wv[2].z, wv[2].w};
  const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t hg = (cw[s] & 0x07070707u) + base4 + ((cw[s] & 0x08080808u) << 4);
    const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + base4 + (cw[s] & 0x80808080u);
    uint32_t a[4];
    a[0] = prmt(lg[s], hg, 0x5140);
    a[1] = prmt(lg8[s], hg8, 0x5140);
    a[2] = prmt(lg[s], hg, 0x7362);
    a[3] = prmt(lg8[s], hg8, 0x7362);
#ifdef ONECHAIN
    mma16816(a0, a, xw[2 * s], xw[2 * s + 1]);
#else
    if (s & 1) mma16816(a1, a, xw[2 * s], xw[2 * s + 1]);
    else mma16816(a0, a, xw[2 * s], xw[2 * s + 1]);
#endif
  }
}

struct Cta { int su0, sn, ds0, dn; };

// scheme 0: whole strips (q or q + 1 per CTA). scheme 1: strips [q*G, S) split evenly in (strip, kb)
// order and done first, then q owned strips. scheme 2: cluster pairs, CTA c does half (c & 1) of K of
// strip c >> 1.
template <int SCHEME>
__device__ __forceinline__ Cta cta_info(const Params& p, int c, int G) {
  Cta ci;
  if (SCHEME == 0) {
    const int q = p.S / G, R = p.S - q * G;
    ci.su0 = 0; ci.sn = 0;
    ci.ds0 = c * q + min(c, R);
    ci.dn = q + (c < R ? 1 : 0);
  } else if (SCHEME == 1) {
    const int q = p.S / G, R = p.S - q * G;
    const unsigned T = (unsigned)R << p.kbs;
    const unsigned u0 = (unsigned)c * T / (unsigned)G, u1 = (unsigned)(c + 1) * T / (unsigned)G;
    ci.su0 = ((q * G) << p.kbs) + (int)u0;
    ci.sn = (int)(u1 - u0);
    ci.ds0 = c * q;
    ci.dn = q;
  } else {
    const int half = p.KB >> 1;
    ci.su0 = ((c >> 1) << p.kbs) + (c & 1) * half;
    ci.sn = half;
    ci.ds0 = 0;
    ci.dn = 0;
  }
  return ci;
}

template <int U, int SCHEME>
__global__ void __launch_bounds__(NT, 1) skinny10(const __grid_constant__ Params p) {
  __shared__ float slots[NW][MAXSEG][SEGF];
  __shared__ float corr[16 * 8];     // split-strip escape corrections (last arriver)
  __shared__ float pairbuf[8 * 16];  // scheme 2: partner's partial sums
  __shared__ int next_batch, split_cnt;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x;
  const Cta ci = cta_info<SCHEME>(p, c, gridDim.x);
  const int nunits = ci.sn + (ci.dn << p.kbs);
  const int s_first = ci.su0 >> p.kbs;
  const int nsplit = ci.sn > 0 ? (((ci.su0 + ci.sn - 1) >> p.kbs) - s_first + 1) : 0;
  const int nseg = nsplit + ci.dn;
  const int g = lane >> 2, cc = lane & 3;
  const int tok = g < p.m ? g : p.m - 1;
  const __nv_bfloat16* xrow = p.x + (size_t)tok * p.K + cc * 16;
  float* myslot = &slots[warp][0][0];
#ifdef STRIDED
  const int nbatch = (nunits + NW * U - 1) / (NW * U) * NW;
  constexpr int ISTEP = NW;
#else
  const int nbatch = (nunits + U - 1) / U;
  constexpr int ISTEP = 1;
#endif
  uint4 wb[U][3], xb[U][2];
  int segu[U];
  auto issue = [&](int bb) {
#ifdef STRIDED
    const int ib = (bb / NW) * NW * U + (bb % NW);
#else
    const int ib = bb * U;
#endif
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = ib + u * ISTEP;
      segu[u] = -1;
      if (i < nunits) {
        int uidx;
        if (i < ci.sn) {
          uidx = ci.su0 + i;
          segu[u] = (uidx >> p.kbs) - s_first;
        } else {
          const int i2 = i - ci.sn;
          uidx = (ci.ds0 << p.kbs) + i2;
          segu[u] = nsplit + (i2 >> p.kbs);
        }
        const int kb = uidx & (p.KB - 1);
        const uint8_t* wp = p.w + (size_t)uidx * UNIT + lane * 16;
        wb[u][0] = ldg_w(wp); wb[u][1] = ldg_w(wp + 512); wb[u][2] = ldg_w(wp + 1024);
        xb[u][0] = ldg_x(xrow + kb * 64);
        xb[u][1] = ldg_x(xrow + kb * 64 + 8);
      }
    }
  };
  int b = warp;
  if (b < nbatch) issue(b);   // first loads go out before anything else
  for (int i = lane; i < MAXSEG * SEGF; i += 32) myslot[i] = 0.f;
  if (tid == 0) { next_batch = NW; split_cnt = 0; }
  // escapes of owned segments: warp w takes records w, w + NW, ... (prefetched, applied at the end)
  uint2 erec[EPW];
#pragma unroll
  for (int j = 0; j < EPW; j++) {
    const int e = warp + j * NW;
    erec[j] = e < p.emax ? p.esc[(size_t)c * p.emax + e] : make_uint2(0xffffffffu, 0u);
  }
  __syncthreads();

  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
  int cur = -1;
  float exv[EPW];
  bool ex_loaded = false;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  auto flush = [&]() {
    if (cur >= 0) {
      float* sl = myslot + cur * SEGF;
      sl[o0] += a0[0] + a1[0];
      sl[o1] += a0[1] + a1[1];
      sl[o0 + 8] += a0[2] + a1[2];
      sl[o1 + 8] += a0[3] + a1[3];
    }
    a0[0] = a0[1] = a0[2] = a0[3] = 0.f;
    a1[0] = a1[1] = a1[2] = a1[3] = 0.f;
  };
  while (b < nbatch) {
#ifdef STRIDED
    const int ib = (b / NW) * NW * U + (b % NW);
#else
    const int ib = b * U;
#endif
    int nb;
    if (lane == 0) nb = atomicAdd(&next_batch, 1);
    nb = __shfl_sync(0xffffffffu, nb, 0);
    int nsplit_units = 0;
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = ib + u * ISTEP;
      if (i < nunits) {
        if (segu[u] != cur) {
          flush();
          cur = segu[u];
        }
        if (i < ci.sn) nsplit_units++;
        unit_mma(a0, a1, wb[u], xb[u][0], xb[u][1], p.base4);
      }
    }
#ifndef NOESCPRE
    if (!ex_loaded) {
      // x values for this warp's escape records: issued after the first batch (records have arrived)
#pragma unroll
      for (int j = 0; j < EPW; j++) {
        exv[j] = 0.f;
        if (erec[j].x != 0xffffffffu && lane < p.m) exv[j] = __bfloat162float(p.x[(size_t)lane * p.K + (erec[j].x >> 16)]);
      }
      ex_loaded = true;
    }
#endif
    if (SCHEME == 1 && nsplit_units > 0) {
      // hand the split part's partial sums over: flush, count, and the warp completing it pushes
      if (cur < nsplit) {
        flush();
      }
      __syncwarp();
      int done = 0;
      if (lane == 0) {
        __threadfence_block();
        done = atomicAdd(&split_cnt, nsplit_units) + nsplit_units;
      }
      done = __shfl_sync(0xffffffffu, done, 0);
      if (done == ci.sn) {
        __threadfence_block();
        // CTA sum of the split segments -> global FP32 workspace
        const int t = lane >> 2, r0 = (lane & 3) * 4;
        for (int sg = 0; sg < nsplit; sg++) {
          const int strip = s_first + sg;
          if (t < p.m) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int ww = 0; ww < NW; ww++) {
              const float* sl = &slots[ww][sg][t * RS + r0];
              acc.x += sl[0]; acc.y += sl[1]; acc.z += sl[2]; acc.w += sl[3];
            }
            atomicAdd(reinterpret_cast<float4*>(p.ws + (size_t)strip * 512 + t * 16 + r0), acc);
          }
        }
        __syncwarp();
        int last = 0;
        if (lane < nsplit) {
          const int strip = s_first + lane;
          const int np = p.nparts[strip];
          int old;
          asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(p.cnt + strip) : "memory");
          last = old == np - 1;
        }
        const unsigned lm = __ballot_sync(0xffffffffu, last);
        for (int sg = 0; sg < nsplit; sg++) {
          if (!((lm >> sg) & 1)) continue;
          const int strip = s_first + sg;
          // escapes of the whole strip: corrections into corr[row][tok]
          for (int i = lane; i < 128; i += 32) corr[i] = 0.f;
          __syncwarp();
          const int e0 = p.sesc_off[strip], e1 = p.sesc_off[strip + 1];
          for (int e = e0 + lane; e < e1; e += 32) {
            const uint2 rec = p.sesc[e];
            const int row = int(rec.x & 0xFFFF), col = int(rec.x >> 16);
            const float wv = bf16bits(rec.y & 0xFFFF), vv = bf16bits(rec.y >> 16);
            for (int tt = 0; tt < p.m; tt++) {
              const float xv = __bfloat162float(p.x[(size_t)tt * p.K + col]);
              atomicAdd(&corr[row * 8 + tt], xv * wv - xv * vv);
            }
          }
          __syncwarp();
          if (t < p.m) {
            float* wsp = p.ws + (size_t)strip * 512 + t * 16 + r0;
            const float4 f = __ldcg(reinterpret_cast<const float4*>(wsp));
            __stcg(reinterpret_cast<float4*>(wsp), make_float4(0.f, 0.f, 0.f, 0.f));
            const float v0 = f.x + corr[(r0 + 0) * 8 + t], v1 = f.y + corr[(r0 + 1) * 8 + t];
            const float v2 = f.z + corr[(r0 + 2) * 8 + t], v3 = f.w + corr[(r0 + 3) * 8 + t];
            __nv_bfloat162 h01 = __floats2bfloat162_rn(v0, v1), h23 = __floats2bfloat162_rn(v2, v3);
            uint2 hv = make_uint2(*reinterpret_cast<uint32_t*>(&h01), *reinterpret_cast<uint32_t*>(&h23));
            *reinterpret_cast<uint2*>(p.out + (size_t)t * p.N + strip * 16 + r0) = hv;
          }
          if (lane == 0) p.cnt[strip] = 0;
          __syncwarp();
        }
      }
    }
    b = nb;
    if (b < nbatch) issue(b);
  }
  flush();
  if (!ex_loaded) {
#pragma unroll
    for (int j = 0; j < EPW; j++) {
      exv[j] = 0.f;
      if (erec[j].x != 0xffffffffu && lane < p.m) exv[j] = __bfloat162float(p.x[(size_t)lane * p.K + (erec[j].x >> 16)]);
    }
  }
#ifdef NOESCPRE
#pragma unroll
  for (int j = 0; j < EPW; j++) {
    exv[j] = 0.f;
    if (erec[j].x != 0xffffffffu && lane < p.m) exv[j] = __bfloat162float(p.x[(size_t)lane * p.K + (erec[j].x >> 16)]);
  }
#endif
  // owned-segment escapes into this warp's slot
#pragma unroll
  for (int j = 0; j < EPW; j++) {
    if (erec[j].x != 0xffffffffu && lane < p.m) {
      const int row = int(erec[j].x & 0xFF), sg = int((erec[j].x >> 8) & 0xFF);
      const float wv = bf16bits(erec[j].y & 0xFFFF), vv = bf16bits(erec[j].y >> 16);
      myslot[sg * SEGF + lane * RS + row] += exv[j] * wv - exv[j] * vv;
    }
  }
  __syncthreads();
  if (SCHEME == 2) {
    // pair reduction over DSMEM: rank r finalizes rows 8r .. 8r + 7 of strip c >> 1
    const uint32_t rank = cluster_rank();
    const int strip = c >> 1;
    float v = 0.f;
    int t = 0, row = 0;
    if (tid < p.m * 16) {
      t = tid >> 4;
      row = tid & 15;
#pragma unroll
      for (int ww = 0; ww < NW; ww++) v += slots[ww][0][t * RS + row];
      const uint32_t owner = (uint32_t)(row >> 3);
      if (owner != rank) dsmem_st(&pairbuf[t * 16 + row], owner, v);
    }
    cluster_sync();
    if (tid < p.m * 16 && (uint32_t)(row >> 3) == rank) {
      v += pairbuf[t * 16 + row];
      p.out[(size_t)t * p.N + strip * 16 + row] = __float2bfloat16(v);
    }
    return;
  }
  // owned strips: thread -> (segment, token, row), sum over the warps' slots
  const int nout = ci.dn * p.m * 16;
  for (int o = tid; o < nout; o += NT) {
    const int sgo = o / (p.m * 16);
    const int rem = o - sgo * p.m * 16;
    const int t = rem >> 4, row = rem & 15;
    const int sg = nsplit + sgo;
    float v = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) v += slots[ww][sg][t * RS + row];
    p.out[(size_t)t * p.N + (ci.ds0 + sgo) * 16 + row] = __float2bfloat16(v);
  }
}

// Router at m <= 8: FP32 weights on CUDA cores; CTA c owns rows [2c, 2c + 2), all of K; warp w takes
// k in [w * K / 16, (w + 1) * K / 16).
__global__ void __launch_bounds__(NT, 1) router_fp32(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                     float* __restrict__ out, int m, int K) {
  __shared__ float red[NW][8][2];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.x * 2;
  const int kw = K / NW;           // 512
  const int kbase = warp * kw;
  float acc[8][2];
#pragma unroll
  for (int t = 0; t < 8; t++) acc[t][0] = acc[t][1] = 0.f;
  float4 wv[2][4];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float* wp = w + (size_t)(r0 + r) * K + kbase + j * 128 + lane * 4;
      asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(wv[r][j].x), "=f"(wv[r][j].y), "=f"(wv[r][j].z), "=f"(wv[r][j].w) : "l"(wp));
    }
#pragma unroll
  for (int t = 0; t < 8; t++) {
    if (t < m) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint2 xr = *reinterpret_cast<const uint2*>(x + (size_t)t * K + kbase + j * 128 + lane * 4);
        const float x0 = __uint_as_float(xr.x << 16), x1 = __uint_as_float(xr.x & 0xffff0000u);
        const float x2 = __uint_as_float(xr.y << 16), x3 = __uint_as_float(xr.y & 0xffff0000u);
#pragma unroll
        for (int r = 0; r < 2; r++) {
          acc[t][r] = fmaf(x0, wv[r][j].x, acc[t][r]);
          acc[t][r] = fmaf(x1, wv[r][j].y, acc[t][r]);
          acc[t][r] = fmaf(x2, wv[r][j].z, acc[t][r]);
          acc[t][r] = fmaf(x3, wv[r][j].w, acc[t][r]);
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < 8; t++)
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float v = acc[t][r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      acc[t][r] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < 8; t++) { red[warp][t][0] = acc[t][0]; red[warp][t][1] = acc[t][1]; }
  }
  __syncthreads();
  if (tid < m * 2) {
    const int t = tid >> 1, r = tid & 1;
    float v = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) v += red[ww][t][r];
    out[(size_t)t * gridDim.x * 2 + r0 + r] = v;
  }
}

}  // namespace s10

void skinny10(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor nparts,
              torch::Tensor esc, int64_t emax, torch::Tensor sesc_off, torch::Tensor sesc, int64_t N, int64_t base,
              int64_t S, int64_t scheme, int64_t G, int64_t U) {
  s10::Params p;
  p.w = w.data_ptr<uint8_t>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.nparts = nparts.data_ptr<int>();
  p.esc = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
  p.emax = emax;
  p.sesc_off = sesc_off.data_ptr<int>();
  p.sesc = reinterpret_cast<const uint2*>(sesc.data_ptr<int>());
  p.m = x.size(0);
  p.K = x.size(1);
  p.N = N;
  p.KB = p.K / 64;
  p.kbs = 31 - __builtin_clz(p.KB);
  p.base4 = uint32_t(base) * 0x01010101u;
  p.S = S;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define S10_CASE(u, sc)                                                                     \
  if (U == u && scheme == sc) {                                                             \
    if (sc == 2) {                                                                          \
      cudaLaunchConfig_t cfg = {};                                                          \
      cfg.gridDim = dim3(G, 1, 1); cfg.blockDim = dim3(s10::NT, 1, 1);                      \
      cfg.dynamicSmemBytes = 0; cfg.stream = st;                                            \
      cudaLaunchAttribute at[1];                                                            \
      at[0].id = cudaLaunchAttributeClusterDimension;                                       \
      at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;   \
      cfg.attrs = at; cfg.numAttrs = 1;                                                     \
      cudaLaunchKernelEx(&cfg, s10::skinny10<u, sc>, p);                                    \
    } else {                                                                                \
      s10::skinny10<u, sc><<<G, s10::NT, 0, st>>>(p);                                       \
    }                                                                                       \
    return;                                                                                 \
  }
  S10_CASE(2, 0) S10_CASE(3, 0) S10_CASE(4, 0)
  S10_CASE(2, 1) S10_CASE(3, 1) S10_CASE(4, 1)
  S10_CASE(2, 2) S10_CASE(3, 2) S10_CASE(4, 2)
  TORCH_CHECK(false, "bad U / scheme");
}

void router10(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  s10::router_fp32<<<N / 2, s10::NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), m, K);
}
"""
CUDA11_SRC = r"""#define S11_CONFIGS S11(2, 4, 1, 1, 1, 16) S11(2, 4, 1, 2, 1, 16) S11(2, 4, 2, 2, 1, 16) S11(2, 4, 1, 3, 1, 16) S11(2, 2, 2, 2, 1, 16) S11(2, 2, 2, 1, 1, 16) S11(2, 2, 4, 2, 1, 16) S11(2, 1, 4, 2, 1, 16) S11(2, 2, 2, 2, 2, 16) S11(4, 4, 1, 1, 1, 8) S11(4, 4, 1, 2, 1, 8) S11(4, 4, 2, 2, 1, 8) S11(4, 4, 1, 3, 1, 8) S11(4, 2, 2, 2, 1, 16) S11(4, 2, 2, 1, 1, 16) S11(4, 1, 4, 2, 1, 16) S11(4, 2, 2, 2, 2, 8) S11(4, 2, 4, 2, 1, 16)
// Skinny kernel for 9 <= m <= 32 (MT = 2 or 4 token tiles of 8) on 12-bit compressed BF16 weights.
//
// CTA c belongs to cluster c / KP (KP CTAs, one per K part) and owns strip group c / KP: NSG = NS * SUB
// consecutive 16-row strips. Warps form SUB sub-groups; sub-group j handles strips [j * NS, j * NS + NS)
// of the group and its warps take the CTA's k-blocks round robin. For each k-block a warp loads the NS
// weight units and the x fragments once, so x is reused across NS strips from registers. Partial sums
// stay in registers until the end: per strip, the sub-group's warps reduce through shared memory, the
// escape corrections are added, and the KP CTAs of the cluster reduce over distributed shared memory.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace s11 {

constexpr int UNIT = 1536;

struct Params {
  const uint8_t* w;
  const __nv_bfloat16* x;
  __nv_bfloat16* out;
  const uint2* esc;   // [G][emax] {row | strip_in_group << 8 | col << 16, wbits | vbits << 16}
  int emax;
  int m, N, K, KB, kbs;
  uint32_t base4;
  int S;              // strips in the matrix (rows / 16)
  long long* dbg;
};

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
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf16bits(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void dsmem_st(float* local_addr, uint32_t rank, float v) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(local_addr), ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(v) : "memory");
}

// decode one 16x64 unit into A fragments and multiply with MT token tiles
template <int MT>
__device__ __forceinline__ void unit_mma(float (&acc)[MT][4], const uint4 (&wv)[3], const uint4 (&xv)[MT][2], uint32_t base4) {
  const uint32_t lg[4] = {wv[0].x, wv[0].y, wv[0].z, wv[0].w};
  const uint32_t lg8[4] = {wv[1].x, wv[1].y, wv[1].z, wv[1].w};
  const uint32_t cw[4] = {wv[2].x, wv[2].y, wv[2].z, wv[2].w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t hg = (cw[s] & 0x07070707u) + base4 + ((cw[s] & 0x08080808u) << 4);
    const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + base4 + (cw[s] & 0x80808080u);
    uint32_t a[4];
    a[0] = prmt(lg[s], hg, 0x5140);
    a[1] = prmt(lg8[s], hg8, 0x5140);
    a[2] = prmt(lg[s], hg, 0x7362);
    a[3] = prmt(lg8[s], hg8, 0x7362);
#pragma unroll
    for (int t = 0; t < MT; t++) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[t][s >> 1]);
      mma16816(acc[t], a, xw[(s & 1) * 2], xw[(s & 1) * 2 + 1]);
    }
  }
}

template <int MT, int NS, int SUB, int KP, int U, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 1) skinny11(const __grid_constant__ Params p) {
  constexpr int NT = NWARPS * 32;
  constexpr int MTOK = MT * 8;
  constexpr int NSG = NS * SUB;
  constexpr int WPS = NWARPS / SUB;      // warps per sub-group
  constexpr int RED = 16 * MTOK;         // floats per strip partial ([tok][row])
  constexpr int RECV = NSG * RED / KP + 1;
  extern __shared__ __align__(16) float smem[];
  float* red = smem;                                  // [NWARPS][NS][RED]
  float* corr = smem + NWARPS * NS * RED;             // [NSG][RED] escape corrections
  float* recv = corr + NSG * RED;                     // [KP][RECV]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x;
  const int grp = c / KP, kp = c - grp * KP;
  const int sub = warp / WPS, wsub = warp - sub * WPS;
  const int strip0 = grp * NSG + sub * NS;
  const int kb0 = (kp * p.KB) / KP, kb1 = ((kp + 1) * p.KB) / KP;
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xr[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    int tok = t * 8 + g;
    tok = tok < p.m ? tok : p.m - 1;
    xr[t] = p.x + (size_t)tok * p.K + cc * 16;
  }
  float acc[NS][MT][4];
#pragma unroll
  for (int s = 0; s < NS; s++)
#pragma unroll
    for (int t = 0; t < MT; t++) acc[s][t][0] = acc[s][t][1] = acc[s][t][2] = acc[s][t][3] = 0.f;
  bool sval[NS];
#pragma unroll
  for (int s = 0; s < NS; s++) sval[s] = strip0 + s < p.S;
  // escape record of this lane (warp w owns records [w * rpw, (w + 1) * rpw))
  uint2 erec = make_uint2(0xffffffffu, 0u);
  {
    const int rpw = (p.emax + NWARPS - 1) / NWARPS;
    const int e = warp * rpw + lane;
    if (lane < rpw && e < p.emax) erec = p.esc[(size_t)c * p.emax + e];
  }
  for (int i = tid; i < NSG * RED; i += NT) corr[i] = 0.f;
  __syncthreads();

  bool first = true;
  for (int kbb = kb0 + wsub; kbb < kb1; kbb += WPS * U) {
    uint4 wb[U][NS][3], xb[U][MT][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int kb = kbb + u * WPS;
      if (kb < kb1) {
#pragma unroll
        for (int s = 0; s < NS; s++) {
          if (sval[s]) {
            const uint8_t* wp = p.w + ((size_t)((strip0 + s) << p.kbs) + kb) * UNIT + lane * 16;
            wb[u][s][0] = ldg_w(wp); wb[u][s][1] = ldg_w(wp + 512); wb[u][s][2] = ldg_w(wp + 1024);
          }
        }
#pragma unroll
        for (int t = 0; t < MT; t++) {
          xb[u][t][0] = ldg_x(xr[t] + kb * 64);
          xb[u][t][1] = ldg_x(xr[t] + kb * 64 + 8);
        }
      }
    }
    float exv[MTOK];
    if (first) {
      // escape x values: loaded with the first batch, applied after it
      const int col = int(erec.x >> 16);
#pragma unroll
      for (int t = 0; t < MTOK; t++)
        exv[t] = (erec.x != 0xffffffffu && t < p.m) ? __bfloat162float(p.x[(size_t)t * p.K + col]) : 0.f;
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int kb = kbb + u * WPS;
      if (kb < kb1) {
#pragma unroll
        for (int s = 0; s < NS; s++)
          if (sval[s]) unit_mma<MT>(acc[s], wb[u][s], xb[u], p.base4);
      }
    }
    if (first) {
      if (erec.x != 0xffffffffu) {
        const int row = int(erec.x & 0xFF), sg = int((erec.x >> 8) & 0xFF);
        const float wv = bf16bits(erec.y & 0xFFFF), vv = bf16bits(erec.y >> 16);
#pragma unroll
        for (int t = 0; t < MTOK; t++)
          if (t < p.m) atomicAdd(&corr[sg * RED + t * 16 + row], exv[t] * wv - exv[t] * vv);
      }
      first = false;
    }
  }
  if (first && erec.x != 0xffffffffu) {  // warp had no k-blocks: still apply its escapes
    const int row = int(erec.x & 0xFF), sg = int((erec.x >> 8) & 0xFF), col = int(erec.x >> 16);
    const float wv = bf16bits(erec.y & 0xFFFF), vv = bf16bits(erec.y >> 16);
    for (int t = 0; t < p.m; t++) {
      const float xv = __bfloat162float(p.x[(size_t)t * p.K + col]);
      atomicAdd(&corr[sg * RED + t * 16 + row], xv * wv - xv * vv);
    }
  }

  // one-round cross-warp reduction
  const int o0 = (2 * cc) * 16 + g, o1 = (2 * cc + 1) * 16 + g;
#pragma unroll
  for (int s = 0; s < NS; s++) {
#pragma unroll
    for (int t = 0; t < MT; t++) {
      float* r = red + (warp * NS + s) * RED + t * 8 * 16;
      r[o0] = acc[s][t][0]; r[o1] = acc[s][t][1]; r[o0 + 8] = acc[s][t][2]; r[o1 + 8] = acc[s][t][3];
    }
  }
  __syncthreads();
  const int per = 16 * p.m;
  const int ntot = NSG * per;
  const uint32_t rank = KP > 1 ? cluster_rank() : 0;
  float keep[(NSG * RED + NT - 1) / NT];
  int ki = 0;
  for (int e = tid; e < ntot; e += NT, ki++) {
    const int sg = e / per, rem = e - sg * per;   // rem = t * 16 + row
    const int j = sg / NS, s = sg - j * NS;
    float v = corr[sg * RED + rem];
#pragma unroll
    for (int ww = 0; ww < WPS; ww++) v += red[((j * WPS + ww) * NS + s) * RED + rem];
    if (KP == 1) {
      const int strip = grp * NSG + sg;
      if (strip < p.S) p.out[(size_t)(rem >> 4) * p.N + strip * 16 + (rem & 15)] = __float2bfloat16(v);
    } else {
      const uint32_t owner = (uint32_t)(e % KP);
      if (owner != rank) dsmem_st(&recv[rank * RECV + e / KP], owner, v);
      keep[ki] = v;
    }
  }
  if (KP == 1) return;
  cluster_sync();
  ki = 0;
  for (int e = tid; e < ntot; e += NT, ki++) {
    if ((uint32_t)(e % KP) != rank) continue;
    float v = keep[ki];
#pragma unroll
    for (int r = 0; r < KP; r++)
      if ((uint32_t)r != rank) v += recv[r * RECV + e / KP];
    const int sg = e / per, rem = e - sg * per;
    const int strip = grp * NSG + sg;
    if (strip < p.S) p.out[(size_t)(rem >> 4) * p.N + strip * 16 + (rem & 15)] = __float2bfloat16(v);
  }
}

template <int MT, int NS, int SUB, int KP, int U, int NWARPS>
void launch11(const Params& p, int G, cudaStream_t st) {
  constexpr int RED = 16 * MT * 8, NSG = NS * SUB;
  const int smem = (NWARPS * NS * RED + NSG * RED + KP * (NSG * RED / KP + 1)) * 4;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(skinny11<MT, NS, SUB, KP, U, NWARPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  if (KP > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(G, 1, 1);
    cfg.blockDim = dim3(NWARPS * 32, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = KP; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, skinny11<MT, NS, SUB, KP, U, NWARPS>, p);
  } else {
    skinny11<MT, NS, SUB, KP, U, NWARPS><<<G, NWARPS * 32, smem, st>>>(p);
  }
}

}  // namespace s11

// cfg = MT * 100000 + NS * 10000 + SUB * 1000 + KP * 100 + U * 10 + (NWARPS / 4)
void skinny11(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t emax, int64_t N,
              int64_t base, int64_t S, int64_t G, int64_t cfg, torch::Tensor dbg) {
  s11::Params p;
  p.dbg = dbg.numel() ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
  p.w = w.data_ptr<uint8_t>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.esc = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
  p.emax = emax;
  p.m = x.size(0);
  p.K = x.size(1);
  p.N = N;
  p.KB = p.K / 64;
  p.kbs = 31 - __builtin_clz(p.KB);
  p.base4 = uint32_t(base) * 0x01010101u;
  p.S = S;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define S11(mt, ns, sub, kp, u, nw) \
  if (cfg == mt * 100000 + ns * 10000 + sub * 1000 + kp * 100 + u * 10 + nw / 4) { s11::launch11<mt, ns, sub, kp, u, nw>(p, G, st); return; }
  S11_CONFIGS
  TORCH_CHECK(false, "skinny11: unsupported cfg ", cfg);
}
"""
MICRO_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void __launch_bounds__(512) l2read(const uint4* __restrict__ src, int n16, int passes, uint32_t* out) {
  uint32_t acc = 0;
  for (int p = 0; p < passes; p++) {
    int start = (blockIdx.x * 37 + p * 101) % n16;
    for (int i = threadIdx.x; i < n16; i += blockDim.x * 4) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        int j = i + u * blockDim.x; j = j < n16 ? j : i;
        int jj = j + start; jj = jj >= n16 ? jj - n16 : jj;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(src + jj));
      }
#pragma unroll
      for (int u = 0; u < 4; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
  }
  if (acc == 0x12345678u) out[0] = acc;
}
int max_clusters(int64_t cs, int64_t smem) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(132 * 8, 1, 1); cfg.blockDim = dim3(256, 1, 1); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cs; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaFuncSetAttribute((void*)l2read, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (cs > 8) cudaFuncSetAttribute((void*)l2read, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  int n = -1; cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)l2read, &cfg);
  if (e != cudaSuccess) { cudaGetLastError(); return -int(e); }
  return n;
}
void l2run(torch::Tensor src, int64_t nbytes, int64_t passes, torch::Tensor out) {
  l2read<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), nbytes / 16, passes, (uint32_t*)out.data_ptr());
}
"""

# ----------------------------------------------------------------------------------------------
# Compression


def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S*KB*1536], base, escapes (unit keys, recs int32 [E, 2])."""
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
    lbm = torch.where(ok, lb, torch.zeros_like(lb))
    lb5 = lbm.view(S, 16, KB, 4, 16)
    c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(-1)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0], idx[:, 1]
    wbits = u[rows, cols]
    vbits = (sign[rows, cols] << 15) | (base << 8)
    keys = (rows // 16).long() * KB + (cols // 64).long()
    recs = torch.stack([rows | (cols << 16), wbits | (vbits << 16)], dim=1).to(torch.int32)
    order = torch.argsort(keys, stable=True)
    dec = decode_units(units, base, N, K)
    dec_u = dec.view(torch.int16).to(torch.int32) & 0xFFFF
    vmain = torch.where(ok, u, (sign << 15) | (base << 8))
    assert torch.equal(dec_u, vmain), "decode mismatch"
    return dict(units=units, base=base, keys=keys[order], recs=recs[order], N=N, K=K, S=S, KB=KB,
                nesc=int(idx.shape[0]))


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


# ----------------------------------------------------------------------------------------------
# Work decomposition (mirrors cta_info in the kernel)


def plan_ctas(S, KB, G, scheme):
    out = []
    if scheme == 0:
        q, R = divmod(S, G)
        s0 = 0
        for c in range(G):
            n = q + (1 if c < R else 0)
            out.append((0, 0, s0, n))
            s0 += n
    elif scheme == 1:
        q, R = divmod(S, G)
        T = R * KB
        for c in range(G):
            u0, u1 = (c * T) // G, ((c + 1) * T) // G
            out.append(((q * G) * KB + u0, u1 - u0, c * q, q))
    else:
        assert G == 2 * S
        for c in range(G):
            out.append(((c >> 1) * KB + (c & 1) * (KB // 2), KB // 2, 0, 0))
    return out


def cta_segments(ci, KB):
    su0, sn, ds0, dn = ci
    segs = []
    if sn > 0:
        for s_ in range(su0 // KB, (su0 + sn - 1) // KB + 1):
            a = max(su0, s_ * KB) - s_ * KB
            b = min(su0 + sn, (s_ + 1) * KB) - s_ * KB
            segs.append((s_, a, b, True))
    for j in range(dn):
        segs.append((ds0 + j, 0, KB, False))
    return segs


LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler"]


def make_plan(st, name, S, scheme, U):
    G = 2 * S if scheme == 2 else st["G"]
    dev = st["ws"].device
    comp = st["comp"][name]
    KB, K = comp["KB"], comp["K"]
    ctas = plan_ctas(S, KB, G, scheme)
    nparts = [0] * S
    # owner of each unit: (cta, segment) for units in owned segments (scheme 2: every unit is owned by its CTA);
    # units of split strips (scheme 1) get escapes applied per strip by the last arriver
    owner_c = torch.full((S * KB,), -1, dtype=torch.int64)
    owner_j = torch.zeros(S * KB, dtype=torch.int64)
    split_strip = torch.zeros(S, dtype=torch.bool)
    for c, ci in enumerate(ctas):
        segs = cta_segments(ci, KB)
        assert len(segs) <= 4
        for j, (s_, a, b, is_split) in enumerate(segs):
            nparts[s_] += 1
            if is_split and scheme == 1:
                split_strip[s_] = True
            else:
                owner_c[s_ * KB + a:s_ * KB + b] = c
                owner_j[s_ * KB + a:s_ * KB + b] = j
    keys = comp["keys"].cpu()
    recs = comp["recs"].cpu()
    keep = keys < S * KB
    keys, recs = keys[keep], recs[keep]
    strip_of = keys // KB
    is_split_esc = split_strip[strip_of]
    # per-CTA owned escapes
    k1, r1 = keys[~is_split_esc], recs[~is_split_esc]
    ec, ej = owner_c[k1], owner_j[k1]
    assert int((ec < 0).sum()) == 0
    order = torch.argsort(ec, stable=True)
    ec, ej, r1 = ec[order], ej[order], r1[order]
    counts = torch.bincount(ec, minlength=G)
    emax = max(1, int(counts.max()) if ec.numel() else 1)
    assert emax <= 8 * 16, emax
    tab = torch.zeros((G, emax, 2), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(ec.numel()) - start[ec]
    rx = r1[:, 0].long() & 0xFFFFFFFF
    row, col = rx & 0xFFFF, rx >> 16
    tab[ec, pos, 0] = (row & 15) | (ej << 8) | (col << 16)
    tab[ec, pos, 1] = r1[:, 1].long() & 0xFFFFFFFF
    tab32 = torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32)
    # split-strip escapes, CSR over strips
    k2, r2 = keys[is_split_esc], recs[is_split_esc]
    s2 = k2 // KB
    order2 = torch.argsort(s2, stable=True)
    s2, r2 = s2[order2], r2[order2]
    soff = torch.zeros(S + 1, dtype=torch.int64)
    soff[1:] = torch.cumsum(torch.bincount(s2, minlength=S), 0)
    rx2 = r2[:, 0].long() & 0xFFFFFFFF
    srec = torch.zeros((max(1, s2.numel()), 2), dtype=torch.int64)
    if s2.numel():
        srec[:, 0] = ((rx2 & 0xFFFF) & 15) | ((rx2 >> 16) << 16)
        srec[:, 1] = r2[:, 1].long() & 0xFFFFFFFF
    srec32 = torch.where(srec >= 2**31, srec - 2**32, srec).to(torch.int32)
    return dict(S=S, scheme=scheme, G=G, U=U, nparts=torch.tensor(nparts, dtype=torch.int32, device=dev),
                esc=tab32.contiguous().to(dev), emax=emax, sesc_off=soff.to(torch.int32).to(dev),
                sesc=srec32.contiguous().to(dev))


def make_plan11(comp, S, NS, SUB, KP, MT, U, NWARPS, dev):
    NSG = NS * SUB
    ngroups = (S + NSG - 1) // NSG
    G = ngroups * KP
    KB, K = comp["KB"], comp["K"]
    keys = comp["keys"].cpu()
    recs = comp["recs"].cpu()
    keep = keys < S * KB
    keys, recs = keys[keep], recs[keep]
    strip, kb = keys // KB, keys % KB
    grp = strip // NSG
    bounds = torch.tensor([(i * KB) // KP for i in range(KP + 1)])
    kp = torch.searchsorted(bounds, kb, right=True) - 1
    c = grp * KP + kp
    order = torch.argsort(c, stable=True)
    c, strip, grp, recs = c[order], strip[order], grp[order], recs[order]
    counts = torch.bincount(c, minlength=G)
    emax = max(1, int(counts.max()) if c.numel() else 1)
    tab = torch.zeros((G, emax, 2), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(c.numel()) - start[c]
    rx = recs[:, 0].long() & 0xFFFFFFFF
    row, col = rx & 0xFFFF, rx >> 16
    tab[c, pos, 0] = (row & 15) | ((strip - grp * NSG) << 8) | (col << 16)
    tab[c, pos, 1] = recs[:, 1].long() & 0xFFFFFFFF
    tab32 = torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32)
    assert emax <= 32 * NWARPS, emax
    cfg = MT * 100000 + NS * 10000 + SUB * 1000 + KP * 100 + U * 10 + NWARPS // 4
    return dict(S=S, G=G, cfg=cfg, esc=tab32.contiguous().to(dev), emax=emax)


# (NS, SUB, KP, U, NWARPS) per layer and token tiles
CFG11 = {
    ("o", 2): (4, 1, 1, 1, 16), ("pooler", 2): (4, 1, 2, 1, 16), ("unpooler", 2): (4, 2, 2, 1, 16), ("qkv_gate", 2): (4, 1, 3, 1, 16),
    ("o", 4): (4, 1, 1, 1, 8), ("pooler", 4): (4, 1, 2, 1, 8), ("unpooler", 4): (4, 2, 2, 1, 8), ("qkv_gate", 4): (4, 1, 3, 1, 8),
}


SCHEMES = {"qkv_gate": 1, "o": 0, "pooler": 0, "unpooler": 2}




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


def _time(graphs, reps=40, flush=True):
    ev = [[] for _ in graphs]
    for r in range(reps):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            if flush:
                _flush()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def prepare(weights: Weights):
    t0 = time.time()
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    mic = load_inline("probe3_micro", cpp_sources="void l2run(torch::Tensor src, int64_t nbytes, int64_t passes, torch::Tensor out); int max_clusters(int64_t cs, int64_t smem);",
                      cuda_sources=MICRO_SRC, functions=["l2run", "max_clusters"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    for cs in [1, 2, 3, 4, 6, 8]:
        print(f"cluster {cs}: max active clusters smem 100KB {mic.max_clusters(cs, 100 * 1024)}, 200KB {mic.max_clusters(cs, 200 * 1024)}", flush=True)
    buf = torch.randint(0, 255, (4 << 20,), dtype=torch.uint8, device=dev)
    o4 = torch.zeros(4, dtype=torch.int32, device=dev)
    for xb, passes in [(128 << 10, 16), (512 << 10, 8), (2 << 20, 4)]:
        g = _graph(lambda: mic.l2run(buf, xb, passes, o4))
        t = _time([g], 20, flush=False)[0]
        print(f"L2 read {xb >> 10}KB x{passes} by 132 CTAs: {t:.1f} us -> {132 * passes * xb / t / 1e6:.2f} TB/s", flush=True)
    import importlib
    os.environ["U10"] = "2"
    e10 = load_inline("probe3_v10", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["skinny10", "router10"],
                      extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    e11 = load_inline("probe3_v11", cpp_sources=CPP11_SRC, cuda_sources=CUDA11_SRC, functions=["skinny11"],
                      extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    print(f"compiled {time.time() - t0:.0f}s", flush=True)
    st = {"G": G, "plans": {}, "comp": {}}
    st["ws"] = torch.zeros(512 * 32 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)
    for name in LAYER_NAMES:
        st["comp"][name] = compress_bf16(weights[name])
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    router = weights["router"].contiguous()
    for m in (1, 8):
        for name in LAYER_NAMES + ["router"]:
            cfgs = []
            if name == "router":
                xin = torch.randn(m, 8192, device=dev).to(torch.bfloat16)
                o_ = torch.empty((m, 256), dtype=torch.float32, device=dev)
                cfgs.append(("fp32cc", lambda: e10.router10(router, xin, o_)))
                cfgs.append(("cublas", lambda: torch.mm(xin.float(), router.t())))
            else:
                comp = st["comp"][name]
                S = 64 if name == "unpooler" else comp["S"]
                n = S * 16
                xin = torch.randn(m, comp["K"], device=dev).to(torch.bfloat16)
                o_ = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                for U in (2, 3, 4):
                    plan = make_plan(st, name, S, SCHEMES[name], U)
                    cfgs.append((f"v10U{U}", lambda plan=plan, comp=comp, n=n: e10.skinny10(comp["units"], xin, o_, st["ws"], st["cnt"], plan["nparts"], plan["esc"], plan["emax"], plan["sesc_off"], plan["sesc"], n, comp["base"], plan["S"], plan["scheme"], plan["G"], plan["U"])))
                wt = weights[name][:n]
                cfgs.append(("cublas", lambda wt=wt: torch.mm(xin, wt.t())))
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            print(f"m={m} {name} | " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for (nm, _), t in zip(cfgs, ts[:-1])), flush=True)
    for m, MT in ((16, 2), (32, 4)):
        for name in LAYER_NAMES:
            comp = st["comp"][name]
            n = comp["N"]
            xin = torch.randn(m, comp["K"], device=dev).to(torch.bfloat16)
            o_ = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            cfgs = []
            cand = {2: [(4, 1, 1, 1, 16), (4, 1, 2, 1, 16), (4, 2, 2, 1, 16), (2, 2, 2, 1, 16), (2, 2, 2, 2, 16), (4, 1, 3, 1, 16)],
                    4: [(4, 1, 1, 1, 8), (4, 1, 2, 1, 8), (2, 2, 2, 1, 16), (1, 4, 2, 1, 16), (2, 2, 2, 2, 8), (4, 1, 3, 1, 8)]}[MT]
            for NS, SUB, KP, U, NW in cand:
                if comp["S"] % (NS * SUB) and KP > 1:
                    pass
                try:
                    pl = make_plan11(comp, comp["S"], NS, SUB, KP, MT, U, NW, dev)
                except AssertionError:
                    continue
                cfgs.append((f"{NS},{SUB},{KP},{U},{NW}", lambda pl=pl, comp=comp, n=n: e11.skinny11(comp["units"], xin, o_, pl["esc"], pl["emax"], n, comp["base"], pl["S"], pl["G"], pl["cfg"], dbg)))
            wt = weights[name]
            cfgs.append(("cublas", lambda wt=wt: torch.mm(xin, wt.t())))
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            print(f"m={m} {name} | " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for (nm, _), t in zip(cfgs, ts[:-1])), flush=True)
    print(f"probe done {time.time() - t0:.0f}s", flush=True)
    st2 = {name: w.contiguous() for name, w in weights.items()}
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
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
