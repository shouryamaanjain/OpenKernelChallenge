# okc: problem=muse_bf16_proj
"""Probe run 2 (check only): build-up kernels vs v8/v9 on the judge GPU, timed inside prepare().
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


V8_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace s8 {
#ifdef NOSPLITFENCE
#define SPLIT_FENCE() do {} while (0)
#else
#define SPLIT_FENCE() __threadfence_block()
#endif

#ifndef NCW
#define NCW 15
#endif
constexpr int NC = NCW;                // compute warps; warp NC = helper (escapes, split reduction)
constexpr int NT = (NC + 1) * 32;
constexpr int UNIT = 1536;
constexpr int MAXCTA = 132;
#ifndef MAXSTRIPV
#define MAXSTRIPV 8
#endif
constexpr int MAXSTRIP = MAXSTRIPV;    // strips (segments) per CTA: up to 2 split + 6 owned
constexpr int RS = 20;                 // [tok][RS] accumulator row stride

// Per CTA: its unit sequence is a split run (units [su0, su0 + sn) of the global strip-major
// order, possibly spanning 2 strips) followed by owned strips [ds0, ds0 + dn), all of K.
// scheme 0: whole strips only (q or q + 1 per CTA); scheme 1: strips [q*G, S) split evenly in
// (strip, kb) order first, then q owned strips.
struct Cta { int su0, sn, ds0, dn; };

struct Params {
  const uint8_t* w;
  const uint8_t* w2;
  const __nv_bfloat16* x;
  void* out;
  float* ws;           // [S][32][16] split partial sums (zeroed; self-cleaning)
  int* cnt;            // [S] arrival counters (self-cleaning)
  const int* nparts;   // [S]
  const uint2* esc;    // [G][emax]
  int emax;
  long long* dbg;
  int m, N, K, KB, kbs;
  uint32_t base4, base4b;
  int S, scheme;
};

__device__ __forceinline__ Cta cta_info(const Params& p, int c, int G) {
  const int q = p.S / G, R = p.S - q * G;
  Cta ci;
  if (p.scheme == 0) {
    ci.su0 = 0; ci.sn = 0;
    ci.ds0 = c * q + min(c, R);
    ci.dn = q + (c < R ? 1 : 0);
  } else {
    const unsigned T = (unsigned)R << p.kbs;
    const unsigned u0 = (unsigned)c * T / (unsigned)G, u1 = (unsigned)(c + 1) * T / (unsigned)G;
    ci.su0 = ((q * G) << p.kbs) + (int)u0;
    ci.sn = (int)(u1 - u0);
    ci.ds0 = c * q;
    ci.dn = q;
  }
  return ci;
}

__device__ __forceinline__ uint4 ldg_w(const uint8_t* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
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
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void unit_mma1(float (&acc)[4], const uint4 (&wv)[3], uint4 x0, uint4 x1, uint32_t base4) {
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
    mma16816(acc, a, xw[2 * s], xw[2 * s + 1]);
  }
}

template <bool F32OUT>
__device__ __forceinline__ void store16(void* out, int N, int tok, int strip, const float* v) {
  if (F32OUT) {
    float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)tok * N + strip * 16);
#pragma unroll
    for (int q = 0; q < 4; q++) op[q] = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
  } else {
    uint32_t h[8];
#pragma unroll
    for (int q = 0; q < 8; q++) {
      __nv_bfloat162 h2 = __floats2bfloat162_rn(v[2 * q], v[2 * q + 1]);
      h[q] = *reinterpret_cast<uint32_t*>(&h2);
    }
    uint4* op = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)tok * N + strip * 16);
    op[0] = make_uint4(h[0], h[1], h[2], h[3]);
    op[1] = make_uint4(h[4], h[5], h[6], h[7]);
  }
}

template <int U, bool DUAL, bool F32OUT>
__global__ void __launch_bounds__(NT, 1) skinny8(const __grid_constant__ Params p) {
  // slots[w][seg][tok * RS + row]: warp w's partial sums (w == NC: the helper's escape corrections)
  extern __shared__ float slots[];
  __shared__ int split_done;
  constexpr int SEGF = 8 * RS;           // floats per (warp, segment)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x;
  const Cta ci = cta_info(p, c, gridDim.x);
  const int nunits = ci.sn + (ci.dn << p.kbs);
  const int s_first = ci.su0 >> p.kbs;
  const int nsplit = ci.sn > 0 ? (((ci.su0 + ci.sn - 1) >> p.kbs) - s_first + 1) : 0;
  const int nseg = nsplit + ci.dn;
  if (p.dbg && tid == 0) p.dbg[c * 16 + 0] = gtimer();
  if (tid == 0) split_done = 0;
  __syncthreads();  // before any warp can signal

  if (warp < NC) {
    const int g = lane >> 2, cc = lane & 3;
    const int tok = g < p.m ? g : p.m - 1;
    const __nv_bfloat16* xrow = p.x + (size_t)tok * p.K + cc * 16;
    auto unit = [&](int i, int& uidx, int& kb, int& seg) {
      if (i < ci.sn) {
        uidx = ci.su0 + i;
        seg = (uidx >> p.kbs) - s_first;
      } else {
        const int i2 = i - ci.sn;
        uidx = (ci.ds0 << p.kbs) + i2;
        seg = nsplit + (i2 >> p.kbs);
      }
      kb = uidx & (p.KB - 1);
    };
    uint4 wb[U][3], wb2[U][3], xb[U][2];
    int segb[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = warp + u * NC;
      segb[u] = -1;
      if (i < nunits) {
        int uidx, kb;
        unit(i, uidx, kb, segb[u]);
        const uint8_t* wp = p.w + (size_t)uidx * UNIT + lane * 16;
        wb[u][0] = ldg_w(wp); wb[u][1] = ldg_w(wp + 512); wb[u][2] = ldg_w(wp + 1024);
        if (DUAL) {
          const uint8_t* wp2 = p.w2 + (size_t)uidx * UNIT + lane * 16;
          wb2[u][0] = ldg_w(wp2); wb2[u][1] = ldg_w(wp2 + 512); wb2[u][2] = ldg_w(wp2 + 1024);
        }
        xb[u][0] = ldg_x(xrow + kb * 64);
        xb[u][1] = ldg_x(xrow + kb * 64 + 8);
      }
    }
    float* myslot = slots + (size_t)warp * MAXSTRIP * SEGF;
    const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int cur = -1;   // segments < cur are written (partial or zero)
    for (int i0 = warp; i0 < nunits; i0 += U * NC) {
#pragma unroll
      for (int u = 0; u < U; u++) {
        const int i = i0 + u * NC;
        if (i < nunits) {
          const int seg = segb[u];
          if (seg != cur) {
            if (cur >= 0) {
              float* sl = myslot + cur * SEGF;
              sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
              acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
            }
            for (int z = cur + 1; z < seg; z++) {
              float* sl = myslot + z * SEGF;
              sl[o0] = 0.f; sl[o1] = 0.f; sl[o0 + 8] = 0.f; sl[o1 + 8] = 0.f;
            }
            if (cur < nsplit && seg >= nsplit) {   // leaving the split part
              __syncwarp();
              if (lane == 0) { SPLIT_FENCE(); atomicAdd(&split_done, 1); }
            }
            cur = seg;
          }
          uint4 w0[3] = {wb[u][0], wb[u][1], wb[u][2]};
          uint4 w1[3];
          if (DUAL) { w1[0] = wb2[u][0]; w1[1] = wb2[u][1]; w1[2] = wb2[u][2]; }
          const uint4 x0 = xb[u][0], x1 = xb[u][1];
          const int in = i + U * NC;
          if (in < nunits) {
            int uidx, kb;
            unit(in, uidx, kb, segb[u]);
            const uint8_t* wp = p.w + (size_t)uidx * UNIT + lane * 16;
            wb[u][0] = ldg_w(wp); wb[u][1] = ldg_w(wp + 512); wb[u][2] = ldg_w(wp + 1024);
            if (DUAL) {
              const uint8_t* wp2 = p.w2 + (size_t)uidx * UNIT + lane * 16;
              wb2[u][0] = ldg_w(wp2); wb2[u][1] = ldg_w(wp2 + 512); wb2[u][2] = ldg_w(wp2 + 1024);
            }
            xb[u][0] = ldg_x(xrow + kb * 64);
            xb[u][1] = ldg_x(xrow + kb * 64 + 8);
          }
          unit_mma1(acc, w0, x0, x1, p.base4);
          if (DUAL) unit_mma1(acc, w1, x0, x1, p.base4b);
        }
      }
    }
    if (cur >= 0) {
      float* sl = myslot + cur * SEGF;
      sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
    }
    for (int z = cur + 1; z < nseg; z++) {
      float* sl = myslot + z * SEGF;
      sl[o0] = 0.f; sl[o1] = 0.f; sl[o0 + 8] = 0.f; sl[o1 + 8] = 0.f;
    }
    if (cur < nsplit && nsplit > 0) {
      __syncwarp();
      if (lane == 0) { SPLIT_FENCE(); atomicAdd(&split_done, 1); }
    }
    if (p.dbg && lane == 0) p.dbg[c * 16 + 2 + (warp == 0 ? 0 : 1)] = gtimer();
    named_sync(2, NT);  // all partials and the helper's corrections are in
    // owned strips: thread -> (segment, token, row), sum over the NC + 1 slots
    const int nout = ci.dn * p.m * 16;
    for (int o = tid; o < nout; o += NC * 32) {
      const int sgo = o / (p.m * 16);
      const int rem = o - sgo * p.m * 16;
      const int t = rem >> 4, row = rem & 15;
      const int sg = nsplit + sgo;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w <= NC; w++) v += slots[(size_t)w * MAXSTRIP * SEGF + sg * SEGF + t * RS + row];
      const int col = (ci.ds0 + sgo) * 16 + row;
      if (F32OUT) reinterpret_cast<float*>(p.out)[(size_t)t * p.N + col] = v;
      else reinterpret_cast<__nv_bfloat16*>(p.out)[(size_t)t * p.N + col] = __float2bfloat16(v);
    }
    if (p.dbg && tid == 0) p.dbg[c * 16 + 5] = gtimer();
  } else {
    // helper: escape corrections into slot NC, then the split segments' cross-CTA reduction
    float* hs = slots + (size_t)NC * MAXSTRIP * SEGF;
    for (int i = lane; i < nseg * SEGF; i += 32) hs[i] = 0.f;
    __syncwarp();
#ifdef NOESC
    const int ne = 0;
#else
    const int ne = p.emax;
#endif
    const uint2* er = p.esc + (size_t)c * p.emax;
    // all records and their x values are loaded at once (lanes strided), then added with atomics
    for (int e0 = 0; e0 < ne; e0 += 128) {
      uint2 rec[4];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int e = e0 + q * 32 + lane;
        rec[q] = e < ne ? er[e] : make_uint2(0xffffffffu, 0u);
      }
      float xv[4][8];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int col = int(rec[q].x >> 16);
#pragma unroll
        for (int t = 0; t < 8; t++)
          xv[q][t] = (rec[q].x != 0xffffffffu && t < p.m) ? __bfloat162float(p.x[(size_t)t * p.K + col]) : 0.f;
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        if (rec[q].x != 0xffffffffu) {
          const int row = int(rec[q].x & 0xFF), sg = int((rec[q].x >> 8) & 0xFF);
          const float wv = bf16bits(rec[q].y & 0xFFFF), vv = bf16bits(rec[q].y >> 16);
#pragma unroll
          for (int t = 0; t < 8; t++)
            if (t < p.m) atomicAdd(&hs[sg * SEGF + t * RS + row], xv[q][t] * wv - xv[q][t] * vv);
        }
      }
    }
    __syncwarp();
    __threadfence_block();
    named_arrive(2, NT);
    if (p.dbg && lane == 0) p.dbg[c * 16 + 1] = gtimer();
    if (nsplit > 0) {
      int np0 = p.nparts[s_first];
      int np1 = nsplit > 1 ? p.nparts[s_first + 1] : 1;
      if (lane == 0) {
        while (*(volatile int*)&split_done < NC) __nanosleep(32);
      }
      __syncwarp();
      __threadfence_block();
      {
        // lane -> (token lane / 4, rows 4 * (lane % 4) .. + 3)
        const int t = lane >> 2, r0 = (lane & 3) * 4;
        for (int sg = 0; sg < nsplit; sg++) {
          const int strip = s_first + sg;
          float* wsp = p.ws + (size_t)strip * 32 * 16;
          if (t < p.m) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w <= NC; w++) {
              const float* sl = slots + (size_t)w * MAXSTRIP * SEGF + sg * SEGF + t * RS + r0;
              a.x += sl[0]; a.y += sl[1]; a.z += sl[2]; a.w += sl[3];
            }
            atomicAdd(reinterpret_cast<float4*>(wsp + t * 16 + r0), a);
          }
        }
      }
      __syncwarp();
      int last = 0;
      if (lane < nsplit) {
        const int strip = s_first + lane;
        const int np = lane == 0 ? np0 : np1;
        int old;
        asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(p.cnt + strip) : "memory");
        last = old == np - 1;
      }
      const unsigned lm = __ballot_sync(0xffffffffu, last);
      for (int sg = 0; sg < nsplit; sg++) {
        if (!((lm >> sg) & 1)) continue;
        const int strip = s_first + sg;
        float* wsp = p.ws + (size_t)strip * 32 * 16;
        if (lane < p.m) {
          float v[16];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float4 f = __ldcg(reinterpret_cast<const float4*>(wsp + lane * 16 + 4 * q));
            v[4 * q] = f.x; v[4 * q + 1] = f.y; v[4 * q + 2] = f.z; v[4 * q + 3] = f.w;
            __stcg(reinterpret_cast<float4*>(wsp + lane * 16 + 4 * q), make_float4(0.f, 0.f, 0.f, 0.f));
          }
          store16<F32OUT>(p.out, p.N, lane, strip, v);
        }
        if (lane == 0) p.cnt[strip] = 0;
      }
    }
    if (p.dbg && lane == 0) p.dbg[c * 16 + 4] = gtimer();
  }
}

}  // namespace s8

void skinny6_v8(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
             torch::Tensor nparts, torch::Tensor esc, int64_t emax, torch::Tensor dbg, int64_t N, int64_t base,
             int64_t base2, int64_t S, int64_t scheme, int64_t G, int64_t U) {
  s8::Params p;
  p.w = w.data_ptr<uint8_t>();
  p.w2 = w2.numel() ? w2.data_ptr<uint8_t>() : nullptr;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.nparts = nparts.data_ptr<int>();
  p.esc = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
  p.emax = emax;
  p.dbg = dbg.numel() ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
  p.m = x.size(0);
  p.K = x.size(1);
  p.N = N;
  p.KB = p.K / 64;
  p.kbs = 31 - __builtin_clz(p.KB);
  p.base4 = uint32_t(base) * 0x01010101u;
  p.base4b = uint32_t(base2) * 0x01010101u;
  p.S = S;
  p.scheme = scheme;
  const bool dual = p.w2 != nullptr;
  const bool f32 = out.scalar_type() == torch::kFloat32;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int smem = (s8::NC + 1) * s8::MAXSTRIP * 8 * s8::RS * 4;
#define S6_LAUNCH(u)                                                                                   \
  if (U == u) {                                                                                        \
    static bool init = false;                                                                          \
    if (!init) {                                                                                       \
      cudaFuncSetAttribute(s8::skinny8<u, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);   \
      cudaFuncSetAttribute(s8::skinny8<u, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);  \
      cudaFuncSetAttribute(s8::skinny8<u, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
      init = true;                                                                                     \
    }                                                                                                  \
    if (dual) s8::skinny8<u, true, true><<<G, s8::NT, smem, st>>>(p);                                  \
    else if (f32) s8::skinny8<u, false, true><<<G, s8::NT, smem, st>>>(p);                             \
    else s8::skinny8<u, false, false><<<G, s8::NT, smem, st>>>(p);                                     \
    return;                                                                                            \
  }
  S6_LAUNCH(2)
  TORCH_CHECK(false, "bad U");
}
"""
V9_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace s9 {
#ifdef NOSPLITFENCE
#define SPLIT_FENCE() do {} while (0)
#else
#define SPLIT_FENCE() __threadfence_block()
#endif

#ifndef NCW
#define NCW 15
#endif
constexpr int NC = NCW;                // compute warps; warp NC = helper (escapes, split reduction)
constexpr int NT = (NC + 1) * 32;
constexpr int UNIT = 1536;
constexpr int MAXCTA = 132;
#ifndef MAXSTRIPV
#define MAXSTRIPV 4
#endif
constexpr int MAXSTRIP = MAXSTRIPV;    // strips (segments) per CTA: up to 2 split + 6 owned
constexpr int RS = 20;                 // [tok][RS] accumulator row stride

// Per CTA: its unit sequence is a split run (units [su0, su0 + sn) of the global strip-major
// order, possibly spanning 2 strips) followed by owned strips [ds0, ds0 + dn), all of K.
// scheme 0: whole strips only (q or q + 1 per CTA); scheme 1: strips [q*G, S) split evenly in
// (strip, kb) order first, then q owned strips.
struct Cta { int su0, sn, ds0, dn; };

struct Params {
  const uint8_t* w;
  const uint8_t* w2;
  const __nv_bfloat16* x;
  void* out;
  float* ws;           // [S][32][16] split partial sums (zeroed; self-cleaning)
  int* cnt;            // [S] arrival counters (self-cleaning)
  const int* nparts;   // [S]
  const uint2* esc;    // [G][emax]
  int emax;
  long long* dbg;
  int m, N, K, KB, kbs;
  uint32_t base4, base4b;
  int S, scheme;
};

__device__ __forceinline__ Cta cta_info(const Params& p, int c, int G) {
  const int q = p.S / G, R = p.S - q * G;
  Cta ci;
  if (p.scheme == 0) {
    ci.su0 = 0; ci.sn = 0;
    ci.ds0 = c * q + min(c, R);
    ci.dn = q + (c < R ? 1 : 0);
  } else {
    const unsigned T = (unsigned)R << p.kbs;
    const unsigned u0 = (unsigned)c * T / (unsigned)G, u1 = (unsigned)(c + 1) * T / (unsigned)G;
    ci.su0 = ((q * G) << p.kbs) + (int)u0;
    ci.sn = (int)(u1 - u0);
    ci.ds0 = c * q;
    ci.dn = q;
  }
  return ci;
}

__device__ __forceinline__ uint4 ldg_w(const uint8_t* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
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
__device__ __forceinline__ void cp16(void* smem, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ void unit_mma1(float (&acc)[4], const uint4 (&wv)[3], uint4 x0, uint4 x1, uint32_t base4) {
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
    mma16816(acc, a, xw[2 * s], xw[2 * s + 1]);
  }
}

template <bool F32OUT>
__device__ __forceinline__ void store16(void* out, int N, int tok, int strip, const float* v) {
  if (F32OUT) {
    float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)tok * N + strip * 16);
#pragma unroll
    for (int q = 0; q < 4; q++) op[q] = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
  } else {
    uint32_t h[8];
#pragma unroll
    for (int q = 0; q < 8; q++) {
      __nv_bfloat162 h2 = __floats2bfloat162_rn(v[2 * q], v[2 * q + 1]);
      h[q] = *reinterpret_cast<uint32_t*>(&h2);
    }
    uint4* op = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)tok * N + strip * 16);
    op[0] = make_uint4(h[0], h[1], h[2], h[3]);
    op[1] = make_uint4(h[4], h[5], h[6], h[7]);
  }
}

template <int U, bool DUAL, bool F32OUT>
__global__ void __launch_bounds__(NT, 1) skinny8(const __grid_constant__ Params p) {
  // slots[w][seg][tok * RS + row]: warp w's partial sums (w == NC: the helper's escape corrections)
  extern __shared__ float slots[];
  __shared__ int split_done;
  constexpr int SEGF = 8 * RS;           // floats per (warp, segment)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x;
  const Cta ci = cta_info(p, c, gridDim.x);
  const int nunits = ci.sn + (ci.dn << p.kbs);
  const int s_first = ci.su0 >> p.kbs;
  const int nsplit = ci.sn > 0 ? (((ci.su0 + ci.sn - 1) >> p.kbs) - s_first + 1) : 0;
  const int nseg = nsplit + ci.dn;
  if (p.dbg && tid == 0) p.dbg[c * 16 + 0] = gtimer();
  if (tid == 0) split_done = 0;
  __syncthreads();  // before any warp can signal

  if (warp < NC) {
    const int g = lane >> 2, cc = lane & 3;
    const int tok = g < p.m ? g : p.m - 1;
    const __nv_bfloat16* xrow = p.x + (size_t)tok * p.K + cc * 16;
    auto unit = [&](int i, int& uidx, int& kb, int& seg) {
      if (i < ci.sn) {
        uidx = ci.su0 + i;
        seg = (uidx >> p.kbs) - s_first;
      } else {
        const int i2 = i - ci.sn;
        uidx = (ci.ds0 << p.kbs) + i2;
        seg = nsplit + (i2 >> p.kbs);
      }
      kb = uidx & (p.KB - 1);
    };
    // per-warp ring of U unit slots (UNIT bytes each, x2 for DUAL), filled with cp.async
    constexpr int UB = DUAL ? 2 * UNIT : UNIT;
    uint8_t* ring = reinterpret_cast<uint8_t*>(slots + (size_t)(NC + 1) * MAXSTRIP * SEGF) + (size_t)warp * U * UB;
    auto issue = [&](int i, int slot) {
      if (i < nunits) {
        int uidx, kb, seg;
        unit(i, uidx, kb, seg);
        const uint8_t* wp = p.w + (size_t)uidx * UNIT + lane * 16;
        uint8_t* d = ring + slot * UB + lane * 16;
        cp16(d, wp); cp16(d + 512, wp + 512); cp16(d + 1024, wp + 1024);
        if (DUAL) {
          const uint8_t* wp2 = p.w2 + (size_t)uidx * UNIT + lane * 16;
          cp16(d + UNIT, wp2); cp16(d + UNIT + 512, wp2 + 512); cp16(d + UNIT + 1024, wp2 + 1024);
        }
      }
      cp_commit();
    };
#pragma unroll
    for (int u = 0; u < U - 1; u++) issue(warp + u * NC, u);
    float* myslot = slots + (size_t)warp * MAXSTRIP * SEGF;
    const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int cur = -1;
    int slot = 0;
    for (int i = warp; i < nunits; i += NC) {
      // keep U - 1 units in flight ahead of this one
      int nslot = slot + U - 1;
      if (nslot >= U) nslot -= U;
      issue(i + (U - 1) * NC, nslot);
      int uidx, kb, seg;
      unit(i, uidx, kb, seg);
      const uint4 x0 = ldg_x(xrow + kb * 64), x1 = ldg_x(xrow + kb * 64 + 8);
      if (seg != cur) {
        if (cur >= 0) {
          float* sl = myslot + cur * SEGF;
          sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
          acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        }
        for (int z = cur + 1; z < seg; z++) {
          float* sl = myslot + z * SEGF;
          sl[o0] = 0.f; sl[o1] = 0.f; sl[o0 + 8] = 0.f; sl[o1 + 8] = 0.f;
        }
        if (cur < nsplit && seg >= nsplit) {
          __syncwarp();
          if (lane == 0) atomicAdd(&split_done, 1);
        }
        cur = seg;
      }
      cp_wait<U - 1>();
      __syncwarp();
      const uint4* up = reinterpret_cast<const uint4*>(ring + slot * UB) + lane;
      uint4 w0[3] = {up[0], up[32], up[64]};
      uint4 w1[3];
      if (DUAL) { w1[0] = up[96]; w1[1] = up[128]; w1[2] = up[160]; }
      __syncwarp();
      unit_mma1(acc, w0, x0, x1, p.base4);
      if (DUAL) unit_mma1(acc, w1, x0, x1, p.base4b);
      if (++slot == U) slot = 0;
    }
    if (cur >= 0) {
      float* sl = myslot + cur * SEGF;
      sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
    }
    for (int z = cur + 1; z < nseg; z++) {
      float* sl = myslot + z * SEGF;
      sl[o0] = 0.f; sl[o1] = 0.f; sl[o0 + 8] = 0.f; sl[o1 + 8] = 0.f;
    }
    if (cur < nsplit && nsplit > 0) {
      __syncwarp();
      if (lane == 0) atomicAdd(&split_done, 1);
    }
    if (p.dbg && lane == 0) p.dbg[c * 16 + 2 + (warp == 0 ? 0 : 1)] = gtimer();
    named_sync(2, NT);  // all partials and the helper's corrections are in
    // owned strips: thread -> (segment, token, row), sum over the NC + 1 slots
    const int nout = ci.dn * p.m * 16;
    for (int o = tid; o < nout; o += NC * 32) {
      const int sgo = o / (p.m * 16);
      const int rem = o - sgo * p.m * 16;
      const int t = rem >> 4, row = rem & 15;
      const int sg = nsplit + sgo;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w <= NC; w++) v += slots[(size_t)w * MAXSTRIP * SEGF + sg * SEGF + t * RS + row];
      const int col = (ci.ds0 + sgo) * 16 + row;
      if (F32OUT) reinterpret_cast<float*>(p.out)[(size_t)t * p.N + col] = v;
      else reinterpret_cast<__nv_bfloat16*>(p.out)[(size_t)t * p.N + col] = __float2bfloat16(v);
    }
    if (p.dbg && tid == 0) p.dbg[c * 16 + 5] = gtimer();
  } else {
    // helper: escape corrections into slot NC, then the split segments' cross-CTA reduction
    float* hs = slots + (size_t)NC * MAXSTRIP * SEGF;
    for (int i = lane; i < nseg * SEGF; i += 32) hs[i] = 0.f;
    __syncwarp();
#ifdef NOESC
    const int ne = 0;
#else
    const int ne = p.emax;
#endif
    const uint2* er = p.esc + (size_t)c * p.emax;
    // all records and their x values are loaded at once (lanes strided), then added with atomics
    for (int e0 = 0; e0 < ne; e0 += 128) {
      uint2 rec[4];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int e = e0 + q * 32 + lane;
        rec[q] = e < ne ? er[e] : make_uint2(0xffffffffu, 0u);
      }
      float xv[4][8];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int col = int(rec[q].x >> 16);
#pragma unroll
        for (int t = 0; t < 8; t++)
          xv[q][t] = (rec[q].x != 0xffffffffu && t < p.m) ? __bfloat162float(p.x[(size_t)t * p.K + col]) : 0.f;
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        if (rec[q].x != 0xffffffffu) {
          const int row = int(rec[q].x & 0xFF), sg = int((rec[q].x >> 8) & 0xFF);
          const float wv = bf16bits(rec[q].y & 0xFFFF), vv = bf16bits(rec[q].y >> 16);
#pragma unroll
          for (int t = 0; t < 8; t++)
            if (t < p.m) atomicAdd(&hs[sg * SEGF + t * RS + row], xv[q][t] * wv - xv[q][t] * vv);
        }
      }
    }
    __syncwarp();
    __threadfence_block();
    named_arrive(2, NT);
    if (p.dbg && lane == 0) p.dbg[c * 16 + 1] = gtimer();
    if (nsplit > 0) {
      int np0 = p.nparts[s_first];
      int np1 = nsplit > 1 ? p.nparts[s_first + 1] : 1;
      if (lane == 0) {
        while (*(volatile int*)&split_done < NC) __nanosleep(32);
      }
      __syncwarp();
      __threadfence_block();
      {
        // lane -> (token lane / 4, rows 4 * (lane % 4) .. + 3)
        const int t = lane >> 2, r0 = (lane & 3) * 4;
        for (int sg = 0; sg < nsplit; sg++) {
          const int strip = s_first + sg;
          float* wsp = p.ws + (size_t)strip * 32 * 16;
          if (t < p.m) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w <= NC; w++) {
              const float* sl = slots + (size_t)w * MAXSTRIP * SEGF + sg * SEGF + t * RS + r0;
              a.x += sl[0]; a.y += sl[1]; a.z += sl[2]; a.w += sl[3];
            }
            atomicAdd(reinterpret_cast<float4*>(wsp + t * 16 + r0), a);
          }
        }
      }
      __syncwarp();
      int last = 0;
      if (lane < nsplit) {
        const int strip = s_first + lane;
        const int np = lane == 0 ? np0 : np1;
        int old;
        asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(p.cnt + strip) : "memory");
        last = old == np - 1;
      }
      const unsigned lm = __ballot_sync(0xffffffffu, last);
      for (int sg = 0; sg < nsplit; sg++) {
        if (!((lm >> sg) & 1)) continue;
        const int strip = s_first + sg;
        float* wsp = p.ws + (size_t)strip * 32 * 16;
        if (lane < p.m) {
          float v[16];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float4 f = __ldcg(reinterpret_cast<const float4*>(wsp + lane * 16 + 4 * q));
            v[4 * q] = f.x; v[4 * q + 1] = f.y; v[4 * q + 2] = f.z; v[4 * q + 3] = f.w;
            __stcg(reinterpret_cast<float4*>(wsp + lane * 16 + 4 * q), make_float4(0.f, 0.f, 0.f, 0.f));
          }
          store16<F32OUT>(p.out, p.N, lane, strip, v);
        }
        if (lane == 0) p.cnt[strip] = 0;
      }
    }
    if (p.dbg && lane == 0) p.dbg[c * 16 + 4] = gtimer();
  }
}

}  // namespace s9

void skinny6_v9(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
             torch::Tensor nparts, torch::Tensor esc, int64_t emax, torch::Tensor dbg, int64_t N, int64_t base,
             int64_t base2, int64_t S, int64_t scheme, int64_t G, int64_t U) {
  s9::Params p;
  p.w = w.data_ptr<uint8_t>();
  p.w2 = w2.numel() ? w2.data_ptr<uint8_t>() : nullptr;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.nparts = nparts.data_ptr<int>();
  p.esc = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
  p.emax = emax;
  p.dbg = dbg.numel() ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
  p.m = x.size(0);
  p.K = x.size(1);
  p.N = N;
  p.KB = p.K / 64;
  p.kbs = 31 - __builtin_clz(p.KB);
  p.base4 = uint32_t(base) * 0x01010101u;
  p.base4b = uint32_t(base2) * 0x01010101u;
  p.S = S;
  p.scheme = scheme;
  const bool dual = p.w2 != nullptr;
  const bool f32 = out.scalar_type() == torch::kFloat32;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int smem_slots = (s9::NC + 1) * s9::MAXSTRIP * 8 * s9::RS * 4;
#define S6_LAUNCH(u)                                                                                   \
  if (U == u) {                                                                                        \
    const int smem = smem_slots + s9::NC * u * (dual ? 2 : 1) * s9::UNIT;                             \
    static int set_d = 0, set_f = 0, set_b = 0;                                                        \
    if (dual) {                                                                                        \
      if (set_d < smem) { cudaFuncSetAttribute(s9::skinny8<u, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set_d = smem; } \
      s9::skinny8<u, true, true><<<G, s9::NT, smem, st>>>(p);                                         \
    } else if (f32) {                                                                                  \
      if (set_f < smem) { cudaFuncSetAttribute(s9::skinny8<u, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set_f = smem; } \
      s9::skinny8<u, false, true><<<G, s9::NT, smem, st>>>(p);                                        \
    } else {                                                                                           \
      if (set_b < smem) { cudaFuncSetAttribute(s9::skinny8<u, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set_b = smem; } \
      s9::skinny8<u, false, false><<<G, s9::NT, smem, st>>>(p);                                       \
    }                                                                                                  \
    return;                                                                                            \
  }
  S6_LAUNCH(2) S6_LAUNCH(3) S6_LAUNCH(4)
  TORCH_CHECK(false, "bad U");
}
"""
BK_SRC = r"""// Build-up kernels for locating the skinny-kernel overhead (MT=1, m=1, strip-aligned whole strips).
// STEP 0: stream + xor; STEP 2: + x loads + decode/mma; STEP 4: + per-warp slots + one sync + stores.
// BATCH 0: rotating buffers (refill before compute); BATCH 1: load U units, then consume U.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace bk {
__device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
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
template <int STEP, int U, int BATCH>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* out,
                                              int S, int KB, int kbs, uint32_t base4, unsigned* sink) {
  __shared__ float wsl[16][8][16];
  const int G = gridDim.x, c = blockIdx.x, NW = 16, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int q = S / G, R = S % G;
  const int s0 = c * q + min(c, R), ns = q + (c < R);
  const int beg = s0 << kbs, cnt = ns << kbs;
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xrow = x + cc * 16;
  uint32_t xx = 0;
  float acc[4] = {0, 0, 0, 0};
  int cur = -1;
  auto flush = [&](int seg) {
    if (STEP >= 4) {
      if (cur >= 0 && cc == 0) { wsl[warp][cur][g] = acc[0]; wsl[warp][cur][g + 8] = acc[2]; }
      for (int z = cur + 1; z < seg; z++) if (cc == 0) { wsl[warp][z][g] = 0.f; wsl[warp][z][g + 8] = 0.f; }
      acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
      cur = seg;
    }
  };
  auto consume = [&](int i, const uint4* wv, uint4 x0, uint4 x1) {
    if (STEP >= 4) { int seg = i >> kbs; if (seg != cur) flush(seg); }
    if (STEP >= 2) mma_unit(acc, wv, x0, x1, base4);
    else { for (int j = 0; j < 3; j++) xx ^= wv[j].x ^ wv[j].y ^ wv[j].z ^ wv[j].w; }
  };
  if (BATCH) {
    for (int i0 = warp; i0 < cnt; i0 += U * NW) {
      uint4 wb[U][3], xb[U][2];
#pragma unroll
      for (int u = 0; u < U; u++) {
        int i = i0 + u * NW;
        if (i < cnt) {
          const uint8_t* p = w + (size_t)(beg + i) * 1536 + lane * 16;
          wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
          if (STEP >= 2) { int kb = (beg + i) & (KB - 1); xb[u][0] = ldg_x(xrow + kb * 64); xb[u][1] = ldg_x(xrow + kb * 64 + 8); }
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) { int i = i0 + u * NW; if (i < cnt) consume(i, wb[u], xb[u][0], xb[u][1]); }
    }
  } else {
    uint4 wb[U][3], xb[U][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = warp + u * NW;
      if (i < cnt) {
        const uint8_t* p = w + (size_t)(beg + i) * 1536 + lane * 16;
        wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
        if (STEP >= 2) { int kb = (beg + i) & (KB - 1); xb[u][0] = ldg_x(xrow + kb * 64); xb[u][1] = ldg_x(xrow + kb * 64 + 8); }
      }
    }
    for (int i0 = warp; i0 < cnt; i0 += U * NW) {
#pragma unroll
      for (int u = 0; u < U; u++) {
        int i = i0 + u * NW;
        if (i < cnt) {
          uint4 w0[3] = {wb[u][0], wb[u][1], wb[u][2]};
          uint4 x0 = xb[u][0], x1 = xb[u][1];
          int in = i + U * NW;
          if (in < cnt) {
            const uint8_t* p = w + (size_t)(beg + in) * 1536 + lane * 16;
            wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
            if (STEP >= 2) { int kb = (beg + in) & (KB - 1); xb[u][0] = ldg_x(xrow + kb * 64); xb[u][1] = ldg_x(xrow + kb * 64 + 8); }
          }
          consume(i, w0, x0, x1);
        }
      }
    }
  }
  if (STEP >= 4) {
    int nseg = cnt >> kbs;
    flush(nseg);
    __syncthreads();
    if (threadIdx.x < nseg * 16) {
      int sg = threadIdx.x >> 4, r = threadIdx.x & 15;
      float v = 0.f;
#pragma unroll
      for (int ww = 0; ww < 16; ww++) v += wsl[ww][sg][r];
      out[((beg >> kbs) + sg) * 16 + r] = __float2bfloat16(v);
    }
  } else {
    if (STEP >= 2) xx = __float_as_uint(acc[0] + acc[1] + acc[2] + acc[3]);
    if (xx == 0x12345678u) sink[0] = xx;
  }
}
}  // namespace bk
void build_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor sink, int64_t S, int64_t KB, int64_t base, int64_t step, int64_t U, int64_t batch) {
  auto st = at::cuda::getCurrentCUDAStream();
  int kbs = 31 - __builtin_clz((int)KB);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  unsigned* sk = (unsigned*)sink.data_ptr();
  uint32_t b4 = (uint32_t)base * 0x01010101u;
#define BK(s, u, b) if (step == s && U == u && batch == b) { bk::kern<s, u, b><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, b4, sk); return; }
  BK(0, 2, 0) BK(0, 4, 0) BK(0, 2, 1) BK(0, 4, 1)
  BK(2, 2, 0) BK(2, 4, 0) BK(2, 2, 1) BK(2, 4, 1)
  BK(4, 2, 0) BK(4, 3, 0) BK(4, 4, 0) BK(4, 2, 1) BK(4, 4, 1)
  TORCH_CHECK(false, "bad build config");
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
# Work decomposition


def plan_ctas(S, KB, G, split):
    """Per CTA (su0, sn, ds0, dn). split=False: whole strips only (q or q+1 per CTA). split=True:
    strips [q*G, S) are split evenly in (strip, kb) order and done first, then q owned strips."""
    out = []
    if not split:
        q, R = divmod(S, G)
        s0 = 0
        for c in range(G):
            n = q + (1 if c < R else 0)
            out.append((0, 0, s0, n))
            s0 += n
    else:
        q, R = divmod(S, G)
        T = R * KB
        for c in range(G):
            u0, u1 = (c * T) // G, ((c + 1) * T) // G
            out.append(((q * G) * KB + u0, u1 - u0, c * q, q))
    return out


def cta_segments(ci, KB):
    su0, sn, ds0, dn = ci
    segs = []
    if sn > 0:
        for s_ in range(su0 // KB, (su0 + sn - 1) // KB + 1):
            a = max(su0, s_ * KB) - s_ * KB
            b = min(su0 + sn, (s_ + 1) * KB) - s_ * KB
            segs.append((s_, a, b))
    for j in range(dn):
        segs.append((ds0 + j, 0, KB))
    return segs


LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler", "router"]
U_DEFAULT = int(os.environ.get("U6", "2"))


def make_plan(st, name, S, split):
    G = st["G"]
    dev = st["ws"].device
    comp = st["comp"][name]
    KB = comp[0]["KB"]
    ctas = plan_ctas(S, KB, G, split)
    nparts = [0] * S
    owner_c = torch.full((S * KB,), -1, dtype=torch.int64)
    owner_j = torch.zeros(S * KB, dtype=torch.int64)
    for c, ci in enumerate(ctas):
        segs = cta_segments(ci, KB)
        assert len(segs) <= 8
        for j, (s_, a, b) in enumerate(segs):
            nparts[s_] += 1
            owner_c[s_ * KB + a:s_ * KB + b] = c
            owner_j[s_ * KB + a:s_ * KB + b] = j
    assert int((owner_c < 0).sum()) == 0
    keys = torch.cat([cp["keys"] for cp in comp]).cpu()
    recs = torch.cat([cp["recs"] for cp in comp]).cpu()
    keep = keys < S * KB
    keys, recs = keys[keep], recs[keep]
    ec, ej = owner_c[keys], owner_j[keys]
    order = torch.argsort(ec, stable=True)
    ec, ej, recs = ec[order], ej[order], recs[order]
    counts = torch.bincount(ec, minlength=G)
    emax = max(1, int(counts.max()) if ec.numel() else 1)
    tab = torch.zeros((G, emax, 2), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(ec.numel()) - start[ec]
    rx = recs[:, 0].long() & 0xFFFFFFFF
    row, col = rx & 0xFFFF, rx >> 16
    tab[ec, pos, 0] = (row & 15) | (ej << 8) | (col << 16)
    tab[ec, pos, 1] = recs[:, 1].long() & 0xFFFFFFFF
    tab32 = torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32)
    return dict(S=S, scheme=1 if split else 0, nparts=torch.tensor(nparts, dtype=torch.int32, device=dev),
                esc=tab32.contiguous().to(dev), emax=emax)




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


def _time(graphs, reps=40):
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
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    sig = """(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
             torch::Tensor nparts, torch::Tensor esc, int64_t emax, torch::Tensor dbg, int64_t N, int64_t base,
             int64_t base2, int64_t S, int64_t scheme, int64_t G, int64_t U);"""
    e8 = load_inline("probe2_v8", cpp_sources="void skinny6_v8" + sig, cuda_sources=V8_SRC, functions=["skinny6_v8"],
                     extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    e9 = load_inline("probe2_v9", cpp_sources="void skinny6_v9" + sig, cuda_sources=V9_SRC, functions=["skinny6_v9"],
                     extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    ebk = load_inline("probe2_bk", cpp_sources="void build_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor sink, int64_t S, int64_t KB, int64_t base, int64_t step, int64_t U, int64_t batch);",
                      cuda_sources=BK_SRC, functions=["build_run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    print(f"compiled {time.time() - t0:.0f}s", flush=True)
    st = {"G": G, "plans": {}, "comp": {}}
    for name in ["o", "pooler", "qkv_gate"]:
        st["comp"][name] = [compress_bf16(weights[name])]
    st["ws"] = torch.zeros(512 * 32 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    empty = torch.zeros(0, dtype=torch.uint8, device=dev)
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    for name in ["o", "pooler", "qkv_gate"]:
        comp = st["comp"][name][0]
        S, KB, K, N = comp["S"], comp["KB"], comp["K"], comp["N"]
        plan_dp = make_plan(st, name, S, False)
        plan_sp = make_plan(st, name, S, True)
        xin = torch.randn(1, K, device=dev).to(torch.bfloat16)
        o_ = torch.empty((1, N), dtype=torch.bfloat16, device=dev)
        cfgs = []
        for step, U, batch in [(0, 2, 0), (0, 4, 0), (0, 2, 1), (0, 4, 1), (2, 2, 0), (2, 4, 0), (2, 2, 1), (2, 4, 1),
                               (4, 2, 0), (4, 3, 0), (4, 4, 0), (4, 2, 1), (4, 4, 1)]:
            cfgs.append((f"b{step}u{U}{'B' if batch else 'R'}", lambda step=step, U=U, batch=batch: ebk.build_run(
                comp["units"], xin, o_, sink, S, KB, comp["base"], step, U, batch)))
        for pl, nm in [(plan_dp, "dp"), (plan_sp, "sp")]:
            cfgs.append((f"v8{nm}U2", lambda pl=pl: e8.skinny6_v8(comp["units"], empty, xin, o_, st["ws"], st["cnt"], pl["nparts"], pl["esc"], pl["emax"], dbg, N, comp["base"], 0, pl["S"], pl["scheme"], G, 2)))
            for U in (2, 3, 4):
                cfgs.append((f"v9{nm}U{U}", lambda pl=pl, U=U: e9.skinny6_v9(comp["units"], empty, xin, o_, st["ws"], st["cnt"], pl["nparts"], pl["esc"], pl["emax"], dbg, N, comp["base"], 0, pl["S"], pl["scheme"], G, U)))
        wt = weights[name]
        cfgs.append(("cublas", lambda: torch.mm(xin, wt.t())))
        gs = [_graph(f) for _, f in cfgs] + [gfix]
        ts = _time(gs)
        fixed = ts[-1]
        res = [(n, t - fixed) for (n, _), t in zip(cfgs, ts[:-1])]
        for i in range(0, len(res), 7):
            print(f"{name} m=1 | " + " | ".join(f"{n} {t:.2f}" for n, t in res[i:i + 7]), flush=True)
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
