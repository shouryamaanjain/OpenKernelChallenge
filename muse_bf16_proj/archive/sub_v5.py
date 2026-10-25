# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v2: skinny path for m <= 32, cuBLAS above).

Weights are stored at 12 bits per BF16 value, losslessly: the low byte verbatim (exponent LSB +
7 mantissa bits) and a 4-bit code for the high byte (sign + exponent >> 1), which covers 8
consecutive values of exponent >> 1 per sign (16 octaves). Values outside that window (about 1
in 7000 for these weights) are escapes: their code decodes to sign * 2^(2*base-127) and an
exact correction x * w - x * v is applied from a sorted escape list. The router's FP32 weights
run as a BF16 hi + lo pair (both compressed the same way) with FP32 accumulation.
"""

from typing import TypedDict

import os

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
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace tk {
#ifdef NOFENCE
#define SK_FENCE() do {} while (0)
#elif defined(ACQREL_FENCE)
#define SK_FENCE() asm volatile("fence.acq_rel.gpu;" ::: "memory")
#else
#define SK_FENCE() __threadfence()
#endif

constexpr int MAXSEG = 32;
constexpr int RS = 20;   // row stride (floats) of a segment accumulator [tok][RS]
constexpr int NC = 14;   // consumer warps; warp 0 = producer, warp 1 = reducer
constexpr int NTHREADS = (NC + 2) * 32;
constexpr int UNIT_BYTES = 1536;

struct Params {
  const uint8_t* w;
  const uint8_t* w2;
  const __nv_bfloat16* x;
  void* out;
  float* ws;
  int* cnt;
  const int* nparts;
  const uint2* esc;
  int emax;
  long long* dbg;
  int m, N, K, KB, kbs;
  uint32_t base4, base4b;
  int S, q, R;
  int nslot, ub;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint64_t* b, uint32_t phase) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
  return ok != 0;
}
__device__ __noinline__ void mbar_wait_dbg(uint64_t* b, uint32_t phase, int tag) {
  long long n = 0;
  while (!mbar_try(b, phase)) {
    if (++n == (1ll << 22)) {
      printf("HANG cta %d thread %d tag %d bar %u phase %u\n", blockIdx.x, threadIdx.x, tag, smem_u32(b), phase);
    }
  }
}
#ifdef SKDEBUG
#define mbar_wait(b, ph) mbar_wait_dbg(b, ph, __LINE__)
#else
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT%=;\n}\n"
      :: "r"(smem_u32(b)), "r"(phase) : "memory");
}
#endif
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf16bits(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ long long gtimer() {
  long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

struct Range { int u0, u1, nsplit_segs, nunits, nsegs; };

// dpsplit: strips [q*G, S) split evenly over the CTAs in (strip, kb) order and done first, then
// CTA c owns strips [c*q, (c+1)*q) over all of K.
__device__ __forceinline__ Range cta_range(const Params& p, int c, int G) {
  Range r;
  const long T = (long)p.R << p.kbs;
  r.u0 = (int)((c * T) / G);
  r.u1 = (int)(((c + 1) * T) / G);
  r.nsplit_segs = r.u1 > r.u0 ? (((r.u1 - 1) >> p.kbs) - (r.u0 >> p.kbs) + 1) : 0;
  r.nunits = (r.u1 - r.u0) + (p.q << p.kbs);
  r.nsegs = r.nsplit_segs + p.q;
  return r;
}
__device__ __forceinline__ void unit_info(const Params& p, const Range& r, int c, int i, int& uidx, int& kb, int& j) {
  const int nsplit = r.u1 - r.u0;
  if (i < nsplit) {
    const int u = r.u0 + i;
    const int sl = u >> p.kbs;
    kb = u & (p.KB - 1);
    uidx = ((p.q * (int)gridDim.x + sl) << p.kbs) + kb;
    j = sl - (r.u0 >> p.kbs);
  } else {
    const int i2 = i - nsplit;
    const int sl = i2 >> p.kbs;
    kb = i2 & (p.KB - 1);
    uidx = ((c * p.q + sl) << p.kbs) + kb;
    j = r.nsplit_segs + sl;
  }
}
__device__ __forceinline__ void seg_info(const Params& p, const Range& r, int c, int j, int& strip) {
  if (j < r.nsplit_segs) strip = p.q * gridDim.x + (r.u0 >> p.kbs) + j;
  else strip = c * p.q + (j - r.nsplit_segs);
}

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

__device__ __forceinline__ void flush1(float (&acc)[4], float* sa, int lane) {
  const int g = lane >> 2, c = lane & 3;
#pragma unroll
  for (int e = 0; e < 2; e++) {
    const int tok = c * 2 + e;
    atomicAdd(&sa[tok * RS + g], acc[e]);
    atomicAdd(&sa[tok * RS + g + 8], acc[2 + e]);
  }
  acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
}

template <bool F32OUT>
__device__ __forceinline__ void store_row16(void* out, int N, int tok, int strip, const float* v) {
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

template <bool DUAL, bool F32OUT>
__global__ void __launch_bounds__(NTHREADS, 1) skinny_tma(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)p.nslot * NC * p.ub);
  const int xst = p.K + 8;
  float* segacc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(xs) + ((p.m * xst * 2 + 127) & ~127));
  uint64_t* full = reinterpret_cast<uint64_t*>(segacc + MAXSEG * 8 * RS);
  uint64_t* empty = full + p.nslot;
  uint64_t* xbar = empty + p.nslot;
  __shared__ int seg_arrive[MAXSEG];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x;
  const Range r = cta_range(p, c, gridDim.x);
  if (p.dbg && tid == 0) p.dbg[c * 16 + 0] = gtimer();
  if (tid == 0) {
    for (int s = 0; s < p.nslot; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], NC); }
    mbar_init(xbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < r.nsegs * 8 * RS; i += NTHREADS) segacc[i] = 0.f;
  if (tid < MAXSEG) seg_arrive[tid] = 0;
  __syncthreads();

  if (warp == 0) {
    // producer: one round = NC consecutive units of this CTA's sequence (one or two contiguous runs)
    if (lane == 0) {
      mbar_expect_tx(xbar, p.m * p.K * 2);
      for (int t = 0; t < p.m; t++) bulk_g2s(xs + t * xst, p.x + (size_t)t * p.K, p.K * 2, xbar);
      const int nsplit = r.u1 - r.u0;
      const long split_base = ((long)p.q * gridDim.x << p.kbs) + r.u0;
      const long dp_base = (long)(c * p.q) << p.kbs;
      const int nrounds = (r.nunits + NC - 1) / NC;
      int slot = 0;
      uint32_t ph = 0;
      for (int rr = 0; rr < nrounds; rr++) {
        if (rr >= p.nslot) mbar_wait(&empty[slot], ph ^ 1);
        const int a = rr * NC;
        const int b = min(a + NC, r.nunits);
        mbar_expect_tx(&full[slot], (b - a) * p.ub);
        uint8_t* dst = ring + (size_t)slot * NC * p.ub;
        int i = a;
        while (i < b) {
          long src;
          int n;
          if (i < nsplit) { src = split_base + i; n = min(b, nsplit) - i; }
          else { src = dp_base + (i - nsplit); n = b - i; }
          bulk_g2s(dst + (i - a) * UNIT_BYTES, p.w + src * UNIT_BYTES, n * UNIT_BYTES, &full[slot]);
          if (DUAL) bulk_g2s(dst + NC * UNIT_BYTES + (i - a) * UNIT_BYTES, p.w2 + src * UNIT_BYTES, n * UNIT_BYTES, &full[slot]);
          i += n;
        }
        if (++slot == p.nslot) { slot = 0; ph ^= 1; }
      }
      if (p.dbg) p.dbg[c * 16 + 10] = gtimer();
    }
  } else if (warp == 1) {
    // reducer
    int my_strip = 0, my_np = 1;
    if (lane < r.nsegs) {
      seg_info(p, r, c, lane, my_strip);
      my_np = p.nparts[my_strip];
    }
    uint2 recs[4];
    const int ne = p.emax < 128 ? p.emax : 128;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int e = q * 32 + lane;
      recs[q] = e < ne ? p.esc[(size_t)c * p.emax + e] : make_uint2(0xffffffffu, 0u);
    }
    mbar_wait(xbar, 0);
#ifdef NOESC
    if (p.emax > 1000000)
#endif
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint2 rec = recs[q];
      if (rec.x != 0xffffffffu) {
        const int row = int(rec.x & 0xFF);
        const int jsel = int((rec.x >> 8) & 0xFF);
        const int col = int(rec.x >> 16);
        const float wv = bf16bits(rec.y & 0xFFFF), vv = bf16bits(rec.y >> 16);
        float* sa = segacc + jsel * 8 * RS;
        for (int t = 0; t < p.m; t++) {
          const float xv = __bfloat162float(xs[t * xst + col]);
          atomicAdd(&sa[t * RS + row], xv * wv - xv * vv);
        }
      }
    }
    for (int e = 128 + lane; e < p.emax; e += 32) {  // rare overflow
      const uint2 rec = p.esc[(size_t)c * p.emax + e];
      if (rec.x != 0xffffffffu) {
        const int row = int(rec.x & 0xFF);
        const int jsel = int((rec.x >> 8) & 0xFF);
        const int col = int(rec.x >> 16);
        const float wv = bf16bits(rec.y & 0xFFFF), vv = bf16bits(rec.y >> 16);
        float* sa = segacc + jsel * 8 * RS;
        for (int t = 0; t < p.m; t++) {
          const float xv = __bfloat162float(xs[t * xst + col]);
          atomicAdd(&sa[t * RS + row], xv * wv - xv * vv);
        }
      }
    }
    if (p.dbg && lane == 0) p.dbg[c * 16 + 1] = gtimer();
    const int tok = lane;
    int j = 0;
    while (j < r.nsegs) {
      if (lane == 0) {
        while (atomicAdd(&seg_arrive[j], 0) < NC) __nanosleep(32);
      }
      __syncwarp();
      __threadfence_block();
      const int strip = __shfl_sync(0xffffffffu, my_strip, j);
      int np = __shfl_sync(0xffffffffu, my_np, j);
#ifdef NOREDUCE
      np = 1;
#endif
      if (np == 1) {
        const float* sa = segacc + j * 8 * RS;
        if (tok < p.m) store_row16<F32OUT>(p.out, p.N, tok, strip, sa + tok * RS);
        j++;
        continue;
      }
      const unsigned splitmask = __ballot_sync(0xffffffffu, lane < r.nsegs && my_np > 1);
      int jb = j + 1;
      if (lane == 0) {
        while (jb < r.nsegs && ((splitmask >> jb) & 1) && atomicAdd(&seg_arrive[jb], 0) >= NC) jb++;
      }
      jb = __shfl_sync(0xffffffffu, jb, 0);
      __threadfence_block();
      for (int jj = j; jj < jb; jj++) {
        const int sj = __shfl_sync(0xffffffffu, my_strip, jj);
        const float* sa = segacc + jj * 8 * RS;
        float* wsp = p.ws + (size_t)sj * 32 * 16;
        if (tok < p.m) {
#pragma unroll
          for (int q = 0; q < 4; q++)
            atomicAdd(reinterpret_cast<float4*>(wsp + tok * 16 + 4 * q),
                      make_float4(sa[tok * RS + 4 * q], sa[tok * RS + 4 * q + 1], sa[tok * RS + 4 * q + 2],
                                  sa[tok * RS + 4 * q + 3]));
        }
      }
      SK_FENCE();
      __syncwarp();
      const int nb = jb - j;
      const int lstrip = __shfl_sync(0xffffffffu, my_strip, (j + lane) & 31);
      const int lnp = __shfl_sync(0xffffffffu, my_np, (j + lane) & 31);
      bool last = false;
      if (lane < nb) last = atomicAdd(&p.cnt[lstrip], 1) == lnp - 1;
      unsigned lastmask = __ballot_sync(0xffffffffu, last);
      if (lastmask) {
        SK_FENCE();
        while (lastmask) {
          const int l = __ffs(lastmask) - 1;
          lastmask &= lastmask - 1;
          const int sj = __shfl_sync(0xffffffffu, lstrip, l);
          float* wsp = p.ws + (size_t)sj * 32 * 16;
          if (tok < p.m) {
            float vals[16];
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const float4 f = __ldcg(reinterpret_cast<const float4*>(wsp + tok * 16 + 4 * q));
              vals[4 * q] = f.x; vals[4 * q + 1] = f.y; vals[4 * q + 2] = f.z; vals[4 * q + 3] = f.w;
              __stcg(reinterpret_cast<float4*>(wsp + tok * 16 + 4 * q), make_float4(0.f, 0.f, 0.f, 0.f));
            }
            store_row16<F32OUT>(p.out, p.N, tok, sj, vals);
          }
          if (lane == 0) atomicExch(&p.cnt[sj], 0);
        }
      }
      if (p.dbg && lane == 0 && j == 0) p.dbg[c * 16 + 7] = gtimer();
      j = jb;
    }
    if (p.dbg && lane == 0) p.dbg[c * 16 + 5] = gtimer();
  } else {
    // consumers
    const int cw = warp - 2;
    const int g = lane >> 2, cc = lane & 3;
    const int tok = g < p.m ? g : p.m - 1;
    const __nv_bfloat16* xrow = xs + tok * xst + cc * 16;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int cur = -1, next_arrive = 0;
    int slot = 0;
    uint32_t ph = 0;
    mbar_wait(xbar, 0);
    const int nrounds = (r.nunits + NC - 1) / NC;
    for (int rr = 0; rr < nrounds; rr++) {
      const int i = rr * NC + cw;
      int uidx = 0, kb = 0, j = cur;
      if (i < r.nunits) unit_info(p, r, c, i, uidx, kb, j);
      if (j != cur) {
        if (cur >= 0) {
          flush1(acc, segacc + cur * 8 * RS, lane);
          __syncwarp();
        }
        if (lane == 0) {
          __threadfence_block();
          for (int a = next_arrive; a < j; a++) atomicAdd(&seg_arrive[a], 1);
        }
        next_arrive = j;
        cur = j;
      }
      mbar_wait(&full[slot], ph);
      if (p.dbg && lane == 0) {
        const long long tnow = gtimer();
        if (rr == 0) atomicMin((unsigned long long*)&p.dbg[c * 16 + 8], (unsigned long long)tnow);
        atomicMax((unsigned long long*)&p.dbg[c * 16 + 9], (unsigned long long)tnow);
      }
      if (i < r.nunits) {
        const uint4* up = reinterpret_cast<const uint4*>(ring + (size_t)slot * NC * p.ub + cw * UNIT_BYTES) + lane;
        uint4 wv[3] = {up[0], up[32], up[64]};
        uint4 wv2[3];
        if (DUAL) {
          const uint4* up2 = up + NC * UNIT_BYTES / 16;
          wv2[0] = up2[0]; wv2[1] = up2[32]; wv2[2] = up2[64];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[slot]);
        const uint4* xr = reinterpret_cast<const uint4*>(xrow + kb * 64);
        const uint4 x0 = xr[0], x1 = xr[1];
#ifndef NOCOMPUTE
        unit_mma1(acc, wv, x0, x1, p.base4);
        if (DUAL) unit_mma1(acc, wv2, x0, x1, p.base4b);
#else
        acc[0] += __uint_as_float(wv[0].x & 0x3f000000u) + __uint_as_float(x0.x & 0x3f000000u);
#endif
      } else {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[slot]);
      }
      if (++slot == p.nslot) { slot = 0; ph ^= 1; }
    }
    if (cur >= 0) {
      flush1(acc, segacc + cur * 8 * RS, lane);
      __syncwarp();
    }
    if (lane == 0) {
      __threadfence_block();
      for (int a = next_arrive; a < r.nsegs; a++) atomicAdd(&seg_arrive[a], 1);
      if (p.dbg) p.dbg[c * 16 + 2 + (cw == 0 ? 0 : 1)] = gtimer();
    }
  }
}

}  // namespace tk

void skinny_tma(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                torch::Tensor nparts, torch::Tensor esc, int64_t emax, torch::Tensor dbg, int64_t N, int64_t base,
                int64_t base2, int64_t S, int64_t G, int64_t MAXRING) {
  tk::Params p;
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
  p.q = S / G;
  p.R = S % G;
  const bool dual = p.w2 != nullptr;
  const bool f32 = out.scalar_type() == torch::kFloat32;
  p.ub = dual ? 2 * tk::UNIT_BYTES : tk::UNIT_BYTES;
  const int smem_max = 225 * 1024;
  const int fixed = ((p.m * (p.K + 8) * 2 + 127) & ~127) + tk::MAXSEG * 8 * tk::RS * 4 + 16 + 1024;
  // max units per CTA
  const long T = (long)p.R * p.KB;
  const int maxu = (int)((T + G - 1) / G) + p.q * p.KB;
  // ring of rounds (NC units each)
  const int rbytes = tk::NC * p.ub;
  int nslot = (smem_max - fixed) / (rbytes + 16);
  const int need = (maxu + tk::NC - 1) / tk::NC;
  if (nslot > need) nslot = need;
  if (nslot > MAXRING) nslot = MAXRING;
  if (nslot < 1) nslot = 1;
  p.nslot = nslot;
  const int smem = nslot * rbytes + ((p.m * (p.K + 8) * 2 + 127) & ~127) + tk::MAXSEG * 8 * tk::RS * 4 + (2 * nslot + 1) * 8;
  TORCH_CHECK(smem <= smem_max, "smem");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(tk::skinny_tma<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);
    cudaFuncSetAttribute(tk::skinny_tma<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);
    cudaFuncSetAttribute(tk::skinny_tma<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);
    init = true;
  }
  if (dual) tk::skinny_tma<true, true><<<G, tk::NTHREADS, smem, st>>>(p);
  else if (f32) tk::skinny_tma<false, true><<<G, tk::NTHREADS, smem, st>>>(p);
  else tk::skinny_tma<false, false><<<G, tk::NTHREADS, smem, st>>>(p);
}
"""

CPP_SRC = """
void skinny_tma(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                torch::Tensor nparts, torch::Tensor esc, int64_t emax, torch::Tensor dbg, int64_t N, int64_t base,
                int64_t base2, int64_t S, int64_t G, int64_t MAXRING);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline("muse_proj_v5" + ("_dbg" if os.environ.get("SKDEBUG") else "") + os.environ.get("SKFLAGS", "").replace(",", "_"), cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["skinny_tma"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"] + (["-DSKDEBUG"] if os.environ.get("SKDEBUG") else []) + [f"-D{f}" for f in os.environ.get("SKFLAGS", "").split(",") if f], verbose=False)
    return _ext


# ----------------------------------------------------------------------------------------------
# Compression


def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S*KB*1536], base, escapes (keys sorted, recs int32 [E, 2])."""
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
    keys = (rows // 16).long() * KB + (cols // 64).long()  # (strip, kb) unit index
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


def escape_tables(comp_list):
    """Merged escapes of comp_list (same shape), sorted by unit; offsets [S*KB + 1]."""
    S, KB = comp_list[0]["S"], comp_list[0]["KB"]
    keys = torch.cat([c["keys"] for c in comp_list])
    recs = torch.cat([c["recs"] for c in comp_list])
    order = torch.argsort(keys, stable=True)
    keys, recs = keys[order], recs[order]
    counts = torch.bincount(keys, minlength=S * KB)
    off = torch.zeros(S * KB + 1, dtype=torch.int64, device=keys.device)
    off[1:] = torch.cumsum(counts, 0)
    if recs.numel() == 0:
        recs = torch.zeros((1, 2), dtype=torch.int32, device=keys.device)
    return off.to(torch.int32).contiguous(), recs.contiguous()


# ----------------------------------------------------------------------------------------------
# Work decomposition (mirrors cta_range / seg_info in the kernel)


def plan_segments(S, KB, G, scheme, Kp):
    """Per CTA, its segments (strip, kb0, kb1) in processing order."""
    per = []
    if scheme == 0:
        q, R = divmod(S, G)
        T = R * KB
        for c in range(G):
            u0, u1 = (c * T) // G, ((c + 1) * T) // G
            lst, u = [], u0
            while u < u1:
                s_, kb0 = divmod(u, KB)
                kb1 = min(KB, kb0 + (u1 - u))
                lst.append((q * G + s_, kb0, kb1))
                u += kb1 - kb0
            for jj in range(q):
                lst.append((c * q + jj, 0, KB))
            per.append(lst)
    else:
        P = KB // Kp
        T = S * KB
        for c in range(G):
            u0, u1 = (c * T) // G, ((c + 1) * T) // G
            lst, u = [], u0
            while u < u1:
                run, b_ = divmod(u, P)
                pp, s_ = divmod(run, S)
                b1 = min(P, b_ + (u1 - u))
                lst.append((s_, pp * P + b_, pp * P + b1))
                u += b1 - b_
            per.append(lst)
    return per


LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler", "router"]
import os
U1 = int(os.environ.get("U1", "4"))
MAXRING = int(os.environ.get("MAXRING", "64"))


def default_cfg(layer, MT, S, KB):
    """(scheme, Kp, NW) for the skinny path."""
    dual = layer == "router"
    if MT == 4:
        return (1, 4, 7, 2 if dual else 3) if KB >= 64 else (0, 1, 7, 3)
    if MT == 2:
        return (1, 2, 15, 2) if KB >= 64 else (0, 1, 15, 3)
    return (0, 1, 15, 3 if dual else U1)


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    st = {"G": G, "plans": {}, "comp": {}, "esc": {}}
    for name in ["qkv_gate", "o", "pooler", "unpooler"]:
        st["comp"][name] = [compress_bf16(weights[name])]
        st[name] = weights[name].contiguous()
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["comp"]["router"] = [compress_bf16(hi), compress_bf16(lo)]
    st["router"] = r
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["ws"] = torch.zeros(512 * 32 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    st["empty"] = torch.zeros(0, dtype=torch.uint8, device=dev)
    st["dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    for name in LAYER_NAMES:
        comp = st["comp"][name]
        KB = comp[0]["KB"]
        for MT in (1, 2, 4):
            S = 64 if (name == "unpooler" and MT == 1) else comp[0]["S"]
            scheme, kp, nw, u = default_cfg(name, MT, S, KB)
            set_plan(st, name, MT, S, KB, scheme, kp, nw, u)
    _get_ext()
    return st


def set_plan(st, name, MT, S, KB, scheme, kp, nw, u):
    G = st["G"]
    dev = st["ws"].device
    comp = st["comp"][name]
    per = plan_segments(S, KB, G, scheme, kp)
    assert max(len(l) for l in per) <= 32
    nparts = [0] * S
    owner_c = torch.full((S * KB,), -1, dtype=torch.int64)
    owner_j = torch.zeros(S * KB, dtype=torch.int64)
    for c, lst in enumerate(per):
        for j, (s_, a, b) in enumerate(lst):
            nparts[s_] += 1
            owner_c[s_ * KB + a:s_ * KB + b] = c
            owner_j[s_ * KB + a:s_ * KB + b] = j
    assert int((owner_c < 0).sum()) == 0
    keys = torch.cat([cp["keys"] for cp in comp]).cpu()
    recs = torch.cat([cp["recs"] for cp in comp]).cpu()
    keep = keys < S * KB
    keys, recs = keys[keep], recs[keep]
    ec = owner_c[keys]
    ej = owner_j[keys]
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
    row = rx & 0xFFFF
    col = rx >> 16
    tab[ec, pos, 0] = (row & 15) | (ej << 8) | (col << 16)
    tab[ec, pos, 1] = recs[:, 1].long() & 0xFFFFFFFF
    tab = tab.to(torch.int64)
    tab32 = (tab & 0xFFFFFFFF).to(torch.int64)
    tab32 = torch.where(tab32 >= 2**31, tab32 - 2**32, tab32).to(torch.int32)
    st["plans"][(name, MT)] = dict(
        scheme=scheme, Kp=kp, NW=nw, U=u, S=S,
        nparts=torch.tensor(nparts, dtype=torch.int32, device=dev),
        esc=tab32.contiguous().to(dev), emax=emax)


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    if m <= 8:
        plan = st["plans"][(layer, 1)]
        comp = st["comp"][layer]
        dual = len(comp) == 2
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _get_ext().skinny_tma(comp[0]["units"], comp[1]["units"] if dual else st["empty"], x, out, st["ws"], st["cnt"],
                              plan["nparts"], plan["esc"], plan["emax"], st["dbg"], n, comp[0]["base"],
                              comp[1]["base"] if dual else 0, plan["S"], st["G"], MAXRING)
        return out
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
