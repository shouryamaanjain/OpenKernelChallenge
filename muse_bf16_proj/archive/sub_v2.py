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

namespace sk {

constexpr int MAXSEG = 32;
constexpr int UNIT_BYTES = 1536;
constexpr int RS = 20;  // row stride (floats) of a segment accumulator [tok][RS]

struct Params {
  const uint8_t* w;
  const uint8_t* w2;
  const __nv_bfloat16* x;
  void* out;
  float* ws;
  int* cnt;
  const int* nparts;   // [S] contributors per strip (1: owner stores directly)
  const int* esc_off;  // [S*KB + 1] escape offsets in (strip, kb) order
  const uint2* esc;    // {row | col << 16, wbits | vbits << 16}
  int m, N, K, KB;
  uint32_t base4, base4b;
  int S, q, R, P, Kp;  // decomposition
};

// ---------------------------------------------------------------- decomposition (arithmetic)
// scheme 0 (dpsplit): strips [q*G, S) split evenly over the G CTAs in (strip, kb) order and done
// first, then CTA c owns strips [c*q, (c+1)*q) over all of K.
// scheme 1 (kpart): units ordered (k-part, strip, kb-in-part) split evenly over the CTAs.
struct Range {
  int u0, u1;       // unit range (split part for scheme 0)
  int nsplit_segs;  // scheme 0
  int nunits, nsegs;
};

template <int SCHEME>
__device__ __forceinline__ Range cta_range(const Params& p, int c, int G) {
  Range r;
  if (SCHEME == 0) {
    const long T = (long)p.R * p.KB;
    r.u0 = (int)((c * T) / G);
    r.u1 = (int)(((c + 1) * T) / G);
    r.nsplit_segs = r.u1 > r.u0 ? ((r.u1 - 1) / p.KB - r.u0 / p.KB + 1) : 0;
    r.nunits = (r.u1 - r.u0) + p.q * p.KB;
    r.nsegs = r.nsplit_segs + p.q;
  } else {
    const long T = (long)p.S * p.KB;
    r.u0 = (int)((c * T) / G);
    r.u1 = (int)(((c + 1) * T) / G);
    r.nsplit_segs = 0;
    r.nunits = r.u1 - r.u0;
    r.nsegs = r.u1 > r.u0 ? ((r.u1 - 1) / p.P - r.u0 / p.P + 1) : 0;
  }
  return r;
}

// unit i of this CTA -> (unit index strip*KB + kb, kb, segment j)
template <int SCHEME>
__device__ __forceinline__ void unit_info(const Params& p, const Range& r, int c, int i, int& uidx, int& kb, int& j) {
  if (SCHEME == 0) {
    const int nsplit = r.u1 - r.u0;
    if (i < nsplit) {
      const int u = r.u0 + i;
      const int sl = u / p.KB;
      kb = u - sl * p.KB;
      uidx = (p.q * gridDim.x + sl) * p.KB + kb;
      j = sl - r.u0 / p.KB;
    } else {
      const int i2 = i - nsplit;
      const int sl = i2 / p.KB;
      kb = i2 - sl * p.KB;
      uidx = (c * p.q + sl) * p.KB + kb;
      j = r.nsplit_segs + sl;
    }
  } else {
    const int u = r.u0 + i;
    const int run = u / p.P;           // p*S + s
    const int b = u - run * p.P;
    const int pp = run / p.S;
    const int s = run - pp * p.S;
    kb = pp * p.P + b;
    uidx = s * p.KB + kb;
    j = run - r.u0 / p.P;
  }
}

template <int SCHEME>
__device__ __forceinline__ void seg_info(const Params& p, const Range& r, int c, int j, int& strip, int& kb0, int& kb1) {
  if (SCHEME == 0) {
    if (j < r.nsplit_segs) {
      const int sl = r.u0 / p.KB + j;
      strip = p.q * gridDim.x + sl;
      kb0 = j == 0 ? r.u0 - sl * p.KB : 0;
      kb1 = j == r.nsplit_segs - 1 ? (r.u1 - 1) - sl * p.KB + 1 : p.KB;
    } else {
      strip = c * p.q + (j - r.nsplit_segs);
      kb0 = 0;
      kb1 = p.KB;
    }
  } else {
    const int run = r.u0 / p.P + j;
    const int pp = run / p.S;
    strip = run - pp * p.S;
    kb0 = j == 0 ? r.u0 - run * p.P + pp * p.P : pp * p.P;
    kb1 = j == r.nsegs - 1 ? (r.u1 - 1) - run * p.P + pp * p.P + 1 : pp * p.P + p.P;
  }
}

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ uint4 ldg_w(const uint8_t* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 r;
  asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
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

// One 16x64 unit: lane (g, c) holds rows g, g+8 at physical k = 16c + [0, 16). mma k16 step s uses
// physical 16c + 4s + {0,1,2,3} for logical {2c, 2c+1, 2c+8, 2c+9} (the same map for x).
template <int MT>
__device__ __forceinline__ void unit_mma(float (&acc)[MT][4], const uint4 (&wv)[3], const uint4 (&xv)[MT][2],
                                         uint32_t base4) {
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

template <int MT>
struct Buf {
  uint4 w[3];
  uint4 w2[3];
  uint4 x[MT][2];
  int j;
};

template <int MT, bool DUAL, int SCHEME>
__device__ __forceinline__ void load_unit(Buf<MT>& b, const Params& p, const Range& r, int c, int i, int lane) {
  if (i < r.nunits) {
    int uidx, kb;
    unit_info<SCHEME>(p, r, c, i, uidx, kb, b.j);
    const uint8_t* wp = p.w + (size_t)uidx * UNIT_BYTES + lane * 16;
    b.w[0] = ldg_w(wp); b.w[1] = ldg_w(wp + 512); b.w[2] = ldg_w(wp + 1024);
    if constexpr (DUAL) {
      const uint8_t* wp2 = p.w2 + (size_t)uidx * UNIT_BYTES + lane * 16;
      b.w2[0] = ldg_w(wp2); b.w2[1] = ldg_w(wp2 + 512); b.w2[2] = ldg_w(wp2 + 1024);
    }
    const int g = lane >> 2, cc = lane & 3;
#pragma unroll
    for (int t = 0; t < MT; t++) {
      int tok = t * 8 + g;
      tok = tok < p.m ? tok : p.m - 1;
      const __nv_bfloat16* xp = p.x + (size_t)tok * p.K + kb * 64 + cc * 16;
      b.x[t][0] = ldg_x(xp);
      b.x[t][1] = ldg_x(xp + 8);
    }
  }
}

template <int MT>
__device__ __forceinline__ void flush_acc(float (&acc)[MT][4], float* sa, int lane) {
  const int g = lane >> 2, c = lane & 3;
#pragma unroll
  for (int t = 0; t < MT; t++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int tok = t * 8 + c * 2 + e;
      atomicAdd(&sa[tok * RS + g], acc[t][e]);
      atomicAdd(&sa[tok * RS + g + 8], acc[t][2 + e]);
      acc[t][e] = 0.f;
      acc[t][2 + e] = 0.f;
    }
  }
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

template <int MT, int NW, bool DUAL, bool F32OUT, int SCHEME>
__global__ void __launch_bounds__((NW + 1) * 32, 1) skinny_kernel(const __grid_constant__ Params p) {
  constexpr int MTOK = MT * 8;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  float* segacc = reinterpret_cast<float*>(smem_raw);
  __shared__ int seg_arrive[MAXSEG];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x;
  const Range r = cta_range<SCHEME>(p, c, gridDim.x);

  if (warp < NW) {
    // issue the first loads before anything else
    Buf<MT> bA, bB;
    load_unit<MT, DUAL, SCHEME>(bA, p, r, c, warp, lane);
    load_unit<MT, DUAL, SCHEME>(bB, p, r, c, warp + NW, lane);
    for (int i = tid; i < r.nsegs * MTOK * RS; i += NW * 32) segacc[i] = 0.f;
    if (tid < MAXSEG) seg_arrive[tid] = 0;
    __syncthreads();
    float acc[MT][4];
#pragma unroll
    for (int t = 0; t < MT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    int cur = -1, next_arrive = 0;
    for (int i = warp; i < r.nunits; i += 2 * NW) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int ii = i + h * NW;
        if (ii < r.nunits) {
          Buf<MT>& b = h == 0 ? bA : bB;
          const int j = b.j;
          if (j != cur) {
            if (cur >= 0) {
              flush_acc<MT>(acc, segacc + cur * MTOK * RS, lane);
              __syncwarp();
            }
            if (lane == 0) {
              __threadfence_block();
              for (int a = next_arrive; a < j; a++) atomicAdd(&seg_arrive[a], 1);
            }
            next_arrive = j;
            cur = j;
          }
          unit_mma<MT>(acc, b.w, b.x, p.base4);
          if constexpr (DUAL) unit_mma<MT>(acc, b.w2, b.x, p.base4b);
          load_unit<MT, DUAL, SCHEME>(b, p, r, c, ii + 2 * NW, lane);
        }
      }
    }
    if (cur >= 0) {
      flush_acc<MT>(acc, segacc + cur * MTOK * RS, lane);
      __syncwarp();
    }
    if (lane == 0) {
      __threadfence_block();
      for (int a = next_arrive; a < r.nsegs; a++) atomicAdd(&seg_arrive[a], 1);
    }
  } else {
    // reducer warp. Prefetch per-segment info, one segment per lane.
    int my_strip = 0, my_kb0 = 0, my_kb1 = 0, my_np = 1, my_e0 = 0, my_e1 = 0;
    if (lane < r.nsegs) {
      seg_info<SCHEME>(p, r, c, lane, my_strip, my_kb0, my_kb1);
      my_np = p.nparts[my_strip];
      my_e0 = p.esc_off[my_strip * p.KB + my_kb0];
      my_e1 = p.esc_off[my_strip * p.KB + my_kb1];
    }
    __syncthreads();
    // escapes: flat over this CTA's segments, lanes strided; corrections go into the segment sums
    int cntj = my_e1 - my_e0;
    int incl = cntj;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    const int total = __shfl_sync(0xffffffffu, incl, 31);
    for (int f0 = 0; f0 < total; f0 += 32) {
      const int f = f0 + lane;
      // segment of flat index f: first j with incl_j > f
      int jsel = 0;
      for (int jj = 0; jj < r.nsegs; jj++) {
        const int ij = __shfl_sync(0xffffffffu, incl, jj);
        if (ij <= f) jsel = jj + 1;
      }
      const int base_e = __shfl_sync(0xffffffffu, my_e0, jsel & 31);
      const int excl = __shfl_sync(0xffffffffu, incl - cntj, jsel & 31);
      const int sstrip = __shfl_sync(0xffffffffu, my_strip, jsel & 31);
      if (f < total) {
        const uint2 rec = p.esc[base_e + (f - excl)];
        const int row = int(rec.x & 0xFFFF) - sstrip * 16;
        const int col = int(rec.x >> 16);
        const float wv = bf16bits(rec.y & 0xFFFF), vv = bf16bits(rec.y >> 16);
        float xv[MTOK];
#pragma unroll
        for (int t = 0; t < MTOK; t++) xv[t] = t < p.m ? __bfloat162float(p.x[(size_t)t * p.K + col]) : 0.f;
        float* sa = segacc + jsel * MTOK * RS;
#pragma unroll
        for (int t = 0; t < MTOK; t++)
          if (t < p.m) atomicAdd(&sa[t * RS + row], xv[t] * wv - xv[t] * vv);
      }
    }
    // finalize segments in order
    for (int j = 0; j < r.nsegs; j++) {
      const int strip = __shfl_sync(0xffffffffu, my_strip, j);
      const int np = __shfl_sync(0xffffffffu, my_np, j);
      if (lane == 0) {
        while (atomicAdd(&seg_arrive[j], 0) < NW) __nanosleep(20);
      }
      __syncwarp();
      __threadfence_block();
      const float* sa = segacc + j * MTOK * RS;
      const int tok = lane;
      if (np == 1) {
        if (tok < p.m) store_row16<F32OUT>(p.out, p.N, tok, strip, sa + tok * RS);
      } else {
        float* wsp = p.ws + (size_t)strip * 32 * 16;
        if (tok < p.m) {
#pragma unroll
          for (int q = 0; q < 4; q++)
            atomicAdd(reinterpret_cast<float4*>(wsp + tok * 16 + 4 * q),
                      make_float4(sa[tok * RS + 4 * q], sa[tok * RS + 4 * q + 1], sa[tok * RS + 4 * q + 2],
                                  sa[tok * RS + 4 * q + 3]));
        }
        __threadfence();
        __syncwarp();
        int old = 0;
        if (lane == 0) old = atomicAdd(&p.cnt[strip], 1);
        old = __shfl_sync(0xffffffffu, old, 0);
        if (old == np - 1) {
          __threadfence();
          if (tok < p.m) {
            float vals[16];
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const float4 f = __ldcg(reinterpret_cast<const float4*>(wsp + tok * 16 + 4 * q));
              vals[4 * q] = f.x; vals[4 * q + 1] = f.y; vals[4 * q + 2] = f.z; vals[4 * q + 3] = f.w;
              __stcg(reinterpret_cast<float4*>(wsp + tok * 16 + 4 * q), make_float4(0.f, 0.f, 0.f, 0.f));
            }
            store_row16<F32OUT>(p.out, p.N, tok, strip, vals);
          }
          if (lane == 0) atomicExch(&p.cnt[strip], 0);
        }
      }
    }
  }
}

template <int MT, int NW, bool DUAL, bool F32OUT, int SCHEME>
void launch_t(const Params& p, int G, cudaStream_t st) {
  constexpr int MTOK = MT * 8;
  const int smem = MAXSEG * MTOK * RS * 4;
  auto kern = skinny_kernel<MT, NW, DUAL, F32OUT, SCHEME>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  kern<<<G, (NW + 1) * 32, smem, st>>>(p);
}

template <int MT, int NW, int SCHEME>
void dispatch3(const Params& p, int G, cudaStream_t st, bool dual, bool f32) {
  if (dual) launch_t<MT, NW, true, true, SCHEME>(p, G, st);
  else if (f32) launch_t<MT, NW, false, true, SCHEME>(p, G, st);
  else launch_t<MT, NW, false, false, SCHEME>(p, G, st);
}

}  // namespace sk

void skinny(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
            torch::Tensor nparts, torch::Tensor esc_off, torch::Tensor esc, int64_t N, int64_t base, int64_t base2,
            int64_t MT, int64_t NW, int64_t scheme, int64_t S, int64_t Kp, int64_t G) {
  sk::Params p;
  p.w = w.data_ptr<uint8_t>();
  p.w2 = w2.numel() ? w2.data_ptr<uint8_t>() : nullptr;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.nparts = nparts.data_ptr<int>();
  p.esc_off = esc_off.data_ptr<int>();
  p.esc = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
  p.m = x.size(0);
  p.K = x.size(1);
  p.N = N;
  p.KB = p.K / 64;
  p.base4 = uint32_t(base) * 0x01010101u;
  p.base4b = uint32_t(base2) * 0x01010101u;
  p.S = S;
  p.q = S / G;
  p.R = S % G;
  p.Kp = Kp;
  p.P = p.KB / Kp;
  const bool dual = p.w2 != nullptr;
  const bool f32 = out.scalar_type() == torch::kFloat32;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define SK_CASE(mt, nw)                                                      \
  if (MT == mt && NW == nw) {                                                \
    if (scheme == 0) sk::dispatch3<mt, nw, 0>(p, G, st, dual, f32);          \
    else sk::dispatch3<mt, nw, 1>(p, G, st, dual, f32);                      \
    return;                                                                  \
  }
  SK_CASE(1, 16) SK_CASE(2, 16) SK_CASE(4, 16) SK_CASE(4, 8)
  TORCH_CHECK(false, "unsupported MT/NW");
}
"""

CPP_SRC = """
void skinny(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
            torch::Tensor nparts, torch::Tensor esc_off, torch::Tensor esc, int64_t N, int64_t base, int64_t base2,
            int64_t MT, int64_t NW, int64_t scheme, int64_t S, int64_t Kp, int64_t G);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline("muse_proj_v2", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["skinny"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)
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


def plan_nparts(S, KB, G, scheme, Kp):
    nparts = [0] * S
    if scheme == 0:
        q, R = divmod(S, G)
        T = R * KB
        for c in range(G):
            u0, u1 = (c * T) // G, ((c + 1) * T) // G
            u = u0
            while u < u1:
                s, kb0 = divmod(u, KB)
                kb1 = min(KB, kb0 + (u1 - u))
                nparts[q * G + s] += 1
                u += kb1 - kb0
            for j in range(q):
                nparts[c * q + j] += 1
    else:
        P = KB // Kp
        T = S * KB
        for c in range(G):
            u0, u1 = (c * T) // G, ((c + 1) * T) // G
            if u1 > u0:
                for run in range(u0 // P, (u1 - 1) // P + 1):
                    nparts[run % S] += 1
    return nparts


def plan_maxsegs(S, KB, G, scheme, Kp):
    if scheme == 0:
        q, R = divmod(S, G)
        return q + 2
    P = KB // Kp
    T = S * KB
    return max(((c + 1) * T // G - 1) // P - (c * T // G) // P + 1 for c in range(G))


LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler", "router"]


def default_cfg(layer, MT, S, KB):
    """(scheme, Kp, NW) for the skinny path."""
    if MT == 4:
        return (1, 4, 8) if KB >= 64 else (0, 1, 8)
    if MT == 2:
        return (1, 2, 16) if KB >= 64 else (0, 1, 16)
    return (0, 1, 16)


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
    for name in LAYER_NAMES:
        st["esc"][name] = escape_tables(st["comp"][name])
    st["ws"] = torch.zeros(512 * 32 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    st["empty"] = torch.zeros(0, dtype=torch.uint8, device=dev)
    for name in LAYER_NAMES:
        comp = st["comp"][name]
        KB = comp[0]["KB"]
        for MT in (1, 2, 4):
            S = 64 if (name == "unpooler" and MT == 1) else comp[0]["S"]
            scheme, kp, nw = default_cfg(name, MT, S, KB)
            set_plan(st, name, MT, S, KB, scheme, kp, nw)
    _get_ext()
    return st


def set_plan(st, name, MT, S, KB, scheme, kp, nw):
    G = st["G"]
    assert plan_maxsegs(S, KB, G, scheme, kp) <= 32
    nparts = torch.tensor(plan_nparts(S, KB, G, scheme, kp), dtype=torch.int32, device=st["ws"].device)
    st["plans"][(name, MT)] = dict(scheme=scheme, Kp=kp, NW=nw, S=S, nparts=nparts)


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    if m <= 32:
        MT = 1 if m <= 8 else (2 if m <= 16 else 4)
        plan = st["plans"][(layer, MT)]
        comp = st["comp"][layer]
        esc_off, esc = st["esc"][layer]
        dual = len(comp) == 2
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _get_ext().skinny(comp[0]["units"], comp[1]["units"] if dual else st["empty"], x, out, st["ws"], st["cnt"],
                          plan["nparts"], esc_off, esc, n, comp[0]["base"], comp[1]["base"] if dual else 0,
                          MT, plan["NW"], plan["scheme"], plan["S"], plan["Kp"], st["G"])
        return out
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
