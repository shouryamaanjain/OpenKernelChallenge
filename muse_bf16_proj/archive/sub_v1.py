# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v1: skinny path for m <= 32, cuBLAS above).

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
constexpr int MAXUNITS = 1024;
constexpr int UNIT_BYTES = 1536;

struct Seg { int strip, kb0, kb1, nparts, esc0, esc1, pad0, pad1; };

struct Params {
  const uint8_t* w;
  const uint8_t* w2;
  const __nv_bfloat16* x;
  void* out;
  float* ws;
  int* cnt;
  const Seg* segs;
  const int* seg_off;
  const uint2* esc;
  int m, N, K, KB;
  uint32_t base4, base4b;
};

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

template <int MT, bool DUAL>
struct Buf {
  uint4 w[3];
  uint4 w2[3];
  uint4 x[MT][2];
};

template <int MT, bool DUAL>
__device__ __forceinline__ void load_unit(Buf<MT, DUAL>& b, const Params& p, const int2* udesc, int i, int nunits,
                                          int lane) {
  if (i < nunits) {
    const int2 d = udesc[i];
    const uint8_t* wp = p.w + (size_t)d.x * UNIT_BYTES + lane * 16;
    b.w[0] = ldg_w(wp); b.w[1] = ldg_w(wp + 512); b.w[2] = ldg_w(wp + 1024);
    if constexpr (DUAL) {
      const uint8_t* wp2 = p.w2 + (size_t)d.x * UNIT_BYTES + lane * 16;
      b.w2[0] = ldg_w(wp2); b.w2[1] = ldg_w(wp2 + 512); b.w2[2] = ldg_w(wp2 + 1024);
    }
    const int kb = d.y & 0xFFFF;
    const int g = lane >> 2, c = lane & 3;
#pragma unroll
    for (int t = 0; t < MT; t++) {
      int tok = t * 8 + g;
      tok = tok < p.m ? tok : p.m - 1;
      const __nv_bfloat16* xp = p.x + (size_t)tok * p.K + kb * 64 + c * 16;
      b.x[t][0] = ldg_x(xp);
      b.x[t][1] = ldg_x(xp + 8);
    }
  }
}

template <int MT>
__device__ __forceinline__ void flush_acc(float (&acc)[MT][4], float* sa, int lane) {
  constexpr int RS = 20;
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

__device__ __forceinline__ float bf16bits(uint32_t b) { return __uint_as_float(b << 16); }

template <int MT, int NW, bool DUAL, bool F32OUT>
__global__ void __launch_bounds__((NW + 1) * 32, 1) skinny_kernel(const Params p) {
  constexpr int MTOK = MT * 8;
  constexpr int RS = 20;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  float* segacc = reinterpret_cast<float*>(smem_raw);
  int2* udesc = reinterpret_cast<int2*>(segacc + MAXSEG * MTOK * RS);
  __shared__ int seg_arrive[MAXSEG];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int sb = p.seg_off[blockIdx.x];
  const int nseg = p.seg_off[blockIdx.x + 1] - sb;
  int nunits = 0;
  for (int j = 0; j < nseg; j++) {
    const Seg sg = p.segs[sb + j];
    const int len = sg.kb1 - sg.kb0;
    for (int i = tid; i < len; i += blockDim.x)
      udesc[nunits + i] = make_int2(sg.strip * p.KB + sg.kb0 + i, (j << 16) | (sg.kb0 + i));
    nunits += len;
  }
  for (int i = tid; i < nseg * MTOK * RS; i += blockDim.x) segacc[i] = 0.f;
  if (tid < MAXSEG) seg_arrive[tid] = 0;
  __syncthreads();

  if (warp < NW) {
    float acc[MT][4];
#pragma unroll
    for (int t = 0; t < MT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    int cur = -1, next_arrive = 0;
    Buf<MT, DUAL> bA, bB;
    load_unit<MT, DUAL>(bA, p, udesc, warp, nunits, lane);
    load_unit<MT, DUAL>(bB, p, udesc, warp + NW, nunits, lane);
    for (int i = warp; i < nunits; i += 2 * NW) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int ii = i + h * NW;
        if (ii < nunits) {
          const int j = udesc[ii].y >> 16;
          if (j != cur) {
            if (cur >= 0) {
              flush_acc<MT>(acc, segacc + cur * MTOK * RS, lane);
              __syncwarp();
            }
            if (lane == 0) {
              __threadfence_block();
              for (; next_arrive < j; next_arrive++) atomicAdd(&seg_arrive[next_arrive], 1);
            }
            next_arrive = j;
            cur = j;
          }
          Buf<MT, DUAL>& b = h == 0 ? bA : bB;
          unit_mma<MT>(acc, b.w, b.x, p.base4);
          if constexpr (DUAL) unit_mma<MT>(acc, b.w2, b.x, p.base4b);
          load_unit<MT, DUAL>(b, p, udesc, ii + 2 * NW, nunits, lane);
        }
      }
    }
    if (cur >= 0) {
      flush_acc<MT>(acc, segacc + cur * MTOK * RS, lane);
      __syncwarp();
    }
    if (lane == 0) {
      __threadfence_block();
      for (; next_arrive < nseg; next_arrive++) atomicAdd(&seg_arrive[next_arrive], 1);
    }
  } else {
    // reducer warp: finalize segments in order as their compute is done
    for (int j = 0; j < nseg; j++) {
      const Seg sg = p.segs[sb + j];
      if (lane == 0) {
        while (atomicAdd(&seg_arrive[j], 0) < NW) __nanosleep(20);
      }
      __syncwarp();
      __threadfence_block();
      float* sa = segacc + j * MTOK * RS;
      for (int e = sg.esc0; e < sg.esc1; e++) {
        const uint2 r = p.esc[e];
        const int row = int(r.x & 0xFFFF) - sg.strip * 16;
        const int col = int(r.x >> 16);
        const float wv = bf16bits(r.y & 0xFFFF), vv = bf16bits(r.y >> 16);
        if (lane < p.m) {
          const float xv = __bfloat162float(p.x[(size_t)lane * p.K + col]);
          sa[lane * RS + row] += xv * wv - xv * vv;
        }
      }
      __syncwarp();
      const int tok = lane;
      if (sg.nparts == 1) {
        if (tok < p.m) {
          if (F32OUT) {
            float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(p.out) + (size_t)tok * p.N + sg.strip * 16);
#pragma unroll
            for (int q = 0; q < 4; q++)
              op[q] = make_float4(sa[tok * RS + 4 * q], sa[tok * RS + 4 * q + 1], sa[tok * RS + 4 * q + 2], sa[tok * RS + 4 * q + 3]);
          } else {
            uint32_t v[8];
#pragma unroll
            for (int q = 0; q < 8; q++) {
              __nv_bfloat162 h2 = __floats2bfloat162_rn(sa[tok * RS + 2 * q], sa[tok * RS + 2 * q + 1]);
              v[q] = *reinterpret_cast<uint32_t*>(&h2);
            }
            uint4* op = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tok * p.N + sg.strip * 16);
            op[0] = make_uint4(v[0], v[1], v[2], v[3]);
            op[1] = make_uint4(v[4], v[5], v[6], v[7]);
          }
        }
      } else {
        float* wsp = p.ws + (size_t)sg.strip * 32 * 16;
        if (tok < p.m) {
#pragma unroll
          for (int q = 0; q < 4; q++)
            atomicAdd(reinterpret_cast<float4*>(wsp + tok * 16 + 4 * q),
                      make_float4(sa[tok * RS + 4 * q], sa[tok * RS + 4 * q + 1], sa[tok * RS + 4 * q + 2], sa[tok * RS + 4 * q + 3]));
        }
        __threadfence();
        __syncwarp();
        int old = 0;
        if (lane == 0) old = atomicAdd(&p.cnt[sg.strip], 1);
        old = __shfl_sync(0xffffffffu, old, 0);
        if (old == sg.nparts - 1) {
          __threadfence();
          if (tok < p.m) {
            float vals[16];
#pragma unroll
            for (int q = 0; q < 4; q++) {
              float4 f = __ldcg(reinterpret_cast<const float4*>(wsp + tok * 16 + 4 * q));
              vals[4 * q] = f.x; vals[4 * q + 1] = f.y; vals[4 * q + 2] = f.z; vals[4 * q + 3] = f.w;
              __stcg(reinterpret_cast<float4*>(wsp + tok * 16 + 4 * q), make_float4(0.f, 0.f, 0.f, 0.f));
            }
            if (F32OUT) {
              float4* op = reinterpret_cast<float4*>(reinterpret_cast<float*>(p.out) + (size_t)tok * p.N + sg.strip * 16);
#pragma unroll
              for (int q = 0; q < 4; q++) op[q] = make_float4(vals[4 * q], vals[4 * q + 1], vals[4 * q + 2], vals[4 * q + 3]);
            } else {
              uint32_t v[8];
#pragma unroll
              for (int q = 0; q < 8; q++) {
                __nv_bfloat162 h2 = __floats2bfloat162_rn(vals[2 * q], vals[2 * q + 1]);
                v[q] = *reinterpret_cast<uint32_t*>(&h2);
              }
              uint4* op = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tok * p.N + sg.strip * 16);
              op[0] = make_uint4(v[0], v[1], v[2], v[3]);
              op[1] = make_uint4(v[4], v[5], v[6], v[7]);
            }
          }
          if (lane == 0) atomicExch(&p.cnt[sg.strip], 0);
        }
      }
    }
  }
}

template <int MT, int NW, bool DUAL, bool F32OUT>
void launch_t(const Params& p, int G, cudaStream_t st) {
  constexpr int MTOK = MT * 8;
  const int smem = MAXSEG * MTOK * 20 * 4 + MAXUNITS * 8;
  auto kern = skinny_kernel<MT, NW, DUAL, F32OUT>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  kern<<<G, (NW + 1) * 32, smem, st>>>(p);
}

}  // namespace sk

void skinny(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
            torch::Tensor segs, torch::Tensor seg_off, torch::Tensor esc, int64_t N, int64_t base, int64_t base2,
            int64_t MT, int64_t NW) {
  sk::Params p;
  p.w = w.data_ptr<uint8_t>();
  p.w2 = w2.numel() ? w2.data_ptr<uint8_t>() : nullptr;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.segs = reinterpret_cast<const sk::Seg*>(segs.data_ptr<int>());
  p.seg_off = seg_off.data_ptr<int>();
  p.esc = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
  p.m = x.size(0);
  p.K = x.size(1);
  p.N = N;
  p.KB = p.K / 64;
  p.base4 = uint32_t(base) * 0x01010101u;
  p.base4b = uint32_t(base2) * 0x01010101u;
  const int G = seg_off.size(0) - 1;
  const bool dual = p.w2 != nullptr;
  const bool f32 = out.scalar_type() == torch::kFloat32;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define SK_CASE(mt, nw)                                                         \
  if (MT == mt && NW == nw) {                                                   \
    if (dual) sk::launch_t<mt, nw, true, true>(p, G, st);                       \
    else if (f32) sk::launch_t<mt, nw, false, true>(p, G, st);                  \
    else sk::launch_t<mt, nw, false, false>(p, G, st);                          \
    return;                                                                     \
  }
  SK_CASE(1, 16) SK_CASE(2, 16) SK_CASE(4, 16) SK_CASE(1, 8) SK_CASE(2, 8) SK_CASE(4, 8)
  TORCH_CHECK(false, "unsupported MT/NW");
}
"""

CPP_SRC = """
void skinny(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
            torch::Tensor segs, torch::Tensor seg_off, torch::Tensor esc, int64_t N, int64_t base, int64_t base2,
            int64_t MT, int64_t NW);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline("muse_proj_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["skinny"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)
    return _ext


# ----------------------------------------------------------------------------------------------
# Compression


def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S*KB*1536], base, escapes (keys int64 sorted, recs int32 [E, 2])."""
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
    keys = (rows // 16).long() * K + cols.long()
    recs = torch.stack([rows | (cols << 16), wbits | (vbits << 16)], dim=1).to(torch.int32)
    order = torch.argsort(keys)
    # lossless check: decode in torch
    dec = decode_units(units, base, N, K)
    dec_u = dec.view(torch.int16).to(torch.int32) & 0xFFFF
    vmain = torch.where(ok, u, (sign << 15) | (base << 8))
    assert torch.equal(dec_u, vmain), "decode mismatch"
    return dict(units=units, base=base, keys=keys[order], recs=recs[order], N=N, K=K, S=S, KB=KB,
                nesc=int(idx.shape[0]))


def decode_units(units, base, N, K):
    S, KB = N // 16, K // 64
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    lbg, lbg8, cw = t[:, :, 0], t[:, :, 1], t[:, :, 2]  # [S, KB, g, c, j]
    cg, cg8 = cw & 15, cw >> 4

    def hb(code):
        return ((code >> 3) << 7) | ((code & 7) + base)

    vg = (hb(cg) << 8) | lbg
    vg8 = (hb(cg8) << 8) | lbg8
    v = torch.stack([vg, vg8], dim=2)  # [S, KB, 2, g, c, j] -> row = 16s + 8h + g, k = 64b + 16c + j
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(N, K)
    return v.to(torch.int16).view(torch.bfloat16)


# ----------------------------------------------------------------------------------------------
# Work decomposition


def make_plan(S, KB, G, scheme, Kp, comp_list, K, device):
    """Per-CTA segment lists. comp_list: list of compressed dicts whose escapes apply (hi/lo)."""
    per = []
    if scheme == "dpsplit":
        q, R = divmod(S, G)
        T = R * KB
        for c in range(G):
            lst = []
            u0, u1 = (c * T) // G, ((c + 1) * T) // G
            while u0 < u1:
                s, kb0 = divmod(u0, KB)
                kb1 = min(KB, kb0 + (u1 - u0))
                lst.append([q * G + s, kb0, kb1])
                u0 += kb1 - kb0
            for j in range(q):
                lst.append([c * q + j, 0, KB])
            per.append(lst)
    elif scheme == "kpart":
        assert KB % Kp == 0
        P = KB // Kp
        T = S * KB
        for c in range(G):
            lst = []
            u0, u1 = (c * T) // G, ((c + 1) * T) // G
            while u0 < u1:
                p, rem = divmod(u0, S * P)
                s, b = divmod(rem, P)
                b1 = min(P, b + (u1 - u0))
                lst.append([s, p * P + b, p * P + b1])
                u0 += b1 - b
            per.append(lst)
    else:
        raise ValueError(scheme)
    nparts = {}
    for lst in per:
        for s, a, b in lst:
            nparts[s] = nparts.get(s, 0) + 1
    # escapes: merged sorted keys/recs over comp_list
    keys = torch.cat([c["keys"] for c in comp_list]).cpu()
    recs = torch.cat([c["recs"] for c in comp_list])
    order = torch.argsort(keys, stable=True)
    keys = keys[order]
    recs = recs[order.to(recs.device)]
    rows = []
    off = [0]
    for lst in per:
        assert len(lst) <= 32, len(lst)
        for s, a, b in lst:
            lo = int(torch.searchsorted(keys, s * K + 64 * a))
            hi = int(torch.searchsorted(keys, s * K + 64 * b))
            rows.append([s, a, b, nparts[s], lo, hi, 0, 0])
        off.append(len(rows))
    units_max = max(sum(b - a for _, a, b in lst) for lst in per)
    assert units_max <= 1024, units_max
    segs = torch.tensor(rows, dtype=torch.int32, device=device)
    seg_off = torch.tensor(off, dtype=torch.int32, device=device)
    if recs.numel() == 0:
        recs = torch.zeros((1, 2), dtype=torch.int32, device=device)
    return dict(segs=segs, seg_off=seg_off, esc=recs.contiguous(), G=G)


LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler", "router"]


def default_cfg(layer, m, S, KB):
    """(scheme, Kp, NW) for the skinny path."""
    MT = (m + 7) // 8
    if MT >= 4:
        kp = 4 if KB % 4 == 0 and KB >= 64 else 1
        return ("kpart", kp, 8) if kp > 1 else ("dpsplit", 1, 8)
    if MT == 2:
        kp = 2 if KB % 2 == 0 and KB >= 64 else 1
        return ("kpart", kp, 16) if kp > 1 else ("dpsplit", 1, 16)
    return ("dpsplit", 1, 16)


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    st = {"G": G, "plans": {}, "comp": {}}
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
    # plans for every layer x token-tile count x (sliced or not)
    for name in LAYER_NAMES:
        comp = st["comp"][name]
        K = comp[0]["K"]
        KB = comp[0]["KB"]
        for MT in (1, 2, 4):
            for sliced in ((False, True) if name == "unpooler" else (False,)):
                if name == "unpooler" and sliced != (MT == 1):
                    continue
                S = 64 if sliced else comp[0]["S"]
                scheme, kp, nw = default_cfg(name, MT * 8, S, KB)
                plan = make_plan(S, KB, G, scheme, kp, comp, K, dev)
                plan["NW"] = nw
                st["plans"][(name, MT)] = plan
    _get_ext()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    if m <= 32:
        MT = 1 if m <= 8 else (2 if m <= 16 else 4)
        plan = st["plans"][(layer, MT)]
        comp = st["comp"][layer]
        dual = len(comp) == 2
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _get_ext().skinny(comp[0]["units"], comp[1]["units"] if dual else st["empty"], x, out, st["ws"], st["cnt"],
                          plan["segs"], plan["seg_off"], plan["esc"], n, comp[0]["base"],
                          comp[1]["base"] if dual else 0, MT, plan["NW"])
        return out
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
