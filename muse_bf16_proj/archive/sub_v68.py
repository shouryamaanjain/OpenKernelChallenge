# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v68).

Weights are stored at 12 bits per BF16 value, losslessly: the low byte verbatim (exponent LSB + 7 mantissa
bits) and a 4-bit code for the high byte (sign + exponent >> 1) covering 8 consecutive values of exponent >> 1
per sign. Values outside that window (about 1 in 7000) are escapes: the kernels add an exact correction
(+w*x - v*x, two mma with a single nonzero A element) from per-warp records, so every product uses the exact
BF16 weight. The router's FP32 weights run as a BF16 hi + lo pair (each compressed the same way) with FP32
accumulation, as extra k-blocks of one GEMV, or in FP32 directly for m <= 8.

Kernels (see the CUDA sources): sk15 / sk16 stream compressed units through per-warp cp.async rings with
mma.sync (sk16 also reuses each x k-block across the strips of a CTA); sk18 does the same with every SM streaming
an equal share whatever the strip count (leftover strips split across CTAs, summed with 64-bit atomics); mk shares
x tiles across warps (TMA ring) and can split K over a thread block cluster reduced through distributed shared
memory; rt14 is the FP32 router for m <= 8; rt2 is the router on all SMs (K split, fp32 red.add into the output);
wg is a wgmma kernel (weights decoded straight into A fragments) used for the router at m > 32; dg is a wgmma GEMM on
the BF16 weights for 33 <= m <= 128 with large tiles (up to 128 tokens x 136 rows) and K split across a thread block
cluster reduced through distributed shared memory, which reads x and W from L2 far fewer times than cuBLAS does here.
prepare() times the candidate kernels of every (layer, token-count bucket) on the GPU it runs on (CUDA graph
replays, cold L2) after checking each against an FP64 reference, and dispatches the fastest; cuBLAS is always
a candidate.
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
// Skinny kernel (m <= 8), cp.async ring version. Same data layout and partition as sk14 (whole strips per CTA,
// warp w handles units w, w+16, ... of its CTA). Each warp keeps R units in flight: every lane cp.async's its own
// 48 B of the 12-bit unit and its own 32 B of x into slot n % R of the warp's ring, so memory traffic never waits
// for decode/mma. Escapes: exact correction mma per escape (+w*x, -v*x) right after the unit's mma.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace sk15 {
#ifdef SK_TL
__device__ long long tl[2048 * 8];   // per-CTA timeline (globaltimer): start, first data, loop end, reduced, end
#define SKT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define SKT(k)
#endif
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
  SKT(0)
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
  uint2 rreg = make_uint2(0xFFFFFFFFu, 0u);
  if (!(ABL & 1) && (ABL & 32)) {
    const uint32_t* ep = esc + (((size_t)c * NW + warp) * 32 + lane) * 4;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(rreg.x), "=r"(rreg.y) : "l"(ep));
  }
#ifdef SK_ER4
  if (!(ABL & 1) && !(ABL & 32) && lane < 8) cp16(recs + lane * 16, esc + ((size_t)c * NW + warp) * 32 + lane * 4);
#else
  if (!(ABL & 1) && !(ABL & 32)) cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
#endif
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
    if (n == 0) { SKT(1) }
    if (!(ABL & 1) && n == 0) {
#ifdef SK_ER4
      rec0 = lds32(recs + lane * 4);
#else
      if (ABL & 32) { rec0 = rreg.x; rec1 = rreg.y; } else { rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4); }
#endif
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
      HG2(cw[s], b4, hg, hg8)
      a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float* ac = acc;
#ifdef SK_ER4
    // escapes of this unit: the unit holds the true low byte, so lane L only replaces the high byte before the mma
    while (!(ABL & 1) && (rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, hbv = (r0 >> 18) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[q2] & 0xFFFF00FFu) | (hbv << 8));
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
#endif
#pragma unroll
    for (int s = 0; s < 4; s++) mma16816(ac, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
    // escapes of this unit: exact correction (+w*x - v*x)
#ifndef SK_ER4
    while (!(ABL & 1) && (rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
      const uint32_t lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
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
#endif
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  }
  const int nseg = spc;
  if (ABL & 8) {
    if (lane == 0) ((float*)out)[c * 16 + warp] = acc[0] + acc[1] + acc[2] + acc[3];
    return;
  }
  SKT(2)
  {
    float* sl = myslot + cur * SEGF;
    sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
  }
  __syncthreads();
  SKT(3)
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
#ifdef SK_TL
  __syncthreads();
#endif
  SKT(4)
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
  SK15A(3, 2, false, 32) SK15A(3, 2, false, 40) SK15A(3, 2, false, 48)
#endif
  SK15(3, 1, false) SK15(4, 1, false) SK15(5, 1, false) SK15(6, 1, false)
  SK15(3, 2, false) SK15(4, 2, false) SK15(5, 2, false) SK15(6, 2, false)
  SK15(3, 4, false) SK15(4, 4, false) SK15(5, 4, false)
  TORCH_CHECK(false, "sk15: no instantiation for R=", R, " maxseg=", maxseg, " router=", router);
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
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace sk16 {
#ifdef SK_TL
__device__ long long tl[2048 * 8];   // per-CTA timeline (globaltimer): start, first data, loop end, reduced, end
#define SKT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define SKT(k)
#endif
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


template <int MT, int SPC, int R, int XR, int NW>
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
template <int MT, int SPC, int R, int XR, bool ROUTER, int NW>
__global__ void __launch_bounds__(NW * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out, const uint32_t* __restrict__ esc,
     int m, int kbs, int K, int N, uint32_t base4, uint32_t base4b) {
  using GG = Geo<MT, SPC, R, XR, NW>;
  constexpr int NT = GG::NT;
  extern __shared__ __align__(16) unsigned char smem[];
  SKT(0)
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int nj = KB / NW;                     // k-blocks of this warp
  const int nu = nj * SPC;
  const int g = lane >> 2, cc = lane & 3;
  const uint32_t wbase = (uint32_t)__cvta_generic_to_shared(smem) + warp * GG::WARP;
  const uint32_t wring = wbase, xring = wbase + R * 1536, recs = wbase + R * 1536 + XR * GG::XSL;
  float* red = (float*)smem;
  const uint8_t* wl = w + ((size_t)(c * SPC) * KB + warp) * 1536 + lane * 16;   // unit (strip c*SPC, kb = warp)
#ifdef SK_ER4
  if (lane < 8) cp16(recs + lane * 16, esc + ((size_t)c * NW + warp) * 32 + lane * 4);   // 32 one-word records (128 B)
#else
  cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
#endif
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
      if (n == 0) { SKT(1) }
      if (n == 0) {
#ifdef SK_ER4
        rec0 = lds32(recs + lane * 4);
#else
        rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4);
#endif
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
        HG2(cw[st], b4, hg, hg8)
        a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
#ifdef SK_ER4
      // escapes of this unit: the unit holds the true low byte, so lane L only replaces the high byte before the mma
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const uint32_t r0 = rnext, hbv = (r0 >> 18) & 0xFFu;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[q2] & 0xFFFF00FFu) | (hbv << 8));
        }
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
      }
#endif
#pragma unroll
      for (int st = 0; st < 4; st++)
#pragma unroll
        for (int i = 0; i < NT; i++) mma16816(acc[s][i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[i][2 * st], xw[i][2 * st + 1]);
#ifndef SK_ER4
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const uint32_t r0 = rnext;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
        const uint32_t lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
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
#endif
      __syncwarp();
      if (n + R < nu) issue(n + R);
      cp_commit();
    }
  }
  // per-warp partials -> red[warp][s][row][t] (red aliases the rings: wait for every warp to finish its loop)
  constexpr int RS = GG::RS;
  SKT(2)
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
  SKT(3)
  // out[t][strip*16 + r] for t < m: thread o -> (t, column pair) ; sum over the 16 warps
  const int ncol = SPC * 16;
  for (int o = threadIdx.x; o < m * (ncol / 2); o += NW * 32) {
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
#ifdef SK_TL
  __syncthreads();
#endif
  SKT(4)
}
}  // namespace sk16

void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router, int64_t NWa) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int G = N / 16 / (int)SPC;
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK16W(mt, spc, r, xr, ro, nw)                                                                      \
  if (MT == mt && SPC == spc && R == r && router == ro && NWa == nw) {                                     \
    using GG = sk16::Geo<mt, spc, r, xr, nw>;                                                              \
    auto kf = sk16::kern<mt, spc, r, xr, ro, nw>;                                                          \
    static bool init = false;                                                                              \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; } \
    kf<<<G, nw * 32, GG::SMEM, st>>>(wp, xp, out.data_ptr(), ep, m, kbs, K, N, b4, b4b);                   \
    return;                                                                                                \
  }
#define SK16(mt, spc, r, xr, ro) SK16W(mt, spc, r, xr, ro, 16)
  SK16W(8, 1, 4, 5, false, 8) SK16W(16, 1, 3, 3, false, 8) SK16W(32, 1, 2, 2, false, 8) SK16W(8, 1, 3, 4, false, 8) SK16W(16, 1, 2, 2, false, 8)
  SK16(8, 1, 4, 5, false) SK16(8, 2, 4, 3, false) SK16(8, 4, 4, 2, false) SK16(8, 2, 3, 2, false) SK16(8, 1, 3, 4, false)
  SK16(16, 1, 3, 4, false) SK16(16, 2, 4, 3, false) SK16(16, 4, 4, 2, false) SK16(16, 2, 3, 2, false)
  SK16(32, 1, 2, 2, false) SK16(32, 2, 3, 2, false) SK16(32, 4, 4, 1, false)
  TORCH_CHECK(false, "sk16: no instantiation for MT=", MT, " SPC=", SPC, " R=", R, " router=", router);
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
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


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
// wgmma m64nNk16, A (decoded weights, mma A fragment layout per warp) from registers, B (x tile) from shared memory
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);
template <> DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
               "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}

constexpr int NCW = 16;                  // consumer warps
#ifndef MK_XS
#define MK_XS 16
#endif
constexpr int XS = MK_XS;               // x ring slots

struct Params {
  const uint8_t* w;        // units [S][KB][1536]
  const uint32_t* esc;     // [G][16 warps][32 lanes][4]: word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte
  void* out;               // [m][N]
  int m, N, KB, KBc;       // KBc: k-blocks per CTA
  uint32_t base4, base4b;
  int abl;                 // diagnostics: 1 = no x loads (TMA), 2 = no mma, 4 = no output stores
  long long* dbg;          // diagnostics: per-CTA timeline (globaltimer) when not null
  int grouped;             // units laid out [S / SPC][KB][SPC][1536]: a CTA's strips stream as one region
};
#define MK_TS(k) if (p.dbg && threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + (k)] = t_; }

// smem layout: x ring [XS][MT*128] (1024-aligned) | W rings [16][R][1536] | records [16][512] | red [16][16][MT+4] floats | bars
template <int MT, int SPC, int CL, int R>
struct Geo {
  static constexpr int XT = MT * 128;
  static constexpr int XB = XS * XT;
  static constexpr int WB = NCW * R * 1536;
  static constexpr int RB = NCW * 512;
  // red row stride: the epilogue reads red with lanes on consecutive tokens (groups of MT lanes 8 rows apart), so the
  // stride puts those groups on disjoint banks; sums rows are padded by 4 floats for the same reason
  static constexpr int RS = MT >= 32 ? MT + 4 : (MT == 16 ? 18 : MT + 1);
  static constexpr int SST = SPC * 16 + 4;
  static constexpr int RED = NCW * 16 * RS * 4;
  static constexpr int SUMS = MT * SST * 4;
  static constexpr int NG = MT * SPC * 2;                     // 8-row groups of the CTA's output (all tokens)
  static constexpr int RECVB = CL > 1 ? (CL - 1) * ((NG + CL - 1) / CL) * 32 : 0;   // partial sums pushed by the other ranks
  static constexpr int SMEM = 1024 + XB + WB + RB + RED + SUMS + RECVB + (2 * XS + 1) * 8 + 64;
};

// AB (probe builds only): compile-time ablations 1 = no escape records, 2 = no x ring, 4 = no epilogue, 8 = no mma,
// 16 = records loaded and parsed but no per-unit escape loop
template <int MT, int SPC, int CL, int R, bool F32OUT, bool RT, bool WG = false, int AB = 0, bool LE = false>
__global__ void __launch_bounds__((NCW + 1) * 32, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p) {
  using GG = Geo<MT, SPC, CL, R>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  // align by offsetting smem_raw itself (an integer round trip would turn every red/sums access into a generic LD/ST)
  unsigned char* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t xring = sbase, wring = sbase + GG::XB, recs = wring + GG::WB;
  float* red = (float*)(smem + GG::XB + GG::WB + GG::RB);
  float* sums = (float*)(smem + GG::XB + GG::WB + GG::RB + GG::RED);
  float* recvb = (float*)(smem + GG::XB + GG::WB + GG::RB + GG::RED + GG::SUMS);
  uint64_t* full = (uint64_t*)(smem + GG::XB + GG::WB + GG::RB + GG::RED + GG::SUMS + GG::RECVB);
  uint64_t* empty = full + XS;
  uint64_t* rbar = empty + XS;                 // cluster: the other ranks' partial sums of this rank's groups landed
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  MK_TS(0)
  // touch the output early: its address translation would otherwise stall the stores at the end
  if ((p.abl & 16) && threadIdx.x == 32) {
    const char* op = (const char*)p.out + (size_t)(blockIdx.x / CL) * SPC * 16 * (F32OUT ? 4 : 2);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(op));
  }
  const int c = blockIdx.x, grp = c / CL, kp = c % CL;
  // this rank's k-blocks [kb0, kb0 + KBc): kb0 = kp KB / CL (uneven by at most one when CL does not divide KB)
  const int kb0 = RT ? kp * p.KBc : (kp * p.KB) / CL;
  const int KBc = RT ? p.KBc : ((kp + 1) * p.KB) / CL - kb0;
  constexpr int KSTEP = NCW / SPC;       // k-block stride of a warp
  if (threadIdx.x == 0) {
    for (int i = 0; i < XS; i++) { mbar_init((uint32_t)__cvta_generic_to_shared(&full[i]), 1); mbar_init((uint32_t)__cvta_generic_to_shared(&empty[i]), SPC); }
    if (CL > 1) {
      mbar_init((uint32_t)__cvta_generic_to_shared(rbar), 1);
      mbar_expect_tx((uint32_t)__cvta_generic_to_shared(rbar), (CL - 1) * (((kp + 1) * GG::NG) / CL - (kp * GG::NG) / CL) * 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // cluster: announce the receive barrier now (relaxed, no fence); the epilogue waits on this phase before pushing
  if (CL > 1 && !(p.abl & 64)) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NCW) {
    // producer: x tiles for k-blocks 0 .. KBc-1 of this CTA. One lane per k phase (k-blocks kb = lane mod KSTEP use
    // slots = lane mod KSTEP only), so a slow phase never holds back the tiles of the others (no head-of-line wait).
    constexpr int NPL = (XS % KSTEP == 0 && !RT) ? KSTEP : 1;
    if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (!(AB & 2) && lane < NPL && !(p.abl & 128 && lane > 0)) {
      const int nx = RT ? KBc / 2 : KBc, kx0 = RT ? kb0 / 2 : kb0;
      const int kstep = (p.abl & 128) ? 1 : NPL;
      for (int kb = lane; kb < nx; kb += kstep) {
        const int slot = kb % XS;
        if (kb >= XS) mbar_wait((uint32_t)__cvta_generic_to_shared(&empty[slot]), ((kb / XS) - 1) & 1);
        const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&full[slot]);
        if (p.abl & 1) { mbar_arrive(bar); continue; }
        mbar_expect_tx(bar, MT * 128);
        tma_2d(xring + slot * GG::XT, &xmap, (kx0 + kb) * 64, 0, bar);
      }
    }
  } else {
  const int s = warp % SPC, kq = warp / SPC;
  const int nu = RT ? KBc / KSTEP : (KBc - kq + KSTEP - 1) / KSTEP;   // units of this warp (router: pairs hi/lo of x k-blocks kq + KSTEP*j)
  const int g = lane >> 2, cc = lane & 3;
  const bool gl = !RT && p.grouped;
  const uint8_t* wl = gl ? p.w + (((size_t)grp * p.KB + kb0 + kq) * SPC + s) * 1536 + lane * 16
                         : p.w + ((size_t)(grp * SPC + s) * p.KB + kb0 + (RT ? 0 : kq)) * 1536 + lane * 16;
  const size_t ustep = (size_t)KSTEP * (gl ? SPC : 1) * 1536;
  const uint32_t ring = wring + warp * (R * 1536);
  const uint32_t myrec = recs + warp * 512;
#ifdef MK_ER4
  // compact metadata: linked records use words 0..39 (160 B, lanes 0..9); plain records are one word each (128 B)
  if (!(AB & 1)) {
    if (LE) { if (lane < 10) cp16(myrec + lane * 16, p.esc + (((size_t)c * NCW + warp) * 32 + lane) * 4); }
    else if (lane < 8) cp16(myrec + lane * 16, p.esc + ((size_t)c * NCW + warp) * 32 + lane * 4);
  }
#else
  if (!(AB & 1)) cp16(myrec + lane * 16, p.esc + (((size_t)c * NCW + warp) * 32 + lane) * 4);
#endif
  auto issue = [&](int n) {
    const uint32_t sb = ring + (n % R) * 1536;
    const uint8_t* q = RT ? (wl + (size_t)(2 * KSTEP * (n >> 1) + (n & 1) + 2 * kq) * 1536) : (wl + ustep * n);
    cp16(sb + lane * 16, q); cp16(sb + 512 + lane * 16, q + 512); cp16(sb + 1024 + lane * 16, q + 1024);
  };
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  // cluster: wait for every rank's receive barrier now, under the first loads (the epilogue pushes need no barrier)
  if (CL > 1 && !(p.abl & 64)) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  float acc[MT / 8][4];
#pragma unroll
  for (int i = 0; i < MT / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  // x fragment offsets inside a tile (128B swizzle): row 8i + g, 16-B chunks (2c)^g and (2c+1)^g
  const uint32_t xo0 = g * 128 + (((2 * cc) ^ g) << 4), xo1 = g * 128 + (((2 * cc + 1) ^ g) << 4);
  if constexpr (WG) {
    // wgmma path (SPC % 4 == 0, not the router): the 4 warps of a warpgroup hold the 4 strips of one k-block, so a
    // warpgroup step is m64 x n(MT) x k64: 4 wgmma with A = the decoded units (registers), B = the x tile (TMA ring).
    // Escapes are exact: the true bf16 replaces the decoded value in the A registers. A is double buffered: the
    // registers of step n are rewritten at step n + 2, after the wait at step n + 1 retired step n's wgmma.
    static_assert(SPC % 4 == 0 && !RT, "wgmma path: whole warpgroups of strips");
    float* dacc = &acc[0][0];
    uint32_t aa[2][16];
    int prev_slot = 0;
    auto step = [&](int n, uint32_t (&a)[16]) {
      const int kb = kq + KSTEP * n;
      const int slot = kb % XS;
      cp_wait<R - 1>();
      if (n == 0) {
        __syncwarp();
        MK_TS(1)
#ifdef MK_ER4
        rec0 = lds32(myrec + lane * 4);
#else
        rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
#endif
        rnext = __shfl_sync(0xffffffffu, rec0, 0);
      }
      const uint32_t sb = ring + (n % R) * 1536;
      const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
      const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
      const uint32_t b4 = p.base4;
#pragma unroll
      for (int st = 0; st < 4; st++) {
        HG2(cw[st], b4, hg, hg8)
        a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const uint32_t r0 = rnext;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
#ifdef MK_ER4
        const uint32_t hbv = (r0 >> 18) & 0xFFu;   // the unit holds the true low byte: replace the high byte only
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[q2] & 0xFFFF00FFu) | (hbv << 8));
        }
#else
        const uint32_t lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
        const uint32_t wv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wv << 16)) : ((a[q2] & 0xFFFF0000u) | wv);
        }
#endif
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
      }
      __syncwarp();
      if (n + R < nu) issue(n + R);      // the unit is in registers: its ring slot may refill
      cp_commit();
      mbar_wait((uint32_t)__cvta_generic_to_shared(&full[slot]), (kb / XS) & 1);
      const uint32_t xt = xring + slot * GG::XT;
      wg_fence();
#pragma unroll
      for (int st = 0; st < 4; st++) wgmma_rs<MT>(dacc, a + 4 * st, make_desc(xt + st * 32), (n | st) != 0);
      wg_commit();
      wg_wait<1>();
      if (n > 0 && lane == 0) mbar_arrive((uint32_t)__cvta_generic_to_shared(&empty[prev_slot]));   // step n - 1 is retired
      prev_slot = slot;
    };
    int n = 0;
    for (; n + 1 < nu; n += 2) { step(n, aa[0]); step(n + 1, aa[1]); }
    if (n < nu) step(n, aa[0]);
    wg_wait<0>();
  } else {
  uint32_t xw[MT / 8][8];
  for (int n = 0; n < nu; n++) {
    const int kb = RT ? (kq + KSTEP * (n >> 1)) : (kq + KSTEP * n);   // x k-block (local)
    const int slot = kb % XS;
    const bool loadx = !RT || !(n & 1);
    cp_wait<R - 1>();
    if (n == 0) {
      __syncwarp();
      MK_TS(1)
      if (LE) {
        // linked escapes: words 0..31 n | lane << 8 | elem << 13 | hb << 18 | next << 26, words 32..39 lane first index
        const uint32_t f = (lds32(myrec + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
        rnext = f < 32 ? lds32(myrec + f * 4) : 0xFFFFFFFFu;
      } else if (!(AB & 1)) {
#ifdef MK_ER4
        rec0 = lds32(myrec + lane * 4);
#else
        rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
#endif
        rnext = __shfl_sync(0xffffffffu, rec0, 0);
      }
    }
    const uint32_t sb = ring + (n % R) * 1536;
    const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
    if ((AB & 2) && loadx) {
#pragma unroll
      for (int i = 0; i < MT / 8; i++) { xw[i][0] = w0.x; xw[i][1] = w0.y; xw[i][2] = w0.z; xw[i][3] = w0.w; xw[i][4] = w1.x; xw[i][5] = w1.y; xw[i][6] = w1.z; xw[i][7] = w1.w; }
    }
    if (!(AB & 2) && loadx) {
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
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    if (LE) {
      // this lane's escapes of unit n: the true high byte replaces the decoded one (rare one-lane branch, no shuffle)
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const int e = (rnext >> 13) & 31;
        const uint32_t hb = (rnext >> 18) & 0xFFu;
        const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if ((e >> 1) == q2) a[q2] = (a[q2] & msk) | val;
        const uint32_t nx = rnext >> 26;
        rnext = nx < 32 ? lds32(myrec + nx * 4) : 0xFFFFFFFFu;
      }
    }
#ifdef MK_ER4
    else if (!(AB & 17)) {
      // compact records: the unit holds the true low byte, so lane L only replaces the high byte before the mma
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const uint32_t r0 = rnext, hbv = (r0 >> 18) & 0xFFu;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[q2] & 0xFFFF00FFu) | (hbv << 8));
        }
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
      }
    }
#endif
    if ((AB & 8) || (p.abl & 2)) {
#pragma unroll
      for (int st = 0; st < 16; st++) acc[0][st & 3] += __int_as_float(a[st] & 0x80000001u);
    } else {
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT / 8; i++) mma16816(acc[i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[i][2 * st], xw[i][2 * st + 1]);
    }
#ifndef MK_ER4
    while (!LE && !(AB & 17) && (rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
      const uint32_t lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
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
#endif
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  }
  }   // !WG
  MK_TS(2)
  if constexpr ((AB & 4) != 0) {
    if (lane == 0 && acc[0][0] == 12345.f) ((float*)p.out)[0] = acc[0][1];
    return;
  }
  // reduce the KSTEP warps of each strip: red[warp][row][t]
  constexpr int RS = GG::RS, SST = GG::SST;
  float* rw = red + warp * 16 * RS;
#pragma unroll
  for (int i = 0; i < MT / 8; i++) {
    const int t = 8 * i + 2 * cc;
    rw[g * RS + t] = acc[i][0]; rw[g * RS + t + 1] = acc[i][1];
    rw[(g + 8) * RS + t] = acc[i][2]; rw[(g + 8) * RS + t + 1] = acc[i][3];
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  MK_TS(3)
  const long long ck0 = clock64();
  if (CL == 1) {
    // 8 consecutive rows of one token per thread: one 16-B (bf16) or two 16-B (fp32) stores
    for (int o = threadIdx.x; o < MT * SPC * 2; o += NCW * 32) {
      const int t = o % MT, ss = (o / MT) >> 1, r0 = ((o / MT) & 1) * 8;   // lanes on consecutive tokens: no bank conflicts
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        v[j] = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KSTEP; k2++) v[j] += red[((k2 * SPC + ss) * 16 + r0 + j) * RS + t];
      }
      if (t < p.m && !(p.abl & 4)) {
        const size_t oi = (size_t)t * p.N + (grp * SPC + ss) * 16 + r0;
        if (F32OUT) {
          *(float4*)((float*)p.out + oi) = make_float4(v[0], v[1], v[2], v[3]);
          *(float4*)((float*)p.out + oi + 4) = make_float4(v[4], v[5], v[6], v[7]);
        } else {
          uint4 pk;
          __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]);
          __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]), b3 = __floats2bfloat162_rn(v[6], v[7]);
          pk.x = *(uint32_t*)&b0; pk.y = *(uint32_t*)&b1; pk.z = *(uint32_t*)&b2; pk.w = *(uint32_t*)&b3;
          *(uint4*)((__nv_bfloat16*)p.out + oi) = pk;
        }
      }
    }
  } else if (!(p.abl & 64)) {
    // cluster: rank r owns 8-row groups [r NGO, (r + 1) NGO). Every rank sums its KSTEP warps per group; a group of
    // another rank is pushed straight into that rank's receive buffer (st.async, completing on its mbarrier: no
    // cluster-wide fence, no round trip), an own group waits for the other ranks' pushes, adds them and is stored.
    constexpr int NG = GG::NG, NGO = (NG + CL - 1) / CL;   // receive slots per sender (owner ranges differ by <= 1 group)
    for (int o = threadIdx.x; o < NG; o += NCW * 32) {
      const int t = o % MT, ss = (o / MT) >> 1, r0 = ((o / MT) & 1) * 8;
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        v[j] = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KSTEP; k2++) v[j] += red[((k2 * SPC + ss) * 16 + r0 + j) * RS + t];
      }
      const int owner = ((o + 1) * CL - 1) / NG;            // largest r with r NG / CL <= o
      if (owner != kp) {
        const int sidx = kp < owner ? kp : kp - 1;
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(recvb) + (uint32_t)((sidx * NGO + o - (owner * NG) / CL) * 32)), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"((uint32_t)__cvta_generic_to_shared(rbar)), "r"(owner));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(bar) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst + 16), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]), "r"(bar) : "memory");
      } else {
        mbar_wait((uint32_t)__cvta_generic_to_shared(rbar), 0);
#pragma unroll
        for (int q = 0; q < CL - 1; q++) {
          const float* rp = recvb + (q * NGO + o - (kp * NG) / CL) * 8;
          const float4 a2 = *(const float4*)rp, b2 = *(const float4*)(rp + 4);
          v[0] += a2.x; v[1] += a2.y; v[2] += a2.z; v[3] += a2.w; v[4] += b2.x; v[5] += b2.y; v[6] += b2.z; v[7] += b2.w;
        }
        if (t < p.m && !(p.abl & 4)) {
          const size_t oi = (size_t)t * p.N + (grp * SPC + ss) * 16 + r0;
          if (F32OUT) {
            *(float4*)((float*)p.out + oi) = make_float4(v[0], v[1], v[2], v[3]);
            *(float4*)((float*)p.out + oi + 4) = make_float4(v[4], v[5], v[6], v[7]);
          } else {
            uint4 pk;
            __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]), b3 = __floats2bfloat162_rn(v[6], v[7]);
            pk.x = *(uint32_t*)&b0; pk.y = *(uint32_t*)&b1; pk.z = *(uint32_t*)&b2; pk.w = *(uint32_t*)&b3;
            *(uint4*)((__nv_bfloat16*)p.out + oi) = pk;
          }
        }
      }
    }
  } else {
    // sums[t * SST + row]: 8 rows of one token per thread, lanes on consecutive tokens
    for (int o = threadIdx.x; o < MT * SPC * 2; o += NCW * 32) {
      const int t = o % MT, ss = (o / MT) >> 1, r0 = ((o / MT) & 1) * 8;
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        v[j] = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KSTEP; k2++) v[j] += red[((k2 * SPC + ss) * 16 + r0 + j) * RS + t];
      }
      float* sp = sums + t * SST + ss * 16 + r0;
      *(float4*)sp = make_float4(v[0], v[1], v[2], v[3]);
      *(float4*)(sp + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
  }
  if (p.dbg && threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + 6] = t_; (void)ck0; }
  }  // consumers
  if (CL >= 2 && (p.abl & 64)) {
    // cluster: the strip sums of the CL K ranges are added over distributed shared memory
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    MK_TS(4)
    // every rank sums 1 / CL of the strip outputs: 8 consecutive rows of one token per thread (sums[t * SPC * 16 + row]),
    // 16-B DSMEM loads; the second (relaxed) barrier only waits for every rank's reads, so the output stores come after it
    constexpr int NG = MT * SPC * 2;                       // groups of 8 rows
    constexpr int GPT = (NG + CL * NCW * 32 - 1) / (CL * NCW * 32);
    float4 va[GPT], vb[GPT];
    if (warp < NCW) {
      const uint32_t lsum = (uint32_t)__cvta_generic_to_shared(sums);
#pragma unroll
      for (int k = 0; k < GPT; k++) {
        const int gi = kp * NCW * 32 + threadIdx.x + k * CL * NCW * 32;
        if (gi >= NG) continue;
        const int o = (gi * 8) / (SPC * 16) * GG::SST + (gi * 8) % (SPC * 16);   // padded sums offset
        va[k] = *(const float4*)&sums[o]; vb[k] = *(const float4*)&sums[o + 4];
#pragma unroll
        for (int q = 0; q < CL; q++) {
          if (q == kp) continue;
          uint32_t ra;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(lsum + o * 4), "r"(q));
          float4 a2, b2;
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(a2.x), "=f"(a2.y), "=f"(a2.z), "=f"(a2.w) : "r"(ra) : "memory");
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(b2.x), "=f"(b2.y), "=f"(b2.z), "=f"(b2.w) : "r"(ra + 16) : "memory");
          va[k].x += a2.x; va[k].y += a2.y; va[k].z += a2.z; va[k].w += a2.w;
          vb[k].x += b2.x; vb[k].y += b2.y; vb[k].z += b2.z; vb[k].w += b2.w;
        }
      }
    }
    if (p.dbg && threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + 7] = t_; }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp < NCW) {
#pragma unroll
      for (int k = 0; k < GPT; k++) {
        const int gi = kp * NCW * 32 + threadIdx.x + k * CL * NCW * 32;
        if (gi >= NG) continue;
        const int o = gi * 8, t = o / (SPC * 16), ro = o % (SPC * 16);
        if (t < p.m) {
          const size_t oi = (size_t)t * p.N + grp * SPC * 16 + ro;
          if (F32OUT) {
            *(float4*)((float*)p.out + oi) = va[k];
            *(float4*)((float*)p.out + oi + 4) = vb[k];
          } else {
            uint4 pk;
            __nv_bfloat162 h0 = __floats2bfloat162_rn(va[k].x, va[k].y), h1 = __floats2bfloat162_rn(va[k].z, va[k].w);
            __nv_bfloat162 h2 = __floats2bfloat162_rn(vb[k].x, vb[k].y), h3 = __floats2bfloat162_rn(vb[k].z, vb[k].w);
            pk.x = *(uint32_t*)&h0; pk.y = *(uint32_t*)&h1; pk.z = *(uint32_t*)&h2; pk.w = *(uint32_t*)&h3;
            *(uint4*)((__nv_bfloat16*)p.out + oi) = pk;
          }
        }
      }
    }
  }
  if (p.dbg && warp < NCW) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  MK_TS(5)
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
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg) {
  // abl bit 8: units are in the grouped layout
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  mk::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = out.data_ptr();
  p.m = m; p.N = N; p.KB = (int)KB; p.KBc = (int)(KB / CL);
  p.base4 = (uint32_t)base * 0x01010101u;
  p.base4b = (uint32_t)baseb * 0x01010101u;
  p.abl = (int)(abl & 215);   // 256 | (ab << 9): compile-time ablation variant (MK_ABLATE builds)
  //  // bit 32 (host only): wgmma variant; bit 64: pull (fenced barrier) cluster epilogue; 128: one producer lane
  p.grouped = (abl >> 3) & 1;
  p.dbg = (dbg.defined() && dbg.numel()) ? (long long*)dbg.data_ptr() : nullptr;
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
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router && !(abl & 32) && !(abl & 256) && !(abl & 1024)) {                                   \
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
#define MKW(mt, spc, cl, rr)                                                                                         \
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router && (abl & 32)) {                                      \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    auto kf = mk::kern<mt, spc, cl, rr, false, false, true>;                                                         \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
#define MKA(mt, spc, cl, rr, ab)                                                                                     \
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router && (abl & 256) && ((abl >> 9) & 31) == ab) {          \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    auto kf = mk::kern<mt, spc, cl, rr, false, false, false, ab>;                                                    \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
#define MKE(mt, spc, cl, rr)                                                                                         \
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router && (abl & 1024)) {                                    \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    TORCH_CHECK(!f32, "mk: linked escapes are bf16-out only");                                                   \
    auto kf = mk::kern<mt, spc, cl, rr, false, false, false, 0, true>;                                               \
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
#ifdef MK_ABLATE
  MKA(32, 4, 2, 3, 1) MKA(32, 4, 2, 3, 2) MKA(32, 4, 2, 3, 4) MKA(32, 4, 2, 3, 8) MKA(32, 4, 2, 3, 3) MKA(32, 4, 2, 3, 7) MKA(32, 4, 2, 3, 15)
  MKA(32, 4, 1, 3, 1) MKA(32, 4, 1, 3, 2) MKA(32, 4, 1, 3, 4) MKA(32, 4, 1, 3, 15)
  MKA(32, 4, 3, 3, 1) MKA(32, 4, 3, 3, 2) MKA(32, 4, 3, 3, 4) MKA(32, 4, 3, 3, 8) MKA(32, 4, 3, 3, 7) MKA(32, 4, 3, 3, 15)
  MKA(32, 4, 3, 3, 16) MKA(32, 4, 2, 3, 16) MKA(32, 4, 1, 3, 16)
#endif
  MKE(32, 4, 2, 3) MKE(32, 4, 2, 4) MKE(32, 4, 1, 3) MKE(32, 4, 1, 4) MKE(32, 4, 3, 3) MKE(32, 4, 3, 4) MKE(32, 2, 1, 3) MKE(32, 8, 2, 3)
  MKE(16, 4, 2, 3) MKE(16, 4, 1, 3) MKE(16, 4, 1, 4) MKE(16, 4, 3, 3) MKE(16, 4, 3, 4) MKE(16, 2, 1, 3) MKE(16, 8, 2, 3)
  MKW(32, 4, 2, 4) MKW(32, 4, 2, 3) MKW(32, 4, 1, 4) MKW(16, 4, 1, 4) MKW(16, 4, 2, 3) MKW(16, 4, 2, 4)
  MKW(8, 4, 1, 4) MKW(8, 4, 2, 4)
  MKR(16, 1, 4, 3) MKR(32, 1, 4, 3) MKR(16, 1, 2, 3) MKR(32, 1, 2, 3) MKR(16, 2, 4, 3) MKR(32, 2, 4, 3)
  MKL(16, 2, 1, 3) MKL(16, 4, 1, 3) MKL(16, 4, 2, 3) MKL(16, 8, 2, 3) MKL(16, 2, 2, 3) MKL(16, 8, 1, 3)
  MKL(32, 2, 1, 3) MKL(32, 4, 1, 3) MKL(32, 4, 2, 3) MKL(32, 8, 2, 3) MKL(32, 2, 2, 3) MKL(32, 8, 1, 3)
#ifdef MK_MORE
  MKL(16, 4, 1, 4) MKL(32, 4, 1, 4) MKL(32, 2, 1, 4) MKL(16, 2, 1, 4) MKL(32, 4, 2, 4) MKL(16, 16, 2, 3) MKL(32, 16, 2, 3)
  MKL(32, 4, 3, 3) MKL(16, 4, 3, 3) MKL(8, 4, 3, 3) MKL(32, 4, 3, 4) MKL(16, 4, 3, 4)
  MKL(8, 4, 1, 3) MKL(8, 4, 1, 4) MKL(8, 4, 2, 3) MKL(8, 4, 2, 4)
#endif
  TORCH_CHECK(false, "mk: no instantiation MT=", MT, " SPC=", SPC, " CL=", CL, " R=", R);
}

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

// Tensor-core kernel for m = 33..256 on 12-bit compressed BF16 weights.
// Weights in "natural" k order inside a unit (lane (g, c) holds k = 16s + 2c + {0, 1, 8, 9}), so a warp's decoded
// registers are exactly its rows of a wgmma A fragment, and units of a warpgroup's 4 strips are interleaved per
// k-block ([row group][kb][NWG*4 strips][1536 B]) so a pipeline stage is one contiguous bulk copy.
// CTA = NWG consumer warpgroups (64 rows each) + 1 producer warp. Work item = (row group, token tile, K part).
// Stage = one k-block: x tile (NT tokens x 64 k, 128B swizzle, TMA 2D; tokens >= m are zero-filled) + the row
// group's units. Each consumer warp decodes its unit into A registers, patches escapes (true high byte from
// per-warp records), and the warpgroup issues 4 x wgmma.m64nNTk16 (A = registers, B = x tile).
// K split (S > 1): partials red.add into an FP32 workspace [row][token]; the CTA completing a tile converts it.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace wg {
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
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s_nh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV void red_v2(float* p, float a, float b) { asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(a), "f"(b) : "memory"); }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

DEV void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void wgmma_n128(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void wgmma_n256(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int N> DEV void wgmma_nt(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
template <> DEV void wgmma_nt<64>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n64(d, a0, a1, a2, a3, desc); }
template <> DEV void wgmma_nt<128>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n128(d, a0, a1, a2, a3, desc); }
template <> DEV void wgmma_nt<256>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n256(d, a0, a1, a2, a3, desc); }


struct Params {
  long long* dbg;
  const uint8_t* w;        // [RG][KB][NWG*4][1536]
  const uint32_t* esc;     // [items][NWG*4 warps][32] word0 records (seq = local k-block), sentinel 0xFFFFFFFF
  void* out;               // [m][N] bf16 (or fp32)
  float* ws;               // [N][TT*NT] fp32 workspace (S > 1), zero between calls
  int* cnt;                // [RG*TT] counters (S > 1)
  int m, N, KB, S, TT;
  uint32_t base4, base4b;
  // direct (fp32 out, S > 1): the K parts red.add straight into the output; the K part 0 CTA of each tile zeroes it at
  // the start and publishes the call epoch (per-CTA call counters tick[G], tile flags ready[RG * TT])
  int direct;
  unsigned* tick;
  unsigned* ready;
};

template <int NT, int NWG, int STAGES, int SQ>
struct Geo {
  static constexpr int XT = NT * 128;                        // x tile (bytes) of one k-block, multiple of 1024
  static constexpr int WB = NWG * 4 * 1536;                  // weights of one k-block
  static constexpr int STG = ((SQ * (XT + WB) + 1023) / 1024) * 1024;
  static constexpr int RECS = NWG * 4 * 32 * 4;
  static constexpr int SMEM = 1024 + STAGES * STG + RECS + 2 * STAGES * 8 + 64;
};

template <int NT, int NWG, int STAGES, int SQ, bool ROUTER, bool F32OUT, int ABL = 0>
__global__ void __launch_bounds__(NWG * 128 + 32, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p) {
  using GG = Geo<NT, NWG, STAGES, SQ>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);   // stays in the shared window
  const uint32_t sbase = s2u(smem);
  const uint32_t recs = sbase + STAGES * GG::STG;
  uint64_t* full = (uint64_t*)(smem + STAGES * GG::STG + GG::RECS);
  uint64_t* empty = full + STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int NCW = NWG * 4;
  const int item = blockIdx.x;
  const int ks = item % p.S, tt = (item / p.S) % p.TT, rg = item / (p.S * p.TT);
  const int KBc = p.KB / p.S, kb0 = ks * KBc;
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) { mbar_init(s2u(&full[s]), 1); mbar_init(s2u(&empty[s]), NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  uint32_t* s_ep = (uint32_t*)(empty + STAGES);
  if (F32OUT && p.direct && warp < NCW) {
    // call epoch; the tile's K part 0 zeroes its output rows and publishes the epoch (the others wait at the end)
    if (tid == 0) *s_ep = atomicAdd(p.tick + blockIdx.x, 1u);
    named_sync(1, NWG * 128);
    if (ks == 0) {
      const int mt = min(NT, p.m - tt * NT), R = NWG * 64;
      for (int o = tid; o < mt * (R / 4); o += NWG * 128) {
        const int t = o / (R / 4), q = o - t * (R / 4);
        *(float4*)((float*)p.out + (size_t)(tt * NT + t) * p.N + rg * R + q * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __threadfence();
      named_sync(1, NWG * 128);
      if (tid == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p.ready + rg * p.TT + tt), "r"(*s_ep + 1u) : "memory");
    }
  }
  if (warp == NCW) {
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wsrc = p.w + ((size_t)rg * p.KB + kb0) * GG::WB;
      for (int it = 0; it < KBc / SQ; it++) {
        const int slot = it % STAGES;
        if (it >= STAGES) mbar_wait(s2u(&empty[slot]), ((it / STAGES) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]);
        const uint32_t sb = sbase + slot * GG::STG;
        if (p.dbg && blockIdx.x == 0 && it < 64) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[64 + it] = t_; }
        mbar_expect_tx(bar, ((ABL & 4) ? 0 : SQ * GG::XT) + ((ABL & 8) ? 0 : SQ * GG::WB) + (it == 0 ? GG::RECS : 0));
        if (it == 0) bulk_g2s_nh(recs, p.esc + (size_t)(rg * p.S + ks) * NCW * 32, GG::RECS, bar);
#pragma unroll
        for (int q = 0; q < SQ; q++)
          if (!(ABL & 4)) tma_2d(sb + q * GG::XT, &xmap, ((kb0 + it * SQ + q) / (ROUTER ? 2 : 1)) * 64, tt * NT, bar);
        if (!(ABL & 8)) bulk_g2s(sb + SQ * GG::XT, wsrc + (size_t)it * SQ * GG::WB, SQ * GG::WB, bar, pol);
      }
    }
  } else {
    float acc[NT / 2];
#pragma unroll
    for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
    uint32_t rec = 0xFFFFFFFFu, rnext = 0xFFFFFFFFu;
    int eidx = 0;
    // software pipeline: W registers of k-block j+1 are loaded while k-block j decodes and multiplies;
    // A fragments are double buffered (A0 / A1) so the decode never writes registers an in-flight wgmma reads.
    uint32_t A0[16], A1[16];
    uint4 wr[3];
    auto ldw = [&](const int j) {      // waits for the stage of k-block j (first k-block of a stage) and loads W(j)
      const int st = j / SQ, q = j % SQ;
      const int slot = st % STAGES;
      if (q == 0) {
        mbar_wait(s2u(&full[slot]), (st / STAGES) & 1);
        if (st == 0) { rec = lds32(recs + (warp * 32 + lane) * 4); rnext = __shfl_sync(0xffffffffu, rec, 0); }
      }
      const uint32_t ua = sbase + slot * GG::STG + SQ * GG::XT + q * GG::WB + warp * 1536 + lane * 16;
      wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024);
    };
    auto body = [&](const int j, uint32_t (&A)[16]) {
      const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w}, cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
      uint32_t b4 = p.base4;
      if (ROUTER) b4 = ((kb0 + j) & 1) ? p.base4b : p.base4;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        if (ABL & 1) { A[4 * s] = lg[s]; A[4 * s + 1] = lg8[s]; A[4 * s + 2] = cw[s]; A[4 * s + 3] = lg[s] ^ cw[s]; continue; }
        HG2(cw[s], b4, hg, hg8)
        A[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        A[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        A[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        A[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
      if (j + 1 < KBc) ldw(j + 1);      // prefetch next W while this k-block's math runs
      while ((rnext & 0xFFu) == (uint32_t)j) {
        if (lane == (int)((rnext >> 8) & 31)) {
          const int e = (rnext >> 13) & 31;
          const uint32_t hb = (rnext >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int q = 0; q < 16; q++)
            if ((e >> 1) == q) A[q] = (A[q] & msk) | val;
        }
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec, eidx & 31) : 0xFFFFFFFFu;
      }
      const int st = j / SQ, q = j % SQ;
      const uint64_t d0 = make_desc(sbase + (st % STAGES) * GG::STG + q * GG::XT);
      wg_fence();
      if (!(ABL & 2)) {
#pragma unroll
        for (int s = 0; s < 4; s++) wgmma_nt<NT>(acc, A[4 * s], A[4 * s + 1], A[4 * s + 2], A[4 * s + 3], d0 + 2 * s);
      } else {
#pragma unroll
        for (int s = 0; s < 16; s++) acc[s] += __uint_as_float(A[s] & 0x3f000000u);
      }
      wg_commit();
      wg_wait<1>();
      // k-block j-1 has retired: if it was the last of its stage, release that stage
      if (j >= 1 && ((j - 1) % SQ) == SQ - 1 && (tid & 127) == 0) mbar_arrive(s2u(&empty[((j - 1) / SQ) % STAGES]));
    };
    ldw(0);
#pragma unroll 1
    for (int j = 0; j < KBc; j += 2) {
      body(j, A0);
      if (j + 1 < KBc) body(j + 1, A1);
    }
    wg_wait<0>();
    if (p.dbg && blockIdx.x == 0 && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[128] = t_; }
    // epilogue: acc[4i + {0,1,2,3}] = D[row g (+8 for 2,3)][token 8i + 2c (+1 for odd)], rows of this warp's strip
    const int wgi = warp >> 2, wq = warp & 3;
    const int g = lane >> 2, c = lane & 3;
    const int row0 = rg * NWG * 64 + wgi * 64 + wq * 16;
    if (p.S == 1) {
      // stage the WG's 64 x NT tile (bf16) through the now idle stage memory, then write token rows of 64 columns
      __nv_bfloat16* tile = (__nv_bfloat16*)(smem + wgi * (NT * 64 * 2));
      named_sync(1, NWG * 128);   // all wgmma done in every warpgroup before reusing stage memory
      if (!F32OUT) {
#pragma unroll
        for (int i = 0; i < NT / 8; i++) {
          const int t = 8 * i + 2 * c;
          tile[(t) * 64 + wq * 16 + g] = __float2bfloat16(acc[4 * i + 0]);
          tile[(t + 1) * 64 + wq * 16 + g] = __float2bfloat16(acc[4 * i + 1]);
          tile[(t) * 64 + wq * 16 + g + 8] = __float2bfloat16(acc[4 * i + 2]);
          tile[(t + 1) * 64 + wq * 16 + g + 8] = __float2bfloat16(acc[4 * i + 3]);
        }
        named_sync(1, NWG * 128);
        const int mt = min(NT, p.m - tt * NT);
        for (int o = tid & 127; o < mt * 8; o += 128) {
          const int t = o >> 3, ch = o & 7;
          *(uint4*)((__nv_bfloat16*)p.out + (size_t)(tt * NT + t) * p.N + rg * NWG * 64 + wgi * 64 + ch * 8) = *(const uint4*)(tile + t * 64 + ch * 8);
        }
      } else {
#pragma unroll
        for (int i = 0; i < NT / 8; i++)
#pragma unroll
          for (int h = 0; h < 4; h++) {
            const int t = tt * NT + 8 * i + 2 * c + (h & 1), r = row0 + g + 8 * (h >> 1);
            if (t < p.m) ((float*)p.out)[(size_t)t * p.N + r] = acc[4 * i + h];
          }
      }
    } else {
      // split K: stage the WG's fp32 tile [NT][64] in idle stage memory, add it to ws[token][row] with coalesced
      // v4 reductions; the CTA that completes the tile converts it to the output and re-zeroes ws.
      float* tile = (float*)(smem + wgi * (NT * 64 * 4));
      named_sync(1, NWG * 128);
#pragma unroll
      for (int i = 0; i < NT / 8; i++) {
        const int t = 8 * i + 2 * c;
        tile[(t) * 64 + wq * 16 + g] = acc[4 * i + 0];
        tile[(t + 1) * 64 + wq * 16 + g] = acc[4 * i + 1];
        tile[(t) * 64 + wq * 16 + g + 8] = acc[4 * i + 2];
        tile[(t + 1) * 64 + wq * 16 + g + 8] = acc[4 * i + 3];
      }
      named_sync(1, NWG * 128);
      const int mt = min(NT, p.m - tt * NT);
      const int colbase = rg * NWG * 64 + wgi * 64;
      if (F32OUT && p.direct) {
        // add straight into the output once the tile's K part 0 has zeroed it (published long before this point)
        if (tid == 0 && ks != 0) {
          const unsigned want = *s_ep + 1u;
          unsigned v;
          long long spins = 0;
          do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.ready + rg * p.TT + tt) : "memory");
            if (++spins > (1ll << 24)) __trap();
          } while ((int)(v - want) < 0);
        }
        named_sync(1, NWG * 128);
        for (int o = tid & 127; o < mt * 16; o += 128) {
          const int t = o >> 4, q = o & 15;
          const float4 v = *(const float4*)(tile + t * 64 + q * 4);
          float* dst = (float*)p.out + (size_t)(tt * NT + t) * p.N + colbase + q * 4;
          asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
        return;
      }
      for (int o = tid & 127; o < mt * 16; o += 128) {
        const int t = o >> 4, q = o & 15;
        const float4 v = *(const float4*)(tile + t * 64 + q * 4);
        float* dst = p.ws + (size_t)(tt * NT + t) * p.N + colbase + q * 4;
        asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
      __threadfence();
      named_sync(1, NWG * 128);
      int* s_last = (int*)(smem + NWG * NT * 64 * 4);
      const int cidx = rg * p.TT + tt;
      if (tid == 0) *s_last = (atomicAdd(&p.cnt[cidx], 1) + 1 == p.S);
      named_sync(1, NWG * 128);
      if (*s_last) {
        __threadfence();
        const int R = NWG * 64;
        constexpr int PER = (NT * NWG * 16) / (NWG * 128);   // float4 per thread for a full tile
        float4 v[PER];
#pragma unroll
        for (int j = 0; j < PER; j++) {
          const int o = tid + j * NWG * 128, t = o / (R / 4), q = o - t * (R / 4);
          v[j] = t < mt ? __ldcg((const float4*)(p.ws + (size_t)(tt * NT + t) * p.N + rg * R) + q) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < PER; j++) {
          const int o = tid + j * NWG * 128, t = o / (R / 4), q = o - t * (R / 4);
          if (t < mt) {
            __stcg((float4*)(p.ws + (size_t)(tt * NT + t) * p.N + rg * R) + q, make_float4(0.f, 0.f, 0.f, 0.f));
            if (F32OUT) {
              *(float4*)((float*)p.out + (size_t)(tt * NT + t) * p.N + rg * R + q * 4) = v[j];
            } else {
              __nv_bfloat162 p0 = __floats2bfloat162_rn(v[j].x, v[j].y), p1 = __floats2bfloat162_rn(v[j].z, v[j].w);
              *(uint2*)((__nv_bfloat16*)p.out + (size_t)(tt * NT + t) * p.N + rg * R + q * 4) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
            }
          }
        }
        if (tid == 0) p.cnt[cidx] = 0;
      }
    }
  }
}
}  // namespace wg

static PFN_cuTensorMapEncodeTiled_v12000 wg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt,
            int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa,
            int64_t direct) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  wg::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = out.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.S = (int)S;
  p.TT = (m + (int)NT - 1) / (int)NT;
  p.base4 = (uint32_t)base * 0x01010101u; p.base4b = (uint32_t)baseb * 0x01010101u;
  p.direct = (int)direct;
  p.tick = (unsigned*)cnt.data_ptr();               // direct: cnt holds tick[4096] then ready[4096] for this grid shape
  p.ready = p.tick + 4096;
  const int RG = N / (64 * (int)NWG);
  const int G = RG * p.TT * (int)S;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)NT};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = wg_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
  const bool f32 = out.scalar_type() == torch::kFloat32;
#define WGLA(nt, nwg, stg, sq, ro, fo, ab)                                                                          \
  if (NT == nt && NWG == nwg && SQa == sq && (bool)router == ro && f32 == fo && abl == ab) {                                         \
    using GG = wg::Geo<nt, nwg, stg, sq>;                                                                      \
    auto kf = wg::kern<nt, nwg, stg, sq, ro, fo, ab>;                                                              \
    static bool init = false;                                                                              \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; } \
    kf<<<G, nwg * 128 + 32, GG::SMEM, st>>>(map, p);                                                       \
    return;                                                                                                \
  }
#define WGL(nt, nwg, stg, sq, ro, fo) WGLA(nt, nwg, stg, sq, ro, fo, 0)
#ifdef WG_ABL
  WGLA(128, 1, 4, 2, false, false, 15) WGLA(128, 2, 3, 2, false, false, 15) WGLA(128, 2, 3, 2, false, false, 2) WGLA(128, 2, 3, 2, false, false, 1)
#endif
  WGL(128, 1, 4, 2, false, false) WGL(128, 2, 3, 2, false, false) WGL(128, 2, 2, 4, false, false) WGL(128, 1, 2, 4, false, false)
  WGL(256, 1, 2, 2, false, false) WGL(256, 2, 2, 2, false, false)
  WGL(64, 1, 4, 2, false, false) WGL(64, 2, 4, 2, false, false)
  WGL(128, 1, 4, 2, true, true) WGL(256, 1, 2, 2, true, true) WGL(64, 1, 4, 2, true, true)
  TORCH_CHECK(false, "wg: no instantiation NT=", NT, " NWG=", NWG, " router=", router);
}

// Balanced skinny kernel (m <= 8) for any strip count. With S strips on G CTAs (one per SM), CTA c owns q = S / G
// whole strips and an even share of the units of the r = S - qG leftover strips ("spill", flattened strip-major), so
// every SM streams the same number of bytes. A CTA streams its spill units first: once every warp is past them, the
// CTA sums them across warps and adds them to a 64-bit word per output, (count << 56) + sum in 2^-30 fixed point, with
// one atomic each. The atomics' results are only looked at after the CTA's whole strips, so their latency hides behind
// streaming; the contribution that brings a word's count to the strip's number of CTAs writes that output and clears
// the word for the next call. Per-warp cp.async rings, decode and escape corrections as in sk15: warp w handles the
// CTA's units w, w + 16, ... (spill units first, then the whole strips).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace sk18 {
#ifdef SK_TL
__device__ long long tl[2048 * 8];   // per-CTA timeline (globaltimer): start, first data, loop end, reduced, end
#define SKT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define SKT(k)
#endif
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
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

#ifndef SK18_ABL
#define SK18_ABL 0
#endif
constexpr int NW = 16, RS = 20, SEGF = 8 * RS;
constexpr int SLOT = 1536 + 1024;   // per warp: unit planes (3 x 512 B) + x fragments (32 lanes x 32 B)
constexpr int MAXSP = 3;            // spill segments a CTA may touch

// dynamic smem: [NW][R][SLOT] ring, slots[NW][MAXSEG][SEGF] floats, records [NW][512 B]. No static smem: it would
// move the ring off 128 B alignment, which doubles the L2 sectors of every cp.async.
template <int R, int MAXSEG, bool ROUTER>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
     const uint32_t* __restrict__ esc, unsigned long long* __restrict__ ws,
     int m, int q, int SU, int kbs, int K, int N, uint32_t base4, uint32_t base4b) {
  extern __shared__ __align__(128) unsigned char smem[];
  SKT(0)
  const int c = blockIdx.x, G = gridDim.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int sbeg = c * SU / G, send = (c + 1) * SU / G;   // SU * G < 2^31 for every layer
  const int ns = send - sbeg;                      // spill units of this CTA
  const int ntot = ns + (q << kbs);
  const int nu = (ntot - warp + NW - 1) / NW;      // units of this warp: list index warp + NW n < ntot
  const int nsw = (ns - warp + NW - 1) / NW > 0 ? (ns - warp + NW - 1) / NW : 0;   // of which spill units
  const int sp0 = G * q;                           // first spill strip
  const int ssg0 = sbeg >> kbs;                    // first spill strip of this CTA, relative to sp0
  const int nss = ns > 0 ? ((send - 1) >> kbs) - ssg0 + 1 : 0;   // spill segments
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xrow = x + (size_t)(g < m ? g : m - 1) * K + cc * 16;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * (R * SLOT);
  float* slots = (float*)(smem + NW * R * SLOT);
  float* myslot = slots + warp * (MAXSEG * SEGF);
  const uint32_t recs = (uint32_t)__cvta_generic_to_shared(smem) + NW * R * SLOT + NW * MAXSEG * SEGF * 4 + warp * 512;
  // list index i -> unit (spill units, then the whole strips: both runs are contiguous in the unit order)
  const int ubs = sp0 * KB + sbeg, ubm = c * q * KB - ns;
  auto unit_of = [&](int i) { return (i < ns ? ubs : ubm) + i; };
  auto issue = [&](int n) {
    const uint32_t sb = ring + (n % R) * SLOT;
    const int u = unit_of(warp + NW * n);
    const uint8_t* p = w + (size_t)u * 1536 + lane * 16;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
    const int kb = u & (KB - 1);
    const __nv_bfloat16* xp = xrow + (ROUTER ? (kb >> 1) : kb) * 64;
    if (g < m) { cp16(sb + 1536 + lane * 32, xp); cp16(sb + 1536 + lane * 32 + 16, xp + 8); }
  };
  const int xl = ((g < m ? g : m - 1) * 4 + cc) * 32;   // x fragment of this lane's token, copied by lane (min(g, m-1), cc)
  cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  // spill segments a warp skips must read as zero
  if (!(SK18_ABL & 32)) for (int i = lane; i < MAXSP * SEGF; i += 32) myslot[i] = 0.f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  int cur = 0;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  // deferred spill atomics (warps 0 .. nss-1, one spill segment each)
  unsigned long long sadd[4] = {0ull, 0ull, 0ull, 0ull}, sold[4] = {0ull, 0ull, 0ull, 0ull};
  int sncta = 0;
  auto flush = [&]() {
    float* sl = myslot + cur * SEGF;
    sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
  };
  auto sum16 = [&](int sg, int t, int r0) {
    float4 v = *(const float4*)&slots[sg * SEGF + t * RS + r0];
#pragma unroll
    for (int ww = 1; ww < NW; ww++) {
      const float4 v2 = *(const float4*)&slots[(ww * MAXSEG + sg) * SEGF + t * RS + r0];
      v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w;
    }
    return v;
  };
  auto cta_of = [&](int us) { return ((us + 1) * G - 1) / SU; };
  // all warps past their spill units: sum the spill segments and issue their atomics (results checked at the end)
  auto spill_done = [&]() {
    if (nsw > 0) flush();
    __syncthreads();
    if (warp < nss && lane < m * 4) {
      const int sg = warp, sstrip = ssg0 + sg, strip = sp0 + sstrip;
      sncta = cta_of(((sstrip + 1) << kbs) - 1) - cta_of(sstrip << kbs) + 1;
      const int t = lane >> 2, r0 = (lane & 3) * 4;
      const float4 v = sum16(sg, t, r0);
      if (sncta == 1) {
        if (ROUTER) {
          *(float4*)((float*)out + (size_t)t * N + strip * 16 + r0) = v;
        } else {
          __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
          *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + strip * 16 + r0) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
        }
      } else {
        const float vv[4] = {v.x, v.y, v.z, v.w};
        unsigned long long* wp = ws + ((size_t)strip * 8 + t) * 16 + r0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          sadd[j] = (1ull << 56) + (unsigned long long)__double2ll_rn((double)vv[j] * 1073741824.0);
          sold[j] = atomicAdd(wp + j, sadd[j]);
        }
      }
    }
  };
  auto body = [&](int n, int u, int seg) {
    cp_wait<R - 1>();
    __syncwarp();
    if (n == 0) { SKT(1) }
    if (n == 0) {
      rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    const uint32_t sb = ring + (n % R) * SLOT;
    const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
    const uint4 x0 = lds128(sb + 1536 + xl), x1 = lds128(sb + 1536 + xl + 16);
    const int kb = u & (KB - 1);
    if (seg != cur) { flush(); cur = seg; }
    uint32_t b4 = base4;
    if (ROUTER) b4 = (kb & 1) ? base4b : base4;
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      HG2(cw[s], b4, hg, hg8)
      a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int s = 0; s < 4; s++) mma16816(acc, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
    // escapes of this unit: exact correction (+w*x - v*x)
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, qq = (e >> 1) & 3, h = e & 1;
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
          if (q2 == qq) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
      }
      mma16816(acc, aw[0], aw[1], aw[2], aw[3], b0, b1);
      mma16816(acc, av[0], av[1], av[2], av[3], b0, b1);
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  };
  // spill units, their sums, then the whole strips
  for (int n = 0; n < nsw; n++) {
    const int u = ubs + warp + NW * n;
    body(n, u, (u >> kbs) - sp0 - ssg0);
  }
  if (ns > 0) spill_done();
  cur = MAXSP;
  for (int n = nsw; n < nu; n++) {
    const int u = ubm + warp + NW * n;
    body(n, u, MAXSP + (u >> kbs) - c * q);
  }
  if (q > 0) flush();
  SKT(2)
  __syncthreads();
  SKT(3)
  // whole strips: straight to the output
  const int mo4 = m * 4, nout4 = q * mo4;
  for (int ob = threadIdx.x; ob < nout4; ob += NW * 32) {
    const int sg = ob / mo4, rem = ob - sg * mo4, t = rem >> 2, r0 = (rem & 3) * 4;
    const int strip = c * q + sg;
    const float4 v = sum16(MAXSP + sg, t, r0);
    if (ROUTER) {
      *(float4*)((float*)out + (size_t)t * N + strip * 16 + r0) = v;
    } else {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + strip * 16 + r0) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
    }
  }
  // spill strips: the contribution that completes an output writes it
  if (warp < nss && lane < m * 4 && sncta > 1) {
    const int strip = sp0 + ssg0 + warp, t = lane >> 2, r0 = (lane & 3) * 4;
    unsigned long long* wp = ws + ((size_t)strip * 8 + t) * 16 + r0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if ((int)((sold[j] + (1ull << 55)) >> 56) + 1 == sncta) {
        const long long tot = (long long)(sold[j] + sadd[j] - ((unsigned long long)sncta << 56));
        const float o = (float)((double)tot * (1.0 / 1073741824.0));
        wp[j] = 0ull;
        if (ROUTER) ((float*)out)[(size_t)t * N + strip * 16 + r0 + j] = o;
        else ((__nv_bfloat16*)out)[(size_t)t * N + strip * 16 + r0 + j] = __float2bfloat16_rn(o);
      }
    }
  }
#ifdef SK_TL
  __syncthreads();
#endif
  SKT(4)
}
}  // namespace sk18

void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws,
              int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int q = (int)(S / G), SU = (int)((S - q * G) * KB);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  unsigned long long* wsp = (unsigned long long*)ws.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK18(r, ms, ro)                                                                                        \
  if (R == r && maxseg == ms && router == ro) {                                                                \
    auto kf = sk18::kern<r, ms, ro>;                                                                           \
    const int smem = sk18::NW * r * sk18::SLOT + sk18::NW * ms * sk18::SEGF * 4 + sk18::NW * 512;               \
    static bool init = false;                                                                                  \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }   \
    kf<<<(int)G, 512, smem, st>>>(wp, xp, out.data_ptr(), ep, wsp, m, q, SU, kbs, K, N, b4, b4b);              \
    return;                                                                                                    \
  }
  SK18(3, 3, false) SK18(4, 3, false)
  SK18(3, 4, false) SK18(4, 4, false)
  SK18(3, 5, false) SK18(4, 5, false)
  SK18(3, 6, false)
  SK18(3, 3, true) SK18(4, 3, true)
  TORCH_CHECK(false, "sk18: no instantiation for R=", R, " maxseg=", maxseg, " router=", router);
}

// Router GEMV (m <= 32) on 12-bit compressed hi/lo BF16 units (k-block kb' = 2 kb + part), FP32 out, all SMs.
// CTA c covers RG strips (16 rows each) and a K range of XKB x k-blocks: G = (16 / RG) * S CTAs. Every warp holds
// whole units (no ring: the CTA's 48 KB or so all lands at once); the CTA's x range is copied to shared memory once.
// Warp w handles strip w % RG and x k-blocks w / RG + (16 / RG) i, hi and lo, so each x fragment serves both parts.
// The K ranges of a row group are summed with fp32 red.add straight into the output: the row group's first CTA zeroes
// its output rows at the start and then publishes the call epoch (its own call counter), and
// the other CTAs wait for that epoch before adding (they finish long after it is published). tick holds one call
// counter per CTA (each CTA's counter advances once per call, so they agree without contention); tick and ready must
// not be shared with another grid shape.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace rt2 {
#ifdef RT2_TL
__device__ long long tl[2048 * 8];
#define RTT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define RTT(k)
#endif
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
DEV void red1(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }

constexpr int NW = 16;
constexpr int K = 8192, XKBT = K / 64;   // x k-blocks in all

template <int MT, int RG, int S>
struct Geo {
  static constexpr int NT = MT / 8;
  static constexpr int XKB = XKBT / S;                 // x k-blocks per CTA
  static constexpr int UPW = RG * XKB * 2 / NW;        // units per warp (hi + lo of UPW / 2 x k-blocks)
  static constexpr int XSL = NT * 1024;                // x k-block in smem: [n-tile][lane][32 B]
  static constexpr int RS = MT + 4;
  static constexpr int WOFF = 0, XOFF = NW * UPW * 1536, ROFF = XOFF + XKB * XSL, SOFF = ROFF + NW * 512;
  static constexpr int SMEM = SOFF + NW * 16 * RS * 4 + 16;
};

template <int MT, int RG, int S>
__global__ void __launch_bounds__(NW * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, const uint32_t* __restrict__ esc,
     unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, uint32_t b4h, uint32_t b4l) {
  using GG = Geo<MT, RG, S>;
  constexpr int NT = GG::NT, XKB = GG::XKB, UPW = GG::UPW, RS = GG::RS;
  constexpr int XSTEP = NW / RG;                       // x k-block stride of a warp
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const int c = blockIdx.x, G = gridDim.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rg = c / S, ks = c % S;
  const int s = warp % RG, j0 = warp / RG;
  const int strip = rg * RG + s;
  const int g = lane >> 2, cc = lane & 3;
  float* slots = (float*)(smem + GG::SOFF);
  unsigned* s_epoch = (unsigned*)(smem + GG::SOFF + NW * 16 * RS * 4);
  RTT(0)
  // ticket first: its reply would queue behind the weight burst otherwise
  unsigned tk0 = 0;
  if (threadIdx.x == 0) tk0 = atomicAdd(tick + c, 1u);   // per-CTA call counter: no contention
  // weight units of this warp (all at once), then its escape records, as one group
  const uint32_t wb = sb + GG::WOFF + warp * UPW * 1536;
  auto load_unit = [&](int u) {
    const int xk = ks * XKB + j0 + XSTEP * (u >> 1);
    const uint8_t* p = w + ((size_t)strip * (2 * XKBT) + 2 * xk + (u & 1)) * 1536 + lane * 16;
    cp16(wb + u * 1536 + lane * 16, p); cp16(wb + u * 1536 + 512 + lane * 16, p + 512); cp16(wb + u * 1536 + 1024 + lane * 16, p + 1024);
  };
  load_unit(0);
  const uint32_t myrec = sb + GG::ROFF + warp * 512;
  cp16(myrec + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
  // x range of the CTA: [XKB][n-tile][lane (g, cc)][32 B] = x[8 i + g][kb * 64 + 16 cc .. + 15]
  for (int q = threadIdx.x; q < XKB * NT * 32 * 2; q += NW * 32) {
    const int h = q & 1, ln = (q >> 1) & 31, i = (q >> 6) % NT, kb = (q >> 6) / NT;
    const int t = 8 * i + (ln >> 2);
    if (t < m) cp16(sb + GG::XOFF + kb * GG::XSL + i * 1024 + ln * 32 + h * 16, x + (size_t)t * K + (ks * XKB + kb) * 64 + (ln & 3) * 16 + h * 8);
  }
  cp_commit();
#pragma unroll
  for (int u = 1; u < UPW; u++) load_unit(u);
  cp_commit();
  // call epoch; the row group's first CTA zeroes its output rows and publishes the epoch
  if (threadIdx.x == 0) *s_epoch = tk0;
  __syncthreads();
  const unsigned epoch = *s_epoch;
  if (ks == 0) {
    for (int q = threadIdx.x; q < m * RG * 16; q += NW * 32) {
      const int t = q / (RG * 16), r = q % (RG * 16);
      out[(size_t)t * 256 + rg * RG * 16 + r] = 0.f;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + rg), "r"(epoch + 1) : "memory");
  }
  cp_wait<1>();
  __syncthreads();
  RTT(1)
  unsigned rdy = 0;
  if (ks != 0 && threadIdx.x == 0) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rdy) : "l"(ready + rg) : "memory");
  float acc2[2][NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc2[0][i][0] = acc2[0][i][1] = acc2[0][i][2] = acc2[0][i][3] = acc2[1][i][0] = acc2[1][i][1] = acc2[1][i][2] = acc2[1][i][3] = 0.f;
  uint32_t rec0 = lds32(myrec + lane * 16), rec1 = lds32(myrec + lane * 16 + 4);
  uint32_t rnext = __shfl_sync(0xffffffffu, rec0, 0);
  int eidx = 0;
#pragma unroll
  for (int u = 0; u < UPW; u++) {
    if (u == 1) cp_wait<0>();                             // this warp's own units: no CTA barrier needed
    float (*acc)[4] = acc2[u & 1];                        // two accumulator sets: independent mma chains
    const int jl = j0 + XSTEP * (u >> 1);                 // local x k-block
    uint32_t xw[NT][8];
    const uint32_t xs = sb + GG::XOFF + jl * GG::XSL + lane * 32;
#pragma unroll
    for (int i = 0; i < NT; i++) {
      const uint4 a = lds128(xs + i * 1024), b = lds128(xs + i * 1024 + 16);
      xw[i][0] = a.x; xw[i][1] = a.y; xw[i][2] = a.z; xw[i][3] = a.w; xw[i][4] = b.x; xw[i][5] = b.y; xw[i][6] = b.z; xw[i][7] = b.w;
    }
    const uint32_t ub = wb + u * 1536;
    const uint4 w0 = lds128(ub + lane * 16), w1 = lds128(ub + 512 + lane * 16), w2 = lds128(ub + 1024 + lane * 16);
    const uint32_t b4 = (u & 1) ? b4l : b4h;
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < NT; i++) mma16816(acc[i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[i][2 * st], xw[i][2 * st + 1]);
    while ((rnext & 0xFFu) == (uint32_t)u) {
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
        mma16816(acc[i], aw[0], aw[1], aw[2], aw[3], b0, b1);
        mma16816(acc[i], av[0], av[1], av[2], av[3], b0, b1);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
  }
  RTT(2)
  // sum the XSTEP warps of each strip, then add the row group's part into the output
  float* sl = slots + warp * 16 * RS;
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++)
#pragma unroll
    for (int e2 = 0; e2 < 4; e2++) acc[i][e2] = acc2[0][i][e2] + acc2[1][i][e2];
#pragma unroll
  for (int i = 0; i < NT; i++) {
    const int t = 8 * i + 2 * cc;
    sl[g * RS + t] = acc[i][0]; sl[g * RS + t + 1] = acc[i][1];
    sl[(g + 8) * RS + t] = acc[i][2]; sl[(g + 8) * RS + t + 1] = acc[i][3];
  }
  if (ks != 0 && threadIdx.x == 0 && (int)(rdy - (epoch + 1)) < 0) {
    unsigned v;
    long long spins = 0;
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + rg) : "memory");
      if (++spins > (1ll << 24)) __trap();   // the first CTA of the row group never published: give up loudly
    } while ((int)(v - (epoch + 1)) < 0);
  }
  __syncthreads();
  RTT(3)
  for (int q = threadIdx.x; q < m * RG * 16; q += NW * 32) {
    const int t = q / (RG * 16), r = q % (RG * 16), ss = r >> 4, rr = r & 15;
    float v = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < XSTEP; k2++) v += slots[((k2 * RG + ss) * 16 + rr) * RS + t];
    red1(out + (size_t)t * 256 + rg * RG * 16 + r, v);
  }
#ifdef RT2_TL
  __syncthreads();
  RTT(4)
#endif
}
}  // namespace rt2

void rt2_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor tick, torch::Tensor ready,
             int64_t base, int64_t baseb, int64_t MT, int64_t RG, int64_t S) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int m = x.size(0);
  const uint32_t b4h = (uint32_t)base * 0x01010101u, b4l = (uint32_t)baseb * 0x01010101u;
#define RT2(mt, rg, s)                                                                                          \
  if (MT == mt && RG == rg && S == s) {                                                                         \
    using GG = rt2::Geo<mt, rg, s>;                                                                             \
    auto kf = rt2::kern<mt, rg, s>;                                                                             \
    static bool init = false;                                                                                   \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; } \
    kf<<<16 / rg * s, 512, GG::SMEM, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), \
                                          (const uint32_t*)esc.data_ptr(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, b4h, b4l); \
    { auto e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "rt2 launch: ", cudaGetErrorString(e), " smem ", GG::SMEM); } \
    return;                                                                                                     \
  }
  RT2(8, 4, 32) RT2(16, 4, 32) RT2(32, 4, 32)
  TORCH_CHECK(false, "rt2: no instantiation for MT=", MT, " RG=", RG, " S=", S);
}

// Dense GEMM for 65 <= m <= 256 (x BF16 [m, K], W BF16 [N, K], out BF16 [m, N]) on wgmma, with K split across a
// thread block cluster. CTA tile: MT tokens x NC weight rows x one K range of KS k-blocks; the CL CTAs of a
// cluster take the CL K ranges of the same NC rows and add their partials through distributed shared memory
// (each CTA sums and writes MT / CL of the tokens). Large tiles + the cluster K split read x and W from L2 far
// fewer times than cuBLAS's 64x64 full-K tiles at these shapes (L2 -> SM traffic is what bounds them).
// Warpgroup 0 = producer (one thread issues the TMA loads of each stage: x tile MT x 64 k and W tile NC x 64 k, both
// 128B swizzled); warpgroups 1 .. MT/64 = consumers, each 64 tokens: 4 x wgmma.m64nNCk16 per stage (A = x, B = W,
// both K-major in shared memory).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace dg {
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
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV float4 ld_dsmem4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}

// generated by src/gen_wgss.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A and B from smem descriptors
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
template <> DEV void wgmma_ss<72>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<80>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<112>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %58, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<136>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %70, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<144>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<152>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %78, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<160>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %82, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<176>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %90, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}


template <int MT, int NC, int CL, int STG, bool PUSH = false>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile: MT tokens x 64 k (bf16), 128B swizzle; multiple of 1024
  static constexpr int WT = NC * 128;          // W tile: NC rows x 64 k; multiple of 1024 (NC % 8 == 0)
  static constexpr int STAGE = XT + WT;
  static constexpr int RING = STG * STAGE;
  static constexpr int TPR = MT / CL;          // tokens each cluster rank sums and writes
  static constexpr int CHUNK = TPR * NC * 4;   // one rank's slice of a partial, in fragment order
  static constexpr int RECV = (CL - 1) * CHUNK;   // slices received from the other ranks
  // after the main loop the ring holds the staging slices [0, CL * CHUNK) and the receive buffer after them
  // push: the slices land in a receive buffer of their own after the ring (no aliasing, so no barrier before sending)
  static constexpr int BODY = PUSH ? RING + RECV : (RING > (2 * CL - 1) * CHUNK ? RING : (2 * CL - 1) * CHUNK);
  static constexpr int RECV0 = PUSH ? RING : CL * CHUNK;
  static constexpr int SMEM = 1024 + BODY + (2 * STG + 1) * 8 + 64;
};

DEV void bulk_s2s(uint32_t dst_cluster, uint32_t src, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src), "r"(bytes), "r"(bar_cluster) : "memory");
}

template <int MT, int NC, int CL, int STG, bool PUSH = false>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, __nv_bfloat16* __restrict__ out,
     int m, int N, int KS, long long* dbg, int ntiles, int pk) {
#define DG_TS(k) if (dbg && threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); dbg[blockIdx.x * 8 + (k)] = t_; }
#define DG_CK(k) if (dbg && threadIdx.x == 128) { dbg[2048 + blockIdx.x * 8 + (k)] = clock64(); }
  DG_TS(0)
  constexpr int NCW = MT / 64, NTH = (NCW + 1) * 128;
  using GG = Geo<MT, NC, CL, STG, PUSH>;
  constexpr int TPR = GG::TPR, NCH = NC / 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  uint64_t* rbar = empty + STG;
  const int tid = threadIdx.x, wgi = tid >> 7;
  const int rank = blockIdx.x % CL, tile = (blockIdx.x / CL) % ntiles, t0 = (blockIdx.x / CL / ntiles) * MT;   // token tile offset
  const int kb0 = rank * KS, n0 = tile * NC;
  // thread 0 (the producer) sets up the barriers and issues the first stages straight away; everyone else syncs after
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]);
    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(sb + slot * GG::STAGE, &xmap, (kb0 + s) * 64, t0, bar);
    if (pk) tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, 0, (tile * (KS * CL) + kb0 + s) * NC, bar);   // packed: contiguous
    else tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, (kb0 + s) * 64, n0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
    mbar_init(s2u(rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KS; s++) issue(s);
    if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);   // the slices of the other ranks land here
  }
  __syncthreads();
  // push: announce the receive barrier now (relaxed); senders wait on this phase just before pushing
  if (PUSH && CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[NC / 2];
#pragma unroll
  for (int i = 0; i < NC / 2; i++) acc[i] = 0.f;
  if (wgi == 0) {
    if (tid == 0) {
      for (int s = STG; s < KS; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }
    }
  } else {
    const int cw = wgi - 1;
    for (int s = 0; s < KS; s++) {
      const int slot = s % STG;
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      if (s == 0) { DG_TS(1) }
      const uint32_t xa = sb + slot * GG::STAGE + cw * 64 * 128;
      const uint32_t wa = sb + slot * GG::STAGE + GG::XT;
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);
      wg_commit();
      wg_wait<1>();
      if (s > 0 && (tid & 127) == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));
    }
    wg_wait<0>();
    DG_TS(2)
  }
  // K-range partials. Rank r owns tokens [r TPR, (r + 1) TPR). A consumer warp holds 16 tokens (one owner): the owner's
  // warps keep their accumulators; every other warp writes its fragments, in their register order ([j][lane][4]), to a
  // staging slice for the owner, and one bulk copy per owner moves each slice into that owner's receive buffer. The
  // owner's warp with the same position reads exactly its own fragment positions back: no layout change anywhere.
  constexpr int FR = NCH * 32 * 16;                       // bytes of one warp's fragments
  const int w = (tid & 127) >> 5, l = tid & 31, cw = wgi - 1;
  const int tw = cw * 64 + w * 16;                        // first token of this consumer warp
  const int own = tw / TPR, wo = (tw - own * TPR) / 16;   // owner rank, warp index inside the owner's tokens
  if (PUSH && CL > 1) {
    // each non-owner warp pushes its fragments from registers into the owner's receive slot (st.async completing on
    // the owner's mbarrier) as soon as its own wgmma retired; owners wait for (CL - 1) slices, add and store
    if (wgi > 0) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive barrier is set up
      if (own != rank) {
        const int slot = rank < own ? rank : rank - 1;
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sb + GG::RECV0 + (uint32_t)(slot * GG::CHUNK + wo * FR + l * 16)), "r"(own));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(own));
#pragma unroll
        for (int j = 0; j < NCH; j++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(bar) : "memory");
      } else {
        mbar_wait(s2u(rbar), 0);
#pragma unroll
        for (int q = 0; q < CL - 1; q++) {
          const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
          for (int j = 0; j < NCH; j++) {
            float4 v;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
            acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
          }
        }
      }
    }
  }
  if (!PUSH && CL > 1) {
    if (wgi > 0) named_sync(1, NCW * 128);                // every consumer is done with the ring (staging aliases it)
    if (wgi > 0 && own != rank) {
      const uint32_t st = sb + (uint32_t)((own * (TPR / 16) + wo) * FR + l * 16);
#pragma unroll
      for (int j = 0; j < NCH; j++)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(st + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]),
                     "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    DG_TS(3)
    // every rank is past its main loop (its ring may now receive) and has its receive barrier set up. Relaxed arrive:
    // the ring's last reads (wgmma) are retired and the slices travel by bulk copy with complete_tx on the receiver's
    // mbarrier, so no memory fence is needed (a release here costs a GPU-scope MEMBAR under full memory load)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (tid == 0) {
#pragma unroll
      for (int q = 1; q < CL; q++) {
        const int r = (rank + q) % CL;
        const int slot = rank < r ? rank : rank - 1;          // slot of sender `rank` at owner r
        bulk_s2s(mapa(sb + GG::RECV0 + slot * GG::CHUNK, r), sb + r * GG::CHUNK, GG::CHUNK, mapa(s2u(rbar), r));
      }
    }
    if (wgi > 0 && own == rank) {
      mbar_wait(s2u(rbar), 0);
#pragma unroll
      for (int q = 0; q < CL - 1; q++) {
        const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
        for (int j = 0; j < NCH; j++) {
          float4 v;
          asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
          acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
        }
      }
    }
    DG_TS(5)
    // once every rank has its slices, every copy out of this CTA is done: arrive now, wait before exiting
    if (wgi == 0 || own != rank) mbar_wait(s2u(rbar), 0);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if (wgi > 0 && own == rank) {
    // d[4j + {0,1,2,3}] = (token tw + l/4 (+8), row 8 j + 2 (l%4) (+1)) -> bf16 pairs
    const int t = t0 + tw + (l >> 2);
#pragma unroll
    for (int j = 0; j < NCH; j++) {
      const int n = n0 + 8 * j + 2 * (l & 3);
      if (n < N) {
        __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]), h1 = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
        if (t < m) *(__nv_bfloat162*)(out + (size_t)t * N + n) = h0;
        if (t + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t + 8) * N + n) = h1;
      }
    }
  }
  DG_TS(6)
  if (!PUSH && CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  DG_TS(4)
  DG_CK(7)
}
}  // namespace dg

static PFN_cuTensorMapEncodeTiled_v12000 dg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap dg_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = dg_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg) {
  long long* dbgp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  // w: BF16 [N, K], or packed [ceil(N / NC)][K / 64][NC][64] as [rows, 64] (each stage's W tile one contiguous block)
  const int m = x.size(0), K = x.size(1), N = out.size(1), pk = w.size(1) == 64 && K != 64 ? 1 : 0;
  TORCH_CHECK(K % (64 * CL) == 0, "dg: K must split into CL ranges of whole k-blocks");   // STG >= 100: push epilogue
  const int KS = K / 64 / (int)CL, ntiles = (N + (int)NC - 1) / (int)NC, ttiles = (m + (int)MT - 1) / (int)MT;
  CUtensorMap xmap = dg_map(x.data_ptr(), m, K, (int)MT);
  CUtensorMap wmap = pk ? dg_map(w.data_ptr(), (int)w.size(0), 64, (int)NC) : dg_map(w.data_ptr(), N, K, (int)NC);
  auto st = at::cuda::getCurrentCUDAStream();
#define DGL(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, stg)
#define DGP(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 100))
#define DGX(mt, nc, cl, stg, push, code)                                                                            \
  if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \
    using GG = dg::Geo<mt, nc, cl, stg, push>;                                                                      \
    auto kf = dg::kern<mt, nc, cl, stg, push>;                                                                      \
    static bool init = false;                                                                                       \
    if (!init) {                                                                                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                              \
      if (cl > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                       \
      init = true;                                                                                                  \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)(ttiles * ntiles * cl)); lc.blockDim = dim3((mt / 64 + 1) * 128); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, (__nv_bfloat16*)out.data_ptr(), m, N, KS, dbgp, ntiles, pk);              \
    TORCH_CHECK(e == cudaSuccess, "dg launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  DGL(64, 64, 1, 8) DGL(64, 64, 1, 12)
  DGL(128, 136, 4, 4) DGL(128, 136, 2, 4) DGL(128, 136, 1, 4) DGL(128, 80, 4, 5) DGL(128, 72, 4, 5)
  DGL(256, 136, 2, 3) DGL(128, 144, 4, 4) DGL(128, 144, 2, 4)
  DGL(128, 144, 4, 6) DGL(128, 136, 2, 6) DGL(128, 80, 4, 8) DGL(128, 136, 2, 5) DGL(128, 136, 1, 6)
  DGL(64, 80, 4, 8) DGL(64, 80, 4, 12) DGL(64, 136, 4, 6) DGL(64, 144, 4, 6) DGL(64, 136, 2, 6) DGL(64, 136, 1, 8)
  DGL(128, 72, 2, 6) DGL(128, 80, 2, 6) DGL(128, 72, 2, 8) DGL(128, 64, 2, 8) DGL(128, 96, 2, 5)
  DGL(128, 128, 2, 4) DGL(128, 128, 2, 5) DGL(128, 128, 1, 5) DGL(128, 144, 2, 4) DGL(128, 72, 1, 8) DGL(128, 64, 1, 8)
  DGP(128, 144, 4, 4) DGP(128, 80, 4, 7) DGP(128, 72, 2, 8) DGP(128, 64, 2, 8) DGP(64, 80, 4, 8) DGP(128, 136, 2, 5)
  TORCH_CHECK(false, "dg: no instantiation for MT=", MT, " NC=", NC, " CL=", CL, " STG=", STG);
}

// Router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]) on wgmma.
// CTA tile: MT tokens x NC experts x one range of KBC x k-blocks; every stage brings the x tile and the hi and lo W
// tiles of one k-block (TMA, 128B swizzle), and each consumer warpgroup (64 tokens) runs the hi and the lo wgmma on the
// same x descriptor, so x is read once for both parts. The KSPL K ranges of a tile are added with fp32 red.add straight
// into the output: the tile's K range 0 CTA zeroes its output block at the start and publishes the call epoch (its
// own call counter, as rt2), the other CTAs wait for that epoch before adding (they finish long after it is published).
// tick holds one call counter per CTA and ready one epoch per tile; both belong to one (MT, NC, KSPL) configuration.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtw {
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
DEV void red_v2(float* p, float a, float b) { asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(a), "f"(b) : "memory"); }

// generated by src/gen_wgss.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A and B from smem descriptors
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
template <> DEV void wgmma_ss<72>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<80>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<112>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %58, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<136>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %70, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<144>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<152>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %78, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<160>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %82, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<176>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %90, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}


template <int MT, int NC, int STG>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile: MT tokens x 64 k (bf16), 128B swizzle
  static constexpr int WT = NC * 128;          // one W tile: NC experts x 64 k
  static constexpr int STAGE = XT + 2 * WT;    // x, hi, lo
  static constexpr int RING = STG * STAGE;
  static constexpr int SMEM = 1024 + RING + (2 * STG + 2) * 8 + 64;
};

template <int MT, int NC, int STG>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap hmap, const __grid_constant__ CUtensorMap lmap,
     float* __restrict__ out, unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, int KSPL, int KBC, int pk) {
  constexpr int NCW = MT / 64, NCH = NC / 8, ET = 256 / NC;
  using GG = Geo<MT, NC, STG>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::RING);
  uint64_t* empty = full + STG;
  uint64_t* rdy = empty + STG;               // the output block may take red.adds (zeroed for this call)
  const int tid = threadIdx.x, wgi = tid >> 7;
  const int ks = blockIdx.x % KSPL, tile = blockIdx.x / KSPL;
  const int mt = tile / ET, et = tile % ET;
  const int kb0 = ks * KBC, t0 = mt * MT, e0 = et * NC;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(dst, &xmap, (kb0 + s) * 64, t0, bar);
    if (pk) {   // packed [expert tile][k-block][hi, lo][NC][64]: the stage's hi and lo tiles are one contiguous block
      tma_2d(dst + GG::XT, &hmap, 0, ((et * (KSPL * KBC) + kb0 + s) * 2) * NC, bar);
    } else {
      tma_2d(dst + GG::XT, &hmap, (kb0 + s) * 64, e0, bar);
      tma_2d(dst + GG::XT + GG::WT, &lmap, (kb0 + s) * 64, e0, bar);
    }
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&hmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&lmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
    mbar_init(s2u(rdy), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KBC; s++) issue(s);
  }
  __syncthreads();
  float acc[NC / 2];
#pragma unroll
  for (int i = 0; i < NC / 2; i++) acc[i] = 0.f;
  if (wgi == 0) {
    const int w = tid >> 5, l = tid & 31;
    if (tid == 0) {
      for (int s = STG; s < KBC; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }
    } else if (w == 1) {
      // call epoch (per-CTA counter: no contention); K range 0 zeroes the output block and publishes it, the others
      // wait for it. Either way the consumers learn through rdy that their red.adds may go.
      unsigned ep = 0;
      if (l == 0) ep = atomicAdd(tick + blockIdx.x, 1u) + 1u;
      ep = __shfl_sync(0xffffffffu, ep, 0);
      if (ks == 0) {
        const int rows = min(MT, m - t0);
        for (int q = l; q < rows * (NC / 4); q += 32) {
          const int t = q / (NC / 4), c4 = q % (NC / 4);
          *(float4*)(out + (size_t)(t0 + t) * 256 + e0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __threadfence();
        __syncwarp();
        if (l == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(ep) : "memory");
      } else if (l == 0) {
        unsigned v;
        long long spins = 0;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
          if (++spins > (1ll << 24)) __trap();   // the zeroing CTA never published: give up loudly
        } while ((int)(v - ep) < 0);
      }
      if (l == 0) mbar_arrive(s2u(rdy));
    }
  } else {
    const int cw = wgi - 1;
    for (int s = 0; s < KBC; s++) {
      const int slot = s % STG;
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      const uint32_t xa = sb + slot * GG::STAGE + cw * 64 * 128;
      const uint32_t ha = sb + slot * GG::STAGE + GG::XT, la = ha + GG::WT;
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) {
        wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(ha + k * 32), (s | k) != 0);
        wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(la + k * 32), 1);
      }
      wg_commit();
      wg_wait<1>();
      if (s > 0 && (tid & 127) == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));
    }
    wg_wait<0>();
    // d[4j + {0,1,2,3}] = (token tw + l/4 (+8), expert 8 j + 2 (l%4) (+1))
    const int w = (tid & 127) >> 5, l = tid & 31;
    const int t = t0 + cw * 64 + w * 16 + (l >> 2);
    mbar_wait(s2u(rdy), 0);
#pragma unroll
    for (int j = 0; j < NCH; j++) {
      const int e = e0 + 8 * j + 2 * (l & 3);
      if (t < m) red_v2(out + (size_t)t * 256 + e, acc[4 * j], acc[4 * j + 1]);
      if (t + 8 < m) red_v2(out + (size_t)(t + 8) * 256 + e, acc[4 * j + 2], acc[4 * j + 3]);
    }
  }
}
}  // namespace rtw

static PFN_cuTensorMapEncodeTiled_v12000 rtw_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtw_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtw_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// hi, lo: BF16 [256, K]; x: BF16 [m, K]; out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles].
// Packed mode (lo empty): hi = [256 / NC][K / 64][2][NC][64] BF16 (hi and lo of a k-block adjacent, contiguous).
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,
             int64_t MT, int64_t NC, int64_t KSPL, int64_t STG) {
  const int pk = lo.numel() == 0 ? 1 : 0;
  const int m = x.size(0), K = x.size(1);
  const int KB = K / 64, KBC = KB / (int)KSPL;
  TORCH_CHECK(KB % KSPL == 0, "rtw: K must split into KSPL ranges of whole k-blocks");
  const int mtiles = (m + (int)MT - 1) / (int)MT, tiles = mtiles * (256 / (int)NC), G = tiles * (int)KSPL;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= tiles, "rtw: tick / ready too small");
  CUtensorMap xmap = rtw_map(x.data_ptr(), m, K, (int)MT);
  CUtensorMap hmap = pk ? rtw_map(hi.data_ptr(), (int)hi.numel() / 64, 64, 2 * (int)NC) : rtw_map(hi.data_ptr(), 256, K, (int)NC);
  CUtensorMap lmap = pk ? hmap : rtw_map(lo.data_ptr(), 256, K, (int)NC);
  auto st = at::cuda::getCurrentCUDAStream();
#define RTWL(mt, nc, stg)                                                                                          \
  if (MT == mt && NC == nc && STG == stg) {                                                                         \
    using GG = rtw::Geo<mt, nc, stg>;                                                                               \
    auto kf = rtw::kern<mt, nc, stg>;                                                                               \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, (mt / 64 + 1) * 128, GG::SMEM, st>>>(xmap, hmap, lmap, out.data_ptr<float>(), (unsigned*)tick.data_ptr(),  \
                                                 (unsigned*)ready.data_ptr(), m, (int)KSPL, KBC, pk);                \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtw launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  RTWL(64, 64, 4) RTWL(64, 64, 8) RTWL(128, 64, 4) RTWL(64, 128, 4) RTWL(128, 128, 3) RTWL(64, 32, 8) RTWL(128, 32, 6)
  RTWL(256, 32, 4) RTWL(256, 32, 5) RTWL(128, 32, 8) RTWL(192, 32, 5) RTWL(128, 48, 6)
  TORCH_CHECK(false, "rtw: no instantiation for MT=", MT, " NC=", NC, " STG=", STG);
}

// GEMM for 33 <= m <= 256 on 12-bit compressed weights (natural-k units, see compress_nat), wgmma with A = the decoded
// weights in registers (16 rows of a warp = one m16 slice of the m64 A operand) and B = the x tile in shared memory
// (TMA, MT tokens x 64 k, 128B swizzle). CTA = 4 strips (64 rows) x one K range: cluster rank r of CL takes k-blocks
// [r KB / CL, (r + 1) KB / CL). Two consumer warpgroups take the CTA's k-blocks alternately (phase q = local kb % 2),
// each with its own x sub-ring filled by producer lane q, so neither phase waits for the other. Warp s of a warpgroup
// streams the units of strip s of its phase through a per-warp cp.async ring. Escapes are exact: the true bf16 replaces
// the decoded value in the A registers. Epilogue: the two phases add through shared memory; with CL > 1 each rank owns
// 1 / CL of the (token, 8-row) groups and the others push their sums into its receive buffer (st.async completing on
// its mbarrier: no cluster-wide fence).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace cg {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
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
DEV uint4 ldg128(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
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

// generated by src/gen_wgrs.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A from registers, B from a smem descriptor
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);
template <> DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<24>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<192>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<256>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}


constexpr int NCW = 8;           // consumer warps: 2 warpgroups (phases) x 4 strips
constexpr int NTH = (NCW + 1) * 32;

struct Params {
  const uint8_t* w;              // natural units [S][KB][1536]
  const uint32_t* esc;           // [G][8 warps][32 lanes][4]: word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte
  __nv_bfloat16* out;            // [m][N]
  int m, N, KB;
  uint32_t base4;
  long long* dbg;
  int ngrp;                      // strip groups (S / 4); grid = token tiles x ngrp x CL
  int xbytes;                    // bytes of one x tile TMA (box rows x 128 B)
};

template <int MT, int CL, int XS, int R>
struct Geo {
  static constexpr int XT = MT * 128;                   // x tile: MT tokens x 64 k
  static constexpr int XB = 2 * XS * XT;                // both phases' x rings
  static constexpr int RS = MT + 4;                     // red row stride (floats)
  static constexpr int RED = 2 * 64 * RS * 4;           // red[phase][row][token], after the main loop
  static constexpr int BODY = XB > RED ? XB : RED;
  static constexpr int WB = R >= 16 ? 0 : NCW * R * 1536;   // R >= 16: units go to registers (LDG), R - 16 in flight
  static constexpr int RB = NCW * 512;
  static constexpr int NG = MT * 8;                     // (token, 8-row group) pairs of the CTA's output
  static constexpr int NGO = (NG + CL - 1) / CL;
  static constexpr int NOWN = (4 + CL - 1) / CL;        // warps (16-row blocks) a rank owns at most: warp s -> rank s % CL
  static constexpr int WPART = 32 * (MT / 2) * 4;       // one warp's partial sums (fragment order)
  static constexpr int RECVB = CL > 1 ? (CL - 1) * NOWN * WPART : 0;
  static constexpr int SMEM = 1024 + BODY + WB + RB + RECVB + (4 * XS + 1) * 8 + 64;
};

template <int MT, int CL, int XS, int R>
__global__ void __launch_bounds__(NTH, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p,
                                               const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<MT, CL, XS, R>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::BODY, recs = wring + GG::WB;
  float* red = (float*)smem;                                       // aliases the x rings after the main loop
  float* recvb = (float*)(smem + GG::BODY + GG::WB + GG::RB);
  uint64_t* full = (uint64_t*)(smem + GG::BODY + GG::WB + GG::RB + GG::RECVB);
  uint64_t* empty = full + 2 * XS;
  uint64_t* rbar = empty + 2 * XS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, kp = c % CL, grp = (c / CL) % p.ngrp, t0 = (c / CL / p.ngrp) * MT;
  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
#define CG_TS(k) if (p.dbg && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + (k)] = t_; }
  CG_TS(0)
  if (tid == 0) {
    for (int i = 0; i < 2 * XS; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), 4); }
    if (CL > 1) {
      mbar_init(s2u(rbar), 1);
      // every other rank pushes its partial of each warp block this rank owns (warps s with s % CL == kp)
      mbar_expect_tx(s2u(rbar), (CL - 1) * ((4 - kp + CL - 1) / CL) * GG::WPART);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NCW) {
    // producer: lane q feeds phase q's sub-ring (slots q XS .. q XS + XS - 1) with the x tiles of k-blocks q, q + 2, ...
    if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (lane < 2) {
      const int q = lane;
      for (int j = 0; q + 2 * j < KBc; j++) {
        const int slot = q * XS + j % XS;
        if (j >= XS) mbar_wait(s2u(&empty[slot]), ((j / XS) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]);
        mbar_expect_tx(bar, p.xbytes);   // box rows: min(MT, m) rounded up to 8
        tma_2d(xring + slot * GG::XT, &xmap, (kb0 + q + 2 * j) * 64, t0, bar);
      }
    }
    return;
  }
  const int q = warp >> 2, s = warp & 3;           // phase, strip
  const int nu = (KBc - q + 1) / 2;                // units of this warp: local k-blocks q, q + 2, ...
  const int g = lane >> 2, cc = lane & 3;
  const uint8_t* wl = p.w + ((size_t)(grp * 4 + s) * p.KB + kb0 + q) * 1536 + lane * 16;
  constexpr bool LG = R >= 16;
  constexpr int RR = LG ? R - 16 : R;              // units in flight per warp
  const uint32_t ring = wring + warp * (RR * 1536);
  const uint32_t myrec = recs + warp * 512;
  cp16(myrec + lane * 16, p.esc + (((size_t)(grp * CL + kp) * NCW + warp) * 32 + lane) * 4);
  auto issue = [&](int n) {
    const uint32_t sbn = ring + (n % R) * 1536;
    const uint8_t* src = wl + (size_t)(2 * n) * 1536;
    cp16(sbn + lane * 16, src); cp16(sbn + 512 + lane * 16, src + 512); cp16(sbn + 1024 + lane * 16, src + 1024);
  };
  uint32_t wr[LG ? RR : 1][12];
  auto ldgu = [&](int n, uint32_t (&d)[12]) {
    const uint8_t* src = wl + (size_t)(2 * n) * 1536;
    const uint4 a0 = ldg128(src), a1 = ldg128(src + 512), a2 = ldg128(src + 1024);
    d[0] = a0.x; d[1] = a0.y; d[2] = a0.z; d[3] = a0.w; d[4] = a1.x; d[5] = a1.y; d[6] = a1.z; d[7] = a1.w;
    d[8] = a2.x; d[9] = a2.y; d[10] = a2.z; d[11] = a2.w;
  };
  if constexpr (LG) {
    cp_commit();
#pragma unroll
    for (int n = 0; n < RR; n++) if (n < nu) ldgu(n, wr[n]);
  } else {
#pragma unroll
    for (int n = 0; n < R; n++) {
      if (n < nu) issue(n);
      cp_commit();
    }
  }
  if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive barrier is set up
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; i++) acc[i] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0, prev_slot = 0;
  uint32_t aa[2][16];
  auto step = [&](int n, uint32_t (&wu)[12], uint32_t (&a)[16]) {
    const int slot = q * XS + n % XS;
    if (!LG) cp_wait<RR - 1>();
    if (n == 0) {
      if (LG) cp_wait<0>();
      __syncwarp();
      CG_TS(1)
      rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    uint32_t lg[4], lg8[4], cw[4];
    if constexpr (LG) {
#pragma unroll
      for (int j = 0; j < 4; j++) { lg[j] = wu[j]; lg8[j] = wu[4 + j]; cw[j] = wu[8 + j]; }
    } else {
      const uint32_t sbn = ring + (n % R) * 1536;
      const uint4 w0 = lds128(sbn + lane * 16), w1 = lds128(sbn + 512 + lane * 16), w2 = lds128(sbn + 1024 + lane * 16);
      lg[0] = w0.x; lg[1] = w0.y; lg[2] = w0.z; lg[3] = w0.w; lg8[0] = w1.x; lg8[1] = w1.y; lg8[2] = w1.z; lg8[3] = w1.w;
      cw[0] = w2.x; cw[1] = w2.y; cw[2] = w2.z; cw[3] = w2.w;
    }
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wv << 16)) : ((a[q2] & 0xFFFF0000u) | wv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if constexpr (LG) {
      if (n + RR < nu) ldgu(n + RR, wu);           // the unit is decoded: its registers take unit n + RR
    } else {
      if (n + R < nu) issue(n + R);                // the unit is in registers: its ring slot may refill
      cp_commit();
    }
    mbar_wait(s2u(&full[slot]), (n / XS) & 1);
    const uint32_t xt = xring + slot * GG::XT;
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; st++) wgmma_rs<MT>(acc, a + 4 * st, make_desc(xt + st * 32), (n | st) != 0);
    wg_commit();
    wg_wait<1>();
    if (n > 0 && lane == 0) mbar_arrive(s2u(&empty[prev_slot]));   // step n - 1 retired: its x slot may refill
    prev_slot = slot;
  };
  if constexpr (LG) {
    constexpr int U = RR % 2 ? 2 * RR : RR;        // lcm(RR, 2): static register indices
    for (int n0 = 0; n0 < nu; n0 += U) {
#pragma unroll
      for (int u = 0; u < U; u++) if (n0 + u < nu) step(n0 + u, wr[u % RR], aa[u % 2]);
    }
  } else {
    int n = 0;
    for (; n + 1 < nu; n += 2) { step(n, wr[0], aa[0]); step(n + 1, wr[0], aa[1]); }
    if (n < nu) step(n, wr[0], aa[0]);
  }
  wg_wait<0>();
  if (nu == 0) {
#pragma unroll
    for (int i = 0; i < MT / 2; i++) acc[i] = 0.f;
  }
  CG_TS(2)
  if constexpr (CL == 1) {
    // no K split: phase 1 hands its partial to phase 0 through shared memory in fragment order ([j][thread]: conflict
    // free), phase 0 adds, converts to bf16 into an [MT][64] tile and one thread stores it with TMA (rows >= m clipped)
    const int lt = tid & 127;
    float* pr = red;                                                   // [MT / 2][128] floats (aliases the x rings)
    __nv_bfloat16* tile = (__nv_bfloat16*)(red + (MT / 2) * 128);      // [MT][64] bf16
    asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");      // every TMA landed, every wgmma retired
    if (q == 1) {
#pragma unroll
      for (int j = 0; j < MT / 2; j++) pr[j * 128 + lt] = acc[j];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
    CG_TS(3)
    if (q == 0) {
      const int r0 = s * 16 + g;
#pragma unroll
      for (int j = 0; j < MT / 8; j++) {
        const int t = 8 * j + 2 * cc;
        const float v0 = acc[4 * j] + pr[(4 * j) * 128 + lt], v1 = acc[4 * j + 1] + pr[(4 * j + 1) * 128 + lt];
        const float v2 = acc[4 * j + 2] + pr[(4 * j + 2) * 128 + lt], v3 = acc[4 * j + 3] + pr[(4 * j + 3) * 128 + lt];
        // 128B-swizzled tile (the output map uses SWIZZLE_128B): 16-B chunk (row / 8) ^ (token % 8) of token row t
        auto tix = [&](int tt, int rr) { return tt * 64 + ((((rr >> 3) ^ (tt & 7)) << 3) | (rr & 7)); };
        tile[tix(t, r0)] = __float2bfloat16_rn(v0); tile[tix(t + 1, r0)] = __float2bfloat16_rn(v1);
        tile[tix(t, r0 + 8)] = __float2bfloat16_rn(v2); tile[tix(t + 1, r0 + 8)] = __float2bfloat16_rn(v3);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 2, 128;" ::: "memory");
      if (lt == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(grp * 64), "r"(t0), "r"(s2u(tile)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
    }
    CG_TS(7)
    if (p.dbg) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
    CG_TS(4)
    return;
  }
  // K split: phase 1 hands its partial to phase 0 (smem, fragment order); warp s of phase 0 then holds the CTA's sum of
  // rows 16 s .. 16 s + 15. Warp blocks are owned by rank s % CL: a non-owner pushes its block (st.async, fragment order)
  // into the owner's receive slot; an owner waits for the other ranks, adds, converts to bf16 into its own [MT][16] tile
  // and TMA-stores it (rows >= m clipped). No cross-warp step after the hand-over.
  {
    const int lt = tid & 127;
    float* pr = red;                                                   // [MT / 2][128] floats (aliases the x rings)
    asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
    if (q == 1) {
#pragma unroll
      for (int j = 0; j < MT / 2; j++) pr[j * 128 + lt] = acc[j];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
    CG_TS(3)
    if (q == 0) {
#pragma unroll
      for (int j = 0; j < MT / 2; j++) acc[j] += pr[j * 128 + lt];
      const int owner = s % CL, own = s / CL;                          // owner rank, slot among its owned blocks
      if (owner != kp) {
        const int sidx = (kp - owner - 1 + CL) % CL;                   // sender slot on the owner: 0 .. CL - 2
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                     : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWN + own) * GG::WPART)), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(owner));
#pragma unroll
        for (int j4 = 0; j4 < MT / 8; j4++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst + (uint32_t)((j4 * 32 + lane) * 16)), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]),
                          "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
        CG_TS(5)
      } else {
        mbar_wait(s2u(rbar), 0);
        CG_TS(6)
#pragma unroll
        for (int qq = 0; qq < CL - 1; qq++) {
          const float4* rp = (const float4*)(recvb + (qq * GG::NOWN + own) * (GG::WPART / 4));
#pragma unroll
          for (int j4 = 0; j4 < MT / 8; j4++) {
            const float4 u = rp[j4 * 32 + lane];
            acc[4 * j4] += u.x; acc[4 * j4 + 1] += u.y; acc[4 * j4 + 2] += u.z; acc[4 * j4 + 3] += u.w;
          }
        }
        // [MT tokens][16 rows] bf16 tile of this warp (32 B per token row), then one TMA store of box {16, MT}
        __nv_bfloat16* tile = (__nv_bfloat16*)(red + (MT / 2) * 128) + s * (MT * 16);
#pragma unroll
        for (int j = 0; j < MT / 8; j++) {
          const int t = 8 * j + 2 * cc;
          tile[t * 16 + g] = __float2bfloat16_rn(acc[4 * j]); tile[(t + 1) * 16 + g] = __float2bfloat16_rn(acc[4 * j + 1]);
          tile[t * 16 + g + 8] = __float2bfloat16_rn(acc[4 * j + 2]); tile[(t + 1) * 16 + g + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) {
          asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"((uint64_t)&omap), "r"(grp * 64 + s * 16), "r"(t0), "r"(s2u(tile)) : "memory");
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
      }
    }
  }
  CG_TS(7)
  if (p.dbg) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  CG_TS(4)
}

// kern2: 8 warps only (2 per SM sub-partition, so up to 255 registers per thread): no producer warp. Each phase
// warpgroup refills its own x sub-ring: after its wgmma of step n retired (empty barrier: 4 warps), its thread 0
// reissues that slot for local k-block q + 2 (n + XS). The weight units go straight to registers (LDG, RR units in
// flight per lane), so shared memory only carries x (TMA write + wgmma read). TT token tiles of MT tokens each:
// grid = TT x (S / 4) x CL, the two token tiles of one strip group read the same units (L2 hits for the second).
template <int MT, int CL, int XS>
struct Geo2 {
  static constexpr int XT = MT * 128;
  static constexpr int XB = 2 * XS * XT;
  static constexpr int RS = MT + 4;
  static constexpr int RED = 2 * 64 * RS * 4;
  static constexpr int BODY = XB > RED ? XB : RED;
  static constexpr int RB = 8 * 512;
  static constexpr int NG = MT * 8;
  static constexpr int NGO = (NG + CL - 1) / CL;
  static constexpr int RECVB = CL > 1 ? (CL - 1) * NGO * 32 : 0;
  static constexpr int SMEM = 1024 + BODY + RB + RECVB + (4 * XS + 1) * 8 + 64;
};

template <int MT, int CL, int XS, int RR>
__global__ void __launch_bounds__(256, 1) kern2(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, int ngrp) {
  using GG = Geo2<MT, CL, XS>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, recs = sb + GG::BODY;
  float* red = (float*)smem;
  float* recvb = (float*)(smem + GG::BODY + GG::RB);
  uint64_t* full = (uint64_t*)(smem + GG::BODY + GG::RB + GG::RECVB);
  uint64_t* empty = full + 2 * XS;
  uint64_t* rbar = empty + 2 * XS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, kp = c % CL, grp = (c / CL) % ngrp, tt = c / CL / ngrp;
  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
  const int t0 = tt * MT;
  CG_TS(0)
  const int q = warp >> 2, s = warp & 3;           // phase, strip
  const int nu = (KBc - q + 1) / 2;                // units of this warp: local k-blocks q, q + 2, ...
  if (tid == 0) {
    for (int i = 0; i < 2 * XS; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), 4); }
    if (CL > 1) {
      mbar_init(s2u(rbar), 1);
      mbar_expect_tx(s2u(rbar), (CL - 1) * (((kp + 1) * GG::NG) / CL - (kp * GG::NG) / CL) * 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const bool feeder = (tid & 127) == 0;            // thread 0 of each phase warpgroup feeds that phase's sub-ring
  if (feeder) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int j = 0; j < XS && j < nu; j++) {
      const uint32_t bar = s2u(&full[q * XS + j]);
      mbar_expect_tx(bar, GG::XT);
      tma_2d(xring + (q * XS + j) * GG::XT, &xmap, (kb0 + q + 2 * j) * 64, t0, bar);
    }
  }
  const int g = lane >> 2, cc = lane & 3;
  const uint8_t* wl = p.w + ((size_t)(grp * 4 + s) * p.KB + kb0 + q) * 1536 + lane * 16;
  const uint32_t myrec = recs + warp * 512;
  cp16(myrec + lane * 16, p.esc + (((size_t)(grp * CL + kp) * NCW + warp) * 32 + lane) * 4);
  cp_commit();
  uint32_t wr[RR][12];
  auto ldgu = [&](int n, uint32_t (&d)[12]) {
    const uint8_t* src = wl + (size_t)(2 * n) * 1536;
    const uint4 a0 = ldg128(src), a1 = ldg128(src + 512), a2 = ldg128(src + 1024);
    d[0] = a0.x; d[1] = a0.y; d[2] = a0.z; d[3] = a0.w; d[4] = a1.x; d[5] = a1.y; d[6] = a1.z; d[7] = a1.w;
    d[8] = a2.x; d[9] = a2.y; d[10] = a2.z; d[11] = a2.w;
  };
#pragma unroll
  for (int n = 0; n < RR; n++) if (n < nu) ldgu(n, wr[n]);
  if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; i++) acc[i] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  uint32_t aa[2][16];
  auto step = [&](int n, uint32_t (&wu)[12], uint32_t (&a)[16]) {
    const int slot = q * XS + n % XS;
    if (n == 0) {
      cp_wait<0>();
      __syncwarp();
      CG_TS(1)
      rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int st = 0; st < 4; st++) {
      const uint32_t cw = wu[8 + st];
      HG2(cw, b4, hg, hg8)
      a[4 * st + 0] = prmt(wu[st], hg, 0x5140);
      a[4 * st + 1] = prmt(wu[4 + st], hg8, 0x5140);
      a[4 * st + 2] = prmt(wu[st], hg, 0x7362);
      a[4 * st + 3] = prmt(wu[4 + st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wv << 16)) : ((a[q2] & 0xFFFF0000u) | wv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    if (n + RR < nu) ldgu(n + RR, wu);             // decoded: the registers take unit n + RR
    mbar_wait(s2u(&full[slot]), (n / XS) & 1);
    const uint32_t xt = xring + slot * GG::XT;
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; st++) wgmma_rs<MT>(acc, a + 4 * st, make_desc(xt + st * 32), (n | st) != 0);
    wg_commit();
    wg_wait<1>();
    if (n > 0) {
      // step n - 1 retired in this warp: release its slot; the feeder refills it once all 4 warps released it
      const int ps = q * XS + (n - 1) % XS;
      __syncwarp();
      if (lane == 0) mbar_arrive(s2u(&empty[ps]));
      const int nk = n - 1 + XS;
      if (feeder && nk < nu) {
        mbar_wait(s2u(&empty[ps]), ((n - 1) / XS) & 1);
        const uint32_t bar = s2u(&full[ps]);
        mbar_expect_tx(bar, GG::XT);
        tma_2d(xring + ps * GG::XT, &xmap, (kb0 + q + 2 * nk) * 64, t0, bar);
      }
    }
  };
  {
    constexpr int U = RR % 2 ? 2 * RR : RR;
    for (int n0 = 0; n0 < nu; n0 += U) {
#pragma unroll
      for (int u = 0; u < U; u++) if (n0 + u < nu) step(n0 + u, wr[u % RR], aa[u % 2]);
    }
  }
  wg_wait<0>();
  if (nu == 0) {
#pragma unroll
    for (int i = 0; i < MT / 2; i++) acc[i] = 0.f;
  }
  CG_TS(2)
  __syncthreads();
  {
    float* rq = red + q * 64 * GG::RS;
    const int r0 = s * 16 + g;
#pragma unroll
    for (int j = 0; j < MT / 8; j++) {
      const int t = 8 * j + 2 * cc;
      rq[r0 * GG::RS + t] = acc[4 * j]; rq[r0 * GG::RS + t + 1] = acc[4 * j + 1];
      rq[(r0 + 8) * GG::RS + t] = acc[4 * j + 2]; rq[(r0 + 8) * GG::RS + t + 1] = acc[4 * j + 3];
    }
  }
  __syncthreads();
  CG_TS(3)
  constexpr int NG = GG::NG, NGO = GG::NGO;
  const int og0 = CL > 1 ? (kp * NG) / CL : 0, og1 = CL > 1 ? ((kp + 1) * NG) / CL : NG;
  auto group_sum = [&](int o, float (&v)[8]) {
    const int t = o % MT, r8 = (o / MT) * 8;
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = red[(r8 + j) * GG::RS + t] + red[(64 + r8 + j) * GG::RS + t];
  };
  if (CL > 1) {
    for (int o = tid; o < NG; o += 256) {
      if (o >= og0 && o < og1) continue;
      float v[8];
      group_sum(o, v);
      const int owner = ((o + 1) * CL - 1) / NG;
      const int sidx = kp < owner ? kp : kp - 1;
      uint32_t dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(s2u(recvb) + (uint32_t)((sidx * NGO + o - (owner * NG) / CL) * 32)), "r"(owner));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(bar) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst + 16), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]), "r"(bar) : "memory");
    }
    CG_TS(5)
    mbar_wait(s2u(rbar), 0);
    CG_TS(6)
  }
  for (int o = og0 + tid; o < og1; o += 256) {
    const int t = o % MT, r8 = (o / MT) * 8;
    float v[8];
    group_sum(o, v);
    if (CL > 1) {
#pragma unroll
      for (int qq = 0; qq < CL - 1; qq++) {
        const float* rp = recvb + (qq * NGO + o - og0) * 8;
        const float4 a2 = *(const float4*)rp, b2 = *(const float4*)(rp + 4);
        v[0] += a2.x; v[1] += a2.y; v[2] += a2.z; v[3] += a2.w; v[4] += b2.x; v[5] += b2.y; v[6] += b2.z; v[7] += b2.w;
      }
    }
    if (t0 + t < p.m) {
      uint4 pk;
      __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]), h1 = __floats2bfloat162_rn(v[2], v[3]);
      __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]), h3 = __floats2bfloat162_rn(v[6], v[7]);
      pk.x = *(uint32_t*)&h0; pk.y = *(uint32_t*)&h1; pk.z = *(uint32_t*)&h2; pk.w = *(uint32_t*)&h3;
      *(uint4*)(p.out + (size_t)(t0 + t) * p.N + grp * 64 + r8) = pk;
    }
  }
  CG_TS(7)
  if (p.dbg) __syncthreads();
  CG_TS(4)
}
}  // namespace cg

static PFN_cuTensorMapEncodeTiled_v12000 cg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: natural units [S][KB][1536]; esc: plan_cg records; out [m][N] bf16
void cg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t CL, int64_t XS, int64_t R, torch::Tensor dbg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  cg::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.m = m; p.N = N; p.KB = (int)KB;
  p.base4 = (uint32_t)base * 0x01010101u;
  p.dbg = (dbg.defined() && dbg.numel()) ? (long long*)dbg.data_ptr() : nullptr;
  p.ngrp = (int)(S / 4);
  const int G = (int)(S / 4 * CL) * ((m + (int)MT - 1) / (int)MT);   // token tiles of MT
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  // m < MT: load only the real rows (rounded up to 8) instead of zero-filled out-of-bounds rows (slow TMA path); the
  // rest of the tile keeps stale data that only feeds output columns >= m, which are never stored
  const int brows = m >= MT ? (int)MT : ((m + 7) / 8) * 8;
  p.xbytes = brows * 128;
  cuuint32_t box[2] = {64, (cuuint32_t)brows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = cg_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  // output tile map (CL = 1 epilogue): [m][N] bf16, box 64 rows x MT tokens, 128B swizzle (conflict-free tile writes)
  CUtensorMap omap;
  cuuint64_t odims[2] = {(cuuint64_t)N, (cuuint64_t)m};
  cuuint64_t ostrides[1] = {(cuuint64_t)N * 2};
  // CL = 1: box 64 rows x MT tokens, 128B swizzle; CL > 1: one 16-row warp block per store, no swizzle
  cuuint32_t obox[2] = {CL == 1 ? 64u : 16u, (cuuint32_t)MT};
  r = cg_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), odims, ostrides, obox, estr,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, CL == 1 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                      CU_TENSOR_MAP_L2_PROMOTION_NONE,
                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (out) failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
#define CGL(mt, cl, xs, rr)                                                                                          \
  if (MT == mt && CL == cl && XS == xs && R == rr) {                                                                 \
    using GG = cg::Geo<mt, cl, xs, rr>;                                                                              \
    auto kf = cg::kern<mt, cl, xs, rr>;                                                                              \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }    \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(cg::NTH); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;    \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, map, p, omap);                                                       \
    TORCH_CHECK(e == cudaSuccess, "cg launch: ", cudaGetErrorString(e));                                             \
    return;                                                                                                          \
  }
#define CGL2(mt, cl, xs, rr)                                                                                         \
  if (MT == mt && CL == cl && XS == 100 + xs && R == rr) {                                                           \
    using GG = cg::Geo2<mt, cl, xs>;                                                                                 \
    auto kf = cg::kern2<mt, cl, xs, rr>;                                                                             \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }    \
    const int ngrp = (int)(S / 4), TT = (m + mt - 1) / mt;                                                           \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(TT * ngrp * cl)); lc.blockDim = dim3(256); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, map, p, ngrp);                                                       \
    TORCH_CHECK(e == cudaSuccess, "cg2 launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  CGL2(128, 1, 4, 3) CGL2(128, 2, 4, 3) CGL2(128, 3, 4, 3) CGL2(128, 1, 4, 4) CGL2(128, 2, 4, 4) CGL2(128, 3, 4, 4)
  CGL2(128, 1, 5, 3) CGL2(128, 2, 5, 3) CGL2(128, 1, 3, 4) CGL2(128, 2, 3, 4)
  CGL(128, 3, 3, 4) CGL(128, 1, 4, 4) CGL(128, 2, 4, 3) CGL(128, 1, 4, 6)
  CGL(128, 3, 4, 3) CGL(128, 3, 4, 4)


  TORCH_CHECK(false, "cg: no instantiation MT=", MT, " CL=", CL, " XS=", XS, " R=", R);
}

// Kernel for small K (the o projection, K = 1024) at 2 <= m <= 32 on 12-bit compressed weights (perm layout): a CTA
// stages all of x in shared memory once (mma B-fragment order), then every warp owns one 16-row strip over the whole
// K range and streams its units through a per-warp cp.async ring. No cross-warp reduction and no cluster: each warp
// stores its own rows. Escapes: the true bf16 replaces the decoded value in the A registers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace okk {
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

// smem: x [KB][NT][32 lanes][32 B] | rings [NW][R][1536] | records [NW][512] ; padded so that one CTA fills an SM
template <int MT, int NW, int R, int KB>
struct Geo {
  static constexpr int NT = MT / 8;
  static constexpr int XSZ = KB * NT * 1024;
  static constexpr int WB = NW * R * 1536;
  static constexpr int SMEM0 = XSZ + WB + NW * 512;
  static constexpr int SMEM = SMEM0 > 120 * 1024 ? SMEM0 : 120 * 1024;   // > half an SM's smem: one CTA per SM
};

template <int MT, int NW, int R, int KB>
__global__ void __launch_bounds__(NW * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
     const uint32_t* __restrict__ esc, int m, int N, uint32_t base4) {
  using GG = Geo<MT, NW, R, KB>;
  constexpr int NT = GG::NT, K = KB * 64;
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t xs = sb, ring0 = sb + GG::XSZ, recs = ring0 + GG::WB;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int strip = blockIdx.x * NW + warp;
  const int g = lane >> 2, cc = lane & 3;
  const uint8_t* wl = w + (size_t)strip * KB * 1536 + lane * 16;
  const uint32_t ring = ring0 + warp * R * 1536;
  auto issue = [&](int n) {
    const uint32_t s = ring + (n % R) * 1536;
    const uint8_t* p = wl + (size_t)n * 1536;
    cp16(s + lane * 16, p); cp16(s + 512 + lane * 16, p + 512); cp16(s + 1024 + lane * 16, p + 1024);
  };
  // group 0: this warp's first unit, its escape records and its share of x (x[8 i + g'][16 cc' ..] per (kb, i, lane'))
  issue(0);
  cp16(recs + warp * 512 + lane * 16, esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
  for (int q = threadIdx.x; q < KB * NT * 32 * 2; q += NW * 32) {
    const int h = q & 1, ln = (q >> 1) & 31, i = (q >> 6) % NT, kb = (q >> 6) / NT;
    const int t = 8 * i + (ln >> 2);
    if (t < m) cp16(xs + (kb * NT + i) * 1024 + ln * 32 + h * 16, x + (size_t)t * K + kb * 64 + (ln & 3) * 16 + h * 8);
  }
  cp_commit();
#pragma unroll
  for (int n = 1; n < R; n++) {
    if (n < KB) issue(n);
    cp_commit();
  }
  cp_wait<R - 1>();
  __syncthreads();                                   // x of every warp is in
  uint32_t rec0 = lds32(recs + warp * 512 + lane * 16), rec1 = lds32(recs + warp * 512 + lane * 16 + 4);
  uint32_t rnext = __shfl_sync(0xffffffffu, rec0, 0);
  int eidx = 0;
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  for (int n = 0; n < KB; n++) {
    if (n > 0) cp_wait<R - 1>();
    __syncwarp();
    const uint32_t s = ring + (n % R) * 1536;
    const uint4 w0 = lds128(s + lane * 16), w1 = lds128(s + 512 + lane * 16), w2 = lds128(s + 1024 + lane * 16);
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], base4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wv << 16)) : ((a[q2] & 0xFFFF0000u) | wv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if (n + R < KB) issue(n + R);                   // the unit is in registers: its slot may refill
    cp_commit();
    const uint32_t xb = xs + (n * NT) * 1024 + lane * 32;
#pragma unroll
    for (int i = 0; i < NT; i++) {
      const uint4 xa = lds128(xb + i * 1024), xc = lds128(xb + i * 1024 + 16);
      const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xc.x, xc.y, xc.z, xc.w};
#pragma unroll
      for (int st = 0; st < 4; st++) mma16816(acc[i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[2 * st], xw[2 * st + 1]);
    }
  }
  // d = (row g (+8), tokens 8 i + 2 cc (+1)): lane pairs exchange so that each lane holds 2 rows x 1 token -> bf16x2
  const int r = strip * 16 + g;
#pragma unroll
  for (int i = 0; i < NT; i++) {
    const int t = 8 * i + 2 * cc;
    if (t < m) { out[(size_t)t * N + r] = __float2bfloat16_rn(acc[i][0]); out[(size_t)t * N + r + 8] = __float2bfloat16_rn(acc[i][2]); }
    if (t + 1 < m) { out[(size_t)(t + 1) * N + r] = __float2bfloat16_rn(acc[i][1]); out[(size_t)(t + 1) * N + r + 8] = __float2bfloat16_rn(acc[i][3]); }
  }
}
}  // namespace okk

// w: perm units [S][KB][1536]; esc: plan_ok records [S / NW][NW][32][4]
void ok_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t NW, int64_t R) {
  const int m = x.size(0), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
#define OKL(mt, nw, rr, kb)                                                                                          \
  if (MT == mt && NW == nw && R == rr && KB == kb) {                                                                 \
    using GG = okk::Geo<mt, nw, rr, kb>;                                                                             \
    auto kf = okk::kern<mt, nw, rr, kb>;                                                                             \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }    \
    kf<<<(int)(S / nw), nw * 32, GG::SMEM, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),  \
        (__nv_bfloat16*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, (uint32_t)base * 0x01010101u);       \
    return;                                                                                                          \
  }
  OKL(8, 4, 8, 16) OKL(16, 4, 8, 16)

  TORCH_CHECK(false, "ok: no instantiation MT=", MT, " NW=", NW, " R=", R, " KB=", KB);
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
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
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

// Register-direct GEMV / skinny GEMM for m <= 32 on 12-bit compressed weights (perm units in stream order, rd_stream).
// CTA = WK warps on one 16-row strip; warp w streams units [w KU, (w + 1) KU) of the strip's K range straight into
// registers (LDG, ST units in flight, no shared memory) and loads the matching x fragments with L1-cached loads, so
// the warps and CTAs of an SM share x through L1. mma.sync m16n8k16: A = decoded weights, B = x (MT n8 token tiles).
// Escapes: the true bf16 replaces the decoded value in the A registers (per-warp records, as sk15). The WK partial
// sums are added through shared memory at the end. S > 1: a cluster of S CTAs splits K (rank r: units [r KB / S, ..))
// and ranks > 0 push their partials into rank 0's receive buffer (st.async on its mbarrier).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


#ifndef RD_ESR
#define RD_ESR 32       // escape-record slots per warp in the RD_ER4 plans (rd::kern)
#endif
namespace rd {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
#ifdef RD_EVICT_FIRST
  // streamed weights: evict-first in L2, so they do not push x, the escape records or the code out of L2
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 lde(const void* p) {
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
// never taken; ends the basic block so the loads above issue where written (ptxas cannot prove it)
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}

// Options beyond the original template (all default off; the host maps rd_run code bits 6+ onto them, see rd_run):
//   OPT & 1  no order points: ptxas schedules the prologue / in-loop loads freely
//   OPT & 2  escape-record load issued after the prologue weight / x loads (default: before them)
//   OPT & 4  owner-distributed cluster sum (S > 1): rank r owns CTA outputs [r OWN, (r + 1) OWN) (OWN = NI / S); every
//            rank pushes the other ranks' parts (st.async) and adds the S - 1 partials it receives for its own part,
//            instead of rank 0 receiving and storing everything
//   OPT & 8  next-early (ST == 1, CP == 0): copy the current unit, issue the next unit's loads, then decode the copy
//            (two units in flight around the decode at ST = 1 register cost + 12)
//   OPT & 16 an order point after the decode as well (with NE / XJ 3: the public o m=16 kernel's step order)
//   OPT & 32 no order point after the escape-record load (the other order points stay)
//   XJ == 2  x fragments loaded just in time at the start of a step (before the decode; XJ == 1: after it)
//   XJ == 3  with next-early: x loaded right after the next unit's weight loads, before the decode (without NE: XJ 2)
//   WR > 1   WR strips per CTA on separate warps (CTA = WR x WK warps, warp = wk WR + wr): the WR warps of one k-range
//            share its x fragments through L1, and big CTAs (e.g. 1024 threads) keep many warps per SM at few CTAs
// dynamic shared memory: reduction buffer (+ cluster receive buffer), then the CP > 0 weight rings
__host__ __device__ constexpr int red_bytes(int MT, int WK, int S, int RT, int WR, int OPT) {
  return ((OPT & 4) && S > 1) ? (WK * WR * RT * MT * 32 + (S - 1) * (WR * RT * MT * 32 / S)) * 16
                              : (WK + S - 1) * WR * RT * MT * 32 * 16;
}
__host__ __device__ constexpr int smem_bytes(int MT, int WK, int S, int RT, int CP, int WR, int OPT) {
  return red_bytes(MT, WK, S, RT, WR, OPT) + WK * WR * CP * RT * 1536;
}
// rd_run code (its D9 argument) -> template parameters. Bits 0-5 as before (1 d9 decode, 2 XJ, 4 occupancy mode,
// 8 / 16 CP ring depth, 32 compile-time unit count); 64 no order points (OPT 1); 128 late escape load (OPT 2);
// 256 owner-distributed cluster sum (OPT 4); 512 next-early (OPT 8); 1024 (with 2): x before the decode (XJ 2);
// 2048 / 4096: WR = 1 << ((code >> 11) & 3); bits 13-16: explicit launch-bounds min blocks (0: occupancy rule);
// 131072 (with 2): x after the next-early weight loads (XJ 3); 262144: order point after the decode (OPT 16);
// 524288: no order point after the escape-record load (OPT 32)
__host__ __device__ constexpr int code_xj(int c) {
  return ((c >> 1) & 1) ? (((c >> 17) & 1) ? 3 : ((c >> 10) & 1) ? 2 : 1) : 0;
}
__host__ __device__ constexpr int code_wr(int c) { return 1 << ((c >> 11) & 3); }
__host__ __device__ constexpr int code_cp(int c) { return (c >> 3) & 3; }
__host__ __device__ constexpr int code_opt(int c) { return ((c >> 6) & 15) | (((c >> 18) & 3) << 4) | (((c >> 20) & 1) << 6); }
__host__ __device__ constexpr int code_ob(int c, int wk) {
  return ((c >> 13) & 15) ? ((c >> 13) & 15) : ((c >> 2) & 1) ? (32 / (wk * code_wr(c)) > 1 ? 32 / (wk * code_wr(c)) : 1) : 1;
}
#ifdef RD_TL
// per-CTA timeline (globaltimer, ns): 0 start, 1 first ST group done, 2 loop end, 3 CTA partials in shared memory,
// 4 end; 5 = SM id
__device__ long long rd_tl[16384 * 8];
#define RDT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); rd_tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define RDT(k)
#endif
template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                int m, int N, int K, int KB, uint32_t base4) {
  extern __shared__ __align__(16) float red[];       // [WK][WR RT MT][32 lanes] float4 (+ S > 1: receive buffer)
  __shared__ __align__(8) uint64_t rbar;
  constexpr bool NOOP = OPT & 1, LATE_ESC = OPT & 2, OWNER = (OPT & 4) && S > 1, NE = (OPT & 8) && ST == 1 && CP == 0;
  constexpr bool OPD = OPT & 16;                     // order point after the decode
  constexpr bool NOEOP = OPT & 32;                   // no order point after the escape-record load
  constexpr bool XPF = OPT & 64;                     // code bit 20: each CTA bulk-prefetches its share of x into L2 first
  constexpr int NW = WK * WR;                        // warps per CTA
  constexpr int NI = WR * RT * MT * 32;              // float4 slots of one CTA's partial sums
  constexpr int OWN = NI / S;                        // OWNER: slots owned by each rank
  static_assert(!OWNER || NI % S == 0, "owner split");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int wk = WR > 1 ? warp / WR : warp;          // k-range of this warp (WR > 1: warp = wk WR + wr)
  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA's WR RT strips
  const int kb0 = (rank * KB) / S, KBc = ((rank + 1) * KB) / S - kb0;
  // KUC > 0: every warp has KUC units (host-checked), a compile-time trip count without per-slot exits
  const int u0 = (wk * KBc) / WK, nu = KUC ? KUC : ((wk + 1) * KBc) / WK - u0;   // this warp's units: k-blocks kb0 + u0 ..
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  RDT(0)
#ifdef RD_TL
  if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); rd_tl[blockIdx.x * 8 + 5] = sm_; }
#endif
  // x is a first-touch DRAM miss that every CTA of a K range wants at the same time; with x loaded just in time
  // (XJ) each unit would wait a DRAM round trip for it. One bulk prefetch per CTA puts all of x in L2 at t = 0.
  if constexpr (XPF) {
    if (threadIdx.x == 0) {
      const size_t xbytes = (size_t)m * K * 2;
      const size_t chunk = ((xbytes + gridDim.x - 1) / gridDim.x + 15) & ~(size_t)15;
      const size_t beg = (size_t)blockIdx.x * chunk;
      if (beg < xbytes)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)x + beg), "r"((uint32_t)(chunk < xbytes - beg ? chunk : xbytes - beg)) : "memory");
    }
  }
  if (S > 1) {
    if ((OWNER || rank == 0) && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      // leader: every other rank pushes its CTA sum (NI float4); owners: every other rank pushes OWN float4
      mbar_expect_tx(rbar_s, (S - 1) * (OWNER ? OWN : NI) * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  // escape records of this warp: lane i holds record i (word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte)
  const uint32_t* escw = esc + ((size_t)blockIdx.x * NW + warp) * RD_ESR + (lane < RD_ESR ? lane : 0);
#ifdef RD_ER4
  // compact: one word per record (128 B per warp, not 512): the unit already holds the true low byte of an escape
  uint32_t er_ = 0xFFFFFFFFu;
  if constexpr (!LATE_ESC) { if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
#else
  uint4 er4_ = make_uint4(0xFFFFFFFFu, 0u, 0u, 0u);
  if constexpr (!LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
#endif
  if constexpr (KUC > 0 && !NOOP && !LATE_ESC && !NOEOP) order_point(m);   // else ptxas issues it after the W / x burst and unit 0 waits behind it
  // units in stream order [KU][G][RT][1536] (G = gridDim.x * NW warps): at step n the grid reads one contiguous span;
  // a warp's RT units of a step (its strips, one k-block) share one x fragment
  const size_t sstride = (size_t)gridDim.x * NW * RT * 1536;
  const uint8_t* wl = w + ((size_t)blockIdx.x * NW + warp) * RT * 1536 + lane * 16;
  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  // XJ: only the weights are prefetched ST deep; the x fragments of a unit are loaded just before its mma (mostly L1
  // hits: the other warps / CTAs of the SM read the same k-blocks), so ST is not limited by MT x 8 registers per slot
  uint4 wv[ST][RT][3];
  uint4 xv[XJ ? 1 : ST][MT][2];
  auto loadx = [&](int slot, int n) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = xl + trow[i] + n * 64;
      xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
    }
  };
  // CP > 0: the weights go through a per-warp cp.async ring of CP units in shared memory (behind the reduction
  // buffer) instead of straight into registers; x keeps its ST-deep register prefetch
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + warp * CP * RT * 1536;
  auto issue_w = [&](int n) {
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint8_t* p = wl + (size_t)n * sstride + r * 1536;
      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * 1536 + lane * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
    }
  };
  auto load = [&](int slot, int n) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint8_t* p = wl + (size_t)n * sstride + r * 1536;
        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512); wv[slot][r][2] = ldw(p + 1024);
      }
    }
    if (!XJ) loadx(slot, n);
  };
  if constexpr (CP > 0) {
#pragma unroll
    for (int c = 0; c < CP; c++) {
      if (c < nu) issue_w(c);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < nu) load(s, s);
  if constexpr (!NOOP) order_point(m);
#ifdef RD_ER4
  if constexpr (LATE_ESC) { if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
  const uint2 er = make_uint2(er_, 0u);
#else
  if constexpr (LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
  const uint4 er = er4_;
#endif
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
  auto step = [&](const int s, const int n) {
    uint32_t b[MT][8];
    auto take_x = [&]() {
      constexpr int XS_ = XJ ? 0 : 1;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int xs_ = XS_ * s;
        b[i][0] = xv[xs_][i][0].x; b[i][1] = xv[xs_][i][0].y; b[i][2] = xv[xs_][i][0].z; b[i][3] = xv[xs_][i][0].w;
        b[i][4] = xv[xs_][i][1].x; b[i][5] = xv[xs_][i][1].y; b[i][6] = xv[xs_][i][1].z; b[i][7] = xv[xs_][i][1].w;
      }
    };
    if constexpr (XJ == 2 || (XJ == 3 && !NE)) loadx(0, n);
    // next-early: the next unit's loads go out before this unit's decode (XJ == 0: its x is taken first, load()
    // refills xv[s]; XJ == 3: its x is loaded right after the next unit's weights)
    uint4 cur[NE ? RT : 1][3];
    if constexpr (NE) {
      if constexpr (!XJ) take_x();
#pragma unroll
      for (int r = 0; r < RT; r++) { cur[r][0] = wv[s][r][0]; cur[r][1] = wv[s][r][1]; cur[r][2] = wv[s][r][2]; }
      if (n + ST < nu) load(s, n + ST);
      if constexpr (XJ == 3) loadx(0, n);
      if constexpr (!NOOP) order_point(m);
    }
    if constexpr (CP > 0) {
      asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint32_t sb = ring + ((n % CP) * RT + r) * 1536 + lane * 16;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][0].x), "=r"(wv[s][r][0].y), "=r"(wv[s][r][0].z), "=r"(wv[s][r][0].w) : "r"(sb) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][1].x), "=r"(wv[s][r][1].y), "=r"(wv[s][r][1].z), "=r"(wv[s][r][1].w) : "r"(sb + 512) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][2].x), "=r"(wv[s][r][2].y), "=r"(wv[s][r][2].z), "=r"(wv[s][r][2].w) : "r"(sb + 1024) : "memory");
      }
    }
    uint32_t a[RT][16];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];
      const uint32_t lg[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
      const uint32_t lg8[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
      const uint32_t cw[4] = {u_[2].x, u_[2].y, u_[2].z, u_[2].w};
#pragma unroll
      for (int st = 0; st < 4; st++) {
        // D9 code bytes: bits 0-2 offset (row g), bit 7 its sign; bits 4-6 offset (row g + 8), its sign in bit 3 of the
        // next byte (cyclic), so a 4-bit rotate lines both sign sets up at bit 7: 9 ALU ops per 8 weights instead of 14
        uint32_t hg, hg8;
        if (D9) {
          hg = (cw[st] & 0x87878787u) + base4;
          hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        } else {
          HG2(cw[st], base4, hs_, hs8_)
          hg = hs_; hg8 = hs8_;
        }
        a[r][4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[r][4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[r][4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[r][4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
    }
    if constexpr (OPD) order_point(m);
    if (XJ == 1) loadx(0, n);
    if constexpr (!NE || XJ) take_x();
    if constexpr (CP > 0) {
      if (n + CP < nu) issue_w(n + CP);      // the slot was read into registers above
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if constexpr (!NE) {
      if (n + ST < nu) load(s, n + ST);
      if constexpr (!NOOP) order_point(m);
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
      while ((rnext & 0xFFu) == (uint32_t)(n * RT + r)) {    // escape records: unit seq = step x RT + strip
        const uint32_t r0 = rnext;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
#ifdef RD_ER4
        const uint32_t hbv = (r0 >> 18) & 0xFFu;   // replace the high byte only
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[r][q2] & 0xFFFF00FFu) | (hbv << 8));
        }
#else
        const uint32_t lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;
        const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[r][q2] & 0xFFFF0000u) | wvv);
        }
#endif
        eidx++;
        rnext = eidx < RD_ESR ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
      }
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int r = 0; r < RT; r++)
#pragma unroll
        for (int i = 0; i < MT; i++) mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
  };
  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");
#pragma unroll 1
    for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) step(s, n0 + s);
      if (n0 == 0) { RDT(1) }
    }
  } else {
    for (int n0 = 0; n0 < nu; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) {
        if (n0 + s >= nu) break;
        step(s, n0 + s);
      }
      if (n0 == 0) { RDT(1) }
    }
  }
  RDT(2)
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  // reduce the WK warps (and, S > 1, the S ranks): red[warp][j][lane] float4 per n-tile j (warp = wk WR + wr, so
  // slot [wk][wr RT MT + j][lane]: the WK partials of CTA output slot idx sit NI apart)
  float4* r4 = (float4*)red;
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) r4[warp * (RT * MT * 32) + (r * MT + i) * 32 + lane] = make_float4(acc[r][i][0], acc[r][i][1], acc[r][i][2], acc[r][i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  RDT(3)
  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if constexpr (OWNER) {
      // slot idx belongs to rank o: push it there (sender slot rank < o ? rank : rank - 1) or collect the S - 1 others
      const int o = idx / OWN;
      if (rank != o) {
        uint32_t dst, bar;
        const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + (rank < o ? rank : rank - 1) * OWN + idx % OWN);
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
        continue;
      }
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    } else {
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * NI + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    }
    // idx = (strip-in-CTA r, n-tile i, lane): r = wr RT + j
    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
  RDT(4)
}

// rr: the FP32 router as BF16 hi + lo (12-bit units, hi and lo of one k-block adjacent: unit 2 kb = hi, 2 kb + 1 = lo).
// One shot: every warp loads all its NU units (and their x fragments, once per k-block pair) up front, then computes;
// the latency is paid once. Grid = 16 strips x S cluster ranks (K split); rank 0 adds the other ranks' CTA sums
// (st.async into its receive buffer) and stores FP32.
template <int MT, int S, int WK>
__global__ void __launch_bounds__(WK * 32) rr(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                              float* __restrict__ out, const uint32_t* __restrict__ esc,
                                              int m, int N, int K, int KB, uint32_t base4, uint32_t base4b) {
  constexpr int KU = 128 / S / WK;                 // k-blocks per warp (K = 8192)
  constexpr int NU = 2 * KU;                       // units per warp (hi, lo)
  extern __shared__ __align__(16) float red[];
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;         // this warp's first k-block
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint4 er = lde(esc + (((size_t)blockIdx.x * WK + warp) * 32 + lane) * 4);
  // stream order [NU][G][1536]: unit n of global warp gw at (n G + gw) 1536
  const size_t sstride = (size_t)gridDim.x * WK * 1536;
  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 1536 + lane * 16;
  uint4 wv[NU][3];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + (size_t)n * sstride;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  order_point(m);
  if (S > 1) {
    if (rank == 0 && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t b4 = (n & 1) ? base4b : base4;
    uint32_t a[16];
    const uint32_t lg[4] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w};
    const uint32_t lg8[4] = {wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w};
    const uint32_t cw[4] = {wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w};
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[q2] & 0xFFFF0000u) | wvv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}

// rrb: rr on uncompressed BF16 hi / lo units (64 B per lane per unit: the lane's 16 A-fragment registers in order, see
// bf16_units): no decode and no escapes on the critical path after the one-shot loads.
template <int MT, int S, int WK>
__global__ void __launch_bounds__(WK * 32) rrb(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K) {
  constexpr int KU = 128 / S / WK;
  constexpr int NU = 2 * KU;
  extern __shared__ __align__(16) float red[];
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const size_t sstride = (size_t)gridDim.x * WK * 2048;
  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 2048 + lane * 64;
  uint4 wv[NU][4];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + (size_t)n * sstride;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 16); wv[n][2] = ldw(p + 32); wv[n][3] = ldw(p + 48);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  order_point(m);
  if (S > 1) {
    if (rank == 0 && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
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
        mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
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
}  // namespace rd

// w: stream-ordered units [KU][S * CS * WK][1536] (rd_stream); esc: plan_rd records [S * CS][WK][32][4]; N = out.size(1)
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int strips = N / 16;
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
// D9 bit 5: compile-time unit count KB / (CS WK) (every warp the same; escape records issued first)
// (codes with bits >= 6 set only match the RDX list below)
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)                                                               \
  if ((D9 >> 6) == 0 && MT == mt && ST == stg && WK == wk && CS == cs && RT == rt && (D9 & 1) == d9 && ((D9 >> 1) & 1) == xj && \
      (((D9 >> 2) & 1) ? 32 / wk : 1) == ob && ((D9 >> 3) & 3) == cp &&                                               \
      (((D9 >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                               \
    auto kf = rd::kern<mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc>;                                                    \
    const int smem = (wk + cs - 1) * rt * mt * 32 * 16 + wk * cp * rt * 1536;                                       \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { kf<<<strips / rt, wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4); return; }           \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4);                                               \
    return;                                                                                                          \
  }
#define RDL6(mt, stg, wk, cs, rt, d9, xj, ob, cp) RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, 0)
#define RDL5(mt, stg, wk, cs, rt, d9, xj, ob) RDL6(mt, stg, wk, cs, rt, d9, xj, ob, 0)
#define RDL4(mt, stg, wk, cs, rt, d9, xj) RDL5(mt, stg, wk, cs, rt, d9, xj, 1)
#define RDLC(mt, stg, wk, cs, cp) RDL6(mt, stg, wk, cs, 1, 1, 0, 1, cp)
// D9 bit 2: occupancy mode, 32 warps per SM (launch bounds min blocks 32 / WK, so at most 64 registers per thread)
#define RDLO(mt, stg, wk, cs) RDL5(mt, stg, wk, cs, 1, 1, 0, 32 / wk)
  RDLO(1, 1, 16, 1) RDLO(1, 1, 8, 1) RDLO(1, 2, 16, 1) RDLO(1, 2, 8, 1) RDLO(2, 1, 16, 1) RDLO(2, 1, 8, 1)
  RDLO(1, 1, 4, 4) RDLO(1, 1, 8, 2) RDLO(1, 1, 4, 2) RDLO(4, 1, 8, 1) RDLO(4, 1, 16, 1) RDLO(2, 1, 4, 2) RDLO(1, 1, 4, 1)
  RDLO(2, 1, 4, 1) RDLO(4, 1, 4, 1) RDLO(4, 1, 4, 2) RDLO(1, 2, 4, 1) RDLO(2, 2, 4, 1)
  RDLC(2, 2, 8, 1, 2) RDLC(2, 1, 8, 1, 2) RDLC(2, 2, 8, 1, 3) RDLC(2, 2, 4, 1, 2) RDLC(4, 1, 8, 1, 2) RDLC(4, 2, 8, 1, 2) RDLC(2, 2, 4, 2, 2)
  RDLC(1, 2, 8, 1, 2) RDLC(1, 2, 16, 1, 2) RDLC(2, 2, 16, 1, 2) RDLC(4, 1, 4, 1, 2)
#define RDL3(mt, stg, wk, cs, rt, d9) RDL4(mt, stg, wk, cs, rt, d9, 0)
#define RDL2(mt, stg, wk, cs, rt) RDL3(mt, stg, wk, cs, rt, 0)
#define RDL(mt, stg, wk, cs) RDL3(mt, stg, wk, cs, 1, 0) RDL3(mt, stg, wk, cs, 1, 1)
#define RDLX(mt, stg, wk, cs) RDL4(mt, stg, wk, cs, 1, 1, 1)
  RDLX(4, 2, 8, 1) RDLX(4, 3, 8, 1) RDLX(4, 4, 8, 1) RDLX(4, 2, 4, 1) RDLX(4, 3, 4, 1) RDLX(4, 4, 4, 1) RDLX(4, 2, 4, 2)
  RDLX(4, 3, 4, 2) RDLX(2, 3, 8, 1) RDLX(2, 4, 8, 1) RDLX(2, 3, 4, 1) RDLX(2, 4, 4, 1) RDLX(2, 3, 4, 2) RDLX(1, 3, 8, 1)
  RDLX(1, 4, 8, 1) RDLX(1, 4, 4, 4) RDLX(4, 3, 2, 4) RDLX(4, 4, 4, 2) RDLX(2, 4, 4, 2) RDLX(1, 4, 4, 2)
  RDL2(2, 1, 8, 1, 2) RDL2(2, 2, 8, 1, 2) RDL2(4, 1, 8, 1, 2) RDL2(2, 1, 4, 2, 2) RDL2(4, 1, 4, 2, 2) RDL2(2, 1, 4, 1, 2)
  RDL2(4, 1, 4, 1, 2) RDL2(1, 2, 8, 1, 2) RDL2(2, 2, 4, 2, 2) RDL2(4, 1, 8, 2, 2) RDL2(2, 1, 8, 2, 2)
  RDL(1, 2, 8, 1) RDL(1, 3, 8, 1) RDL(1, 2, 4, 1) RDL(1, 2, 4, 4) RDL(1, 2, 4, 2) RDL(1, 3, 4, 4)
  RDL(2, 2, 8, 1) RDL(2, 3, 8, 1) RDL(2, 2, 4, 1) RDL(2, 2, 4, 4) RDL(2, 2, 4, 2)
  RDL(4, 1, 8, 1) RDL(4, 2, 8, 1) RDL(4, 2, 4, 1) RDL(4, 2, 4, 4) RDL(4, 2, 4, 2) RDL(4, 1, 4, 4) RDL(4, 1, 4, 1) RDL(4, 1, 4, 2)
// fixed unit count: RDK (d9, 1 block/SM bound) / RDKO (occupancy mode) / RDKC (cp.async W ring)
#define RDK(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, 0, kuc)
#define RDKO(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 32 / wk, 0, kuc)
#define RDKC(mt, stg, wk, cs, cp, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, cp, kuc)
#ifdef RD_KUC
  RDKC(2, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 16) RDKC(1, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 4) RDKO(1, 1, 16, 1, 8)
  RDKO(1, 1, 4, 1, 4) RDKO(1, 1, 4, 4, 8) RDK(2, 2, 4, 4, 8) RDK(1, 2, 8, 1, 2) RDK(1, 1, 16, 1, 1) RDKC(2, 2, 8, 1, 2, 2)
  RDK(2, 2, 8, 1, 2) RDK(4, 2, 8, 1, 2)
#endif
#ifdef RD_KUC_MORE
  RDKC(2, 2, 16, 1, 2, 8) RDKC(2, 2, 8, 1, 2, 8) RDKC(4, 1, 8, 1, 2, 16)
  RDKC(4, 2, 8, 1, 2, 16) RDKC(4, 1, 4, 1, 2, 16) RDKC(4, 2, 4, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 4) RDKC(4, 1, 4, 1, 2, 4)
  RDKC(1, 2, 16, 1, 2, 8) RDKC(2, 2, 4, 2, 2, 8)
  RDKO(1, 2, 16, 1, 8) RDKO(1, 1, 8, 1, 16) RDKO(1, 2, 8, 1, 16) RDKO(2, 1, 16, 1, 8)
  RDKO(2, 1, 8, 1, 16) RDKO(1, 2, 4, 1, 4) RDKO(2, 2, 4, 1, 4) RDKO(2, 1, 4, 1, 4) RDKO(1, 1, 4, 1, 16) RDKO(1, 2, 4, 1, 16)
  RDK(2, 2, 4, 1, 4) RDK(4, 1, 4, 1, 4) RDK(2, 2, 8, 1, 16) RDK(2, 2, 4, 1, 16) RDK(4, 1, 8, 1, 16) RDK(4, 2, 4, 1, 4)
  RDK(1, 2, 8, 1, 2) RDKO(1, 2, 8, 1, 2) RDK(2, 2, 8, 1, 2) RDKO(2, 2, 8, 1, 2) RDK(4, 2, 8, 1, 2) RDKC(2, 2, 8, 1, 2, 2)
  RDK(1, 1, 16, 1, 1) RDK(2, 1, 16, 1, 1) RDK(4, 1, 16, 1, 1) RDK(1, 4, 4, 1, 4) RDK(2, 4, 4, 1, 4) RDKO(1, 4, 4, 1, 4)
  RDK(1, 2, 4, 4, 8) RDKO(1, 2, 4, 4, 8) RDKO(1, 1, 4, 4, 8) RDK(2, 2, 4, 4, 8) RDKC(2, 2, 4, 4, 2, 8) RDK(2, 1, 4, 4, 8)
  RDKC(1, 2, 4, 4, 2, 8) RDK(2, 2, 8, 2, 8) RDKC(2, 2, 8, 2, 2, 8) RDK(1, 2, 8, 2, 8)
#endif
#ifdef RD_MORE
  RDL(1, 2, 4, 8) RDL(1, 2, 2, 8) RDL(2, 2, 4, 8) RDL(2, 2, 2, 8) RDL(4, 1, 4, 8) RDL(4, 1, 2, 8) RDL(2, 1, 4, 8)
  RDL(1, 4, 8, 1) RDL(1, 2, 16, 1) RDL(1, 3, 4, 2) RDL(1, 2, 8, 2) RDL(1, 4, 4, 4) RDL(1, 2, 2, 4) RDL(1, 3, 4, 1)
  RDL(2, 3, 4, 1) RDL(2, 2, 16, 1) RDL(2, 3, 4, 2) RDL(2, 3, 4, 4) RDL(2, 2, 8, 2) RDL(2, 1, 8, 1) RDL(2, 2, 2, 4)
  RDL(4, 1, 16, 1) RDL(4, 1, 8, 2) RDL(4, 1, 2, 4) RDL(4, 2, 2, 4)
  RDL(1, 2, 8, 4) RDLO(1, 2, 8, 4)
#endif
// full-code instantiations (any code bits, RT = 1): template parameters derived from the code (rd::code_*)
#define RDX(mt, stg, wk, cs, kuc, code)                                                                              \
  if (MT == mt && ST == stg && WK == wk && CS == cs && RT == 1 && D9 == (code) &&                                    \
      ((((code) >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                           \
    constexpr int wr_ = rd::code_wr(code), cp_ = rd::code_cp(code), opt_ = rd::code_opt(code);                       \
    auto kf = rd::kern<mt, stg, wk, cs, 1, (code) & 1, rd::code_xj(code), rd::code_ob(code, wk), cp_, kuc, opt_, wr_>; \
    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_);                                                  \
    TORCH_CHECK(strips % wr_ == 0, "rd: strips % WR");                                                               \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4); return; }    \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim = dim3(wk * wr_ * 32); lc.dynamicSmemBytes = smem; \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4);                                               \
    return;                                                                                                          \
  }
#ifdef RD_SMALLM   // submission candidates (scratch/smallm_cmp): codes with the smallm options, see rd::code_*
  RDX(1, 1, 4, 4, 8, 549) RDX(1, 1, 16, 1, 8, 101) RDX(1, 2, 4, 4, 8, 49185) RDX(1, 2, 8, 1, 2, 101)
  RDX(1, 2, 8, 1, 2, 229) RDX(1, 2, 8, 1, 2, 4197) RDX(1, 2, 8, 1, 2, 5351) RDX(1, 2, 16, 2, 2, 97)
  RDX(1, 2, 16, 2, 2, 289) RDX(1, 2, 16, 2, 2, 353) RDX(2, 1, 4, 1, 4, 1059) RDX(2, 1, 4, 1, 4, 1123)
  RDX(2, 1, 4, 1, 4, 1571) RDX(2, 1, 4, 4, 8, 49187) RDX(2, 1, 4, 4, 8, 50211) RDX(2, 1, 4, 4, 8, 50275)
  RDX(2, 1, 8, 2, 8, 25635) RDX(4, 1, 4, 1, 4, 1059) RDX(4, 1, 4, 1, 4, 32803) RDX(4, 1, 4, 1, 4, 33827)
  RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 4, 2, 101) RDX(1, 1, 16, 1, 8, 229) RDX(2, 2, 8, 1, 16, 113) RDX(2, 2, 4, 1, 16, 113)
  RDX(2, 2, 4, 1, 16, 2097)
  RDX(2, 1, 4, 1, 4, 131683) RDX(2, 1, 4, 1, 4, 133731) RDX(2, 1, 4, 1, 4, 918051) RDX(2, 1, 4, 1, 4, 920099)
  RDX(1, 2, 16, 1, 8, 1127) RDX(1, 2, 16, 1, 8, 103) RDX(2, 2, 4, 4, 8, 50275) RDX(2, 2, 4, 4, 8, 1123)
  RDX(2, 2, 8, 1, 16, 121) RDX(2, 2, 4, 1, 16, 121)
  RDX(1, 2, 16, 1, 8, 1049703) RDX(2, 1, 4, 4, 8, 1098851) RDX(2, 2, 4, 4, 8, 1098851)
#endif
#ifdef RD_KUC_MORE   // every other configuration tested by scratch/smallm_cmp/cmp.py and probe40
  RDX(1, 1, 4, 1, 4, 37) RDX(1, 1, 4, 4, 4, 37) RDX(1, 1, 4, 4, 8, 37) RDX(1, 1, 4, 4, 8, 101)
  RDX(1, 1, 4, 4, 8, 293) RDX(1, 1, 16, 1, 1, 101) RDX(1, 1, 16, 1, 8, 37) RDX(1, 2, 4, 4, 4, 101)
  RDX(1, 2, 4, 4, 8, 49249) RDX(1, 2, 4, 4, 8, 49441) RDX(1, 2, 4, 4, 8, 50211) RDX(1, 2, 8, 1, 2, 37)
  RDX(1, 2, 8, 1, 2, 1127) RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 1, 2, 4133) RDX(1, 2, 8, 1, 2, 41057)
  RDX(1, 2, 8, 4, 2, 33) RDX(1, 2, 8, 4, 2, 37) RDX(1, 2, 8, 4, 2, 101) RDX(1, 2, 8, 4, 2, 357)
  RDX(1, 2, 16, 1, 4, 97) RDX(1, 2, 16, 2, 2, 33) RDX(2, 1, 4, 1, 4, 545) RDX(2, 1, 4, 1, 4, 547)
  RDX(2, 1, 4, 1, 4, 1635) RDX(2, 1, 4, 1, 4, 2595) RDX(2, 1, 4, 1, 4, 3619) RDX(2, 1, 4, 4, 8, 42531)
  RDX(2, 1, 4, 4, 8, 49185) RDX(2, 1, 4, 4, 8, 50467) RDX(2, 1, 4, 4, 8, 50531) RDX(2, 1, 4, 4, 8, 50723)
  RDX(2, 1, 8, 1, 2, 1571) RDX(2, 2, 4, 1, 4, 49) RDX(2, 2, 4, 1, 4, 1059) RDX(2, 2, 4, 1, 4, 3107)
  RDX(2, 2, 4, 1, 4, 33827) RDX(2, 2, 4, 4, 8, 33) RDX(2, 2, 4, 4, 8, 33827) RDX(2, 2, 4, 4, 8, 42019)
  RDX(2, 2, 4, 4, 8, 50227) RDX(2, 2, 8, 1, 2, 49) RDX(2, 2, 8, 1, 2, 1123) RDX(2, 2, 8, 1, 2, 32865)
  RDX(4, 1, 4, 1, 4, 1123) RDX(4, 1, 4, 1, 4, 1571) RDX(4, 1, 8, 1, 2, 1059) RDX(4, 2, 8, 1, 2, 33)
  RDX(4, 2, 8, 1, 2, 1123)
#endif
#ifdef RD_XLIST   // ad-hoc lists: -DRD_XLIST="RDX(...) RDX(...)"
  RD_XLIST
#endif
  TORCH_CHECK(false, "rd: no instantiation MT=", MT, " ST=", ST, " WK=", WK, " CS=", CS, " RT=", RT, " D9=", D9);
}

// router: w = stream-ordered hi/lo units [2 KU][16 S WK][1536] (rr_stream); out fp32 [m][256]
void rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t baseb,
            int64_t MT, int64_t CS, int64_t WK) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define RRL(mt, cs, wk)                                                                                              \
  if (MT == mt && CS == cs && WK == wk) {                                                                            \
    auto kf = rd::rr<mt, cs, wk>;                                                                                    \
    const int smem = (wk + cs - 1) * mt * 32 * 16;                                                                   \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, K, 128, b4, b4b);                             \
    TORCH_CHECK(e == cudaSuccess, "rr launch: ", cudaGetErrorString(e));                                             \
    return;                                                                                                          \
  }
  RRL(1, 8, 8) RRL(1, 16, 8) RRL(1, 16, 4) RRL(1, 8, 4)
  RRL(2, 8, 8) RRL(2, 16, 8) RRL(2, 16, 4) RRL(2, 8, 4)
  RRL(4, 8, 8) RRL(4, 16, 8) RRL(4, 16, 4) RRL(4, 8, 4)
  TORCH_CHECK(false, "rr: no instantiation MT=", MT, " CS=", CS, " WK=", WK);
}

// router on uncompressed hi/lo units: w = stream-ordered [2 KU][16 S WK][2048]
void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
#define RRBL(mt, cs, wk)                                                                                             \
  if (MT == mt && CS == cs && WK == wk) {                                                                            \
    auto kf = rd::rrb<mt, cs, wk>;                                                                                   \
    const int smem = (wk + cs - 1) * mt * 32 * 16;                                                                   \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K);                                                                            \
    TORCH_CHECK(e == cudaSuccess, "rrb launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  RRBL(1, 8, 8) RRBL(1, 16, 8) RRBL(1, 16, 4) RRBL(1, 8, 4)
  RRBL(2, 8, 8) RRBL(2, 16, 8) RRBL(2, 16, 4) RRBL(2, 8, 4)
  RRBL(4, 8, 8) RRBL(4, 16, 8) RRBL(4, 16, 4) RRBL(4, 8, 4)
  TORCH_CHECK(false, "rrb: no instantiation MT=", MT, " CS=", CS, " WK=", WK);
}

// router at m <= 16 (rrt): w = [16 S WK][2 KU][2048] (hi, lo of each k-block adjacent, per warp contiguous)
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
#define RRTL(mt, cs, wk, pp)                                                                                         \
  if (MT == mt && CS == cs && WK == wk && P == pp) {                                                                 \
    auto kf = rd::rrt<mt, cs, wk, pp>;                                                                               \
    const int smem = (wk * mt * 32 + (cs - 1) * (mt * 32 / pp)) * 16;                                                \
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
  RRTL(1, 16, 8, 4) RRTL(2, 16, 8, 4) RRTL(1, 16, 8, 1) RRTL(2, 16, 8, 1) RRTL(1, 8, 8, 4) RRTL(2, 8, 8, 4)
  RRTL(1, 16, 4, 4) RRTL(2, 16, 4, 4) RRTL(4, 16, 8, 4) RRTL(1, 16, 8, 8) RRTL(2, 16, 8, 8)
  RRTL(4, 16, 8, 1) RRTL(4, 16, 4, 4) RRTL(4, 16, 8, 8) RRTL(4, 8, 8, 4) RRTL(2, 16, 4, 1) RRTL(1, 16, 4, 1)
// options (rd::rrt OPT) in bits 8+ of P: P = owners | OPT << 8 (OPT 4 needs the rank-major unit order)
#define RRTX(mt, cs, wk, pp, opt)                                                                                    \
  if (MT == mt && CS == cs && WK == wk && P == ((pp) | ((opt) << 8))) {                                              \
    auto kf = rd::rrt<mt, cs, wk, pp, opt>;                                                                          \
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
#ifdef RD_SMALLM   // OPT 9 = no order point + public-style owner epilogue (scratch/smallm_cmp/cmp_router.py)
  RRTX(1, 16, 8, 4, 9) RRTX(2, 16, 8, 4, 9) RRTX(1, 16, 8, 4, 11) RRTX(2, 16, 8, 4, 11) RRTX(4, 16, 4, 4, 9)
#endif
#ifdef RD_KUC_MORE
  RRTX(1, 16, 8, 4, 1) RRTX(1, 16, 8, 4, 2) RRTX(1, 16, 8, 4, 3) RRTX(1, 16, 8, 4, 4) RRTX(1, 16, 8, 4, 8) RRTX(1, 16, 8, 4, 15)
  RRTX(2, 16, 8, 4, 1) RRTX(2, 16, 8, 4, 2) RRTX(2, 16, 8, 4, 3) RRTX(2, 16, 8, 4, 4) RRTX(2, 16, 8, 4, 8) RRTX(2, 16, 8, 4, 15)
  RRTX(1, 16, 8, 8, 1) RRTX(1, 16, 8, 8, 9) RRTX(1, 16, 8, 1, 1) RRTX(2, 16, 8, 1, 1) RRTX(4, 16, 4, 4, 1) RRTX(4, 16, 4, 4, 3)
#endif
#ifdef RRT_XLIST
  RRT_XLIST
#endif
  TORCH_CHECK(false, "rrt: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P);
}

#ifdef RD_TL
torch::Tensor rd_tl_get(int64_t n) {
  auto t = torch::empty({n * 8}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), rd::rd_tl, n * 8 * sizeof(long long));
  return t;
}
#endif

// wq: GEMM on 12-bit compressed BF16 weights (natural-k units, compress_nat + wg_units), wgmma with A = the decoded
// weights in registers (warp w of a warpgroup = rows 16 w .. 16 w + 15 of its m64 A operand) and B = the x tile in
// shared memory (TMA 2D, NT tokens x 64 k, 128B swizzle; tokens >= m zero-filled).
// CTA = NWG consumer warpgroups (64 weight rows each) + 1 producer warp; work item = (row group rg of 64 NWG rows,
// token tile t0, K rank kp of a CL-CTA cluster; rank kp takes k-blocks [kp KB / CL, (kp + 1) KB / CL)).
// Two independent rings so the weight stream can run far ahead of x: W (WS slots of one k-block = NWG * 4 units,
// one bulk copy each, released per warp as soon as the warp's unit is in registers) and x (XS slots, released per
// warpgroup when the wgmma that read it retired). Producer lane 0 feeds W, lane 1 feeds x.
// Escapes are exact: the true high byte replaces the decoded one in the A registers (per-warp records, seq = local kb).
// Epilogue: warp block b (16 rows x NT tokens) is owned by rank b % CL; non-owners push their fp32 partial
// (st.async, fragment order) into the owner's receive buffer; owners add, convert to bf16 into a [NT][16] tile and
// TMA-store it (tokens >= m clipped by the tensor map). CL == 1: every warp stores its own block.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif

#ifndef WQ_IL
#define WQ_IL 0
#endif
#ifndef WQ_EARLY
#define WQ_EARLY 1
#endif
namespace wq {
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
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_2d_pf(const CUtensorMap* map, int c0, int c1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)map), "r"(c0), "r"(c1) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// x tile into the same offset of every CTA in ctamask (each CTA's own barrier at that offset gets the bytes)
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t ctamask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(ctamask) : "memory");
}
// arrive on the barrier at the same offset in cluster CTA `rank` (relaxed: the slot's reads have already completed)
DEV void mbar_arrive_cl(uint32_t bar, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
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

// generated by src/gen_wgrs.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A from registers, B from a smem descriptor
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);
template <> DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<24>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<192>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<256>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}


struct Params {
  const uint8_t* w;              // [RG][KB][NWG * 4][1536] (wg_units)
  const uint32_t* esc;           // [RG * CL][NWG * 4][32] word0 records (seq = local k-block), sentinel 0xFFFFFFFF
  long long* dbg;
  int m, N, KB, ngrp;
  uint32_t base4;
  int so;                        // 1: W in stream order [k-block step][row group * CL + rank] (one contiguous span per step)
  int xpf;                       // 1: the x producer prefetches all of this CTA's x tiles into L2 at the start
  __nv_bfloat16* out;            // [m, N] (the piecewise cluster epilogue stores directly)
};

template <int NT, int NWG, int CL, int WS, int XS, int KQ = 1, int WC = 0, int AL = 0>
struct Geo {
  static constexpr int NCW = NWG * 4;
  static constexpr int XT = NT * 128;                   // x slot: NT tokens x 64 k bf16
  static constexpr int WB = NCW * 1536;                 // W slot: the row group's units of one k-block
  static constexpr int XR = XS * XT, WR = WS * WB * (WC ? KQ : 1);   // WC: every consumer warp owns WS unit slots
  static constexpr int RECS = KQ * NCW * 40 * 4;          // per consumer warp: 32 linked records + 32 per-lane first indices
  static constexpr int WPART = 32 * (NT / 2) * 4;       // one warp block's fp32 partial (fragment order)
  static constexpr int NOWN = (NCW + CL - 1) / CL;      // warp blocks a rank owns at most (block b -> rank b % CL)
  // PW (more cluster ranks than warp blocks): ownership by 512 B pieces (one float4 per lane: a warp block's 8-token
  // column j4), piece p = sw NT / 8 + j4 owned by rank p % CL, so every rank receives and the busiest one less
  static constexpr bool PW = CL > NCW;
  static constexpr int NPT = NCW * (NT / 8), NOWNP = (NPT + CL - 1) / CL;
  static constexpr int RECVB = CL > 1 ? (PW ? (CL - 1) * NOWNP * 512 : (CL - 1) * NOWN * WPART) : 0;
  // AL: the receive buffer lives in the x ring past the K-phase hand-over area (used only once every wgmma retired)
  static constexpr int KQEND = NCW * NT * 32 + (KQ - 1) * NCW * 32 * (NT / 2) * 4;
  static constexpr int OFF_W = XR, OFF_REC = XR + WR;
  static constexpr int OFF_RECV = AL ? (KQEND + 15) / 16 * 16 : OFF_REC + RECS;
  static constexpr int OFF_BAR = OFF_REC + RECS + (AL ? 0 : RECVB);
  static_assert(!AL || (CL > 1 && OFF_RECV + RECVB <= XR), "aliased receive buffer must fit in the x ring");
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * XS + 2 * WS + 2) * 8 + 16;
  static_assert(NT % 8 == 0 && NT <= 256, "NT");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(NT * 32 <= (CL > 1 ? WPART : XT * XS / NCW), "bf16 staging tile");
  // K phases 1 .. KQ - 1 hand their partials to phase 0 through the x ring (past phase 0's bf16 staging tiles)
  static_assert(KQ == 1 || NCW * NT * 32 + (KQ - 1) * NCW * 32 * (NT / 2) * 4 <= XT * XS, "K phases");
};

// Register split (setmaxnreg) for wide tiles (NT >= 192) or 4 consumer warpgroups of NT >= 96: the producers form a
// full warpgroup that drops to 24 registers so the consumers can hold NT / 2 accumulators plus the A buffers without
// ptxas spilling or serializing the wgmma (C7512).
// setmaxnreg moves registers within the CTA's launch allocation (L per thread, the most the launch bounds allow):
// the consumers may only grow by what the producer warpgroup frees, or setmaxnreg.inc would wait forever.
template <int NT, int NCT> struct RAc {
  static constexpr bool on = NT >= 192 || (NCT >= 16 && NT >= 96);
  static constexpr int prod = on ? 128 : 64;
  static constexpr int L = (65536 / (NCT * 32 + prod)) / 8 * 8;
  static constexpr int cons0 = L + ((L - 24) * 128 / (NCT * 32)) / 8 * 8;
  static constexpr int cons = cons0 > 256 ? 256 : cons0;
  static_assert(!on || (cons * NCT * 32 + 24 * 128 <= L * (NCT * 32 + 128)), "register split exceeds the launch allocation");
};
// DPX = DP + 10 (UB - 1): UB k-blocks per wgmma group (UB = 2: 8 wgmma per commit, so one warpgroup's per-group
// chain of barrier waits, loads and decode hides under the other's longer group; needs KBc % (UB KQ) == 0)
template <int NT, int NWG, int CL, int WS, int XS, int ABL = 0, int DPX = 2, int KQ = 1>
__global__ void __launch_bounds__(KQ * NWG * 128 + RAc<NT, KQ * NWG * 4>::prod, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p,
                                                          const __grid_constant__ CUtensorMap omap) {
  // DPX = DP + 10 (UB - 1) + 20 WC; WC: each consumer warp streams its own units through a cp.async ring of WS slots
  // (no W producer, no W mbarriers: a warp-local cp.async.wait_group replaces them)
  // DPX >= 40: x multicast (MC = 2): a cluster of 2 CTAs on adjacent row groups (same token tile, whole K) shares
  // every x tile; CTA r issues the tiles of k-blocks j with j % 2 == r into both CTAs' rings
  // DPX >= 80: the cluster receive buffer aliases the x ring (AL), freeing smem for deeper rings
  constexpr int AL = DPX >= 80 ? 1 : 0, MC = (DPX % 80) >= 40 ? 2 : 1, DPX0 = DPX % 40;
  constexpr int DP = DPX0 % 10, UB = (DPX0 / 10) % 2 + 1, WC = DPX0 / 20;
  static_assert(MC == 1 || (CL == 1 && XS % MC == 0 && UB == 1 && DP != 3), "multicast: CL 1, XS % MC == 0, plain loop");
  using GG = Geo<NT, NWG, CL, WS, XS, KQ, WC, AL>;
  constexpr int NCW = GG::NCW;          // warps per K phase (one 16-row strip each)
  constexpr int NCT = NCW * KQ;         // consumer warps: KQ phases take the CTA's k-blocks round robin
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
  float* recvb = (float*)(smem + GG::OFF_RECV);
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* rbar = wempty + WS;
  uint64_t* recbar = rbar + 1;          // the escape records (their own barrier: every K phase waits for them)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int abl = ABL;
  const int c = blockIdx.x, kp = c % CL, rg = (c / CL) % p.ngrp, t0 = (c / CL / p.ngrp) * NT;
  const int mr = c % MC;   // multicast cluster rank (CL == 1)
  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
#define WQ_TS(k) if (p.dbg && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + (k)] = t_; }
  WQ_TS(0)
  const bool wprod = warp == NCT && lane == 0 && !(abl & 16), xprod = warp == NCT + 1 && lane == 0 && !(abl & 32);
  const size_t wstride = p.so ? (size_t)p.ngrp * CL * GG::WB : (size_t)GG::WB;
  const uint8_t* wsrc = p.so ? p.w + (size_t)(rg * CL + kp) * GG::WB : p.w + ((size_t)rg * p.KB + kb0) * GG::WB;
  uint64_t pol = 0;
  // Each producer initializes its own ring's barriers and issues its first full ring of loads before the CTA-wide
  // sync, so DRAM latency overlaps the rest of the setup (a serial init of every barrier by one thread first, then the
  // first loads, cost ~0.3-0.5 us of startup; a per-thread parallel init with many fences was ~1 us worse).
  auto wload = [&](const int j) {
    const int slot = j % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (abl & 8) ? 0 : GG::WB);
    if (!(abl & 8)) bulk_g2s_ef(wring + slot * GG::WB, wsrc + (size_t)j * wstride, GG::WB, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int j) {
    const int slot = j % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (abl & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, GG::XT);
    tma_2d(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, bar);
  };
  constexpr int WE = WQ_EARLY ? WS : 0, XE = (WQ_EARLY && MC == 1) ? XS : 0;   // loads issued before the sync
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, p.esc + (size_t)(rg * CL + kp) * NCT * 40, GG::RECS, s2u(recbar));
    if (!WC) for (int j = 0; j < WE && j < KBc; j++) wload(j);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), NWG * MC); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int j = 0; j < XE && j < KBc; j++) xload(j);
    // x tiles are first-touch DRAM misses that every CTA of this K range requests in lockstep: with XS tiles in
    // flight the x ring would advance one DRAM round trip per XS k-blocks, so request the rest into L2 right away,
    // split over the row groups that share this K range (each tile requested once: whole-range prefetches by every
    // CTA flood the memory system with duplicates)
    if (p.xpf && MC == 1)
      for (int j = rg; j < KBc; j += p.ngrp)   // tile j by row group j % ngrp
        if (j >= XE) tma_2d_pf(&xmap, (kb0 + j) * 64, t0);
  }
  if (tid == 0 && CL > 1) {
    mbar_init(s2u(rbar), 1);
    if constexpr (GG::PW) mbar_expect_tx(s2u(rbar), (CL - 1) * (kp < GG::NPT ? (GG::NPT - 1 - kp) / CL + 1 : 0) * 512);
    else mbar_expect_tx(s2u(rbar), (CL - 1) * ((NCW - kp + CL - 1) / CL) * GG::WPART);   // pushes into my blocks
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1 || MC > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCT) {
    if constexpr (RAc<NT, NCT>::on) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (wprod && !WC) {
      for (int j = WE; j < KBc; j++) {
        if (j >= WS) mbar_wait(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
        wload(j);
      }
    } else if (MC > 1 && warp == NCT + 1) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's x barriers are initialized
      if (xprod) {
        // arm the first phase of every slot here; later phases are armed by this CTA's consumers when they free a slot
        for (int j = 0; j < XS && j < KBc; j++) mbar_expect_tx(s2u(&xfull[j]), GG::XT);
        for (int j = mr; j < KBc; j += MC) {
          const int slot = j % XS;
          if (j >= XS) mbar_wait(s2u(&xempty[slot]), ((j / XS) - 1) & 1);   // both CTAs freed the slot
          tma_2d_mc(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, s2u(&xfull[slot]), (uint16_t)((1u << MC) - 1));
        }
      }
    } else if (xprod) {
      for (int j = XE; j < KBc; j++) {
        if (j >= XS) mbar_wait(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
        xload(j);
      }
    }
    return;
  }
  if constexpr (RAc<NT, NCT>::on) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RAc<NT, NCT>::cons) : "memory");
  const int q = warp / NCW, sw = warp % NCW;   // K phase, strip
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
  // escapes: per warp 32 records (n | lane << 8 | elem << 13 | hb << 18 | next << 26: index of the same lane's next record,
  // 63 = none) and a byte table of each lane's first record. A lane patches only its own entries: a rare one-lane branch
  // with one shared load per escape, no warp-wide loop or shuffle in front of the warpgroup-collective wgmma.
  const uint32_t wrecs = recs + warp * 40 * 4;   // consumer warp = q * NCW + strip
  uint32_t myrec = 0xFFFFFFFFu;
  uint32_t A[DP][16];        // DP wgmma groups in flight: their A registers stay untouched until retired
  uint4 wr[3];
  // keeps the compiler from moving accumulator reads above a wgmma wait (ptxas would serialize every wgmma)
  auto fence_acc = [&]() {
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  };
  // WC: this warp's ring (warp = q * NCW + sw) and the global address of its unit of k-block j (lane's 16 B per plane)
  const uint32_t wcring = wring + (uint32_t)warp * WS * 1536 + lane * 16;
  const uint8_t* wcsrc = wsrc + sw * 1536 + lane * 16;
  auto wcp = [&](const int j, const int slot) {   // issue k-block j's unit into ring slot `slot` (one commit group)
    if (j < KBc && !(abl & 8)) {   // ablation 8: no W data (the ring keeps stale bytes)
      const uint8_t* g = wcsrc + (size_t)j * wstride;
      const uint32_t d = wcring + slot * 1536;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(g) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(g + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(g + 1024) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr (WC) {
    if (q < KBc)
#pragma unroll 1
      for (int i = 0; i < WS; i++) wcp(q + KQ * i, i);
  }
  auto ldw = [&](const int j) {   // waits for k-block j's weights and loads this warp's unit
    if constexpr (WC) {
      asm volatile("cp.async.wait_group %0;" :: "n"(WS - 1) : "memory");   // this lane's 48 B of the unit landed
      const uint32_t ua = wcring + (((j - q) / KQ) % WS) * 1536;
      wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024);
      return;
    }
    const int slot = j % WS;
    if (!(abl & 16)) mbar_wait(s2u(&wfull[slot]), (j / WS) & 1);
    const uint32_t ua = wring + slot * GG::WB + sw * 1536 + lane * 16;
    if constexpr (abl & 128) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  // decode slices 2 h, 2 h + 1 (k 32 h .. 32 h + 31) of the unit in wr into Ab
  auto dec = [&](uint32_t (&Ab)[16], const int h) {
    const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w};
    const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int s = 2 * h; s < 2 * h + 2; s++) {
      if (abl & 4) {
        Ab[4 * s] = lg[s] ^ 0x00400040u; Ab[4 * s + 1] = lg8[s] ^ 0x00400040u; Ab[4 * s + 2] = cw[s] ^ 0x00400040u; Ab[4 * s + 3] = lg[s] ^ cw[s];
      } else {
        HG2(cw[s], b4, hg, hg8)
        Ab[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        Ab[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        Ab[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        Ab[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
    }
  };
  // k-block j's unit is decoded: release the W slot, patch this lane's escapes of k-block j
  auto fin = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (WC) {   // the unit is decoded (its LDS results consumed): refill the slot with unit + WS
      const int i = (j - q) / KQ;
      wcp(j + KQ * WS, i % WS);
    } else {
    __syncwarp();
    if (lane == 0 && !(abl & 16)) mbar_arrive(s2u(&wempty[j % WS]));   // this warp's unit is in registers: the slot may refill
    }
    if (!(abl & 256)) {
      while ((myrec & 0xFFu) == (uint32_t)j) {
        const int e = (myrec >> 13) & 31;
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
        for (int q = 0; q < 16; q++)
          if ((e >> 1) == q) Ab[q] = (Ab[q] & msk) | val;
        const uint32_t nx = myrec >> 26;
        myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      }
    }
  };
  auto prep = [&](const int j, uint32_t (&Ab)[16]) { dec(Ab, 0); dec(Ab, 1); fin(j, Ab); };
  // k-block jr's x slot is free in this CTA (one thread per warpgroup). MC: the slot's next tile comes from CTA
  // slot % MC: re-arm the local barrier for it (first warpgroup of the phase), then release the slot at the issuer.
  auto xrel = [&](const int jr) {
    const int s = jr % XS;
    if constexpr (MC == 1) {
      mbar_arrive(s2u(&xempty[s]));
    } else {
      if (jr + XS >= KBc) return;   // no later tile uses this slot
      if ((warp % NCW) < 4) mbar_expect_tx(s2u(&xfull[s]), GG::XT);
      if (s % MC == mr) mbar_arrive(s2u(&xempty[s]));
      else mbar_arrive_cl(s2u(&xempty[s]), (uint32_t)(s % MC));
    }
  };
  auto mma = [&](const int j, uint32_t (&Ab)[16]) {
    const int xs = j % XS;
    if (!(abl & 32)) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
    const uint64_t d0 = make_desc(xring + xs * GG::XT);
    if constexpr ((abl & 64) && NWG > 1) asm volatile("bar.sync 2, %0;" :: "n"(NCW * 32) : "memory");   // warpgroups in lockstep
    wg_fence();
    if (!(abl & 1)) {
#pragma unroll
      for (int s = 0; s < 4; s++) wgmma_rs<NT>(acc, Ab + 4 * s, d0 + 2 * s, 1);
    } else {
      asm volatile("" :: "r"(Ab[0]), "r"(Ab[5]), "r"(Ab[10]), "r"(Ab[15]));
    }
    wg_commit();
    wg_wait<DP - 1>();
    if (j >= (DP - 1) * KQ && (tid & 127) == 0 && !(abl & 32)) xrel(j - (DP - 1) * KQ);   // that k-block retired
  };
  // software pipeline: this phase's next k-block is loaded, decoded and patched while the wgmma group of the current runs
  if (q < KBc) {
    ldw(q);
    WQ_TS(1)
    if (!(abl & 16)) {   // the records come with the W producer (ablation 16: no producer, no escapes)
      mbar_wait(s2u(recbar), 0);
      const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
      myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    }
    prep(q, A[0]);
  }
  if constexpr (UB > 1) {
    // group g of this phase: k-blocks q + KQ (UB g + v), v < UB; the host guarantees KBc % (UB KQ) == 0
    uint32_t B[DP][UB][16];
#pragma unroll
    for (int v = 0; v < UB; v++) B[0][v][0] = 0;
    if (q < KBc) {
#pragma unroll
      for (int v = 1; v < UB; v++) { ldw(q + KQ * v); prep(q + KQ * v, B[0][v]); }
#pragma unroll
      for (int i = 0; i < 16; i++) B[0][0][i] = A[0][i];   // k-block q was decoded by the common prologue
    }
    const int NG = KBc > q ? (KBc - q) / (UB * KQ) : 0;
#pragma unroll 1
    for (int g0 = 0; g0 < NG; g0 += DP) {
#pragma unroll
      for (int u = 0; u < DP; u++) {
        const int g = g0 + u;
        if (g < NG) {
          const int jb = q + KQ * UB * g;
#pragma unroll
          for (int v = 0; v < UB; v++)
            if (!(abl & 32)) mbar_wait(s2u(&xfull[(jb + KQ * v) % XS]), ((jb + KQ * v) / XS) & 1);
          wg_fence();
#pragma unroll
          for (int v = 0; v < UB; v++) {
            const uint64_t d0 = make_desc(xring + ((jb + KQ * v) % XS) * GG::XT);
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) wgmma_rs<NT>(acc, B[u][v] + 4 * s4, d0 + 2 * s4, 1);
          }
          wg_commit();
          wg_wait<DP - 1>();
          if (g >= DP - 1 && (tid & 127) == 0 && !(abl & 32)) {
            const int jr = q + KQ * UB * (g - (DP - 1));
#pragma unroll
            for (int v = 0; v < UB; v++) mbar_arrive(s2u(&xempty[(jr + KQ * v) % XS]));   // group g - DP + 1 retired
          }
          if (g + 1 < NG) {
#pragma unroll
            for (int v = 0; v < UB; v++) { ldw(jb + KQ * UB + KQ * v); prep(jb + KQ * UB + KQ * v, B[(u + 1) % DP][v]); }
          }
        }
      }
    }
  } else if constexpr (DP == 3) {
    // wgmma issue blocks the warp until the tensor pipe takes the instruction, so the next k-block's work (decode,
    // W slot release, escapes, the following unit's loads) goes between the 4 wgmma of this k-block. Three A buffers:
    // the one being read, the one being decoded, and the one of the group that may still be in flight.
    if (q + KQ < KBc) ldw(q + KQ);
#pragma unroll 1
    for (int j0 = q; j0 < KBc; j0 += 3 * KQ) {
#pragma unroll
      for (int u = 0; u < 3; u++) {
        const int j = j0 + u * KQ;
        if (j < KBc) {
          const int xs = j % XS;
          if (!(abl & 32)) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
          const uint64_t d0 = make_desc(xring + xs * GG::XT);
          const bool nx = j + KQ < KBc;
          uint32_t (&An)[16] = A[(u + 1) % 3];
          wg_fence();
#if WQ_IL == 0
          // straight-line decode between the wgmma (branches there make ptxas serialize the group)
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          if (nx) dec(An, 0);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          if (nx) dec(An, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) fin(j + KQ, An);
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#elif WQ_IL == 1
          // decode unconditionally (a duplicate decode of stale data past the end is harmless)
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          dec(An, 0);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          dec(An, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) fin(j + KQ, An);
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#else
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) { dec(An, 0); dec(An, 1); fin(j + KQ, An); }
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#endif
          wg_wait<1>();
          if (j >= KQ && (tid & 127) == 0 && !(abl & 32)) mbar_arrive(s2u(&xempty[(j - KQ) % XS]));   // group j - KQ retired
        }
      }
    }
  } else {
#pragma unroll 1
  for (int j0 = q; j0 < KBc; j0 += DP * KQ) {
#pragma unroll
    for (int u = 0; u < DP; u++) {
      const int j = j0 + u * KQ;
      if (j < KBc) {
        mma(j, A[u]);
        if (j + KQ < KBc) { ldw(j + KQ); prep(j + KQ, A[(u + 1) % DP]); }
      }
    }
  }
  }
  wg_wait<0>();
  if constexpr (WC) asm volatile("cp.async.wait_group 0;" ::: "memory");
  fence_acc();
  const int g = lane >> 2, cc = lane & 3;
  const int row0 = rg * NWG * 64 + sw * 16;
  if constexpr (KQ > 1) {
    // phases 1 .. KQ - 1 hand their partials to phase 0 through shared memory (fragment order, past the bf16 staging tiles)
    float* pr = (float*)(smem + NCW * NT * 32) + sw * (32 * (NT / 2));
    constexpr int PS = NCW * 32 * (NT / 2);    // floats per phase
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");    // every wgmma retired: the x ring is free
    if (q > 0) {
#pragma unroll
      for (int i = 0; i < NT / 2; i++) pr[(q - 1) * PS + i * 32 + lane] = acc[i];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
    if (q > 0) return;
#pragma unroll
    for (int qq = 0; qq < KQ - 1; qq++)
#pragma unroll
      for (int i = 0; i < NT / 2; i++) acc[i] += pr[qq * PS + i * 32 + lane];
  }
  // acc[4 i + h]: row g + 8 (h >> 1) of the warp block, token 8 i + 2 cc + (h & 1). The bf16 tile is [NT][16] (TMA
  // store box {16, NT}); lanes g and g ^ 1 swap one value so each writes a row pair of one token as a 32-bit word
  // (scalar 16-bit shared stores of the accumulators make ptxas serialize every wgmma of the main loop).
  auto store_tile = [&](uint32_t* tile) {
    const bool odd = g & 1;
    const int r2 = g >> 1;
#pragma unroll
    for (int i = 0; i < NT / 8; i++) {
      const int t = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i] : acc[4 * i + 1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i + 2] : acc[4 * i + 3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, acc[4 * i + 1]) : __floats2bfloat162_rn(acc[4 * i], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, acc[4 * i + 3]) : __floats2bfloat162_rn(acc[4 * i + 2], x2);
      tile[t * 8 + r2] = *(const uint32_t*)&lo;
      tile[t * 8 + 4 + r2] = *(const uint32_t*)&hi;
    }
  };
  if constexpr (CL == 1) {
    if constexpr (KQ == 1) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");   // every wgmma retired: the x ring is free
    uint32_t* tile = (uint32_t*)smem + sw * (NT * 8);
    store_tile(tile);
    WQ_TS(2)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(row0), "r"(t0), "r"(s2u(tile)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    WQ_TS(4)
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");      // every rank's receive barrier is set up
    if constexpr (AL) {   // the receive buffers alias the x rings: push only once every rank's loop is over
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    }
    WQ_TS(2)
    if constexpr (GG::PW) {
      // push every piece this rank does not own, then add the pieces it owns and store them (bf16, straight to global)
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++) {
        const int pc = sw * (NT / 8) + j4, o = pc % CL;
        if (o != kp) {
          const int sidx = (kp - o - 1 + CL) % CL;
          uint32_t dst, bar;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                       : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWNP + pc / CL) * 512 + lane * 16)), "r"(o));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(o));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]), "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
        }
      }
      bool waited = false;
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++) {
        const int pc = sw * (NT / 8) + j4;
        if (pc % CL == kp) {
          if (!waited) { mbar_wait(s2u(rbar), 0); waited = true; }
          float v0 = acc[4 * j4], v1 = acc[4 * j4 + 1], v2 = acc[4 * j4 + 2], v3 = acc[4 * j4 + 3];
#pragma unroll
          for (int qq = 0; qq < CL - 1; qq++) {
            const float4 u = *(const float4*)(recvb + ((qq * GG::NOWNP + pc / CL) * 512 + lane * 16) / 4);
            v0 += u.x; v1 += u.y; v2 += u.z; v3 += u.w;
          }
          // (row g / g + 8 of the warp block, tokens 8 j4 + 2 cc, + 1)
          const int t = t0 + 8 * j4 + 2 * cc, rr = row0 + g;
          if (t < p.m) { p.out[(size_t)t * p.N + rr] = __float2bfloat16_rn(v0); p.out[(size_t)t * p.N + rr + 8] = __float2bfloat16_rn(v2); }
          if (t + 1 < p.m) { p.out[(size_t)(t + 1) * p.N + rr] = __float2bfloat16_rn(v1); p.out[(size_t)(t + 1) * p.N + rr + 8] = __float2bfloat16_rn(v3); }
        }
      }
      WQ_TS(4)
      return;
    }
    const int owner = sw % CL, own = sw / CL;
    if (owner != kp) {
      const int sidx = (kp - owner - 1 + CL) % CL;                    // sender slot on the owner: 0 .. CL - 2
      uint32_t dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                   : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWN + own) * GG::WPART)), "r"(owner));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(owner));
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst + (uint32_t)((j4 * 32 + lane) * 16)), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]),
                        "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
      WQ_TS(3)
    } else {
      mbar_wait(s2u(rbar), 0);
      WQ_TS(3)
#pragma unroll
      for (int qq = 0; qq < CL - 1; qq++) {
        const float4* rp = (const float4*)(recvb + (qq * GG::NOWN + own) * (GG::WPART / 4));
#pragma unroll
        for (int j4 = 0; j4 < NT / 8; j4++) {
          const float4 u = rp[j4 * 32 + lane];
          acc[4 * j4] += u.x; acc[4 * j4 + 1] += u.y; acc[4 * j4 + 2] += u.z; acc[4 * j4 + 3] += u.w;
        }
      }
      __syncwarp();
      uint32_t* tile = (uint32_t*)(recvb + own * (GG::WPART / 4));   // sender slot 0 of my block, consumed
      store_tile(tile);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(row0), "r"(t0), "r"(s2u(tile)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
      WQ_TS(4)
    }
  }
}
}  // namespace wq

#ifndef WQ_LIST
#define WQ_LIST(X) \
  X(32, 1, 2, 16, 8, 1, 4) X(32, 1, 1, 16, 8, 1, 4) X(32, 1, 3, 20, 8, 1, 4) X(32, 1, 11, 2, 3, 2, 1) X(32, 1, 11, 2, 4, 2, 1) X(32, 1, 6, 2, 4, 2, 1) \
  X(16, 1, 11, 2, 4, 2, 1) X(16, 1, 6, 2, 4, 2, 1) X(16, 1, 3, 2, 4, 2, 1) X(32, 1, 2, 2, 4, 2, 1) X(16, 1, 2, 2, 4, 2, 1)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wq_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp) {
  const int64_t abl = abl_dp & 0xFFFF, KQ = (abl_dp >> 20) & 15 ? (abl_dp >> 20) & 15 : 1;
  const int64_t DP = ((abl_dp >> 16) & 15 ? (abl_dp >> 16) & 15 : 2) + 20 * ((abl_dp >> 25) & 1) + 40 * ((abl_dp >> 26) & 1) + 80 * ((abl_dp >> 27) & 1);   // DPX (+20 WC, +40 MC, +80 AL)
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  wq::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB;
  p.ngrp = N / (64 * (int)NWG);
  p.base4 = (uint32_t)base * 0x01010101u;
  p.so = (int)((abl_dp >> 24) & 1);
  p.xpf = (int)((abl_dp >> 28) & 1);
  p.out = (__nv_bfloat16*)out.data_ptr();
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)NT};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wq: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {16, (cuuint32_t)NT};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wq_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wq: out tensor map failed ", (int)r);
  }
  if ((DP % 20) >= 10) {
    const int ub = (int)((DP % 20) / 10) + 1;
    for (int r = 0; r < CL; r++) TORCH_CHECK((((r + 1) * KB) / CL - (r * KB) / CL) % (ub * KQ) == 0, "wq: KBc % (UB KQ) != 0");
  }
  const int TT = (m + (int)NT - 1) / (int)NT;
  const int G = p.ngrp * (int)CL * TT;
  auto st = at::cuda::getCurrentCUDAStream();
#define WQLA(nt, nwg, cl, ws, xs, ab, dp, kq)                                                                       \
  if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && abl == ab && DP == dp && KQ == kq) {              \
    using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, dp >= 80>;                                            \
    auto kf = wq::kern<nt, nwg, cl, ws, xs, ab, dp, kq>;                                                              \
    static bool init = false;                                                                                         \
    if (!init) {                                                                                                      \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                \
      if (cl * ((dp % 80) >= 40 ? 2 : 1) > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
      init = true;                                                                                                    \
    }                                                                                                                 \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4>::prod); cfg.dynamicSmemBytes = GG::SMEM; cfg.stream = st;     \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl * ((dp % 80) >= 40 ? 2 : 1);         \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = cl * ((dp % 80) >= 40 ? 2 : 1) > 1 ? 1 : 0;                                        \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wq launch failed: ", cudaGetErrorString(e));                                       \
    return;                                                                                                           \
  }
#define WQL(nt, nwg, cl, ws, xs, dp, kq) WQLA(nt, nwg, cl, ws, xs, 0, dp, kq)
  WQ_LIST(WQL)
#ifdef WQ_ABL
#ifdef WQ_ABL_LIST
  WQ_ABL_LIST(WQLA)
#else
  WQLA(128, 2, 2, 9, 5, 1, 2, 1) WQLA(128, 2, 2, 9, 5, 2, 2, 1) WQLA(128, 2, 2, 9, 5, 4, 2, 1) WQLA(128, 2, 2, 9, 5, 8, 2, 1)
  WQLA(128, 2, 2, 9, 5, 3, 2, 1) WQLA(128, 2, 2, 9, 5, 10, 2, 1) WQLA(128, 2, 2, 9, 5, 15, 2, 1) WQLA(128, 2, 2, 9, 5, 5, 2, 1)
  WQLA(128, 2, 2, 9, 5, 14, 2, 1) WQLA(128, 1, 1, 16, 6, 14, 2, 1) WQLA(128, 1, 1, 16, 6, 10, 2, 1) WQLA(128, 1, 1, 16, 6, 0, 2, 1)
  WQLA(128, 2, 2, 9, 5, 54, 2, 1) WQLA(128, 2, 2, 9, 5, 22, 2, 1) WQLA(128, 2, 2, 9, 5, 46, 2, 1) WQLA(128, 2, 2, 9, 5, 48, 2, 1)
  WQLA(128, 2, 2, 9, 5, 54, 4, 1) WQLA(128, 2, 2, 9, 5, 10, 4, 1) WQLA(128, 2, 2, 9, 5, 182, 2, 1) WQLA(128, 2, 2, 9, 5, 310, 2, 1)
  WQLA(128, 2, 2, 9, 5, 438, 2, 1) WQLA(128, 2, 1, 8, 6, 438, 2, 1)
  WQLA(32, 1, 2, 16, 8, 256, 2, 1) WQLA(32, 1, 2, 16, 8, 10, 2, 1) WQLA(32, 1, 2, 16, 8, 5, 2, 1)
  WQLA(32, 1, 2, 16, 8, 256, 2, 2) WQLA(32, 1, 2, 16, 8, 10, 2, 2) WQLA(32, 1, 2, 16, 8, 5, 2, 2)
  WQLA(128, 2, 2, 9, 5, 5, 2, 1) WQLA(128, 2, 2, 9, 5, 256, 2, 1) WQLA(128, 2, 2, 9, 5, 266, 2, 1)
  WQLA(128, 2, 1, 8, 6, 256, 2, 1) WQLA(32, 1, 2, 16, 8, 256, 2, 1) WQLA(32, 1, 1, 16, 8, 256, 2, 1)
#endif
#endif
  TORCH_CHECK(false, "wq: no instantiation NT=", NT, " NWG=", NWG, " CL=", CL, " WS=", WS, " XS=", XS);
}

// how many clusters of this configuration can be resident at once (0 = config not instantiated)
int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS) {
  const int64_t DP = 2, KQ = 1;
#define WQM(nt, nwg, cl, ws, xs, dp, kq)                                                                            \
  if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && dp == 2 && kq == 1) {                            \
    using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, dp >= 80>;                                            \
    auto kf = wq::kern<nt, nwg, cl, ws, xs, 0, dp, kq>;                                                               \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                  \
    if (cl > 1) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                          \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(cl * 64); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4>::prod); cfg.dynamicSmemBytes = GG::SMEM;               \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1;          \
    at[0].val.clusterDim.z = 1;                                                                                       \
    cfg.attrs = at; cfg.numAttrs = 1;                                                                                 \
    int n = 0;                                                                                                        \
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)kf, &cfg);                                              \
    return e == cudaSuccess ? n : -(int)e;                                                                            \
  }
  WQ_LIST(WQM)
  return 0;
}

// Uncompressed swap-AB GEMM for small m on a short K (the o projection: N = 8192, K = 1024): out [m, N] = x W^T with
// A = a 64-row tile of W and B = an NT-token tile of x, both from shared memory (wgmma m64nNTk16). Every CTA owns 64
// weight rows over the whole K; all KB stages are issued at t = 0 (one TMA pair per k-block, own mbarrier each), so
// the loads queue at once and the wgmma chain follows them. Epilogue: fp32 -> bf16 tile [NT][64] in shared memory,
// one TMA store (tokens >= m clipped by the tensor map). CTA = one consumer warpgroup + one producer warp.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace ol {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_2d_ef(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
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

// generated by src/gen_wgss.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A and B from smem descriptors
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
template <> DEV void wgmma_ss<72>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<80>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<112>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %58, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<136>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %70, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<144>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<152>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %78, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<160>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %82, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<176>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %90, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}


template <int NT, int KB>
struct Geo {
  static constexpr int WT = 64 * 128;                  // W tile: 64 rows x 64 k, 128B swizzle
  static constexpr int XT = NT * 128;                  // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int OUT = NT * 64 * 2;              // bf16 output tile [NT][64]
  static constexpr int SMEM = 1024 + KB * STAGE + OUT + KB * 8 + 16;
  static_assert(NT % 16 == 0 && NT <= 64, "NT");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int NT, int KB>
__global__ void __launch_bounds__(160, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<NT, KB>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem), otile = sb + KB * GG::STAGE;
  uint64_t* full = (uint64_t*)(smem + KB * GG::STAGE + GG::OUT);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.x * 64;
  if (tid == 128) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int s = 0; s < KB; s++) mbar_init(s2u(&full[s]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int s = 0; s < KB; s++) {   // every k-block at t = 0
      const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE;
      mbar_expect_tx(bar, GG::STAGE);
      tma_2d_ef(dst, &wmap, s * 64, r0, bar, pol);
      tma_2d(dst + GG::WT, &xmap, s * 64, 0, bar);
    }
  }
  __syncthreads();
  if (warp == 4) return;
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < KB; s++) {
    mbar_wait(s2u(&full[s]), 0);
    const uint32_t wa = sb + s * GG::STAGE, xa = wa + GG::WT;
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma_ss<NT>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), (s | k) != 0);
    wg_commit();
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  // acc[4 j + c]: row 16 w + l / 4 + 8 (c >> 1) of the tile, token 8 j + 2 (l % 4) + (c & 1)
  __nv_bfloat16* ot = (__nv_bfloat16*)(smem + KB * GG::STAGE);
  const int rr = 16 * warp + (lane >> 2);
#pragma unroll
  for (int j = 0; j < NT / 8; j++) {
    const int t = 8 * j + 2 * (lane & 3);
    ot[t * 64 + rr] = __float2bfloat16_rn(acc[4 * j]);
    ot[(t + 1) * 64 + rr] = __float2bfloat16_rn(acc[4 * j + 1]);
    ot[t * 64 + rr + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
    ot[(t + 1) * 64 + rr + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (tid == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"((uint64_t)&omap), "r"(r0), "r"(0), "r"(otile) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}
}  // namespace ol

static PFN_cuTensorMapEncodeTiled_v12000 ol_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap ol_map(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool swz) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = ol_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// w: BF16 [N, K] (uncompressed, row-major); x: BF16 [m, K]; out: BF16 [m, N]; NT >= m (one token tile)
void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT) {
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(m <= NT && N % 64 == 0 && K % 64 == 0, "ol: shape");
  CUtensorMap xmap = ol_map(x.data_ptr(), m, K, 64, (int)NT, true);
  CUtensorMap wmap = ol_map(w.data_ptr(), N, K, 64, 64, true);
  CUtensorMap omap = ol_map(out.data_ptr(), m, out.size(1), 64, (int)NT, false);
  auto st = at::cuda::getCurrentCUDAStream();
#define OLL(nt, kb)                                                                                                \
  if (NT == nt && K == kb * 64) {                                                                                   \
    using GG = ol::Geo<nt, kb>;                                                                                     \
    auto kf = ol::kern<nt, kb>;                                                                                     \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<N / 64, 160, GG::SMEM, st>>>(xmap, wmap, omap);                                                            \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "ol launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  OLL(32, 16) OLL(16, 16)
  TORCH_CHECK(false, "ol: no instantiation NT=", NT, " K=", K);
}

// rrc: the router (FP32 W as BF16 hi + lo, FP32 accumulation) at m <= 32 on 12-bit compressed hi / lo units: rrt's
// grid (16 strips x a cluster of S ranks along K, WK warps per CTA, every warp loads its KU k-blocks of hi and lo once,
// up front), with 1536 B units (low-byte planes + d9 code plane, 25% fewer bytes than BF16 units) decoded in registers
// (separate exponent bases for hi and lo) and the rare escapes patched from 4-byte per-warp records. The cluster sum
// goes to P owner ranks (rank o owns outputs [o OWN, (o + 1) OWN)).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef RRC_ESR
#define RRC_ESR 16      // escape-record slots per warp
#endif

namespace rrc {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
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

// w: [16 S][WK][NU][1536] (unit 2 j = hi, 2 j + 1 = lo of the warp's k-block j); esc: [16 S WK][RRC_ESR] records
// (n | lane << 8 | elem << 13 | true high byte << 18, sorted by n; 0xFFFFFFFF = none)
template <int MT, int S, int WK, int P>
__global__ void __launch_bounds__(WK * 32) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                float* __restrict__ out, const uint32_t* __restrict__ esc, int m, int N,
                                                int K, uint32_t b4h, uint32_t b4l) {
  constexpr int KU = 128 / S / WK;
  constexpr int NU = 2 * KU;
  constexpr int NI = MT * 32;          // float4 outputs of a strip
  constexpr int OWN = NI / P;          // float4 outputs per owner rank
  static_assert(NI % P == 0 && P <= S && KU >= 1, "rrc shape");
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  uint32_t er = 0xFFFFFFFFu;
#ifdef RRC_EMB
  // records embedded right after the warp's units (same DRAM rows as the units, not a separate array)
  constexpr int WBLK = NU * 1536 + RRC_ESR * 4;
  if (lane < RRC_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er)
      : "l"((const uint32_t*)(w + (size_t)(blockIdx.x * WK + warp) * WBLK + NU * 1536) + lane));
#elif !defined(RRC_NOESC)
  if (lane < RRC_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(esc + ((size_t)blockIdx.x * WK + warp) * RRC_ESR + lane));
  order_point(m);   // the record load goes out before the unit burst
#endif
#ifdef RRC_EMB
  const uint8_t* wl = w + (size_t)(blockIdx.x * WK + warp) * (NU * 1536 + RRC_ESR * 4) + lane * 16;
#else
  const uint8_t* wl = w + ((size_t)(blockIdx.x * WK + warp) * NU) * 1536 + lane * 16;
#endif
  uint4 wv[NU][3];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + n * 1536;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  order_point(m);
  if (S > 1) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er, 0);
  int eidx = 0;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t b4 = (n & 1) ? b4l : b4h;
    const uint32_t lg[4] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w};
    const uint32_t lg8[4] = {wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w};
    const uint32_t cw[4] = {wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w};
    uint32_t a[16];
#ifdef RRC_NODEC
#pragma unroll
    for (int st = 0; st < 4; st++) { a[4 * st] = lg[st]; a[4 * st + 1] = lg8[st]; a[4 * st + 2] = cw[st]; a[4 * st + 3] = lg[st] ^ cw[st] ^ b4; }
#else
#pragma unroll
    for (int st = 0; st < 4; st++) {
      const uint32_t hg = (cw[st] & 0x87878787u) + b4;
      const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + b4;
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
#endif
#if defined(RRC_NOLOOP) || defined(RRC_POST) || defined(RRC_POST2)
    if (n == NU - 1) asm volatile("" :: "r"(rnext));
    while (false) {
#else
    while ((rnext & 0xFFu) == (uint32_t)n) {     // escapes of unit n: the unit holds the true low byte
#endif
      const uint32_t r0 = rnext, hbv = (r0 >> 18) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[q2] & 0xFFFF00FFu) | (hbv << 8));
      }
      eidx++;
      rnext = eidx < RRC_ESR ? __shfl_sync(0xffffffffu, er, eidx & 31) : 0xFFFFFFFFu;
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[n & 1][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
#ifdef RRC_POST
  // escapes after the main loop, so no MMA waits for the records (a small per-warp load that lands behind the whole
  // grid's one-shot weight burst): per record, one-element A fragments add +true and -decoded for that weight with
  // two MMAs on the x fragments already in registers (both exact bf16 values, exact fp32 products)
#pragma unroll 1
  for (int ei = 0; ei < RRC_ESR; ei++) {
    const uint32_t rec = __shfl_sync(0xffffffffu, er, ei);
    if (rec == 0xFFFFFFFFu) break;
    const int n = rec & 0xFF, L = (rec >> 8) & 31, el = (rec >> 13) & 31;
    const uint32_t hbv = (rec >> 18) & 0xFFu;
    const int q = el >> 1, st = q >> 2, jj = q & 3, hh = el & 1;
    uint32_t tw = 0, ww = 0;
    if (lane == L) {
      uint4 p0 = wv[0][0], p1 = wv[0][1], p2 = wv[0][2];
#pragma unroll
      for (int u = 1; u < NU; u++) if (n == u) { p0 = wv[u][0]; p1 = wv[u][1]; p2 = wv[u][2]; }
      const uint32_t b4 = (n & 1) ? b4l : b4h;
      uint32_t lgw = p0.x, lg8w = p1.x, cww = p2.x;
      if (st == 1) { lgw = p0.y; lg8w = p1.y; cww = p2.y; }
      if (st == 2) { lgw = p0.z; lg8w = p1.z; cww = p2.z; }
      if (st == 3) { lgw = p0.w; lg8w = p1.w; cww = p2.w; }
      const uint32_t hg = (cww & 0x87878787u) + b4;
      const uint32_t hg8 = (__funnelshift_r(cww, cww, 4) & 0x87878787u) + b4;
      uint32_t reg = prmt(lgw, hg, 0x5140);
      if (jj == 1) reg = prmt(lg8w, hg8, 0x5140);
      if (jj == 2) reg = prmt(lgw, hg, 0x7362);
      if (jj == 3) reg = prmt(lg8w, hg8, 0x7362);
      ww = hh ? (reg >> 16) : (reg & 0xFFFFu);
      tw = (ww & 0x00FFu) | (hbv << 8);
    }
    const uint32_t tv = hh ? (tw << 16) : tw, nv = hh ? ((ww ^ 0x8000u) << 16) : (ww ^ 0x8000u);
    uint32_t at[4] = {0u, 0u, 0u, 0u}, aw[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int j = 0; j < 4; j++) if (lane == L && j == jj) { at[j] = tv; aw[j] = nv; }
#pragma unroll
    for (int i = 0; i < MT; i++) {
      uint4 x0 = xv[0][i][0], x1 = xv[0][i][1];
#pragma unroll
      for (int u = 1; u < KU; u++) if ((n >> 1) == u) { x0 = xv[u][i][0]; x1 = xv[u][i][1]; }
      uint32_t b0 = x0.x, b1 = x0.y;
      if (st == 1) { b0 = x0.z; b1 = x0.w; }
      if (st == 2) { b0 = x1.x; b1 = x1.y; }
      if (st == 3) { b0 = x1.z; b1 = x1.w; }
      mma16816(acc[0][i], at, b0, b1);
      mma16816(acc[0][i], aw, b0, b1);
    }
  }
#endif
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++)
    r4[(warp * MT + i) * 32 + lane] = make_float4(acc[0][i][0] + acc[1][i][0], acc[0][i][1] + acc[1][i][1],
                                                  acc[0][i][2] + acc[1][i][2], acc[0][i][3] + acc[1][i][3]);
#ifdef RRC_POST2
  // escapes after the main loop, into this warp's partials in shared memory: lane L (owner of the escaped weight in
  // the A fragment) broadcasts delta = true - decoded (exact in FP32), and the 8 lanes holding that k column of x in
  // their B fragments (lanes g * 4 + cc_L) add delta * x[token][k] at (row, token) of the C fragment layout
  __syncwarp();
#pragma unroll 1
  for (int ei = 0; ei < RRC_ESR; ei++) {
    const uint32_t rec = __shfl_sync(0xffffffffu, er, ei);
    if (rec == 0xFFFFFFFFu) break;
    const int n = rec & 0xFF, L = (rec >> 8) & 31, el = (rec >> 13) & 31;
    const int q = el >> 1, st = q >> 2, jj = q & 3, hh = el & 1;
    float dl = 0.f;
    if (lane == L) {
      uint4 p0 = wv[0][0], p1 = wv[0][1], p2 = wv[0][2];
#pragma unroll
      for (int u = 1; u < NU; u++) if (n == u) { p0 = wv[u][0]; p1 = wv[u][1]; p2 = wv[u][2]; }
      const uint32_t b4 = (n & 1) ? b4l : b4h;
      uint32_t lgw = p0.x, lg8w = p1.x, cww = p2.x;
      if (st == 1) { lgw = p0.y; lg8w = p1.y; cww = p2.y; }
      if (st == 2) { lgw = p0.z; lg8w = p1.z; cww = p2.z; }
      if (st == 3) { lgw = p0.w; lg8w = p1.w; cww = p2.w; }
      const uint32_t hg = (cww & 0x87878787u) + b4;
      const uint32_t hg8 = (__funnelshift_r(cww, cww, 4) & 0x87878787u) + b4;
      uint32_t reg = prmt(lgw, hg, 0x5140);
      if (jj == 1) reg = prmt(lg8w, hg8, 0x5140);
      if (jj == 2) reg = prmt(lgw, hg, 0x7362);
      if (jj == 3) reg = prmt(lg8w, hg8, 0x7362);
      const uint32_t ww = hh ? (reg >> 16) : (reg & 0xFFFFu);
      const uint32_t tw = (ww & 0x00FFu) | (((rec >> 18) & 0xFFu) << 8);
      dl = __uint_as_float(tw << 16) - __uint_as_float(ww << 16);
    }
    dl = __shfl_sync(0xffffffffu, dl, L);
    if ((lane & 3) == (L & 3)) {
      const int gs = lane >> 2, wsel = 2 * st + (jj >> 1);
      float* rb = (float*)red;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        uint4 x0 = xv[0][i][0], x1 = xv[0][i][1];
#pragma unroll
        for (int u = 1; u < KU; u++) if ((n >> 1) == u) { x0 = xv[u][i][0]; x1 = xv[u][i][1]; }
        uint32_t xw = x0.x;
        if (wsel == 1) xw = x0.y;
        if (wsel == 2) xw = x0.z;
        if (wsel == 3) xw = x0.w;
        if (wsel == 4) xw = x1.x;
        if (wsel == 5) xw = x1.y;
        if (wsel == 6) xw = x1.z;
        if (wsel == 7) xw = x1.w;
        const float xval = __uint_as_float(hh ? (xw & 0xFFFF0000u) : (xw << 16));
        atomicAdd(rb + ((warp * MT + i) * 32 + (L >> 2) * 4 + (gs >> 1)) * 4 + (jj & 1) * 2 + (gs & 1), dl * xval);
      }
    }
  }
#endif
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
}  // namespace rrc

// w: [16 CS][WK][2 KU][1536] compressed hi / lo units; esc: [16 CS WK][RRC_ESR] int32; out FP32 [m][256]
void rrc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base_hi, int64_t base_lo,
             int64_t MT, int64_t CS, int64_t WK, int64_t P) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4h = (uint32_t)base_hi * 0x01010101u, b4l = (uint32_t)base_lo * 0x01010101u;
#define RRCL(mt, cs, wk, pp)                                                                                         \
  if (MT == mt && CS == cs && WK == wk && P == pp) {                                                                 \
    auto kf = rrc::kern<mt, cs, wk, pp>;                                                                             \
    const int smem = (wk * mt * 32 + (cs - 1) * (mt * 32 / pp)) * 16;                                                \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = cs > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, K, b4h, b4l);                                 \
    TORCH_CHECK(e == cudaSuccess, "rrc launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  RRCL(1, 16, 8, 4) RRCL(1, 16, 8, 1) RRCL(1, 16, 8, 8) RRCL(2, 16, 8, 4) RRCL(2, 16, 8, 1) RRCL(4, 16, 4, 4)
  RRCL(1, 16, 4, 4) RRCL(2, 16, 4, 4) RRCL(4, 16, 8, 4) RRCL(1, 8, 8, 4) RRCL(2, 8, 8, 4)
  TORCH_CHECK(false, "rrc: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P);
}

// r8: skinny GEMV (m <= 8) on 8-row strips, so that small layers get one CTA per strip over the whole K with no
// cross-CTA reduction (the unpooler slice: 1024 rows = 128 strips, every CTA a whole row range).
// mma.sync m16n8k16 with the operands swapped: A = x (rows = tokens 0..7, rows 8..15 zero), B = W^T (n = the strip's
// 8 rows). Units are the 12-bit units of the other kernels (1536 B: low bytes plane 0 / plane 1, code plane 2) with
// the two "row halves" g / g + 8 replaced by two consecutive k-blocks of the same row, so the decoder is unchanged:
// lane (g, c) holds W[row g][kb * 64 + 16 c .. 16 c + 15] of k-block kb = 2 u (planes 0 + low code nibbles) and
// kb = 2 u + 1 (plane 1 + high nibbles). The k order inside a k-block is permuted (A and B alike) so that lane c's
// x data is x[token g][kb * 64 + 16 c .. + 15]: k16 step s uses positions 4 s .. 4 s + 3 of that run.
// CTA = NW warps on one strip; warp w handles units [w KU, (w + 1) KU), all loaded at t = 0. Escapes: the true high
// byte replaces the decoded one (per-warp records, seq = local unit index). The NW partial sums meet in shared memory.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif
#ifndef R8_ESR
#define R8_ESR 16       // escape-record slots per warp
#endif

namespace r8 {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
// d += A (x: a0 = rows 0..7, a2 = rows 0..7 at k + 8; rows 8..15 zero) * B (w: b0, b1)
DEV void mma(float* d, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}

// w: units [S8][KB / 2][1536]; x: bf16 [m][K]; out: bf16 [m][N]; esc: [S8 * NW][R8_ESR] word0 records
template <int NW, int KU, int OB>
__global__ void __launch_bounds__(NW * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                   __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                   int m, int N, int K, uint32_t base4) {
  __shared__ __align__(16) float2 red[NW][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int strip = blockIdx.x;
  const int KH = K / 128;                                     // units (k-block pairs) per strip
  const uint8_t* wl = w + ((size_t)strip * KH + warp * KU) * 1536 + lane * 16;
  // escape records first (one word per lane), then every unit and its x at t = 0
  uint32_t er = 0xFFFFFFFFu;
  if (lane < R8_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(esc + ((size_t)strip * NW + warp) * R8_ESR + lane));
  uint4 wv[KU][3];
#pragma unroll
  for (int u = 0; u < KU; u++) {
    const uint8_t* p = wl + (size_t)u * 1536;
    wv[u][0] = ldw(p); wv[u][1] = ldw(p + 512); wv[u][2] = ldw(p + 1024);
  }
  uint4 xv[KU][4];
  const bool xt = g < m;
  const __nv_bfloat16* xl = x + (size_t)(xt ? g : 0) * K + (size_t)warp * KU * 128 + c * 16;
#pragma unroll
  for (int u = 0; u < KU; u++) {
    if (xt) {
      const __nv_bfloat16* q = xl + u * 128;
      xv[u][0] = ldx(q); xv[u][1] = ldx(q + 8); xv[u][2] = ldx(q + 64); xv[u][3] = ldx(q + 72);
    } else {
      xv[u][0] = xv[u][1] = xv[u][2] = xv[u][3] = make_uint4(0, 0, 0, 0);
    }
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t rnext = __shfl_sync(0xffffffffu, er, 0);
  int eidx = 0;
#pragma unroll
  for (int u = 0; u < KU; u++) {
    const uint32_t lg[4] = {wv[u][0].x, wv[u][0].y, wv[u][0].z, wv[u][0].w};
    const uint32_t lg8[4] = {wv[u][1].x, wv[u][1].y, wv[u][1].z, wv[u][1].w};
    const uint32_t cw[4] = {wv[u][2].x, wv[u][2].y, wv[u][2].z, wv[u][2].w};
    uint32_t b[16];   // b[4 s + 0/2]: k-block 2u step s (b0, b1); b[4 s + 1/3]: k-block 2u + 1 step s
#pragma unroll
    for (int s = 0; s < 4; s++) {
      HG2(cw[s], base4, hg, hg8)
      b[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      b[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      b[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      b[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)u) {    // this unit's escapes: lane L, element e (register e >> 1, half e & 1)
      const int L = (rnext >> 8) & 31, e = (rnext >> 13) & 31;
      const uint32_t hbv = (rnext >> 18) & 0xFFu;
      if (lane == L) {
#pragma unroll
        for (int q = 0; q < 16; q++)
          if (q == (e >> 1)) b[q] = (e & 1) ? ((b[q] & 0x00FFFFFFu) | (hbv << 24)) : ((b[q] & 0xFFFF00FFu) | (hbv << 8));
      }
      eidx++;
      rnext = eidx < R8_ESR ? __shfl_sync(0xffffffffu, er, eidx & 31) : 0xFFFFFFFFu;
    }
    // x: xv[u][0..1] = x[g][kb0 64 + 16 c .. + 15], xv[u][2..3] = k-block kb0 + 1; step s: positions 4 s .. 4 s + 3
    const uint32_t xa[8] = {xv[u][0].x, xv[u][0].y, xv[u][0].z, xv[u][0].w, xv[u][1].x, xv[u][1].y, xv[u][1].z, xv[u][1].w};
    const uint32_t xb[8] = {xv[u][2].x, xv[u][2].y, xv[u][2].z, xv[u][2].w, xv[u][3].x, xv[u][3].y, xv[u][3].z, xv[u][3].w};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      mma(acc, xa[2 * s], xa[2 * s + 1], b[4 * s + 0], b[4 * s + 2]);
      mma(acc, xb[2 * s], xb[2 * s + 1], b[4 * s + 1], b[4 * s + 3]);
    }
  }
  // acc[0] = D[token g][row 2 c], acc[1] = D[g][2 c + 1] (acc[2..3]: tokens 8..15, zero)
  red[warp][lane] = make_float2(acc[0], acc[1]);
  __syncthreads();
  if (warp == 0) {
    float2 v = red[0][lane];
#pragma unroll
    for (int q = 1; q < NW; q++) { const float2 t = red[q][lane]; v.x += t.x; v.y += t.y; }
    if (g < m) {
      const __nv_bfloat162 o = __floats2bfloat162_rn(v.x, v.y);
      *(__nv_bfloat162*)(out + (size_t)g * N + strip * 8 + 2 * c) = o;
    }
  }
}
}  // namespace r8

#ifndef R8_LIST
#define R8_LIST(X) X(8, 4, 1) X(16, 2, 1) X(32, 1, 1) X(8, 4, 2)
#endif

void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m <= 8 && N % 8 == 0 && K % 128 == 0, "r8: shape");
  const int KH = K / 128;
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
#define R8X(nw, ku, ob)                                                                                              \
  if (NW == nw && KH == nw * ku && OB == ob) {                                                                       \
    r8::kern<nw, ku, ob><<<N / 8, nw * 32, 0, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), \
        (__nv_bfloat16*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, K, b4);                               \
    return;                                                                                                          \
  }
  R8_LIST(R8X)
  TORCH_CHECK(false, "r8: no instantiation NW=", NW, " K=", K, " OB=", OB);
}

"""

CPP_SRC = """
void sk15_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);
void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router, int64_t NWa);
void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg);
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S,
            int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa,
            int64_t direct);
void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws,
              int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router);
void rt2_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor tick, torch::Tensor ready,
             int64_t base, int64_t baseb, int64_t MT, int64_t RG, int64_t S);
void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);
void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);
void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB);
void rrc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base_hi, int64_t base_lo, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,
             int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void cg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t CL, int64_t XS, int64_t R, torch::Tensor dbg);
void ok_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t NW, int64_t R);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);
void rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t baseb, int64_t MT, int64_t CS, int64_t WK);
void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ext = load_inline("muse_proj_v56", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "wg_run", "sk18_run", "rt2_run", "dg_run", "rtw_run", "cg_run", "ok_run", "lts_run", "rd_run", "rr_run", "rrb_run", "rrt_run", "wq_run", "wq_maxclusters", "ol_run", "rrc_run", "r8_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE", "-DRD_MORE", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_KUC", "-DRD_SMALLM", "-DRD_ESR=16", "-DRRC_POST"],
                           extra_ldflags=["-lcublasLt", "-lcuda"], verbose=False)
    return _ext


# ----------------------------------------------------------------------------------------------
# Compression


def _d9(units):
    """d9 code layout (all kernels build with -DD9_LAYOUT): in code byte j of a 32-bit word, offset(row g) bits 0-2,
    sign(row g + 8 of byte j - 1) bit 3, offset(row g + 8) bits 4-6, sign(row g) bit 7 (see HG2 in the kernels)."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


# host side of src/r8.cu: 8-row-strip units (two k-blocks per unit) and per-warp escape records


def compress_r8(w, d9):
    """w [N, K] bf16 -> units uint8 [N/8, K/128, 1536] (r8 layout), base, escapes (rows, cols, high byte)."""
    N, K = w.shape
    S8, KH = N // 8, K // 128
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
    lb6 = lb.view(S8, 8, KH, 2, 4, 16)          # [strip, g, unit, half (k-block of the pair), c, 16 k]
    c6 = code.view(S8, 8, KH, 2, 4, 16)
    p0 = lb6[:, :, :, 0].permute(0, 2, 1, 3, 4)  # [strip, unit, g, c, 16]
    p1 = lb6[:, :, :, 1].permute(0, 2, 1, 3, 4)
    p2 = (c6[:, :, :, 0] | (c6[:, :, :, 1] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S8, KH, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    return dict(units=d9(units), base=base, rows=rows, cols=cols, hb=ehb, S8=S8, KH=KH)


def plan_r8(S8, KH, NW, rows, cols, hb, ESR=16):
    """Escape records [S8 * NW, ESR] int32: n | lane << 8 | elem << 13 | hb << 18 sorted by n (n = unit of the warp)."""
    KU = KH // NW
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    strip, g = rows // 8, rows % 8
    kb = cols // 64
    unit, h = kb // 2, kb % 2
    kk = cols % 64
    c, i = kk // 16, kk % 16
    s, j = i // 4, i % 4
    q = 4 * s + h + 2 * (j >= 2).long()
    e = 2 * q + (j % 2)
    lane = g * 4 + c
    warp, n = unit // KU, unit % KU
    rec = n | (lane << 8) | (e << 13) | (hb << 18)
    gid = strip * NW + warp
    order = torch.argsort(gid * 4096 + n)
    rec, gid = rec[order], gid[order]
    G = S8 * NW
    counts = torch.bincount(gid, minlength=G)
    assert int(counts.max()) <= ESR, f"r8: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G, ESR), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S, KB, 1536] (perm layout), base, escapes (rows, cols, high byte, low byte)."""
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
    dec = decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)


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
    """(row, col) -> (lane, element 0..31 of the lane's 16 decoded registers) for the perm layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e


def _records(cta, w, n, rows, cols, hb, lb, G, NW=16, lane_elem=None):
    """Pack escape records per (CTA, warp) sorted by unit sequence n: [G * NW, 32, 4] int32 (word0, word1, 0, 0)."""
    lane, elem = (lane_elem or perm_lane_elem)(rows, cols)
    assert (n.numel() == 0) or int(n.max()) < 255
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    gid = cta * NW + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid, lbs = rec[order], gid[order], lb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert counts.numel() == G * NW and int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * NW, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_sk15(S, KB, G, rows, cols, hb, lb):
    """sk15: CTA c owns strips [c*spc, (c+1)*spc); warp w handles units w, w+16, ... of the CTA range."""
    spc = S // G
    u = (rows // 16) * KB + cols // 64
    cta = u // (spc * KB)
    i = u - cta * spc * KB
    return _records(cta, i % 16, i // 16, rows, cols, hb, lb, G)


def plan_sk16(S, KB, SPC, rows, cols, hb, lb, NW=16):
    """sk16: CTA c owns strips [c*SPC, (c+1)*SPC); warp w owns k-blocks w + NW j; unit n = j * SPC + s."""
    strip, kb = rows // 16, cols // 64
    return _records(strip // SPC, kb % NW, (kb // NW) * SPC + strip % SPC, rows, cols, hb, lb, S // SPC, NW)


def plan_mk(S, KB, SPC, CL, rows, cols, hb, lb, part=None, natural=False):
    """mk: CTA (group, K part); warp (kq, s); router units come as hi/lo pairs of x k-blocks."""
    KBc, KSTEP = KB // CL, 16 // SPC
    strip = rows // 16
    grp, s = strip // SPC, strip % SPC
    if part is None:
        kb = cols // 64
        kp = ((kb + 1) * CL - 1) // KB                 # rank r covers k-blocks [r KB / CL, (r + 1) KB / CL)
        kbl = kb - (kp * KB) // CL
        w, n = (kbl % KSTEP) * SPC + s, kbl // KSTEP
    else:
        kbp = (cols // 64) * 2 + part
        kp, kbl = kbp // KBc, kbp % KBc
        kxl, h = kbl // 2, kbl % 2
        w, n = (kxl % KSTEP) * SPC + s, (kxl // KSTEP) * 2 + h
    return _records(grp * CL + kp, w, n, rows, cols, hb, lb, S // SPC * CL, lane_elem=nat_lane_elem if natural else None)


def records_linked(cta, w, n, rows, cols, hb, G, NW, lane_elem):
    """Linked escape records per (CTA, warp): [G * NW, 128] int32. Words 0..31: the warp's records sorted by unit sequence
    n, n | lane << 8 | elem << 13 | hb << 18 | next << 26 (next = index of the same lane's next record, 63 = none);
    words 32..39: byte table of each lane's first record (255 = none)."""
    lane, elem = lane_elem(rows, cols)
    lane, elem, n, hb = lane.long(), elem.long(), n.long(), hb.long()
    gid = (cta * NW + w).long()
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 255
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    ns = torch.full_like(pos, 63)
    ns[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = ns
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.zeros((G * NW, 128), dtype=torch.int64)
    tab[:, :32] = 0xFFFFFFFF
    tab[gid, pos] = rec
    firstpos = torch.full((G * NW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NW, 8, 4)
    tab[:, 32:40] = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_mk_linked(S, KB, SPC, CL, rows, cols, hb):
    """mk unit order (as plan_mk) with linked escape records."""
    KSTEP = 16 // SPC
    strip = rows // 16
    grp, s_ = strip // SPC, strip % SPC
    kb = cols // 64
    kp = ((kb + 1) * CL - 1) // KB
    kbl = kb - (kp * KB) // CL
    w, n = (kbl % KSTEP) * SPC + s_, kbl // KSTEP
    return records_linked(grp * CL + kp, w, n, rows, cols, hb, S // SPC * CL, 16, perm_lane_elem)


def plan_cg(S, KB, CL, rows, cols, hb, lb):
    """cg: CTA (group of 4 strips, K rank); warp = phase * 4 + strip, phase = local k-block % 2; natural layout."""
    strip = rows // 16
    grp, s = strip // 4, strip % 4
    kb = cols // 64
    kp = ((kb + 1) * CL - 1) // KB
    kbl = kb - (kp * KB) // CL
    q, n = kbl % 2, kbl // 2
    return _records(grp * CL + kp, q * 4 + s, n, rows, cols, hb, lb, S // 4 * CL, NW=8, lane_elem=nat_lane_elem)


def plan_ok(S, KB, NW, rows, cols, hb, lb):
    """ok: CTA c owns strips [c NW, (c + 1) NW), warp w = strip w of the CTA, unit n = k-block."""
    strip = rows // 16
    return _records(strip // NW, strip % NW, cols // 64, rows, cols, hb, lb, S // NW, NW=NW)


def units_d9(units):
    return units   # global d9: every unit tensor is already in the d9 layout


def _units_d9_off(units):
    """d9 code layout: in code byte j of a 32-bit word, offset(row g) bits 0-2, sign(row g + 8 of byte j - 1) bit 3,
    offset(row g + 8) bits 4-6, sign(row g) bit 7, so hg = (C & 0x87878787) + base4, hg8 = (rot4(C) & ..) + base4."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


def bf16_units(wb):
    """BF16 [N, K] -> [N / 16, K / 64, 2048] uint8: per unit, lane l's 16 A-fragment registers (64 B) in order."""
    N, K = wb.shape
    rr_ = torch.arange(N).repeat_interleave(K)
    cc_ = torch.arange(K).repeat(N)
    ln_, el_ = perm_lane_elem(rr_, cc_)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int16)
    u[rr_ // 16, cc_ // 64, ln_, el_] = wb.contiguous().view(torch.int16).cpu().flatten()
    return u.view(torch.uint8).view(N // 16, K // 64, 2048)


def plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):
    """rd: CTA (strip // WR) * CS + rank (rank: k-blocks [rank KB // CS, ..)); warp wk WR + strip % WR: units
    [wk KBc // WK, ..) of that range."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    return _records((strip // WR) * CS + rank, w * WR + strip % WR, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)


def plan_sk18(S, KB, G, rows, cols, hb, lb, part=None):
    """sk18: CTA c owns whole strips [c q, (c+1) q) after its share of the spill units; warp w takes list index w + 16 n."""
    q = S // G
    SU = (S - q * G) * KB
    sbeg = (torch.arange(G + 1, dtype=torch.int64) * SU) // G
    ns = sbeg[1:] - sbeg[:-1]
    kb = cols // 64 if part is None else (cols // 64) * 2 + part
    strip = rows // 16
    main = strip < G * q
    c_main = strip // max(q, 1)
    us = (strip - G * q) * KB + kb
    c_sp = ((us + 1) * G - 1) // max(SU, 1)
    c = torch.where(main, c_main, c_sp)
    cc = c.clamp(max=G - 1)
    i = torch.where(main, ns[cc] + (strip - c_main * q) * KB + kb, us - sbeg[cc])
    return _records(c, i % 16, i // 16, rows, cols, hb, lb, G)


def plan_rt2(RG, S, rows, cols, hb, lb, part):
    """rt2: CTA (row group, K split); warp (x k-block j0, strip s); unit u = 2 i + part."""
    XKB, XSTEP = 128 // S, 16 // RG
    strip, xk = rows // 16, cols // 64
    rg, s = strip // RG, strip % RG
    ks, jl = xk // XKB, xk % XKB
    j0, i = jl % XSTEP, jl // XSTEP
    return _records(rg * S + ks, j0 * RG + s, 2 * i + part, rows, cols, hb, lb, 16 // RG * S)


# ----------------------------------------------------------------------------------------------
# Natural-layout units for the wgmma kernel (router at m > 32)


_KNAT = None


def _knat(dev):
    """k (0..63) held by lane column c, byte b of a unit in the natural layout: 16(b>>2) + 2c + (b&1) + 8((b>>1)&1)."""
    c = torch.arange(4).view(4, 1)
    b = torch.arange(16).view(1, 16)
    return (16 * (b >> 2) + 2 * c + (b & 1) + 8 * ((b >> 1) & 1)).to(dev)


def compress_nat(w: torch.Tensor):
    """w [N, K] bf16 -> natural-layout units uint8 [S, KB, 1536], base, escapes (rows, cols, high byte)."""
    N, K = w.shape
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
    kn = _knat(w.device)
    lbk = lb.view(S, 16, KB, 64)[:, :, :, kn]          # [S, 16, KB, 4, 16]
    ck = code.view(S, 16, KB, 64)[:, :, :, kn]
    p0 = lbk[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lbk[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (ck[:, 0:8] | (ck[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    # verify: decode (natural) + patch == input
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    def hbf(cd):
        return ((cd >> 3) << 7) | ((cd & 7) + base)
    vg = (hbf(t[:, :, 2] & 15) << 8) | t[:, :, 0]
    vg8 = (hbf(t[:, :, 2] >> 4) << 8) | t[:, :, 1]
    v = torch.stack([vg, vg8], dim=2)                   # [S, KB, 2, 8, 4, 16]
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(S, 16, KB, 4, 16)
    dec = torch.empty((S, 16, KB, 64), dtype=torch.int32, device=w.device)
    dec[:, :, :, kn] = v
    dec = dec.view(N, K)
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "natural compression is not lossless"
    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)


def nat_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's decoded registers) in the natural layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    lane = g * 4 + c
    e = s * 8 + (p + 2 * hi8) * 2 + h
    return lane, e


def wq_stream(un, KB, CL):
    """wg_units [RG, KB, 4 NWG, 1536] -> stream order [KBmax, RG * CL, 4 NWG * 1536]: step j holds k-block
    kb0(rank) + j of every (row group, K rank), so the whole grid reads one contiguous span per step."""
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.reshape(RG, KB, WB)
    KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
    st_ = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
        st_[:kb1 - kb0, kp::CL] = u3[:, kb0:kb1].permute(1, 0, 2)
    return st_.contiguous()


def wg_units(units, NWG):
    """[S, KB, 1536] -> [S / (4 NWG), KB, 4 NWG, 1536] (a warpgroup's strips interleaved per k-block)."""
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()


def plan_wq(S, KB, NWG, CL, rows, cols, hb, KQ=1):
    """Escape records for wq: [RG * CL * 4 NWG warps, 40] int32. Words 0..31: the warp's records sorted by local k-block,
    n | lane << 8 | elem << 13 | hb << 18 | next << 26 (next = index of the same lane's next record, 63 = none);
    words 32..39: byte table, lane l's first record index (255 = none)."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    NCW = 4 * NWG
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    starts = torch.tensor([(k * KB) // CL for k in range(CL + 1)], dtype=torch.int64)
    ks = torch.searchsorted(starts, kb, right=True) - 1
    n = kb - starts[ks]
    lane, elem = nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S // NCW) * CL * KQ
    gid = ((rg * CL + ks) * KQ + n % KQ) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wq: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = nxt_sorted
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    out = torch.cat([tab, fw], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()


def plan_wg(S, KB, NWG, SPL, rows, cols, hb):
    """Escape records for wg: [RG * SPL, 4 NWG warps, 32] int32 word0 (seq = k-block within the K part)."""
    rows, cols, hb = rows.cpu(), cols.cpu(), hb.cpu()
    KBc = KB // SPL
    strip, kb = rows // 16, cols // 64
    rg, w = strip // (4 * NWG), strip % (4 * NWG)
    ks, n = kb // KBc, kb % KBc
    lane, elem = nat_lane_elem(rows, cols)
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    G = (S // (4 * NWG)) * SPL
    gid = (rg * SPL + ks) * (4 * NWG) + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid = rec[order], gid[order]
    counts = torch.bincount(gid, minlength=G * 4 * NWG)
    assert int(counts.max()) <= 32, f"wg: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * 4 * NWG + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * 4 * NWG, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_wg4(S, KB, NWG, SPL, rows, cols, hb):
    """Escape records for wg4 (uneven K split: part ks covers k-blocks [ks*KB//SPL, (ks+1)*KB//SPL)):
    [RG * SPL, 4 NWG warps, 32] int32 word0 records (seq = k-block within the part)."""
    rows, cols, hb = rows.cpu(), cols.cpu(), hb.cpu()
    strip, kb = rows // 16, cols // 64
    rg, w = strip // (4 * NWG), strip % (4 * NWG)
    starts = torch.tensor([(k * KB) // SPL for k in range(SPL + 1)], dtype=torch.int64)
    ks = torch.searchsorted(starts, kb, right=True) - 1
    n = kb - starts[ks]
    lane, elem = nat_lane_elem(rows, cols)
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    G = (S // (4 * NWG)) * SPL
    gid = (rg * SPL + ks) * (4 * NWG) + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid = rec[order], gid[order]
    counts = torch.bincount(gid, minlength=G * 4 * NWG)
    assert int(counts.max()) <= 32, f"wg4: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * 4 * NWG + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * 4 * NWG, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


# ----------------------------------------------------------------------------------------------
# Candidates per (layer, m bucket); prepare() checks and times them on this GPU and keeps the fastest.
#   ("sk15", G, R) | ("sk16", MT, SPC, R, NW) | ("sk18", R) | ("mk", MT, SPC, CL[, R]) | ("mkw", MT, SPC, CL, R) (wgmma, natural
#   units) | ("dg", MT, NC, CL, STG) | ("cublas",)
#   router: ("rt14",) | ("rt2",) | ("sk18", R) | ("mkr", MT, SPC, CL) | ("wgr", S, NT) | ("rtw", MT, NC, KSPL, STG) | ("cublas2",)

LAYER_NAMES = ["qkv_gate", "o", "pooler", "unpooler"]
BUCKETS = (1, 8, 16, 32, 128, 256)
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 101), ("rd", 1, 1, 16, 1, 229), ("sk16", 8, 2, 4, 16), ("rd", 1, 2, 16, 1, 1127), ("rd", 1, 2, 16, 1, 103), ("rd", 1, 2, 16, 1, 1049703)],
    ("qkv_gate", 8): [("rd", 1, 1, 16, 1, 101), ("rd", 1, 1, 16, 1, 229), ("rd", 1, 1, 4, 4, 37), ("rd", 1, 2, 16, 1, 1127), ("rd", 1, 2, 16, 1, 103), ("rd", 1, 2, 16, 1, 1049703), ("wq", 16, 1, 11, 2, 4, 2, 1, 1)],
    ("qkv_gate", 16): [("mke", 16, 4, 3, 4), ("rd", 2, 1, 4, 4, 50275), ("rd", 2, 1, 4, 4, 50211), ("rd", 2, 1, 8, 2, 25635), ("rd", 2, 2, 4, 4, 50275), ("rd", 2, 2, 4, 4, 1123), ("rd", 2, 1, 4, 4, 1098851), ("rd", 2, 2, 4, 4, 1098851), ("wq", 16, 1, 11, 2, 4, 2, 1, 1)],
    ("qkv_gate", 32): [("wq", 32, 1, 3, 20, 8, 1, 4, 1), ("mke", 32, 4, 3, 4), ("wq", 32, 1, 3, 20, 8, 1, 4, 1, 1), ("wq", 32, 1, 11, 2, 3, 2, 1, 1), ("wq", 32, 1, 11, 2, 4, 2, 1, 1)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 37), ("rd", 1, 1, 16, 1, 229), ("rd", 1, 2, 16, 1, 1127)],
    ("pooler", 8): [("rd", 1, 1, 16, 1, 37), ("rd", 1, 1, 16, 1, 229), ("rd", 1, 2, 16, 1, 1127)],
    ("pooler", 16): [("rd", 2, 2, 8, 1, 49), ("rd", 2, 2, 8, 1, 113), ("rd", 2, 2, 8, 1, 121), ("wq", 16, 1, 6, 2, 4, 2, 1, 1)],
    ("pooler", 32): [("wq", 32, 1, 2, 16, 8, 1, 4, 1), ("wq", 32, 1, 2, 16, 8, 1, 4, 1, 1), ("wq", 32, 1, 6, 2, 4, 2, 1, 1)],
    ("o", 1): [("rd", 1, 2, 8, 1, 2149), ("rd", 1, 2, 8, 1, 229), ("rd", 1, 2, 8, 1, 101), ("sk15", 128, 3)],
    ("o", 8): [("rd", 1, 2, 8, 1, 101), ("rd", 1, 2, 8, 1, 229), ("rd", 1, 1, 4, 1, 37)],
    ("o", 16): [("rd", 2, 1, 4, 1, 1123), ("rd", 2, 2, 4, 1, 49), ("rd", 2, 1, 4, 1, 131683), ("rd", 2, 1, 4, 1, 133731), ("ol", 16), ("wq", 16, 1, 2, 2, 4, 2, 1, 1)],
    ("o", 32): [("ol", 32), ("wq", 32, 1, 1, 16, 8, 1, 4, 1), ("cublas",), ("wq", 32, 1, 1, 16, 8, 1, 4, 1, 1), ("wq", 32, 1, 2, 2, 4, 2, 1, 1)],
    ("unpooler", 1): [("sk15", 64, 4), ("rd", 1, 2, 16, 2, 97), ("rd", 1, 2, 8, 4, 101), ("r8", 32, 1), ("r8", 16, 1)],
    ("unpooler", 8): [("rd", 1, 2, 8, 4, 101), ("sk15", 64, 3), ("rd", 1, 2, 16, 2, 97), ("r8", 16, 1), ("r8", 32, 1)],
    ("unpooler", 16): [("rd", 2, 2, 4, 1, 49), ("rd", 2, 2, 4, 1, 113), ("rd", 2, 2, 4, 1, 2097), ("rd", 2, 2, 4, 1, 121), ("wq", 16, 1, 3, 2, 4, 2, 1, 1), ("wq", 16, 1, 2, 2, 4, 2, 1, 1)],
    ("unpooler", 32): [("wq", 32, 1, 1, 16, 8, 1, 4, 1), ("wq", 32, 1, 1, 16, 8, 1, 4, 1, 1), ("wq", 32, 1, 2, 2, 4, 2, 1, 1)],
    ("qkv_gate", 128): [("dg", 128, 80, 4, 107)],
    ("pooler", 128): [("lt", 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))],
    ("unpooler", 128): [("lt", 3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],
    ("o", 128): [("lt", 1, (66, 18, 1, 0, 0, 4, 35, 0, 2))],
    ("qkv_gate", 256): [("lt", 0, (66, 124, 1, 0, 0, 0, 35, 0, 2))],
    ("pooler", 256): [("lt", 1, (66, 18, 1, 0, 0, 0, 35, 0, 2)), ("lt", 3, (66, 18, 1, 0, 0, 0, 35, 0, 2))],
    ("unpooler", 256): [("lt", 0, (66, 20, 1, 0, 0, 5, 35, 0, 2)), ("lt", 1, (66, 20, 1, 0, 0, 0, 35, 0, 2))],
    ("o", 256): [("lt", 1, (66, 21, 1, 0, 0, 4, 35, 0, 2))],
    ("router", 1): [("rt14",), ("rrc", 16, 8, 1)],
    ("router", 8): [("rrt", 16, 8, 8), ("rrt", 16, 8, 1), ("rrt", 16, 8, 2308), ("rrt", 16, 8, 2820), ("rrc", 16, 8, 1)],
    ("router", 16): [("rrt", 16, 8, 4), ("rrt", 16, 8, 1), ("rrt", 16, 8, 2308), ("rrt", 16, 8, 2820), ("rrc", 16, 8, 4)],
    ("router", 32): [("rrt", 16, 4, 4), ("rrc", 16, 8, 4)],
    ("router", 128): [("rtw", 128, 32, 16, 6), ("rtwp", 128, 32, 16, 6), ("rtwp", 128, 32, 8, 8), ("rtw", 128, 64, 32, 4), ("rtw", 128, 128, 64, 3), ("rtwp", 128, 64, 32, 4)],
    ("router", 256): [("rtw", 128, 32, 8, 6), ("rtwp", 128, 32, 8, 6), ("rtw", 128, 64, 16, 4), ("rtw", 128, 128, 32, 3), ("rtwp", 128, 64, 16, 4)],
}


def _bucket(m):
    for b in BUCKETS:
        if m <= b:
            return b
    return None


_FL = None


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


def _time(graphs, reps=45):
    global _FL
    if _FL is None:
        _FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    ev = [[] for _ in graphs]
    for r in range(reps):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            _FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    out = []
    for e in ev:
        v = sorted(a.elapsed_time(b) for a, b in e)
        out.append(v[len(v) // 2])
    return out


def _run(st, layer, ch, x, out):
    """Run candidate ch for layer on x into out (out already shaped [m, n])."""
    ext = _get_ext()
    m, n = out.shape
    if ch[0] == "cublas":
        torch.mm(x, st[layer][:n].t(), out=out)
        return
    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
    if ch[0] == "lt":
        # pinned cuBLASLt config: ("lt", layout, (9 config values)); layouts 1 / 3 use W^T [k, n] packed in prepare()
        wl = st[layer + "_t"] if ch[1] & 1 else st[layer]
        ext.lts_run(x, wl, out, st["lt_cfg"][ch], st["lt_ws"], ch[1])
        return
    if ch[0] == "dg":
        ext.dg_run(st[layer], x, out, ch[1], ch[2], ch[3], ch[4], st["nodbg"])
        return
    if ch[0] == "cublas2":
        torch.mm(x, st["router_hi_t"], out_dtype=torch.float32, out=out)
        out += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return
    if ch[0] == "rt14":
        ext.rt14_run(st["router"], x, out)
        return
    if ch[0] == "rtwp":
        tk, rd = st["rtw_sync"][ch]
        ext.rtw_run(st[f"router_pk{ch[2]}"], st["router_empty"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rtw":
        tk, rd = st["rtw_sync"][ch]
        ext.rtw_run(st["router_hi"], st["router_lo"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "mkr":
        ext.mk_run(st["router_units"], x, out, st["plans"][("router", ch)], st["router_KB"], st["router_S"], st["router_base"],
                   ch[1], ch[2], ch[3], 3, st["router_baseb"], 1, 0, st["nodbg"])
        return
    if ch[0] == "rrc":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        hb_, lb_ = st["router_rrc_bases"]
        ext.rrc_run(st[f"router_rrcu_{ch[1]}_{ch[2]}"], x, out, st["plans"][("router", ch)], hb_, lb_, mt, ch[1], ch[2], ch[3])
        return
    if ch[0] == "rrt":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        ext.rrt_run(st[f"router_rrtu_{ch[1]}_{ch[2]}"], x, out, mt, ch[1], ch[2], ch[3])
        return
    if ch[0] == "rrb":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        ext.rrb_run(st[f"router_rrbu_{ch[1]}_{ch[2]}"], x, out, mt, ch[1], ch[2])
        return
    if ch[0] == "rr":
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        ext.rr_run(st[f"router_rru_{ch[1]}_{ch[2]}"], x, out, st["plans"][("router", ch)], st["router_base"], st["router_baseb"], mt, ch[1], ch[2])
        return
    if ch[0] == "rt2":
        mt = 8 if m <= 8 else (16 if m <= 16 else 32)
        ext.rt2_run(st["router_units"], x, out, st["plans"][("router", ch)], st["rt2_tick"], st["rt2_ready"],
                    st["router_base"], st["router_baseb"], mt, 4, 32)
        return
    if ch[0] == "sk18" and layer == "router":
        G = st["nsm"]
        ext.sk18_run(st["router_units"], x, out, st["plans"][("router", ch)], st["ws64"], st["router_KB"], st["router_S"],
                     st["router_base"], st["router_baseb"], G, ch[1], 3 + st["router_S"] // G, 1)
        return
    if ch[0] == "wgr":
        ext.wg_run(st["router_wg_units"], x, out, st["plans"][("router", ch)], st["wg_ws"], st["wgr_sync"][ch], st["router_KB"], ch[1],
                   st["router_wg_base"][0], st["router_wg_base"][1], ch[2], 1, 1, 0, st["nodbg"], 2, 1)
        return
    if ch[0] == "wq":
        so = ch[8] if len(ch) > 8 else 0
        ext.wq_run(st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")], x, out, st["plans"][(layer, ch)], st[layer + "_KB"],
                   st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"],
                   ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25) | ((ch[9] if len(ch) > 9 else 0) << 28))
        return
    sliced = layer == "unpooler" and m <= 8
    if ch[0] == "r8":   # 8-row strips over the whole K: no cross-CTA reduction
        ext.r8_run(st[layer + "_r8u" + ("_s" if sliced else "")], x, out, st["plans"][(layer + ("_s" if sliced else ""), ch)],
                   st[layer + "_r8b" + ("_s" if sliced else "")], ch[1], ch[2])
        return
    esc = st["plans"][(layer + ("_s" if sliced else ""), ch)]
    units, base, KB = st[layer + "_units"], st[layer + "_base"], st[layer + "_KB"]
    S = 64 if sliced else st[layer + "_S"]
    if ch[0] == "sk15":
        spc = S // ch[1]
        ext.sk15_run(units, x, out, esc, KB, spc, base, base, ch[1], ch[2], spc, 0, 0)
    elif ch[0] == "sk16":
        ext.sk16_run(units, x, out, esc, KB, base, base, ch[1], ch[2], ch[3], 0, ch[4])
    elif ch[0] == "sk18":
        G = st["nsm"]
        ext.sk18_run(units, x, out, esc, st["ws64"], KB, S, base, base, G, ch[1], 3 + S // G, 0)
    elif ch[0] == "rd":
        d9 = ch[5] if len(ch) > 5 else 0
        wr = 1 << ((d9 >> 11) & 3)
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)
    elif ch[0] == "ok":
        ext.ok_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3])
    elif ch[0] == "cg":
        ext.cg_run(st[layer + "_nunits"], x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], st["nodbg"])
    elif ch[0] == "mkw":
        ext.mk_run(st[layer + "_nunits"], x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], base, 0, 32, st["nodbg"])
    elif ch[0] == "mke":
        ext.mk_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], base, 0, 1024, st["nodbg"])
    else:
        ext.mk_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4] if len(ch) > 4 else 3, base, 0, 0, st["nodbg"])


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    st = {"plans": {}, "choice": {}}
    st["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
    st["ws64"] = torch.zeros(512 * 8 * 16, dtype=torch.int64, device=dev)     # sk18 spill sums (left zeroed by every call)
    st["rt2_tick"] = torch.zeros(128, dtype=torch.int32, device=dev)          # rt2 per-CTA call counters
    st["rt2_ready"] = torch.zeros(16, dtype=torch.int32, device=dev)          # rt2 row-group epochs
    for name in LAYER_NAMES:
        w = weights[name]
        comp = compress_bf16(w)
        S, KB = comp["S"], comp["KB"]
        rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        st[name] = w.contiguous()
        st[name + "_units"], st[name + "_base"], st[name + "_KB"], st[name + "_S"] = comp["units"], comp["base"], KB, S
        for (ln, b), cands in CANDS.items():
            if ln != name:
                continue
            sliced = name == "unpooler" and b <= 8
            Sl = 64 if sliced else S
            keep = rows < Sl * 16
            r_, c_, h_, l_ = rows[keep], cols[keep], hb[keep], lb[keep]
            for ch in cands:
                key = (name + ("_s" if sliced else ""), ch)
                if ch[0] == "lt":
                    if "lt_cfg" not in st:
                        st["lt_cfg"], st["lt_ws"] = {}, torch.empty(32 << 20, dtype=torch.uint8, device=dev)
                    st["lt_cfg"][ch] = torch.tensor(list(ch[2]) + [32 << 20], dtype=torch.int64)
                    if ch[1] & 1 and name + "_t" not in st:
                        st[name + "_t"] = w.t().contiguous()
                    continue
                if ch[0] == "wq":
                    assert not sliced
                    if key not in st["plans"]:
                        if name + "_nunits" not in st:
                            cn = compress_nat(w)
                            assert cn["base"] == comp["base"]
                            st[name + "_nunits"] = cn["units"]
                        if f"{name}_wqu{ch[2]}" not in st:
                            st[f"{name}_wqu{ch[2]}"] = wg_units(st[name + "_nunits"], ch[2])
                        if len(ch) > 8 and ch[8] and f"{name}_wqu{ch[2]}_so{ch[3]}" not in st:
                            st[f"{name}_wqu{ch[2]}_so{ch[3]}"] = wq_stream(st[f"{name}_wqu{ch[2]}"], KB, ch[3])
                        try:
                            st["plans"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7]).to(dev)
                        except AssertionError as e:   # too many escapes for a warp: the tuner skips it
                            print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                    continue
                if key in st["plans"] or ch[0] in ("cublas", "dg"):
                    continue
                if ch[0] == "sk15":
                    st["plans"][key] = plan_sk15(Sl, KB, ch[1], r_, c_, h_, l_).to(dev)
                elif ch[0] == "sk16":
                    st["plans"][key] = plan_sk16(Sl, KB, ch[2], r_, c_, h_, l_, ch[4]).to(dev)
                elif ch[0] == "sk18":
                    st["plans"][key] = plan_sk18(Sl, KB, st["nsm"], r_, c_, h_, l_).to(dev)
                elif ch[0] == "ok":
                    st["plans"][key] = plan_ok(Sl, KB, ch[2], r_, c_, h_, l_).to(dev)
                elif ch[0] == "r8":
                    sfx = "_s" if sliced else ""
                    if name + "_r8u" + sfx not in st:
                        c8 = compress_r8(w[:Sl * 16].contiguous(), _d9)
                        st[name + "_r8u" + sfx], st[name + "_r8b" + sfx] = c8["units"].to(dev), c8["base"]
                        st[name + "_r8c" + sfx] = c8
                    c8 = st[name + "_r8c" + sfx]
                    try:
                        st["plans"][key] = plan_r8(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"]).to(dev)
                    except AssertionError as e:
                        print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                elif ch[0] == "rd":
                    WK_, CS_ = ch[3], ch[4]
                    KU_ = KB // CS_ // WK_
                    assert KU_ * CS_ * WK_ == KB
                    WR_ = 1 << (((ch[5] if len(ch) > 5 else 0) >> 11) & 3)
                    assert Sl % WR_ == 0
                    uk = f"{name}_rdu_{WK_}_{CS_}_{WR_}" + ("_s" if sliced else "")
                    if uk not in st:   # global warp ((strip group CS + rank) WK + wk) WR + wr holds strip group WR + wr
                        st[uk] = comp["units"][:Sl].view(Sl // WR_, WR_, CS_, WK_, KU_, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()
                    pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                    assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                    st["plans"][key] = pr_[:, :16].contiguous().to(dev)   # RD_ER4 + RD_ESR=16: word0, 16 slots per warp
                elif ch[0] == "cg":
                    if name + "_nunits" not in st:
                        cn = compress_nat(w)
                        assert cn["base"] == comp["base"]
                        st[name + "_nunits"] = cn["units"]
                    st["plans"][key] = plan_cg(Sl, KB, ch[2], r_, c_, h_, l_).to(dev)
                elif ch[0] == "mkw":
                    if name + "_nunits" not in st:
                        cn = compress_nat(w)
                        assert cn["base"] == comp["base"]
                        st[name + "_nunits"] = cn["units"]
                    st["plans"][key] = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_, natural=True).to(dev)
                elif ch[0] == "mke":
                    try:
                        st["plans"][key] = plan_mk_linked(Sl, KB, ch[2], ch[3], r_, c_, h_).to(dev)
                    except AssertionError as e:
                        print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                elif ch[0] == "mk":
                    pk = (name + ("_s" if sliced else ""), ("mk",) + ch[1:4])
                    if pk not in st["plans"]:
                        st["plans"][pk] = plan_mk(Sl, KB, ch[2], ch[3], r_, c_, h_, l_).to(dev)
                    st["plans"][key] = st["plans"][pk]
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    ch_, cl_ = compress_bf16(hi), compress_bf16(lo)
    S, KB = ch_["S"], ch_["KB"]
    st["router_units"] = torch.stack([ch_["units"], cl_["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    st["router_base"], st["router_baseb"] = ch_["base"], cl_["base"]
    rows = torch.cat([ch_["rows"], cl_["rows"]]).cpu()
    cols = torch.cat([ch_["cols"], cl_["cols"]]).cpu()
    hb = torch.cat([ch_["hb"], cl_["hb"]]).cpu()
    lb = torch.cat([ch_["lb"], cl_["lb"]]).cpu()
    part = torch.cat([torch.zeros_like(ch_["rows"]), torch.ones_like(cl_["rows"])]).cpu()
    st["router_S"], st["router_KB"] = S, 2 * KB
    st["router"] = r
    nh, nl = compress_nat(hi), compress_nat(lo)
    nunits = torch.stack([nh["units"], nl["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    st["router_wg_units"] = wg_units(nunits, 1)
    nrows = torch.cat([nh["rows"], nl["rows"]]); ncols = torch.cat([nh["cols"], nl["cols"]]); nhb = torch.cat([nh["hb"], nl["hb"]])
    npart = torch.cat([torch.zeros_like(nh["rows"]), torch.ones_like(nl["rows"])])
    ncolsp = (ncols // 64) * 128 + npart * 64 + (ncols % 64)
    st["router_wg_base"] = (nh["base"], nl["base"])
    for (ln, b), cands in CANDS.items():
        if ln != "router":
            continue
        for ch in cands:
            if ch[0] == "mkr" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_mk(S, 2 * KB, ch[2], ch[3], rows, cols, hb, lb, part=part).to(dev)
            if ch[0] == "wgr" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_wg(S, 2 * KB, 1, ch[1], nrows, ncolsp, nhb).to(dev)
                st.setdefault("wgr_sync", {})[ch] = torch.zeros(8192, dtype=torch.int32, device=dev)   # tick[4096], ready[4096]
            if ch[0] in ("rtw", "rtwp") and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtwp" and f"router_pk{ch[2]}" not in st:
                NC_ = ch[2]
                st[f"router_pk{NC_}"] = torch.stack([hi.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
                st["router_empty"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
            if ch[0] == "rt2" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_rt2(4, 32, rows, cols, hb, lb, part).to(dev)
            if ch[0] == "sk18" and ("router", ch) not in st["plans"]:
                st["plans"][("router", ch)] = plan_sk18(S, 2 * KB, st["nsm"], rows, cols, hb, lb, part).to(dev)
            if ch[0] == "rrc" and ("router", ch) not in st["plans"]:
                try:   # 12-bit hi / lo units of the router (ch_ / cl_ above), per-warp records (16 slots)
                    CS_, WK_ = ch[1], ch[2]
                    KU_ = 128 // CS_ // WK_
                    st["router_rrc_bases"] = (ch_["base"], cl_["base"])
                    if f"router_rrcu_{CS_}_{WK_}" not in st:
                        u_ = torch.stack([ch_["units"].view(16, CS_, WK_, KU_, 1536), cl_["units"].view(16, CS_, WK_, KU_, 1536)], dim=4)
                        st[f"router_rrcu_{CS_}_{WK_}"] = u_.reshape(16 * CS_ * WK_, 2 * KU_, 1536).contiguous().to(dev)
                    rl_ = []
                    for part_, c_ in ((0, ch_), (1, cl_)):
                        rr_, cc_ = c_["rows"].cpu(), c_["cols"].cpu()
                        kb_ = cc_ // 64
                        rl_.append(((rr_ // 16) * CS_ + kb_ // (WK_ * KU_), (kb_ // KU_) % WK_, 2 * (kb_ % KU_) + part_, rr_, cc_, c_["hb"].cpu(), c_["lb"].cpu()))
                    tab_ = _records(*[torch.cat([r_[i_] for r_ in rl_]) for i_ in range(7)], 16 * CS_, WK_)[:, :, 0]
                    assert bool((tab_[:, 16:] == -1).all()), "rrc: more than 16 escape records in a warp"
                    st["plans"][("router", ch)] = tab_[:, :16].contiguous().to(dev)
                except AssertionError as e:
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
            if ch[0] == "rrt" and f"router_rrtu_{ch[1]}_{ch[2]}" not in st:
                CS_, WK_ = ch[1], ch[2]
                KU_ = 128 // CS_ // WK_
                if "router_bunits" not in st:
                    st["router_bunits"] = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).to(dev)
                st[f"router_rrtu_{CS_}_{WK_}"] = st["router_bunits"].view(16, CS_, WK_, 2 * KU_, 32, 4, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(16 * CS_ * WK_, 2 * KU_, 2048).contiguous()   # plane-major
            if ch[0] == "rrb" and f"router_rrbu_{ch[1]}_{ch[2]}" not in st:
                CS_, WK_ = ch[1], ch[2]
                KU_ = 128 // CS_ // WK_
                if "router_bunits" not in st:
                    st["router_bunits"] = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).to(dev)
                st[f"router_rrbu_{CS_}_{WK_}"] = st["router_bunits"].view(16, CS_, WK_, 2 * KU_, 2048).permute(3, 0, 1, 2, 4).reshape(2 * KU_, 16 * CS_ * WK_, 2048).contiguous()
            if ch[0] == "rr" and ("router", ch) not in st["plans"]:
                CS_, WK_ = ch[1], ch[2]
                KU_ = 128 // CS_ // WK_
                uk = f"router_rru_{CS_}_{WK_}"
                if uk not in st:
                    st[uk] = st["router_units"].view(16, CS_, WK_, 2 * KU_, 1536).permute(3, 0, 1, 2, 4).reshape(2 * KU_, 16 * CS_ * WK_, 1536).contiguous()
                strip_, kb_ = rows // 16, cols // 64
                rank_ = kb_ // (WK_ * KU_); w_ = (kb_ // KU_) % WK_; n_ = 2 * (kb_ % KU_) + part
                st["plans"][("router", ch)] = _records(strip_ * CS_ + rank_, w_, n_, rows, cols, hb, lb, 16 * CS_, WK_).to(dev)
    st["wg_ws"] = torch.zeros(8192 * 256, dtype=torch.float32, device=dev)
    st["wg_cnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    st["nodbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    st["router_hi"], st["router_lo"] = hi.contiguous(), lo.contiguous()
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    _get_ext()
    # autotune: check every candidate against FP64 and time the passing ones on this GPU
    gen = torch.Generator(device=dev).manual_seed(1234)
    for (layer, b), cands in CANDS.items():
        K = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        xin = torch.randn((b, K), generator=gen, device=dev).to(torch.bfloat16)
        wt = weights[layer][:n].double()
        ref = xin.double() @ wt.t()
        tol = 2e-5 if layer == "router" else 5e-3
        odt = torch.float32 if layer == "router" else torch.bfloat16
        ok, gs, outs = [], [], []   # outs: keep every candidate's output alive while its graph exists (capture empties the cache)
        for ch in cands:
            out = torch.empty((b, n), dtype=odt, device=dev)
            try:
                _run(st, layer, ch, xin, out)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
            except Exception as e:  # a candidate that cannot run here is skipped
                print(f"[tune] {layer} m={b} {ch} failed: {str(e)[:80]}", flush=True)
                continue
            if not err < tol:
                print(f"[tune] {layer} m={b} {ch} rejected: err {err:.2e}", flush=True)
                continue
            ok.append(ch)
            outs.append(out)
            gs.append(_graph(lambda ch=ch, out=out: _run(st, layer, ch, xin, out)))
        ts = _time(gs)
        best = ok[min(range(len(ok)), key=lambda i: ts[i])]
        st["choice"][(layer, b)] = best
        print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + f" -> {best}", flush=True)
        del gs, outs
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    b = _bucket(m)
    ch = st["choice"].get((layer, b)) if b is not None else None
    if ch is None:
        if layer == "router":
            acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
            return acc
        return x @ st[layer][:n].T
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _run(st, layer, ch, x, out)
    return out
