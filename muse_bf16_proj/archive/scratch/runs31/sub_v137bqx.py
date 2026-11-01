# okc: problem=muse_bf16_proj
"""Dense projections with losslessly compressed weights (v86; scored build v122).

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
#define WQ_LIST(X) X(32, 1, 1, 16, 16, 1, 4) X(32, 1, 2, 16, 8, 1, 4) X(32, 1, 2, 12, 12, 1, 4) X(32, 1, 2, 12, 20, 1, 4) X(32, 1, 2, 12, 16, 1, 4) X(32, 1, 3, 16, 12, 1, 4) X(32, 1, 12, 2, 3, 2, 1) X(32, 1, 3, 16, 16, 1, 4) X(128, 1, 3, 8, 8, 1, 4) X(32, 1, 1, 16, 8, 1, 4) X(32, 1, 1, 3, 8, 2561, 4) X(32, 1, 1, 12, 12, 1, 4) X(32, 1, 1, 12, 16, 1, 4)
#define RX_LIST(X) X(1, 1, 8, 1, 4, 2) X(2, 1, 8, 1, 4, 2) X(2, 2, 4, 2, 4, 16)
#define RD_XLIST RDX(1, 1, 16, 1, 8, 8804691346021) RDX(1, 1, 16, 1, 8, 8804691346149) RDX(1, 1, 16, 1, 8, 8804691347685) RDX(1, 2, 8, 1, 2, 8804691345637) RDX(1, 2, 8, 4, 2, 8804691345509) RDX(1, 1, 16, 1, 8, 283476230757) RDX(1, 1, 16, 1, 8, 283476230885) RDX(1, 1, 16, 1, 8, 283476232421) RDX(1, 2, 8, 1, 2, 283476230373) RDX(1, 2, 8, 4, 2, 283476230245) RDX(1, 1, 16, 1, 8, 274886296165) RDX(1, 1, 16, 1, 8, 274886296293) RDX(1, 1, 16, 1, 8, 274886297829) RDX(2, 1, 4, 4, 8, 274886345827) RDX(2, 2, 4, 1, 16, 274886295601) RDX(2, 2, 4, 1, 16, 274886297649) RDX(2, 2, 8, 1, 16, 274886295665) RDX(2, 4, 4, 1, 4, 274886299745) RDX(1, 1, 16, 1, 8, 274890489973) RDX(1, 1, 16, 1, 8, 274890490469) RDX(1, 1, 16, 1, 8, 274890490597) RDX(1, 1, 16, 1, 8, 274890492133) RDX(1, 2, 8, 1, 2, 274890490085) RDX(1, 2, 8, 4, 2, 274890489957) RDX(1, 2, 8, 1, 2, 8388837) RDX(1, 2, 8, 1, 2, 12583141) RDX(2, 4, 4, 1, 4, 8392801) RDX(4, 1, 4, 1, 4, 8391779) RDX(1, 1, 16, 1, 8, 37) RDX(1, 1, 16, 1, 8, 229) RDX(1, 1, 16, 1, 8, 8389349) RDX(1, 1, 16, 1, 8, 2277) RDX(1, 1, 16, 1, 8, 8390885) RDX(2, 2, 8, 1, 16, 8388721) RDX(1, 1, 16, 1, 8, 8388725) RDX(1, 1, 16, 1, 8, 8389221) RDX(1, 1, 16, 1, 8, 137447342197) RDX(2, 1, 4, 4, 8, 8438883) RDX(1, 2, 8, 4, 2, 8388709) RDX(2, 2, 4, 1, 16, 8388657) RDX(2, 2, 4, 1, 16, 8390705) RDX(2, 2, 8, 1, 16, 8804691345521) RDX(2, 2, 8, 1, 16, 283476230257) RDX(1, 1, 16, 1, 8, 4503599635759845) RDX(1, 1, 16, 1, 8, 9007199263130341) RDX(1, 1, 16, 1, 8, 13510798890500837) RDX(1, 1, 16, 1, 8, 4503874513666789) RDX(1, 1, 16, 1, 8, 13511073768407781) RDX(1, 1, 16, 1, 8, 4503874513668325) RDX(1, 1, 16, 1, 8, 9007474141038821) RDX(1, 1, 16, 1, 8, 13511073768409317) RDX(1, 1, 16, 1, 8, 9007474145230965) RDX(1, 1, 16, 1, 8, 13511073772601461) RDX(1, 2, 8, 1, 2, 4503874517860581) RDX(1, 2, 8, 1, 2, 9007474145231077) RDX(1, 2, 8, 1, 2, 13511073772601573) RDX(1, 2, 8, 4, 2, 4503874517860453) RDX(1, 2, 8, 4, 2, 9007474145230949) RDX(1, 2, 8, 4, 2, 13511073772601445) RDX(2, 1, 4, 4, 8, 9007474141086819) RDX(2, 1, 4, 4, 8, 13511073768457315) RDX(2, 2, 8, 1, 16, 13519603573457009) RDX(2, 4, 4, 1, 4, 4503874513670241) RDX(2, 4, 4, 1, 4, 13511073768411233) RDX(1, 1, 16, 1, 8, 4503599635759717) RDX(1, 1, 16, 1, 8, 13510798890500709) RDX(2, 2, 4, 1, 16, 4503874513666097) RDX(2, 2, 4, 1, 16, 4503874513668145) RDX(2, 2, 4, 1, 16, 4503599635761201) RDX(1, 1, 16, 1, 8, 4503883103601381) RDX(1, 1, 16, 1, 8, 9007482730971877) RDX(1, 1, 16, 1, 8, 13511082358342373) RDX(1, 1, 16, 1, 8, 4512404318716645) RDX(1, 1, 16, 1, 8, 9016003946087141) RDX(1, 1, 16, 1, 8, 13519603573457637) RDX(4, 1, 4, 1, 4, 4503599635762275) RDX(4, 1, 4, 1, 4, 9007199263132771) RDX(4, 1, 4, 1, 4, 13510798890503267) RDX(1, 2, 8, 1, 2, 4503599635759333) RDX(1, 2, 8, 1, 2, 9007199263129829) RDX(1, 2, 8, 1, 2, 13510798890500325) RDX(1, 2, 8, 1, 2, 4503599639953637) RDX(1, 2, 8, 1, 2, 9007199267324133) RDX(1, 2, 8, 1, 2, 13510798894694629) RDX(1, 2, 8, 1, 2, 4503883103600869) RDX(1, 2, 8, 1, 2, 9007482730971365) RDX(1, 2, 8, 1, 2, 13511082358341861) RDX(1, 2, 8, 1, 2, 4512404318716133) RDX(1, 2, 8, 1, 2, 9016003946086629) RDX(1, 2, 8, 1, 2, 13519603573457125) RDX(2, 4, 4, 1, 4, 4503599635763297) RDX(2, 4, 4, 1, 4, 9007199263133793) RDX(2, 4, 4, 1, 4, 13510798890504289) RDX(1, 1, 16, 1, 8, 4503874517861093) RDX(1, 1, 16, 1, 8, 9007474145231589) RDX(1, 1, 16, 1, 8, 13511073772602085) RDX(1, 1, 16, 1, 8, 4503599627370725) RDX(1, 1, 16, 1, 8, 9007199254741221) RDX(1, 1, 16, 1, 8, 13510798882111717) RDX(1, 1, 16, 1, 8, 4503599627370533) RDX(1, 1, 16, 1, 8, 9007199254741029) RDX(1, 1, 16, 1, 8, 13510798882111525) RDX(1, 1, 16, 1, 8, 4503883103602917) RDX(1, 1, 16, 1, 8, 9007482730973413) RDX(1, 1, 16, 1, 8, 13510936346230897) RDX(1, 1, 16, 1, 8, 13510798907277921) RDX(1, 1, 16, 1, 8, 9007199279907425) RDX(1, 1, 16, 1, 8, 13510798907278049) RDX(1, 1, 16, 1, 8, 9007199279907553) RDX(1, 2, 16, 1, 8, 13510936346230897)
#define WQX_LIST(X) X(4, 3, 2, 134615040) X(4, 3, 2, 134610944) X(3, 3, 2, 134615040) X(5, 8, 2, 131072) X(4, 3, 4, 134610944) X(4, 3, 6, 134610944) X(5, 5, 2, 134352896) X(5, 6, 2, 134352896)

#define RQ_ZC_LIST X(1, 16, 8, 4, 4224, 1, 3) X(1, 8, 16, 4, 128, 1, 2) X(1, 16, 8, 4, 128, 1, 3) X(2, 16, 8, 4, 136, 1, 3) X(2, 16, 8, 4, 2176, 1, 3) X(4, 16, 8, 8, 2432, 1, 3) X(1, 16, 8, 4, 12416, 1, 3) X(1, 16, 8, 4, 8320, 1, 3) X(2, 16, 8, 4, 8328, 1, 3) X(2, 16, 8, 4, 10368, 1, 3) X(4, 16, 8, 8, 10624, 1, 3) X(1, 16, 8, 4, 4096, 1, 3) X(1, 16, 8, 4, 0, 1, 3) X(2, 16, 8, 4, 8, 1, 3) X(2, 16, 8, 4, 2048, 1, 3) X(4, 16, 8, 8, 2304, 1, 3) X(1, 8, 16, 4, 0, 1, 2) X(2, 8, 16, 4, 0, 1, 2)

#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
// Skinny kernel (m <= 8), cp.async ring version. Same data layout and partition as sk14 (whole strips per CTA,
// warp w handles units w, w+16, ... of its CTA). Each warp keeps R units in flight: every lane cp.async's its own
// 48 B of the 12-bit unit and its own 32 B of x into slot n % R of the warp's ring, so memory traffic never waits
// for decode/mma. Escapes: exact correction mma per escape (+w*x, -v*x) right after the unit's mma.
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
  MKE(32, 4, 3, 4) MKE(16, 4, 3, 4)
#ifndef MK_NO_LEGACY   // configurations of earlier submissions (only the two MKE above are candidates since v50)
  MKE(32, 4, 2, 3) MKE(32, 4, 2, 4) MKE(32, 4, 1, 3) MKE(32, 4, 1, 4) MKE(32, 4, 3, 3) MKE(32, 2, 1, 3) MKE(32, 8, 2, 3)
  MKE(16, 4, 2, 3) MKE(16, 4, 1, 3) MKE(16, 4, 1, 4) MKE(16, 4, 3, 3) MKE(16, 2, 1, 3) MKE(16, 8, 2, 3)
  MKW(32, 4, 2, 4) MKW(32, 4, 2, 3) MKW(32, 4, 1, 4) MKW(16, 4, 1, 4) MKW(16, 4, 2, 3) MKW(16, 4, 2, 4)
  MKW(8, 4, 1, 4) MKW(8, 4, 2, 4)
  MKR(16, 1, 4, 3) MKR(32, 1, 4, 3) MKR(16, 1, 2, 3) MKR(32, 1, 2, 3) MKR(16, 2, 4, 3) MKR(32, 2, 4, 3)
  MKL(16, 2, 1, 3) MKL(16, 4, 1, 3) MKL(16, 4, 2, 3) MKL(16, 8, 2, 3) MKL(16, 2, 2, 3) MKL(16, 8, 1, 3)
  MKL(32, 2, 1, 3) MKL(32, 4, 1, 3) MKL(32, 4, 2, 3) MKL(32, 8, 2, 3) MKL(32, 2, 2, 3) MKL(32, 8, 1, 3)
#endif
#ifdef MK_MORE
  MKL(16, 4, 1, 4) MKL(32, 4, 1, 4) MKL(32, 2, 1, 4) MKL(16, 2, 1, 4) MKL(32, 4, 2, 4) MKL(16, 16, 2, 3) MKL(32, 16, 2, 3)
  MKL(32, 4, 3, 3) MKL(16, 4, 3, 3) MKL(8, 4, 3, 3) MKL(32, 4, 3, 4) MKL(16, 4, 3, 4)
  MKL(8, 4, 1, 3) MKL(8, 4, 1, 4) MKL(8, 4, 2, 3) MKL(8, 4, 2, 4)
#endif
  TORCH_CHECK(false, "mk: no instantiation MT=", MT, " SPC=", SPC, " CL=", CL, " R=", R);
}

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

// Dense GEMM for 65 <= m <= 256 (x BF16 [m, K], W BF16 [N, K], out BF16 [m, N]) on wgmma, with K split across a
// thread block cluster. CTA tile: MT tokens x NC weight rows x one K range of KS k-blocks; the CL CTAs of a
// cluster take the CL K ranges of the same NC rows and add their partials through distributed shared memory
// (each CTA sums and writes MT / CL of the tokens). Large tiles + the cluster K split read x and W from L2 far
// fewer times than cuBLAS's 64x64 full-K tiles at these shapes (L2 -> SM traffic is what bounds them).
// Warpgroup 0 = producer (one thread issues the TMA loads of each stage: x tile MT x 64 k and W tile NC x 64 k, both
// 128B swizzled); warpgroups 1 .. MT/64 = consumers, each 64 tokens: 4 x wgmma.m64nNCk16 per stage (A = x, B = W,
// both K-major in shared memory).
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
DEV void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);
template <> DEV void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<72>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<80>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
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
template <> DEV void wgmma_rs<136>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %73, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, {%68, %69, %70, %71}, %72, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<144>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %77, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, {%72, %73, %74, %75}, %76, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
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

template <int MT, int NC, int CL, int STG, bool PUSH = false, int RS = 0>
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
      if constexpr (RS) {
        // RS: A = this warp's 16 tokens x 16 k of the 128B-swizzled x tile (row r: 16 B chunk c at ((c ^ (r & 7)) << 4))
        const int lw = (tid & 127) >> 5, ll = tid & 31;
        const int row = lw * 16 + (ll & 7) + ((ll >> 3) & 1) * 8;
        uint32_t af[4][4];
#pragma unroll
        for (int k = 0; k < 4; k++) ldsm_x4(af[k], xa + row * 128 + ((((2 * k) + (ll >> 4)) ^ (row & 7)) << 4));
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; k++) wgmma_rs<NC>(acc, af[k], make_desc(wa + k * 32), (s | k) != 0);
      } else {
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);
      }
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
#define DGL(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, stg, 0)
#define DGP(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 100), 0)
#define DGPR(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 1100), 1)
#define DGLR(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, (stg + 1000), 1)
#define DGX(mt, nc, cl, stg, push, code, rs)                                                                            \
  if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \
    using GG = dg::Geo<mt, nc, cl, stg, push>;                                                                      \
    auto kf = dg::kern<mt, nc, cl, stg, push, rs>;                                                                      \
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
  DGPR(128, 80, 4, 7)
  TORCH_CHECK(false, "dg: no instantiation for MT=", MT, " NC=", NC, " CL=", CL, " STG=", STG);
}

// Router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]) on wgmma.
// CTA tile: MT tokens x NC experts x one range of KBC x k-blocks; every stage brings the x tile and the hi and lo W
// tiles of one k-block (TMA, 128B swizzle), and each consumer warpgroup (64 tokens) runs the hi and the lo wgmma on the
// same x descriptor, so x is read once for both parts. The KSPL K ranges of a tile are added with fp32 red.add straight
// into the output: the tile's K range 0 CTA zeroes its output block at the start and publishes the call epoch (its
// own call counter, as rt2), the other CTAs wait for that epoch before adding (they finish long after it is published).
// tick holds one call counter per CTA and ready one epoch per tile; both belong to one (MT, NC, KSPL) configuration.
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
     float* __restrict__ out, unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, int KSPL, int KBC, int pk,
     const __grid_constant__ CUtensorMap xmapt, int xtbt) {
  // xmapt / xtbt: the last token tile when it is partial (box = ceil8 of its rows: a box past m takes TMA's slow
  // out-of-bounds path); the rows past m in that stage stay stale and only feed outputs that are never stored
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
    const bool tl = t0 + MT > m;
    mbar_expect_tx(bar, tl ? (uint32_t)(xtbt + 2 * GG::WT) : (uint32_t)GG::STAGE);
    tma_2d(dst, tl ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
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
  const int rt = m - (mtiles - 1) * (int)MT, bt = rt < (int)MT ? ((rt + 7) & ~7) : (int)MT;
  CUtensorMap xmapt = bt < (int)MT ? rtw_map(x.data_ptr(), m, K, bt) : xmap;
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
                                                 (unsigned*)ready.data_ptr(), m, (int)KSPL, KBC, pk, xmapt, bt * 128); \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtw launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  RTWL(64, 64, 4) RTWL(64, 64, 8) RTWL(128, 64, 4) RTWL(64, 128, 4) RTWL(128, 128, 3) RTWL(64, 32, 8) RTWL(128, 32, 6)
  RTWL(256, 32, 4) RTWL(256, 32, 5) RTWL(128, 32, 8) RTWL(192, 32, 5) RTWL(128, 48, 6)
  TORCH_CHECK(false, "rtw: no instantiation for MT=", MT, " NC=", NC, " STG=", STG);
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
// Hooks for embedding a kernel in a layer (programmatic dependent launch): LAYER_WAIT() runs after the weight
// prologue is issued and before the first x load, LAYER_TRIGGER() right after it. Empty here.
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
#endif
#ifndef BQX
#define BQX 3   // BQ extra warps per CTA (mk_sub_bqx.py)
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
// MINI (OPT 2097152): a mini reduction region (the mini rows' words ride inline after each warp's unit 0)
__host__ __device__ constexpr int slot_bytes(int OPT) { return 1536; }
__host__ __device__ constexpr int red_bytes0(int MT, int WK, int S, int RT, int WR, int OPT) {
  return (((OPT & 4) && S > 1) ? (WK * WR * RT * MT * 32 + (S - 1) * (WR * RT * MT * 32 / S)) * 16
                               : (WK + S - 1) * WR * RT * MT * 32 * 16) + ((OPT & 2097152) ? WK * WR * 32 * 16 : 0);
}
// + SWE (OPT 8388608): the side warp's [2][WR 16 rows][MT 8 tokens] float sums (cancel terms, then escape terms), then
// its staging area: x values [32 records][MT 8 tokens], then rows / w / -v of the 32 records
__host__ __device__ constexpr int red_bytes(int MT, int WK, int S, int RT, int WR, int OPT) {
  return red_bytes0(MT, WK, S, RT, WR, OPT) + ((OPT & 8388608) ? (2 * WR * 16 * MT * 8 + 32 * MT * 8 + 3 * 32) * 4 : 0);
}
__host__ __device__ constexpr int smem_bytes(int MT, int WK, int S, int RT, int CP, int WR, int OPT) {
  return red_bytes(MT, WK, S, RT, WR, OPT) + WK * WR * CP * RT * slot_bytes(OPT) + ((OPT & 131072) ? WK * WR * (RD_ESR * 4 + 16) : 0);
}
// rd_run code (its D9 argument) -> template parameters. Bits 0-5 as before (1 d9 decode, 2 XJ, 4 occupancy mode,
// 8 / 16 CP ring depth, 32 compile-time unit count); 64 no order points (OPT 1); 128 late escape load (OPT 2);
// 256 owner-distributed cluster sum (OPT 4); 512 next-early (OPT 8); 1024 (with 2): x before the decode (XJ 2);
// 2048 / 4096: WR = 1 << ((code >> 11) & 3); bits 13-16: explicit launch-bounds min blocks (0: occupancy rule);
// 131072 (with 2): x after the next-early weight loads (XJ 3); 262144: order point after the decode (OPT 16);
// 524288: no order point after the escape-record load (OPT 32)
__host__ __device__ constexpr int code_xj(long long c) {
  return ((c >> 1) & 1) ? (((c >> 17) & 1) ? 3 : ((c >> 10) & 1) ? 2 : 1) : 0;
}
__host__ __device__ constexpr int code_wr(long long c) { return 1 << ((c >> 11) & 3); }
__host__ __device__ constexpr int code_cp(long long c) { return (c >> 3) & 3; }
// code bits 24-27 (probes only): ablations OPT 128 no mma (A and x consumed by xor into the accumulators), 256 no decode
// (raw words as A), 512 no x loads (constant B), 1024 no escape patching
// code bit 21 (OPT 2048, F11): 11-bit units (1408 B: low bytes rows g / g + 8, then 8 + 4 code bytes per lane: sign + 2-bit
// exponent window); escapes (~1.3%: exponent outside the window, stored as offset 0) are fixed in the decoded high bytes
// by an xor through a per-warp shared-memory staging area; their 16-bit records (lane | byte << 5 | word << 7 | t << 10,
// true exponent b - 59 + t) sit in a per-warp block (16 count bytes, one per unit, then the records) of rs bytes, rs
// passed in bits 8+ of base (CP == 0, RT == 1, at most 16 units per warp)
// code bit 31 (OPT 131072, RS, with VE): each warp's VE records come by one 64-byte bulk copy (TMA, own mbarrier) into
// shared memory and are read after the loop. The records are a scattered side read that DRAM serves late (the weight
// stream's row hits go first): as a register load they shared a scoreboard with the first x fragments, and as a
// cp.async they joined unit 0's group, so either way the first unit waited ~1 us for them (qkv m=1 CP2)
// code bit 32 (OPT 262144, XF, CP > 0 without XJ): the ST x fragments are loaded before the cp.async W prologue (an
// order point in between); else ptxas may queue them behind the prologue's DRAM-bound LDGSTS burst (VE builds did)
// code bit 33 (OPT 524288, VEI, with VE): each warp's 16 VE record words sit right after its unit 0 in the stream
// (step 0 = [G][1536 + 64], then [KU - 1][G][1536]; rs = 64 in base bits 8+), loaded with unit 0: the records come
// from unit 0's DRAM rows instead of a scattered side read that the weight stream's row hits starve
// code bit 34 (OPT 1048576, VEG, with VEI): the x values of the VE correction are gathered at step 1 (records long
// arrived), so the post-loop pass has no loads left
// code bit 35 (OPT 2097152, MINI, S = RT = WR = 1, KUC = 8, N = 18 x CTAs): each CTA also computes two "mini" rows
// (escape-free 12-bit, N / 9 of them, rows permuted by the host): one extra mma per k16 step with A = the warp's x
// fragments (tokens as M) and B = the mini rows' 16 weights of lanes 0..7 (row lane / 4, k 16 (lane % 4) ..). The warp's
// mini words of all 8 units (1536 B) ride inline after its unit 0 (same DRAM rows: a separate per-step mini block was a
// late side read, +1.1 us at m=8 on the H100) and reach lanes 0..7 by 6 shuffles per step. qkv: 128 CTAs of 18 rows
// instead of 144 of 16 (12 SMs holding two). The host table behind the escape records maps output rows to W rows.
// H100: m=8 tie, m=1 +0.4 us vs the 144-CTA picks (the H100 shows no doubled-SM penalty; the H200 decides, probe bal1).
// code bit 37 (OPT 8388608, SWE, with VE): one extra side warp (warp NW) applies all VE corrections of the CTA: it loads
// every warp's records at t = 0, gathers their x values and adds x w / x (-v) into shared sums that the final
// reduction adds after the main partials (cancel terms first, so probe rows stay exact). The main warps carry no
// escape code at all (no record load, no post-loop pass): the escape-free diagnostic's loop on an exact plan.
// code bit 36 (OPT 4194304, MW, S = RT = WR = 1, KUC > 0, N = 18 x CTAs): two extra "mini" warps per CTA stream the
// CTA's two escape-free mini rows from their own units (after the main stream: [G][2][KB / 16][1536], lane l holds the
// 32 consecutive k 1024 u + 32 l .. of unit u: low bytes j 0..15 / 16..31, then 32 nibbles) and FMA them with x from L1;
// the 16 main warps run unchanged on the permuted main strips. 128 CTAs of 18 rows for qkv, no new work on the main warps.
__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 57) & 1) << 26) | (int)(((c >> 56) & 1) << 27) | (int)(((c >> 55) & 1) << 28) | (int)(((c >> 53) & 1) << 30) | (int)(((c >> 52) & 1) << 25) | (int)(((c >> 43) & 1) << 29) | (int)(((c >> 38) & 1) << 24) | (int)(((c >> 37) & 1) << 23) | (int)(((c >> 36) & 1) << 22) | (int)(((c >> 35) & 1) << 21) | (int)(((c >> 34) & 1) << 20) | (int)(((c >> 33) & 1) << 19) | (int)(((c >> 32) & 1) << 18) | (int)(((c >> 31) & 1) << 17) | ((c >> 6) & 15) | (((c >> 18) & 3) << 4) | (((c >> 20) & 1) << 6) | (((c >> 24) & 15) << 7) | (((c >> 21) & 1) << 11) | (((c >> 22) & 3) << 12) | (((c >> 28) & 1) << 14) | (((c >> 29) & 1) << 15) | (((c >> 30) & 1) << 16); }
__host__ __device__ constexpr int code_ob(long long c, int wk) {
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
// cp.async.wait_group with a count known only after unrolling (MW2's per-unit waits)
__device__ __forceinline__ void cp_wait_dyn(int n) {
  switch (n) {
    case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
    case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
    case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
    case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
    case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
    case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;
    case 6: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;
    case 7: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
    default: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
  }
}
template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32 + ((OPT & 4194304) ? 64 : 0) + ((OPT & 8388608) ? 32 : 0) + ((OPT & 128) ? 32 * (1 + BQX) : 0), OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                int m, int N, int K, int KB, uint32_t base4, int rs = 0, float osc = 1.0f, uint32_t m28 = 0x10000000u) {
  extern __shared__ __align__(16) float red[];       // [WK][WR RT MT][32 lanes] float4 (+ S > 1: receive buffer)
  __shared__ __align__(8) uint64_t rbar;
  constexpr bool NOOP = OPT & 1, LATE_ESC = OPT & 2, OWNER = (OPT & 4) && S > 1, NE = (OPT & 8) && ST == 1 && CP == 0;
  constexpr bool OPD = OPT & 16;                     // order point after the decode
  constexpr bool NOEOP = OPT & 32;                   // no order point after the escape-record load
  constexpr bool XPF = OPT & 64;                     // code bit 20: each CTA bulk-prefetches its share of x into L2 first
  constexpr bool AB_NOMMA = false, AB_NODEC = OPT & 256, AB_NOX = OPT & 512;   // probe ablations (OPT 128 = BQ)
  // OPT 128 (code bit 24, BQ): 144 strips on 132 CTAs, the 12 extra strips in 11 k-block pieces (see mk_sub_bq.py)
  constexpr bool BQ = OPT & 128;
  constexpr bool F11 = OPT & 2048;                   // 11-bit units + staged escape xor
  // probe ablations (code bits 22 / 23): 1 no record block (no wait, no planes); 2 wait + counts, no planes; 3 wait +
  // counts + plane reads, no scatter
  constexpr int F11A = (OPT >> 12) & 3;
  constexpr bool F11_NOREC = F11A == 1, F11_NOPL = F11A == 2, F11_NOSC = F11A == 3;
  // code bit 28 (F11D): deferred escape correction instead of the xor planes. Escapes decode to the window's bottom
  // value v; after the first ST group (its successors' loads in flight) every lane adds x w - x v for the escapes of its
  // fragment rows straight into its accumulators. Block: 8 count bytes (group g = rows g, g + 8), 8 pad, then 32-bit
  // records grouped by g: h | k << 1 (k within the warp's k range) | e7 << 14 | sign << 21 | low << 22
  // DEFER (code bit 28) also for the 12-bit units (ED): their ~1e-4 escapes make the in-loop patch code, not the work,
  // the expensive part; the same per-warp block format, offset-0 decode = base
  constexpr bool DEFER = OPT & 16384;
  constexpr bool ED = DEFER && !F11;
  constexpr bool F11D = F11 && DEFER;
  // code bit 29 (F11R): each warp's record block sits right after its unit 0 (stream: step 0 = [G][1408 + rs], then
  // [KU - 1][G][1408]) and is fetched right after that unit, so both arrive together (separately stored records arrive
  // at a random point of the initial DRAM burst and every warp waits for the later of the two)
  constexpr bool F11R = F11 && (OPT & 32768);
  // code bit 30 (EH, 12-bit units): every unit carries a 16-byte escape header (1552 B units): u16 count, then up to 7
  // u16 records lane | elem << 5 | d << 10 (true exponent e7 = base + 8 - d, sign kept). The header arrives with its
  // unit (no record list, no start-up dependency) and units without escapes (~86%) skip the patch on a uniform branch
  constexpr bool EH = !F11 && (OPT & 65536);
  // code bit 30 with F11 (F11S): shifted exponent pairing s = (e8 + 1) >> 1 = e7 + exp0 (code = s - b): the decoded high
  // byte is sign | s, then the low byte's top bit (exp0) is subtracted (after the escape xor, whose records hold s)
  constexpr bool F11S = F11 && (OPT & 65536);
  static_assert(!EH || (RT == 1 && CP == 0), "EH: RT 1, register path");
  // code bit 22 with 12-bit units (FX): the warp's escapes (~1-2 for its whole k range) as a header right after its unit
  // 0 (step 0 = [G][1536 + rs], rs = header bytes: u32 count, then u32 records row | k << 4 | hb << 14 | low << 22, k
  // within the warp's k range), loaded with unit 0; at step 0 the owner lanes add x w - x v into their accumulators
  // (x from L1: the warp just read those columns). No escape code in the steps, no separate record list.
  constexpr bool FX = !F11 && (OPT & 4096) && !(OPT & 8192);
  // code bit 23 without bit 27, 12-bit units (VE): escapes are corrected after the loop by one extra mma.sync per 8
  // escapes: virtual column pair j holds (w_j, -v_j) (v = the offset-0 decode, both exact bf16) in row rho_j, B holds
  // x[t][k_j] twice. Lane (g, c) owns pairs c and c + 4 of a group, so its A / B fragments are 2 records away: static
  // positions, no selects over registers. Records (RD_ER4 slots, lane i holds record i, loaded at the start and only
  // consumed after the loop): rho | k << 4 (within the warp's k range) | hb << 14 | low << 22. No escape code in the
  // steps and no start-up wait.
  constexpr bool VE = !F11 && (OPT & 8192) && !(OPT & 1024);
  static_assert(!VE || RT == 1, "VE: RT 1");
  // VE with code bit 22 (VEP): the x values the correction mma needs are gathered before the main loop (the records
  // come with the prologue loads), so the post-loop pass has no dependent global loads left. VEI / VEG: code bits 33 /
  // 34 (records inline after unit 0; the gather after the first ST group), see code_opt.
  constexpr bool VEI = VE && (OPT & 524288);
  constexpr bool VEG = VEI && (OPT & 1048576);       // VEI + x gather for the correction at step 1
  constexpr bool VEP = VE && (OPT & 4096) && !(OPT & 524288);
  constexpr bool RS = VE && (OPT & 131072);          // VE records via cp.async into shared memory, read after the loop
  constexpr bool XF = (OPT & 262144) && CP > 0 && !XJ;   // x fragments of the ST prologue slots before the CP prologue
  constexpr bool MINI = OPT & 2097152;               // + two mini rows per CTA (code bit 35, see code_opt)
#ifndef RD_MINI_ABL
#define RD_MINI_ABL 0
#endif
  static_assert(!MINI || (S == 1 && RT == 1 && WR == 1 && MT <= 2), "MINI: S = RT = WR = 1, MT <= 2");
  constexpr int SLB = slot_bytes(OPT);               // CP ring slot bytes
  static_assert(!(RS && VEP), "RS: records only after the loop");
  static_assert(!(RS && (OPT & 524288)), "RS and VEI exclude each other");
#ifdef RD_ER4
  static_assert(!(VEP || VEG) || RD_ESR <= 16, "VEP / VEG: at most 16 records per warp (two groups of 8)");
#endif
  static_assert(!FX || (RT == 1 && CP == 0), "FX: RT 1, register path");
  constexpr bool ERI = FX || VEI || MINI;            // step 0 = [G NW][unit 0 + inline words] (layout shared with F11R)
  constexpr bool ERI_REC = FX || VEI;                // escape records inline (else from esc)
  constexpr int XB0 = 0;
  constexpr bool AB_NOESC = (OPT & 1024) || F11 || ED || EH || FX || VE;   // (F11 / ED / EH / FX / VE have their own escape paths)
  static_assert(!F11 || RT == 1, "F11: RT 1");
  static_assert(!F11R || CP == 0, "F11R: register path");
  constexpr int UB = F11 ? 1408 : EH ? 1552 : 1536;  // bytes per unit (MINI: + 192 mini bytes in the step's mini block)
  constexpr int MALL = MINI ? 1536 : 0;              // MINI: the warp's mini words of all its units, inline after unit 0
  static_assert(!MINI || (!F11 && !EH && !FX && !ED), "MINI: 12-bit units, VE / RD_ER4 escape paths");
  static_assert(!MINI || KUC == 8, "MINI: 8 units per warp (mini block = 8 x 192 B)");
  constexpr bool MWX = OPT & 4194304;                // + two mini warps (code bit 36, see code_opt)
  static_assert(!MWX || (S == 1 && RT == 1 && WR == 1 && MT <= 2 && KUC > 0 && (KUC * WK) % 16 == 0 && KUC * WK <= 128 && !MINI && !RS && !F11 && !EH && !FX && !ED && !XPF),
                "MW: S = RT = WR = 1, MT <= 2, compile-time unit count, plain VE / VEI escape paths");
  __shared__ float mres_s[MWX ? 32 : 1];             // MW: [mini row][token] sums
  constexpr int NW = WK * WR;                        // warps per CTA
  constexpr int NI = WR * RT * MT * 32;              // float4 slots of one CTA's partial sums
  constexpr int OWN = NI / S;                        // OWNER: slots owned by each rank
  static_assert(!OWNER || NI % S == 0, "owner split");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  constexpr bool SWE = OPT & 8388608;                // code bit 37: VE corrections by one side warp (see code_opt)
  // code bit 52 (OPT 33554432, UN2): the KUC unit loop unrolled by 2 (main warps)
  constexpr bool UN2 = (OPT & 33554432) && KUC > 0 && (KUC / ST) % 2 == 0;
  // code bit 53 (OPT 1073741824, LEAN): the loop's next-unit loads from running pointers (d9 units, XJ == 0)
  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && (XJ == 0 || XJ == 2) && !AB_NOX;
  // code bit 55 (OPT 268435456, ALN): units of W 2^k whose exponent window starts at a multiple of 8 (host), so the d9
  // base add is an OR (one LOP3 with the mask); the FP32 outputs are multiplied by osc = 2^-k (exact)
  constexpr bool ALN = (OPT & 268435456) && D9;
  static_assert(!(OPT & 268435456) || (D9 && !F11 && !MINI && !MWX), "ALN: d9 units, plain output rows");
  // code bit 56 (OPT 134217728, ROT, with ALN): the decode's nibble rotate on the FMA pipe (IMAD + IMAD.HI by m28 = 2^28)
  constexpr bool ROT = ALN && (OPT & 134217728);
  // code bit 57 (OPT 67108864, PEEL): unconditional next-unit loads in the KUC loop, the last ST units peeled after it
  constexpr bool PEEL = (OPT & 67108864) && KUC > 0 && CP == 0 && KUC >= ST;
  // code bit 38 (OPT 16777216, VEE; with or without VEP): the VE correction mma runs right after unit 0's step (the warp's first
  // DRAM wait; records and the VEP-gathered x values are in flight since the prologue) instead of after the loop: no
  // escape work is left between the last unit's data and the CTA reduction. Same two exact products per escape,
  // added earlier (FP32 order only)
  constexpr bool VEE = VE && !SWE && (OPT & 16777216);
  // code bit 43 (OPT 536870912, VS, with VE + VEI): the VE records of a unit are applied right after its main mma with
  // that step's own x fragments (pair (w, -v) in lane L's A register, x duplicated by the lanes of its k column)
  constexpr bool VS = VEI && (OPT & 536870912);
  static_assert(!VS || (!VEE && !SWE && !RS && RT == 1 && !(OPT & 2097152) && !(OPT & 4194304) && !(OPT & 1048576)), "VS: plain VE + VEI");
  static_assert(!SWE || (VE && !VEI && !VEP && !RS && !MWX && !MINI && RT == 1 && NI <= NW * 32), "SWE: plain VE, RT 1");
  static_assert(!BQ || (VE && !VEI && !RS && !MINI && !MWX && RT == 1 && WR == 1 && S == 1 && D9 && KUC > 0 && !F11 && !EH && !XJ && MT <= 2), "BQ: VE records, MT <= 2, KUC");
  const bool mw = (MWX && warp >= NW) || (SWE && warp == NW) || (BQ && warp >= NW + (SWE ? 1 : 0));   // MW: a mini warp; SWE: the side warp; BQ: the combine warp (no main units)
  const int wk = WR > 1 ? warp / WR : warp;          // k-range of this warp (WR > 1: warp = wk WR + wr)
  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA's WR RT strips
  const int kb0 = (rank * KB) / S, KBc = ((rank + 1) * KB) / S - kb0;
  // KUC > 0: every warp has KUC units (host-checked), a compile-time trip count without per-slot exits
  const int u0 = (wk * KBc) / WK, nu = mw ? 0 : KUC ? KUC : ((wk + 1) * KBc) / WK - u0;   // this warp's units: k-blocks kb0 + u0 ..
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  // MINI: output rows from the host table behind the escape records (main: this thread's store rows g / g + 8 of the
  // strip; threads NI .. NI + 31: the CTA's two mini rows), loaded now, used by the stores at the end
  uint32_t rmA = 0u, rmB = 0u;
#ifdef RD_ER4
  if constexpr (MINI || MWX) {
    const uint32_t* tab = esc + (size_t)gridDim.x * NW * RD_ESR;
    if ((int)threadIdx.x < NI) { const int rr = strip * 16 + (int)((threadIdx.x & 31) >> 2); rmA = __ldg(tab + rr); rmB = __ldg(tab + rr + 8); }
    else if ((int)threadIdx.x < NI + 32) { rmA = __ldg(tab + gridDim.x * 16 + 2 * blockIdx.x); rmB = __ldg(tab + gridDim.x * 16 + 2 * blockIdx.x + 1); }
  }
#else
  static_assert(!MINI, "MINI: RD_ER4 layout");
#endif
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
  if constexpr (!LATE_ESC && !ERI_REC && !ED && !EH && !FX && !RS && !SWE) { if (lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
  // RS: [warp] 16-byte mbarrier slot + RD_ESR record words, behind the CP rings
  const uint32_t rs_bar = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + NW * CP * RT * SLB + warp * (RD_ESR * 4 + 16);
  const uint32_t rs_slot = rs_bar + 16 + (lane < RD_ESR ? lane : 0) * 4;
  if constexpr (RS) {
    if (lane == 0) {
      mbar_init(rs_bar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(rs_bar, RD_ESR * 4);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(rs_bar + 16), "l"(esc + ((size_t)blockIdx.x * NW + warp) * RD_ESR), "r"(RD_ESR * 4), "r"(rs_bar) : "memory");
    }
  }
#else
  uint4 er4_ = make_uint4(0xFFFFFFFFu, 0u, 0u, 0u);
  if constexpr (!LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
#endif
  // F11: this warp's record block -> shared memory (cp.async, first thing; waited for before the first unit)
  // F11 shared memory sits behind the CP > 0 weight rings: planes (2 KB per warp), then the record blocks (rs per warp)
  const uint32_t f11_base = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + NW * CP * RT * SLB;
  const uint32_t f11_stg = f11_base + warp * 2048;
  const uint32_t f11_rec = f11_base + NW * 2048 + warp * rs;
  auto f11_fetch = [&](const uint8_t* src) {
    for (int c = lane; c < rs / 16; c += 32)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(f11_rec + c * 16), "l"(src + c * 16) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr ((F11 || ED) && !F11_NOREC && !F11R) f11_fetch((const uint8_t*)esc + ((size_t)blockIdx.x * NW + warp) * rs);
  if constexpr (KUC > 0 && !NOOP && !LATE_ESC && !NOEOP) order_point(m);   // else ptxas issues it after the W / x burst and unit 0 waits behind it
  // units in stream order [KU][G][RT][1536] (G = gridDim.x * NW warps): at step n the grid reads one contiguous span;
  // a warp's RT units of a step (its strips, one k-block) share one x fragment
  const size_t sstride = (size_t)gridDim.x * NW * RT * UB;
  // MINI: step 0 = [G NW][unit 0 + 1536 mini bytes (+ VEI records)]; ERI = MINI or a record layout
  const int ub0 = UB + MALL + ((F11R || FX || VEI) ? rs : XB0);   // F11R / FX / VEI: unit 0 + its warp's records
  const uint8_t* wl = (F11R || ERI) ? w + (size_t)gridDim.x * NW * ub0 + ((size_t)blockIdx.x * NW + warp) * UB + lane * 16 - sstride
                                    : w + ((size_t)blockIdx.x * NW + warp) * RT * UB + lane * 16;
  const uint8_t* wl0 = w + ((size_t)blockIdx.x * NW + warp) * ub0 + lane * 16;
  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;
  // LEAN: the next unit the loop loads (W: CP > 0 ? CP : ST ahead, x: ST ahead), advanced one step stride per unit
  const uint8_t* wrn = wl + (size_t)(CP > 0 ? CP : ST) * sstride;
  const __nv_bfloat16* xrn = xl + (size_t)ST * 64;
  const __nv_bfloat16* xcr = xl;   // LEAN with XJ == 2: the current step's x (unit 0, + 64 per step)
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  // XJ: only the weights are prefetched ST deep; the x fragments of a unit are loaded just before its mma (mostly L1
  // hits: the other warps / CTAs of the SM read the same k-blocks), so ST is not limited by MT x 8 registers per slot
  uint4 wv[ST][RT][EH ? 4 : 3];
  // MINI: the warp's mini block (1536 B: unit n, mini lane l < 8, word j < 6 in lane l + 8 (n % 4), register 6 (n / 4) + j),
  // loaded with unit 0 (same DRAM rows), handed to lanes 0..7 by 6 shuffles per step
  uint4 mall[MINI ? 3 : 1];
  uint32_t fxw = 0;                                  // FX: header word lane (0: count, i: record i - 1)
  uint4 xv[XJ ? 1 : ST][MT][2];
  auto loadx = [&](int slot, int n) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if constexpr (AB_NOX) {
        xv[slot][i][0] = xv[slot][i][1] = make_uint4(0x3f803f80u + n, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
      } else {
        const __nv_bfloat16* q = xl + trow[i] + n * 64;
        xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
      }
    }
  };
  // CP > 0: the weights go through a per-warp cp.async ring of CP units in shared memory (behind the reduction
  // buffer) instead of straight into registers; x keeps its ST-deep register prefetch
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + warp * CP * RT * SLB;
  auto issue_w = [&](int n) {
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint8_t* p = (ERI && n == 0) ? wl0 + r * UB : wl + (size_t)n * sstride + r * UB;
      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * SLB + lane * 16;
      if constexpr (F11) {   // 1408-byte unit: 88 chunks of 16 B over the warp
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
        if (lane < 24) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
      } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
      }
    }
  };
  auto load = [&](int slot, int n) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint8_t* p = ((F11R || ERI) && n == 0) ? wl0 : wl + (size_t)n * sstride + r * UB;
        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512);
        if constexpr (F11) {   // code bytes: 8 per lane at 1024, 4 per lane at 1280 (p includes lane * 16)
          uint32_t c0, c1, c2;
          asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "l"(p - lane * 8 + 1024));
          asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(c2) : "l"(p - lane * 12 + 1280));
          wv[slot][r][2] = make_uint4(c0, c1, c2, 0u);
        } else {
          wv[slot][r][2] = ldw(p + 1024);
          if constexpr (EH) wv[slot][r][EH ? 3 : 2] = ldw(p - lane * 16 + 1536);   // escape header (broadcast)

        }
      }
    }
    if (!XJ) loadx(slot, n);
  };
  auto issue_wn = [&](int n) {   // LEAN: the loop's next cp.async unit (n >= CP) from the running pointer
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint8_t* p = wrn + r * UB;
      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * SLB + lane * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
    }
    wrn += sstride;
  };
  auto load_n = [&](int slot) {   // LEAN: the loop's next register unit (CP == 0) and x fragments from running pointers
    if constexpr (CP == 0) {
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint8_t* p = wrn + r * UB;
        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512); wv[slot][r][2] = ldw(p + 1024);
      }
      wrn += sstride;
    }
    if constexpr (!XJ) {
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const __nv_bfloat16* q = xrn + trow[i];
        xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
      }
      xrn += 64;
    }
  };
  // BQ: extra strip 132 + c % 12, piece c / 12 of 11 = k-blocks [bq_kb, bq_kb + bq_len); warp w < bq_len takes k-block
  // bq_kb + w (its unit sits after the main stream: [KUC][G][UB] main, then [G][UB], one per warp)
  const int bq_e = (int)blockIdx.x % 12, bq_p = (int)blockIdx.x / 12;
  const int bq_kb = (bq_p * KB) / 11, bq_len = ((bq_p + 1) * KB) / 11 - bq_kb;
  if constexpr (XF) {
    LAYER_WAIT(); LAYER_TRIGGER();
#pragma unroll
    for (int s = 0; s < ST; s++) if (s < nu) loadx(s, s);
    order_point(m);
  }
  if constexpr (CP > 0) {
#pragma unroll
    for (int c = 0; c < CP; c++) {
      if (c < nu) issue_w(c);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
  // x is the only input a previous kernel writes (CP == 0 without XJ: the prologue loads W and x together, so the
  // hooks go before it; XJ: x is loaded inside the steps)
  if constexpr (!XF && (CP > 0 || !XJ)) { LAYER_WAIT(); LAYER_TRIGGER(); }
#pragma unroll
  for (int s = 0; s < ST; s++) {
    if (!XF && s < nu) load(s, s);
    if (F11R && !F11_NOREC && s == 0) f11_fetch(wl0 - lane * 16 + UB);
    if (FX && s == 0 && lane < rs / 4) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(fxw) : "l"(wl0 - lane * 12 + UB));
#ifdef RD_ER4
    if (VEI && s == 0 && lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(wl0 - lane * 12 + UB + MALL));
#endif
    if constexpr (MINI) { if (s == 0) { mall[0] = ldw(wl0 + UB); mall[1] = ldw(wl0 + UB + 512); mall[2] = ldw(wl0 + UB + 1024); } }
  }
  if constexpr (CP == 0 && XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
  if constexpr (!NOOP) order_point(m);
#ifdef RD_ER4
  if constexpr (LATE_ESC && !ERI_REC && !ED && !EH && !FX && !RS && !SWE) { if (lane < RD_ESR && !mw) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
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
  float accm[4] = {0.f, 0.f, 0.f, 0.f};              // MINI: D[token g (+ 8)][mini row 2 cc (+ 1)]
  if constexpr (BQ) {
    const int bqx_j = warp - NW - (SWE ? 1 : 0) - 1;   // BQX extra warp j (after the main, SWE and combine warps)
    if (bqx_j >= 0) {
      constexpr int BQXU = (12 + BQX - 1) / BQX;     // units per extra warp at most (pieces <= 12 k-blocks)
      float accx[MT][4];
#pragma unroll
      for (int i = 0; i < MT; i++) accx[i][0] = accx[i][1] = accx[i][2] = accx[i][3] = 0.f;
      const uint8_t* pw = w + (size_t)KUC * sstride + (size_t)blockIdx.x * NW * UB + lane * 16;   // piece units [16][UB]
      uint4 cw_[2][3], cx_[2][MT][2];
      auto ldu = [&](const int bb, const int u) {
        const uint8_t* p = pw + (size_t)u * UB;
        cw_[bb][0] = ldw(p); cw_[bb][1] = ldw(p + 512); cw_[bb][2] = ldw(p + 1024);
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const __nv_bfloat16* q = x + (size_t)(bq_kb + u) * 64 + cc * 16 + trow[i];
          cx_[bb][i][0] = ldx(q); cx_[bb][i][1] = ldx(q + 8);
        }
      };
      if (bqx_j < bq_len) ldu(0, bqx_j);
#pragma unroll
      for (int t = 0; t < BQXU; t++) {
        const int u = bqx_j + t * BQX;
        if (u + BQX < bq_len) ldu((t + 1) & 1, u + BQX);
        if (u < bq_len) {
          const uint32_t lg[4] = {cw_[t & 1][0].x, cw_[t & 1][0].y, cw_[t & 1][0].z, cw_[t & 1][0].w};
          const uint32_t lg8[4] = {cw_[t & 1][1].x, cw_[t & 1][1].y, cw_[t & 1][1].z, cw_[t & 1][1].w};
          const uint32_t cw[4] = {cw_[t & 1][2].x, cw_[t & 1][2].y, cw_[t & 1][2].z, cw_[t & 1][2].w};
#pragma unroll
          for (int st = 0; st < 4; st++) {
            const uint32_t hg = (cw[st] & 0x87878787u) + base4, hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
            const uint32_t ax[4] = {prmt(lg[st], hg, 0x5140), prmt(lg8[st], hg8, 0x5140), prmt(lg[st], hg, 0x7362), prmt(lg8[st], hg8, 0x7362)};
#pragma unroll
            for (int i = 0; i < MT; i++) {
              const uint32_t xb[8] = {cx_[t & 1][i][0].x, cx_[t & 1][i][0].y, cx_[t & 1][i][0].z, cx_[t & 1][i][0].w,
                                      cx_[t & 1][i][1].x, cx_[t & 1][i][1].y, cx_[t & 1][i][1].z, cx_[t & 1][i][1].w};
              mma16816(accx[i], ax, xb[2 * st], xb[2 * st + 1]);
            }
          }
        }
      }
      float4* bqs = (float4*)((char*)red + smem_bytes(MT, WK, S, RT, CP, WR, OPT));
#pragma unroll
      for (int i = 0; i < MT; i++) bqs[(bqx_j * MT + i) * 32 + lane] = make_float4(accx[i][0], accx[i][1], accx[i][2], accx[i][3]);
      asm volatile("bar.arrive 7, %0;" :: "n"((BQX + 1) * 32) : "memory");
    }
  }
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
  // VEP: gather the x values of this warp's (at most 16) VE records now; they arrive while the units stream (VEG: the
  // same gather after the first ST group, when the inline records have arrived with unit 0)
  uint32_t vpx[(VEP || VEG) ? 2 : 1][(VEP || VEG) ? MT : 1];
  auto vgather = [&]() {
#ifdef RD_ER4
    const uint32_t vr_ = er.x;
    const int ne_ = __popc(__ballot_sync(0xffffffffu, lane < RD_ESR && vr_ != 0xFFFFFFFFu));
    const __nv_bfloat16* xk_ = x + (size_t)(kb0 + u0) * 64;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int j0 = 8 * h;
      const uint32_t ra = __shfl_sync(0xffffffffu, vr_, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr_, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne_, vb = j0 + cc + 4 < ne_;
      const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int t = 8 * i + g;
        unsigned short xa = 0, xb = 0;
        if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk_ + (size_t)t * K + ka));
        if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk_ + (size_t)t * K + kbb));
        vpx[h][i] = (uint32_t)xa | ((uint32_t)xb << 16);
      }
    }
#endif
  };
  if constexpr (VEP) vgather();
  auto ve_pass = [&]() {
#ifdef RD_ER4
    uint32_t vr = er.x;
    if constexpr (RS) {
      __syncwarp();
      mbar_wait_cl(rs_bar, 0);
      uint32_t t_;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(t_) : "r"(rs_slot) : "memory");
      vr = lane < RD_ESR ? t_ : 0xFFFFFFFFu;
    }
    const uint32_t valid = __ballot_sync(0xffffffffu, lane < RD_ESR && vr != 0xFFFFFFFFu);
    const int ne = __popc(valid);                    // records sit in lanes 0 .. ne - 1
    const uint32_t b7v = base4 & 0x7Fu;
    const __nv_bfloat16* xk0 = x + (size_t)(kb0 + u0) * 64;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
      uint32_t A[4];
      auto pairof = [&](uint32_t r) {               // (w, -v) as bf16x2: low half column 2j, high half column 2j + 1
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t w = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
        return w | (nv << 16);
      };
      const uint32_t pa = pairof(ra), pb = pairof(rb);
      A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
      A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
      A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
      A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
      const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int t = 8 * i + g;
        unsigned short xa = 0, xb = 0;
        if constexpr (VEP || VEG) {
          const uint32_t pv = ((j0 >> 3) & 1) ? vpx[1][i] : vpx[0][i];   // static indices: vpx stays in registers (a runtime index put it in local memory, so the VEP gather's stores waited for their DRAM loads)
          xa = (unsigned short)(pv & 0xFFFFu); xb = (unsigned short)(pv >> 16);
        } else {
          if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk0 + (size_t)t * K + ka));
          if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk0 + (size_t)t * K + kbb));
        }
        const uint32_t b0 = (uint32_t)xa | ((uint32_t)xa << 16), b1 = (uint32_t)xb | ((uint32_t)xb << 16);
        mma16816(acc[0][i], A, b0, b1);
      }
    }
#endif
  };
  // probe (code bit 23 with 12-bit units, no escape patching): still wait for the record words before the loop
  if constexpr (!F11 && (OPT & 8192) && (OPT & 1024)) { if (__shfl_sync(0xffffffffu, er.x, 0) == 0x7ffffffeu) never(); }
  // F11: record counts per unit (lanes 0..15) and their exclusive prefix (record offsets). Escapes go through two
  // per-warp xor planes (unit n uses plane n & 1: word q of lane L at (q >> 2) 512 + L 16 + (q & 3) 4): the records of
  // unit n + 1 are scattered (red.xor) and its plane read into xr while unit n is processed, so a unit's decode only
  // adds 8 xors; a plane is zeroed again by its readers right after the read
  uint32_t f11_cnt = 0, f11_off = 0, xr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  const uint32_t b7 = base4 & 0x7Fu;
  auto f11_scatter = [&](int n) {   // records of unit n -> plane n & 1 (zero)
    const uint32_t on = __shfl_sync(0xffffffffu, f11_off, n & 15), cn = __shfl_sync(0xffffffffu, f11_cnt, n & 15);
    const uint32_t pl = f11_stg + (n & 1) * 1024;
    for (uint32_t i0 = 0; i0 < cn; i0 += 32) {
      if (i0 + lane < cn) {
        uint32_t rec;
        asm volatile("ld.shared.u16 %0, [%1];" : "=r"(rec) : "r"(f11_rec + 16 + 2 * (on + i0 + lane)) : "memory");
        const uint32_t q = (rec >> 7) & 7;
        const uint32_t xo = (b7 ^ (b7 - 59u + (rec >> 10))) & 0x7Fu;   // each escape owns its byte of the zero plane
        asm volatile("st.shared.u8 [%0], %1;" :: "r"(pl + (q >> 2) * 512 + (rec & 31) * 16 + (q & 3) * 4 + ((rec >> 5) & 3)), "r"(xo) : "memory");
      }
    }
  };
  auto f11_read = [&](int n) {      // plane n & 1 -> xr, then zero it (own words only)
    const uint32_t pl = f11_stg + (n & 1) * 1024 + lane * 16;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[0]), "=r"(xr[1]), "=r"(xr[2]), "=r"(xr[3]) : "r"(pl) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[4]), "=r"(xr[5]), "=r"(xr[6]), "=r"(xr[7]) : "r"(pl + 512) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(pl), "r"(0u) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(pl + 512), "r"(0u) : "memory");
  };
  if constexpr (F11 && !F11_NOREC && !F11D) {
    // zero both planes (own 64 B), counts + prefix, unit 0's records -> plane 0 -> xr
#pragma unroll
    for (int i = 0; i < 4; i++) asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(f11_stg + i * 512 + lane * 16), "r"(0u) : "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    if (lane < 16) asm volatile("ld.shared.u8 %0, [%1];" : "=r"(f11_cnt) : "r"(f11_rec + lane) : "memory");
    uint32_t inc = f11_cnt;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) { const uint32_t t = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += t; }
    f11_off = inc - f11_cnt;
    if constexpr (!F11_NOPL) {
      if constexpr (!F11_NOSC) f11_scatter(0);
      __syncwarp();
      f11_read(0);
    }
  }
  auto step = [&](const int s, const int n, const bool full = false) {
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
    if constexpr (LEAN && XJ == 2) {
#pragma unroll
      for (int i = 0; i < MT; i++) { const __nv_bfloat16* q = xcr + trow[i]; xv[0][i][0] = ldx(q); xv[0][i][1] = ldx(q + 8); }
      xcr += 64;
    } else if constexpr (XJ == 2 || (XJ == 3 && !NE)) loadx(0, n);
    // next-early: the next unit's loads go out before this unit's decode (XJ == 0: its x is taken first, load()
    // refills xv[s]; XJ == 3: its x is loaded right after the next unit's weights)
    uint4 cur[NE ? RT : 1][EH ? 4 : 3];
    if constexpr (NE) {
      if constexpr (!XJ) take_x();
#pragma unroll
      for (int r = 0; r < RT; r++) { cur[r][0] = wv[s][r][0]; cur[r][1] = wv[s][r][1]; cur[r][2] = wv[s][r][2]; if constexpr (EH) cur[r][EH ? 3 : 2] = wv[s][r][EH ? 3 : 2]; }
      if (full || n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }
      if constexpr (XJ == 3) loadx(0, n);
      if constexpr (!NOOP) order_point(m);
    }
    if constexpr (CP > 0) {
      asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint32_t sb = ring + ((n % CP) * RT + r) * SLB + lane * 16;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][0].x), "=r"(wv[s][r][0].y), "=r"(wv[s][r][0].z), "=r"(wv[s][r][0].w) : "r"(sb) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][1].x), "=r"(wv[s][r][1].y), "=r"(wv[s][r][1].z), "=r"(wv[s][r][1].w) : "r"(sb + 512) : "memory");
        if constexpr (F11) {   // code words: 8 B per lane at 1024, 4 B per lane at 1280
          uint32_t c0, c1, c2;
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(sb - lane * 8 + 1024) : "memory");
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(c2) : "r"(sb - lane * 12 + 1280) : "memory");
          wv[s][r][2] = make_uint4(c0, c1, c2, 0u);
        } else {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][2].x), "=r"(wv[s][r][2].y), "=r"(wv[s][r][2].z), "=r"(wv[s][r][2].w) : "r"(sb + 1024) : "memory");
        }
      }
    }
    uint32_t a[RT][16];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];
      if constexpr (F11) {
        // high bytes of the 8 groups (step st = q / 2, row g / g + 8 = q & 1): words A0 / A1 / B hold groups (st 0 / 1 / 2,
        // row g) in bits 0-1 + sign bit 7 and (same st, row g + 8) in bits 3-4 + sign in bit 2 of the next byte; st 3's
        // offsets sit in bits 5-6 of A0 (row g) / A1 (row g + 8), their signs in bits 5 / 6 of B
        const uint32_t cA0 = u_[2].x, cA1 = u_[2].y, cB = u_[2].z;
        uint32_t h[8];
        h[0] = (cA0 & 0x83838383u) + base4; h[1] = (__funnelshift_r(cA0, cA0, 3) & 0x83838383u) + base4;
        h[2] = (cA1 & 0x83838383u) + base4; h[3] = (__funnelshift_r(cA1, cA1, 3) & 0x83838383u) + base4;
        h[4] = (cB & 0x83838383u) + base4;  h[5] = (__funnelshift_r(cB, cB, 3) & 0x83838383u) + base4;
        h[6] = ((__funnelshift_r(cA0, cA0, 5) & 0x03030303u) + base4) | (__funnelshift_l(cB, cB, 2) & 0x80808080u);
        h[7] = ((__funnelshift_r(cA1, cA1, 5) & 0x03030303u) + base4) | (__funnelshift_l(cB, cB, 1) & 0x80808080u);
        // escapes: unit n's xor plane (read a step ago); then the next unit's records go into the other plane
#pragma unroll
        for (int q = 0; q < 8; q++) h[q] ^= xr[q];
        const uint32_t lgF[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
        const uint32_t lg8F[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
        if constexpr (F11S) {
#pragma unroll
          for (int st = 0; st < 4; st++) { h[2 * st] -= (lgF[st] >> 7) & 0x01010101u; h[2 * st + 1] -= (lg8F[st] >> 7) & 0x01010101u; }
        }
#pragma unroll
        for (int st = 0; st < 4; st++) {
          a[r][4 * st + 0] = prmt(lgF[st], h[2 * st], 0x5140);
          a[r][4 * st + 1] = prmt(lg8F[st], h[2 * st + 1], 0x5140);
          a[r][4 * st + 2] = prmt(lgF[st], h[2 * st], 0x7362);
          a[r][4 * st + 3] = prmt(lg8F[st], h[2 * st + 1], 0x7362);
        }
        continue;
      }
      const uint32_t lg[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
      const uint32_t lg8[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
      const uint32_t cw[4] = {u_[2].x, u_[2].y, u_[2].z, u_[2].w};
#pragma unroll
      for (int st = 0; st < 4; st++) {
        // D9 code bytes: bits 0-2 offset (row g), bit 7 its sign; bits 4-6 offset (row g + 8), its sign in bit 3 of the
        // next byte (cyclic), so a 4-bit rotate lines both sign sets up at bit 7: 9 ALU ops per 8 weights instead of 14
        uint32_t hg, hg8;
        if constexpr (AB_NODEC) {
          a[r][4 * st + 0] = lg[st]; a[r][4 * st + 1] = lg8[st]; a[r][4 * st + 2] = cw[st]; a[r][4 * st + 3] = lg[st] + cw[st];   // + (not ^): no plane cancels in the no-mma xor
          continue;
        }
        if constexpr (ALN) {   // base4 bytes have bits 0-2 and 7 clear: + == |
          hg = (cw[st] & 0x87878787u) | base4;
          if constexpr (ROT) {   // rot(c, 4) = hi(c m28) + lo(c m28), m28 = 2^28 (a parameter: stays IMAD)
            uint32_t lo_, ro_;
            asm("mul.lo.u32 %0, %1, %2;" : "=r"(lo_) : "r"(cw[st]), "r"(m28));
            asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(ro_) : "r"(cw[st]), "r"(m28), "r"(lo_));
            hg8 = (ro_ & 0x87878787u) | base4;
          } else {
            hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) | base4;
          }
        } else if (D9) {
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
      if constexpr (EH) {   // this unit's escapes (header loaded with it; the same for every lane)
        const uint4 hd = u_[EH ? 3 : 2];
        const uint32_t cnt = hd.x & 0xFFFFu;
        if (cnt) {
          const uint32_t rec7[7] = {hd.x >> 16, hd.y & 0xFFFFu, hd.y >> 16, hd.z & 0xFFFFu, hd.z >> 16, hd.w & 0xFFFFu, hd.w >> 16};
          const uint32_t b7e = base4 & 0x7Fu;
#pragma unroll
          for (int j = 0; j < 7; j++) {
            if ((uint32_t)j < cnt && lane == (int)(rec7[j] & 31u)) {
              const uint32_t e = (rec7[j] >> 5) & 31u, e7 = b7e + 8u - (rec7[j] >> 10), sh = (e & 1u) ? 24u : 8u;
#pragma unroll
              for (int q2 = 0; q2 < 16; q2++)
                if ((uint32_t)q2 == (e >> 1)) a[r][q2] = (a[r][q2] & ~(0x7Fu << sh)) | (e7 << sh);
            }
          }
        }
      }
    }
    if constexpr (FX) {
      if (n == 0) {
        const uint32_t cnt = __shfl_sync(0xffffffffu, fxw, 0);
        const uint32_t b7f = base4 & 0x7Fu;
        for (uint32_t j = 1; j <= cnt; j++) {      // uniform loop over the warp's escapes
          const uint32_t rr = __shfl_sync(0xffffffffu, fxw, j);
          if (g == (int)(rr & 7u)) {
            const uint32_t hbv = (rr >> 14) & 0xFFu, lbv = (rr >> 22) & 0xFFu, kk = (rr >> 4) & 1023u;
            const float wv_ = __uint_as_float(((hbv << 8) | lbv) << 16);
            const float vv_ = __uint_as_float(((((hbv & 0x80u) | b7f) << 8) | lbv) << 16);
            const int hh = (rr >> 3) & 1;
            const __nv_bfloat16* xk = x + (size_t)(kb0 + u0) * 64 + kk;
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
              for (int e = 0; e < 2; e++) {
                const int t = 8 * i + 2 * cc + e;
                if (t < m) {
                  unsigned short xs;
                  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(xk + (size_t)t * K));
                  const float xf = __uint_as_float((uint32_t)xs << 16);
                  acc[0][i][hh * 2 + e] = fmaf(xf, -vv_, fmaf(xf, wv_, acc[0][i][hh * 2 + e]));
                }
              }
          }
        }
      }
    }
    if constexpr (OPD) order_point(m);
    if (XJ == 1) loadx(0, n);
    if constexpr (!NE || XJ) take_x();
    if constexpr (CP > 0) {
      if (n + CP < nu) { if constexpr (LEAN) issue_wn(n + CP); else issue_w(n + CP); }   // the slot was read into registers above
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if constexpr (!NE) {
      if (full || n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }
      if constexpr (!NOOP) order_point(m);
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
      if constexpr (AB_NOESC) break;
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
        for (int i = 0; i < MT; i++) {
          if constexpr (AB_NOMMA) {   // keep the decode and x alive without the tensor core
            const uint32_t h = a[r][4 * st] ^ a[r][4 * st + 1] ^ a[r][4 * st + 2] ^ a[r][4 * st + 3] ^ b[i][2 * st] ^ b[i][2 * st + 1];
            acc[r][i][0] = __int_as_float(__float_as_int(acc[r][i][0]) ^ (int)(h & 0x0F0F0F0Fu));
          } else {
            mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
          }
        }
#ifdef RD_ER4
    if constexpr (VS) {   // this unit's escape records (sorted by unit; -1 ends the list)
      const uint32_t b7s = base4 & 0x7Fu;
      while (eidx < RD_ESR) {
        const uint32_t rec = __shfl_sync(0xffffffffu, er.x, eidx);
        if (rec == 0xFFFFFFFFu || (int)((rec >> 10) & 15u) != n) break;
        const int row16 = (int)(rec & 15u), col64 = (int)((rec >> 4) & 63u);
        const uint32_t hbv = (rec >> 14) & 0xFFu, lbv = (rec >> 22) & 0xFFu;
        const int L = (row16 & 7) * 4 + (col64 >> 4), s_ = (col64 & 15) >> 2, bb = col64 & 3, kh = bb >> 1, hf = bb & 1;
        const int jr = (row16 >> 3) + 2 * kh;
        const uint32_t wv = (hbv << 8) | lbv, nv = ((((hbv & 0x80u) | b7s) << 8) | lbv) ^ 0x8000u;
        const uint32_t pr = wv | (nv << 16);
        uint32_t A[4];
#pragma unroll
        for (int q = 0; q < 4; q++) A[q] = (lane == L && q == jr) ? pr : 0u;
        const bool bl = (lane & 3) == (col64 >> 4);
#pragma unroll
        for (int i = 0; i < MT; i++) {
          // x pick by a select tree on literal indices (a runtime-indexed pick sent b[][] to local memory)
          const uint32_t t0_ = kh ? b[i][1] : b[i][0], t1_ = kh ? b[i][3] : b[i][2];
          const uint32_t t2_ = kh ? b[i][5] : b[i][4], t3_ = kh ? b[i][7] : b[i][6];
          const uint32_t u0_ = (s_ & 1) ? t1_ : t0_, u1_ = (s_ & 1) ? t3_ : t2_;
          const uint32_t bx = (s_ & 2) ? u1_ : u0_;
          const uint32_t xh = hf ? (bx >> 16) : (bx & 0xFFFFu);
          const uint32_t bd = bl ? (xh | (xh << 16)) : 0u;
          mma16816(acc[0][i], A, kh ? 0u : bd, kh ? bd : 0u);
        }
        eidx++;
      }
    }
#endif
    // MINI: decode the mini rows (their words sit in registers since unit 0, so after the next unit's loads). Lane
    // (g < 2, cc) holds row g's 16 weights at k 16 cc .. 16 cc + 15 of this k-block (the k order of its x fragment):
    // low bytes lm, code nibbles (step 2q in the low, 2q + 1 in the high nibble of byte j of word q)
    uint32_t mb[MINI ? 8 : 1];
    if constexpr (MINI && (RD_MINI_ABL & 2)) {
#pragma unroll
      for (int q = 0; q < 8; q++) mb[q] = 0u;
    } else if constexpr (MINI) {
      const uint32_t ma[12] = {mall[0].x, mall[0].y, mall[0].z, mall[0].w, mall[1].x, mall[1].y, mall[1].z, mall[1].w,
                               mall[2].x, mall[2].y, mall[2].z, mall[2].w};
      const int srcl = (lane & 7) + 8 * (n & 3);
      uint32_t mw[6];
#pragma unroll
      for (int j = 0; j < 6; j++) mw[j] = __shfl_sync(0xffffffffu, n < 4 ? ma[j] : ma[6 + j], srcl);
      const uint32_t lm[4] = {mw[0], mw[1], mw[2], mw[3]}, cm[2] = {mw[4], mw[5]};
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const uint32_t ha = ((cm[q] & 0x07070707u) + base4) | ((cm[q] & 0x08080808u) << 4);
        const uint32_t hb_ = (((cm[q] >> 4) & 0x07070707u) + base4) | (cm[q] & 0x80808080u);
        mb[4 * q + 0] = prmt(lm[2 * q], ha, 0x5140); mb[4 * q + 1] = prmt(lm[2 * q], ha, 0x7362);
        mb[4 * q + 2] = prmt(lm[2 * q + 1], hb_, 0x5140); mb[4 * q + 3] = prmt(lm[2 * q + 1], hb_, 0x7362);
      }
    }
    if constexpr (MINI && !(RD_MINI_ABL & 1)) {
#pragma unroll
      for (int st = 0; st < 4; st++) {
        // A = x (tokens g / g + 8 = the n-tile 0 / 1 fragments), B = the mini rows: D[token][mini row 2 cc + e]
        const uint32_t am[4] = {b[0][2 * st], MT > 1 ? b[MT > 1 ? 1 : 0][2 * st] : 0u, b[0][2 * st + 1], MT > 1 ? b[MT > 1 ? 1 : 0][2 * st + 1] : 0u};
        mma16816(accm, am, mb[2 * st], mb[2 * st + 1]);
      }
    }
    // F11 planes: the next unit's escapes, after this unit's loads and mma were issued (off the critical path)
    if constexpr (F11 && !F11D && !F11_NOREC && !F11_NOPL) {
      if (n + 1 < nu) {
        if constexpr (!F11_NOSC) f11_scatter(n + 1);
        __syncwarp();
        f11_read(n + 1);
      }
    }
  };
  auto f11d_pass = [&]() {
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    uint32_t c0, c1;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(f11_rec) : "memory");
    const uint64_t c64 = ((uint64_t)c1 << 32) | c0;
    const uint32_t cnt = (uint32_t)(c64 >> (8 * g)) & 0xFFu;
    uint32_t pre = 0;
#pragma unroll
    for (int q = 0; q < 7; q++) pre += (q < g) ? (uint32_t)(c64 >> (8 * q)) & 0xFFu : 0u;
    const bool split = m <= 2;          // MT 1: only lanes cc == 0 own tokens; the 4 lanes of a group share the records
    const uint32_t j0 = split ? (uint32_t)cc : 0u, js = split ? 4u : 1u;
    const __nv_bfloat16* xb = x + (size_t)(kb0 + u0) * 64;
    float sc[MT][4];
#pragma unroll
    for (int i = 0; i < MT; i++) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
    for (uint32_t j = j0; j < cnt; j += js) {
      uint32_t r;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(f11_rec + 16 + 4 * (pre + j)) : "memory");
      const uint32_t hh = r & 1u, k = (r >> 1) & 0x1FFFu, sg = (r >> 21) & 1u, lbv = (r >> 22) & 0xFFu;
      const uint32_t e7 = (r >> 14) & 127u;
      const float wv = __uint_as_float(((sg << 15) | (e7 << 8) | lbv) << 16);
      const float vv = __uint_as_float(((sg << 15) | (b7 << 8) | lbv) << 16);
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int t = split ? e : 8 * i + 2 * cc + e;
          if (t < m) {
            unsigned short xs;
            asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(xb + (size_t)t * K + k));
            const float xf = __uint_as_float((uint32_t)xs << 16);
            float& d = sc[i][hh * 2 + e];
            d = fmaf(xf, wv, d);
            d = fmaf(xf, -vv, d);
          }
        }
    }
    if (split) {
#pragma unroll
      for (int q = 0; q < 4; q++) { sc[0][q] += __shfl_xor_sync(0xffffffffu, sc[0][q], 1); sc[0][q] += __shfl_xor_sync(0xffffffffu, sc[0][q], 2); }
      if (cc == 0) { acc[0][0][0] += sc[0][0]; acc[0][0][1] += sc[0][1]; acc[0][0][2] += sc[0][2]; acc[0][0][3] += sc[0][3]; }
    } else {
#pragma unroll
      for (int i = 0; i < MT; i++) { acc[0][i][0] += sc[i][0]; acc[0][i][1] += sc[i][1]; acc[0][i][2] += sc[i][2]; acc[0][i][3] += sc[i][3]; }
    }
  };
  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");
    if constexpr (PEEL) {
      if (!mw) {
#pragma unroll 2
        for (int n0 = 0; n0 < KUC - ST; n0 += ST) {
#pragma unroll
          for (int s = 0; s < ST; s++) { step(s, n0 + s, true); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }
#pragma unroll
        for (int s = 0; s < ST; s++) { step(s, KUC - ST + s); if constexpr (VEE) { if (KUC - ST + s == 0) ve_pass(); } }
        if constexpr (KUC == ST) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
      }
    } else if constexpr (UN2) {
      if (!mw) {
#pragma unroll 2
        for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
          for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }
      }
    } else {
#pragma unroll 1
    for (int n0 = 0; n0 < (mw ? 0 : KUC); n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
    }
    }
  } else {
    for (int n0 = 0; n0 < nu; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) {
        if (n0 + s >= nu) break;
        step(s, n0 + s);
        if constexpr (VEE) { if (n0 + s == 0) ve_pass(); }
      }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
    }
  }
#if defined(RD_PROBE_LATEWAIT) && defined(RD_ER4)
  if constexpr (AB_NOESC && !VE) { if (er.x == 0x7ffffffeu) never(); }   // probe: consume the record word after the loop
#endif
#ifdef RD_TL3
  RDT(6)   // (TL3 probes) loop end before the VE pass
#endif
  if constexpr (VE && !SWE && !VEE && !VS) {
#ifdef RD_ER4
    uint32_t vr = er.x;
    if constexpr (RS) {
      __syncwarp();
      mbar_wait_cl(rs_bar, 0);
      uint32_t t_;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(t_) : "r"(rs_slot) : "memory");
      vr = lane < RD_ESR ? t_ : 0xFFFFFFFFu;
    }
    const uint32_t valid = __ballot_sync(0xffffffffu, lane < RD_ESR && vr != 0xFFFFFFFFu);
    const int ne = __popc(valid);                    // records sit in lanes 0 .. ne - 1
    const uint32_t b7v = base4 & 0x7Fu;
    const __nv_bfloat16* xk0 = x + (size_t)(kb0 + u0) * 64;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
      uint32_t A[4];
      auto pairof = [&](uint32_t r) {               // (w, -v) as bf16x2: low half column 2j, high half column 2j + 1
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t w = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
        return w | (nv << 16);
      };
      const uint32_t pa = pairof(ra), pb = pairof(rb);
      A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
      A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
      A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
      A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
      const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int t = 8 * i + g;
        unsigned short xa = 0, xb = 0;
        if constexpr (VEP || VEG) {
          const uint32_t pv = ((j0 >> 3) & 1) ? vpx[1][i] : vpx[0][i];   // static indices: vpx stays in registers (a runtime index put it in local memory, so the VEP gather's stores waited for their DRAM loads)
          xa = (unsigned short)(pv & 0xFFFFu); xb = (unsigned short)(pv >> 16);
        } else {
          if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk0 + (size_t)t * K + ka));
          if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk0 + (size_t)t * K + kbb));
        }
        const uint32_t b0 = (uint32_t)xa | ((uint32_t)xa << 16), b1 = (uint32_t)xb | ((uint32_t)xb << 16);
        mma16816(acc[0][i], A, b0, b1);
      }
    }
#endif
  }
  if constexpr (BQ) {
#ifdef RD_ER4
    if (warp == NW + (SWE ? 1 : 0)) {   // BQ warp: combine of the CTA's extra-strip piece (in parallel with the SWE side warp)
      constexpr int SWT = MT * 8;
      float* sxs = (float*)((char*)red + smem_bytes(MT, WK, S, RT, CP, WR, OPT) + NW * MT * 32 * 16);   // [32][SWT] staged x
      int* srow = (int*)(sxs + 32 * SWT);
      float* sw_ = (float*)(srow + 32);
      float* snv = sw_ + 32;
      uint32_t bq_rec = 0xFFFFFFFFu;
      asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(bq_rec) : "l"(esc + (size_t)gridDim.x * NW * RD_ESR + (size_t)blockIdx.x * 32 + lane));
      unsigned short bqxs[SWT];
#pragma unroll
      for (int t = 0; t < SWT; t++) {
        bqxs[t] = 0;
        if (bq_rec != 0xFFFFFFFFu && t < m)
          asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(bqxs[t]) : "l"(x + (size_t)t * K + bq_kb * 64 + (int)((bq_rec >> 4) & 1023u)));
      }
      {
        asm volatile("bar.sync 7, %0;" :: "n"((BQX + 1) * 32) : "memory");
        const float4* bqs = (const float4*)((const char*)red + smem_bytes(MT, WK, S, RT, CP, WR, OPT));
        float4 sxv[MT];   // n-tile i, lane g 4 + cc: rows g / g + 8, tokens 8 i + 2 cc / + 1
#pragma unroll
        for (int i = 0; i < MT; i++) {
          sxv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int q = 0; q < BQX; q++) { const float4 u = bqs[(q * MT + i) * 32 + lane]; sxv[i].x += u.x; sxv[i].y += u.y; sxv[i].z += u.z; sxv[i].w += u.w; }
        }
        // the piece's escape records (32 slots per CTA after the main records; k from the piece's first column)
        const uint32_t* xrec = esc + (size_t)gridDim.x * NW * RD_ESR;
        const uint32_t rec = bq_rec;
        const int nrec = __popc(__ballot_sync(0xffffffffu, rec != 0xFFFFFFFFu));   // lanes 0 .. nrec - 1
        if (nrec > 0) {
          const uint32_t b7x = base4 & 0x7Fu;
          if (rec != 0xFFFFFFFFu) {
            const uint32_t hb = (rec >> 14) & 0xFFu, lb = (rec >> 22) & 0xFFu;
#pragma unroll
            for (int t = 0; t < SWT; t++) sxs[lane * SWT + t] = __uint_as_float((uint32_t)bqxs[t] << 16);
            srow[lane] = (int)(rec & 15u);
            sw_[lane] = __uint_as_float(((hb << 8) | lb) << 16);
            snv[lane] = __uint_as_float(((((hb & 0x80u) ^ 0x80u) << 8) | (b7x << 8) | lb) << 16);
          }
          __syncwarp();
          for (int j = 0; j < nrec; j++) {
            const int rw = srow[j];
            if (rw == g || rw == g + 8) {
#pragma unroll
              for (int i = 0; i < MT; i++) {
                const float x0 = sxs[j * SWT + 8 * i + 2 * cc], x1 = sxs[j * SWT + 8 * i + 2 * cc + 1];
                if (rw == g) { sxv[i].x += x0 * snv[j]; sxv[i].x += x0 * sw_[j]; sxv[i].y += x1 * snv[j]; sxv[i].y += x1 * sw_[j]; }
                else { sxv[i].z += x0 * snv[j]; sxv[i].z += x0 * sw_[j]; sxv[i].w += x1 * snv[j]; sxv[i].w += x1 * sw_[j]; }
              }
            }
          }
          __syncwarp();
        }
        // 64-bit words [12 strips][16 rows][16 tokens]: count (bits 56-63) + biased fixed-point sum (40 fractional bits,
        // bias 2^51 per contribution). One atom.add per element; the contributor that gets count 10 back holds the full
        // sum (no fence, no counter, no re-read), converts, stores, and re-zeroes the word for the next call. Integer adds:
        // exact and independent of the order (2^-40 resolution).
        unsigned long long* scr = (unsigned long long*)(xrec + (size_t)gridDim.x * 32) + bq_e * 256;
        const int row0 = (int)(gridDim.x + bq_e) * 16;
        unsigned long long olds[MT][4], adds[MT][4];
#pragma unroll
        for (int i = 0; i < MT; i++) {   // all atomics first (independent: one round trip for the warp)
          const float vv[4] = {sxv[i].x, sxv[i].y, sxv[i].z, sxv[i].w};
#pragma unroll
          for (int c4 = 0; c4 < 4; c4++) {
            const int r_ = g + ((c4 >> 1) << 3), t_ = 8 * i + 2 * cc + (c4 & 1);
            olds[i][c4] = 0ull;
            adds[i][c4] = (1ull << 56) + (unsigned long long)(__double2ll_rn((double)vv[c4] * 1099511627776.0) + (1ll << 51));   // 2^40
            if (t_ < m) asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(olds[i][c4]) : "l"(scr + r_ * 16 + t_), "l"(adds[i][c4]));
          }
        }
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int c4 = 0; c4 < 4; c4++) {
            const int r_ = g + ((c4 >> 1) << 3), t_ = 8 * i + 2 * cc + (c4 & 1);
            if (t_ < m && (olds[i][c4] >> 56) == 10ull) {   // the 11th contribution: old holds the other ten
              const long long tot = (long long)((olds[i][c4] & ((1ull << 56) - 1)) + (adds[i][c4] & ((1ull << 56) - 1))) - 11ll * (1ll << 51);
              const float v_ = (float)((double)tot * 9.094947017729282e-13);   // 2^-40
              out[(size_t)t_ * N + row0 + r_] = __float2bfloat16_rn(ALN ? v_ * osc : v_);
              asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(scr + r_ * 16 + t_), "l"(0ull) : "memory");
            }
          }
        __syncwarp();
      }
    }
#endif
  }
  if constexpr (SWE) {
#ifdef RD_ER4
    if (mw && warp == NW) {
      // side warp: every record of the CTA (warp q's records sit in lanes 0 .. n_q - 1 of its RD_ESR slots), compacted
      // 32 per round: lane j takes record r0 + j and stages its x[t][k] (all loads at once), row, w and -v in shared
      // memory; then lane t walks the round's records in order and adds x (-v) and x w into the cancel / escape sums
      // of token t (one writer per sum: no atomics, a fixed order; products exact in FP32, one nonzero term per
      // probe-row output)
      constexpr int SWT = MT * 8, SWN = WR * 16 * SWT;
      float* swc = (float*)((char*)red + red_bytes0(MT, WK, S, RT, WR, OPT));
      float* sxs = swc + 2 * SWN;                    // [32][SWT] staged x
      int* srow = (int*)(sxs + 32 * SWT);            // [32] rows, then [32] w, [32] -v (floats)
      float* sw_ = (float*)(srow + 32);
      float* snv = sw_ + 32;
      for (int i = lane; i < 2 * SWN; i += 32) swc[i] = 0.f;
      uint32_t rr[NW];
#pragma unroll
      for (int q = 0; q < NW; q++) {
        rr[q] = 0xFFFFFFFFu;
        if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(rr[q]) : "l"(esc + ((size_t)blockIdx.x * NW + q) * RD_ESR + lane));
      }
      int tot = 0;
#pragma unroll
      for (int q = 0; q < NW; q++) tot += __popc(__ballot_sync(0xffffffffu, rr[q] != 0xFFFFFFFFu));
      const uint32_t b7v = base4 & 0x7Fu;
      for (int r0 = 0; r0 < tot; r0 += 32) {
        const int pos = r0 + lane, nr = min(32, tot - r0);
        uint32_t rec = 0xFFFFFFFFu;
        int qq = 0, pre = 0;
#pragma unroll
        for (int q = 0; q < NW; q++) {
          const int nq = __popc(__ballot_sync(0xffffffffu, rr[q] != 0xFFFFFFFFu));
          const uint32_t v_ = __shfl_sync(0xffffffffu, rr[q], (pos - pre) & 31);
          if (pos >= pre && pos < pre + nq) { rec = v_; qq = q; }
          pre += nq;
        }
        __syncwarp();
        if (rec != 0xFFFFFFFFu) {
          const int wkq = WR > 1 ? qq / WR : qq, wrq = WR > 1 ? qq % WR : 0;
          const int kq = (kb0 + (wkq * KBc) / WK) * 64 + (int)((rec >> 4) & 1023u);
          const uint32_t hb = (rec >> 14) & 0xFFu, lb = (rec >> 22) & 0xFFu;
          unsigned short xs[SWT];
#pragma unroll
          for (int t = 0; t < SWT; t++) {
            xs[t] = 0;
            if (t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs[t]) : "l"(x + (size_t)t * K + kq));
          }
#pragma unroll
          for (int t = 0; t < SWT; t++) sxs[lane * SWT + t] = __uint_as_float((uint32_t)xs[t] << 16);
          srow[lane] = wrq * 16 + (int)(rec & 15u);
          sw_[lane] = __uint_as_float(((hb << 8) | lb) << 16);
          snv[lane] = __uint_as_float(((((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb) << 16);
        }
        __syncwarp();
        if (lane < m && lane < SWT) {
          for (int j = 0; j < nr; j++) {
            const int rw = srow[j];
            const float xv = sxs[j * SWT + lane];
            swc[rw * SWT + lane] += xv * snv[j];
            swc[SWN + rw * SWT + lane] += xv * sw_[j];
          }
        }
        __syncwarp();
      }
    }
#endif
  }
  if constexpr (MWX) {
    if (mw) {
      // mini warp mr: row 16 G + 2 blockIdx + mr of the permuted matrix (escape-free), units after the main stream
      // MW2: every unit of the warp's row is cp.async'ed into its own shared-memory slot at t = 0 (one commit group
      // per unit, so unit u is consumed as soon as it lands); m == 1 prefetches the next unit's x one step ahead
      constexpr int MWU = KUC * WK / 16;              // mini units per row (K / 1024; host-checked KB == KUC WK)
      const int mr = warp - NW;
      const size_t mainb = (size_t)gridDim.x * NW * ((size_t)KUC * UB + (ub0 - UB));
      const uint8_t* mp = w + mainb + ((size_t)blockIdx.x * 2 + mr) * MWU * 1536 + lane * 16;
      const uint32_t msm = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + NW * CP * RT * SLB
                           + mr * MWU * 1536 + lane * 16;
#pragma unroll
      for (int u = 0; u < MWU; u++) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(msm + u * 1536), "l"(mp + (size_t)u * 1536) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(msm + u * 1536 + 512), "l"(mp + (size_t)u * 1536 + 512) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(msm + u * 1536 + 1024), "l"(mp + (size_t)u * 1536 + 1024) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
      const uint32_t b7m = base4 & 0x7Fu;
      float am[MT * 8];
#pragma unroll
      for (int t = 0; t < MT * 8; t++) am[t] = 0.f;
      uint4 xn[4];
      if (m == 1) { const __nv_bfloat16* q = x + lane * 32; xn[0] = ldx(q); xn[1] = ldx(q + 8); xn[2] = ldx(q + 16); xn[3] = ldx(q + 24); }
#pragma unroll 1
      for (int u = 0; u < MWU; u++) {
        cp_wait_dyn(MWU - 1 - u);
        uint4 q0, q1, q2;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(msm + u * 1536) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(msm + u * 1536 + 512) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q2.x), "=r"(q2.y), "=r"(q2.z), "=r"(q2.w) : "r"(msm + u * 1536 + 1024) : "memory");
        const uint32_t lbw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w}, nbw[4] = {q2.x, q2.y, q2.z, q2.w};
        float wf[32];
#pragma unroll
        for (int j = 0; j < 32; j++) {
          const uint32_t lb = (lbw[j >> 2] >> (8 * (j & 3))) & 0xFFu, nb = (nbw[j >> 3] >> (4 * (j & 7))) & 0xFu;
          const uint32_t hb = ((nb & 8u) << 4) | ((nb & 7u) + b7m);
          wf[j] = __uint_as_float(((hb << 8) | lb) << 16);
        }
        const int kb_ = u * 1024 + lane * 32;
        if (m == 1) {
          const uint32_t xw[16] = {xn[0].x, xn[0].y, xn[0].z, xn[0].w, xn[1].x, xn[1].y, xn[1].z, xn[1].w,
                                   xn[2].x, xn[2].y, xn[2].z, xn[2].w, xn[3].x, xn[3].y, xn[3].z, xn[3].w};
          if (u + 1 < MWU) { const __nv_bfloat16* q = x + kb_ + 1024; xn[0] = ldx(q); xn[1] = ldx(q + 8); xn[2] = ldx(q + 16); xn[3] = ldx(q + 24); }
          float sacc = am[0];
#pragma unroll
          for (int j = 0; j < 16; j++) {
            sacc = fmaf(wf[2 * j], __uint_as_float(xw[j] << 16), sacc);
            sacc = fmaf(wf[2 * j + 1], __uint_as_float(xw[j] & 0xFFFF0000u), sacc);
          }
          am[0] = sacc;
        } else {
#pragma unroll
        for (int t = 0; t < MT * 8; t++) {
          if (t < m) {
            const __nv_bfloat16* q = x + (size_t)t * K + kb_;
            const uint4 xa = ldx(q), xb = ldx(q + 8), xc = ldx(q + 16), xd = ldx(q + 24);
            const uint32_t xw[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w, xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
            float sacc = am[t];
#pragma unroll
            for (int j = 0; j < 16; j++) {
              sacc = fmaf(wf[2 * j], __uint_as_float(xw[j] << 16), sacc);
              sacc = fmaf(wf[2 * j + 1], __uint_as_float(xw[j] & 0xFFFF0000u), sacc);
            }
            am[t] = sacc;
          }
        }
        }
      }
#pragma unroll
      for (int t = 0; t < MT * 8; t++) {
        float v_ = am[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v_ += __shfl_xor_sync(0xffffffffu, v_, o);
        if (lane == 0 && t < 16) mres_s[mr * 16 + t] = v_;
      }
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
    for (int i = 0; i < MT; i++) if (!mw) r4[warp * (RT * MT * 32) + (r * MT + i) * 32 + lane] = make_float4(acc[r][i][0], acc[r][i][1], acc[r][i][2], acc[r][i][3]);
  if constexpr (MINI) r4[NW * NI + warp * 32 + lane] = make_float4(accm[0], accm[1], accm[2], accm[3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  RDT(3)
#ifdef RD_TL2
  long long ck0_ = clock64();
#endif
  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if constexpr (SWE) {   // side warp sums: rows (strip-in-CTA r) 16 r + g / + 8, tokens 8 i + 2 cc / + 1
      constexpr int SWT = MT * 8, SWN = WR * 16 * SWT;
      const float* swc = (const float*)((const char*)red + red_bytes0(MT, WK, S, RT, WR, OPT));
      const int ln_ = idx & 31, i_ = (idx >> 5) % MT, r_ = (idx >> 5) / MT;
      const float* cn = swc + (r_ * 16 + (ln_ >> 2)) * SWT + 8 * i_ + 2 * (ln_ & 3);
      v.x += cn[0]; v.y += cn[1]; v.z += cn[8 * SWT]; v.w += cn[8 * SWT + 1];
      v.x += cn[SWN]; v.y += cn[SWN + 1]; v.z += cn[SWN + 8 * SWT]; v.w += cn[SWN + 8 * SWT + 1];
    }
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
#ifdef RD_TL2
    long long ck1_ = 0;
    if (idx == 0) { asm volatile("" :: "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)); ck1_ = clock64(); rd_tl[blockIdx.x * 8 + 6] = ck1_ - ck0_; }
#endif
    const int rA = (MINI || MWX) ? (int)rmA : row, rB = (MINI || MWX) ? (int)rmB : row + 8;   // MINI / MW: rows through the host table
    if constexpr (ALN) { v.x *= osc; v.y *= osc; v.z *= osc; v.w *= osc; }   // 2^-k: exact
    if (tok < m) { out[(size_t)tok * N + rA] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + rB] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + rA] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + rB] = __float2bfloat16_rn(v.w); }
#ifdef RD_TL2
    if (idx == 0) rd_tl[blockIdx.x * 8 + 7] = clock64() - ck1_;
#endif
  }
  if constexpr (MWX) {    // threads NI .. NI + 31: the mini warps' row sums (j < m: row 0, token j; m <= j < 2 m: row 1)
    const int j = (int)threadIdx.x - NI;
    if (j >= 0 && j < 2 * m && j < 32) {
      const int r_ = j / m, t = j % m;
      out[(size_t)t * N + (r_ ? rmB : rmA)] = __float2bfloat16_rn(mres_s[r_ * 16 + t]);
    }
  }
  if constexpr (MINI) {   // threads NI .. NI + 31: the mini rows (lanes cc == 0 hold rows 0 / 1 of tokens g, g + 8)
    const int j = (int)threadIdx.x - NI;
    if (j >= 0 && j < 32) {
      const float4* rm4 = r4 + NW * NI;
      float4 v = rm4[j];
#pragma unroll
      for (int q = 1; q < NW; q++) { const float4 u = rm4[q * 32 + j]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      if ((j & 3) == 0) {
        const int t = j >> 2;
        if (t < m) { out[(size_t)t * N + rmA] = __float2bfloat16_rn(v.x); out[(size_t)t * N + rmB] = __float2bfloat16_rn(v.y); }
        if (MT > 1 && t + 8 < m) { out[(size_t)(t + 8) * N + rmA] = __float2bfloat16_rn(v.z); out[(size_t)(t + 8) * N + rmB] = __float2bfloat16_rn(v.w); }
      }
    }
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
  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
  const int rs = (int)((base >> 8) & 0xFFFFFF);   // F11: bytes per warp record block
  const float osc = ldexpf(1.0f, -(int)((base >> 40) & 31));   // ALN: output scale 2^-k (k in base bits 40-44)
// D9 bit 5: compile-time unit count KB / (CS WK) (every warp the same; escape records issued first)
// (codes with bits >= 6 set only match the RDX list below)
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)                                                               \
  if ((D9 >> 6) == 0 && MT == mt && ST == stg && WK == wk && CS == cs && RT == rt && (D9 & 1) == d9 && ((D9 >> 1) & 1) == xj && \
      (((D9 >> 2) & 1) ? 32 / wk : 1) == ob && ((D9 >> 3) & 3) == cp &&                                               \
      (((D9 >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                               \
    auto kf = rd::kern<mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc>;                                                    \
    const int smem = (wk + cs - 1) * rt * mt * 32 * 16 + wk * cp * rt * 1536;                                       \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { kf<<<strips / rt, wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, 0, 1.0f, 0x10000000u); return; }        \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0, 1.0f, 0x10000000u);                                            \
    return;                                                                                                          \
  }
#define RDL6(mt, stg, wk, cs, rt, d9, xj, ob, cp) RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, 0)
#define RDL5(mt, stg, wk, cs, rt, d9, xj, ob) RDL6(mt, stg, wk, cs, rt, d9, xj, ob, 0)
#define RDL4(mt, stg, wk, cs, rt, d9, xj) RDL5(mt, stg, wk, cs, rt, d9, xj, 1)
#define RDLC(mt, stg, wk, cs, cp) RDL6(mt, stg, wk, cs, 1, 1, 0, 1, cp)
// D9 bit 2: occupancy mode, 32 warps per SM (launch bounds min blocks 32 / WK, so at most 64 registers per thread)
#define RDLO(mt, stg, wk, cs) RDL5(mt, stg, wk, cs, 1, 1, 0, 32 / wk)
#ifndef RD_NO_LEGACY   // configurations of earlier submissions (no candidate uses them since v50)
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
#endif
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
    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0) + ((opt_ & 4194304) ? 2 * (int)(KB / 16) * 1536 : 0) + ((opt_ & 128) ? wk * mt * 32 * 16 + 2560 : 0); \
    TORCH_CHECK(!(opt_ & (2048 | 16384)) || (rs > 0 && rs % 16 == 0 && KB / (cs * wk) <= 16), "rd F11 / ED: record block / units"); \
    const int strips_ = (opt_ & (2097152 | 4194304)) ? N / 18 : (opt_ & 128) ? strips - 12 : strips;   /* MINI / MW: 18 rows per CTA; BQ: 132 */ \
    TORCH_CHECK(strips_ % wr_ == 0, "rd: strips % WR");                                                              \
    TORCH_CHECK(!(opt_ & 128) || (strips == 144 && KB == 128 && (int)KB / (cs * wk) == kuc), "rd BQ: qkv 144 strips");  \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { kf<<<strips_ / wr_, wk * wr_ * 32 + ((opt_ & 4194304) ? 64 : 0) + ((opt_ & 8388608) ? 32 : 0) + ((opt_ & 128) ? 32 * (1 + BQX) : 0), smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs, osc, 0x10000000u); return; } \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim = dim3(wk * wr_ * 32 + ((opt_ & 8388608) ? 32 : 0)); lc.dynamicSmemBytes = smem; \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs, osc, 0x10000000u);                                           \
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
  RDX(1, 4, 8, 1, 16, 1059) RDX(2, 4, 4, 1, 4, 33)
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
#ifndef RD_NO_LEGACY
  RRL(1, 8, 8) RRL(1, 16, 8) RRL(1, 16, 4) RRL(1, 8, 4)
  RRL(2, 8, 8) RRL(2, 16, 8) RRL(2, 16, 4) RRL(2, 8, 4)
  RRL(4, 8, 8) RRL(4, 16, 8) RRL(4, 16, 4) RRL(4, 8, 4)
#endif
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
#ifndef RD_NO_LEGACY
  RRBL(1, 8, 8) RRBL(1, 16, 8) RRBL(1, 16, 4) RRBL(1, 8, 4)
  RRBL(2, 8, 8) RRBL(2, 16, 8) RRBL(2, 16, 4) RRBL(2, 8, 4)
  RRBL(4, 8, 8) RRBL(4, 16, 8) RRBL(4, 16, 4) RRBL(4, 8, 4)
#endif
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
// Hooks for embedding the kernel in a layer (programmatic dependent launch): the x producer runs LAYER_WAIT() before
// its first x load (x is the only input a previous kernel writes) and LAYER_TRIGGER() right after. Empty here.
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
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
#ifdef WQ_RELAXED
// relaxed: a consumer's slot release needs no release fence (the slot's LDS results are already consumed, its wgmma
// reads already retired by wgmma.wait_group); the default .release makes the arrive wait for the warp's in-flight wgmma
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
#else
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
#endif
#ifndef WQ_PSLEEP
#define WQ_PSLEEP 0
#endif
// producer polls: back off between failed try_waits so a waiting producer does not compete with the consumers
DEV void mbar_wait_p(uint32_t bar, uint32_t phase) {
  if constexpr (WQ_PSLEEP == 0) {
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
  } else {
    uint32_t ok;
    for (;;) {
      asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
      if (ok) break;
      __nanosleep(WQ_PSLEEP);
    }
  }
}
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
  int ri;                        // 1 (with so): each CTA's escape records sit right after its k-block-0 tile in the W
                                 // stream (step 0 = [G][WB + RECS], then [KB - 1][G][WB]): fetched next to that tile
                                 // instead of from a separate array that DRAM serves late (the stream's row hits first)
  uint32_t xtb;                  // bytes of one x tile: min(NT, ceil8(m)) rows x 128 (a box past m takes TMA's slow
                                 // out-of-bounds fill; rows >= m of a slot stay stale and only feed unstored outputs)
  __nv_bfloat16* out;            // [m, N] (the piecewise cluster epilogue stores directly)
};

template <int NT, int NWG, int CL, int WS, int XS, int KQ = 1, int WC = 0, int AL = 0, int GW = 1>
struct Geo {
  static constexpr int NCW = NWG * 4;
  static constexpr int XT = NT * 128;                   // x slot: NT tokens x 64 k bf16
  static constexpr int WB = NCW * 1536;                 // W slot: the row group's units of one k-block
  static constexpr int XR = XS * XT, WR = WS * WB * (WC ? KQ : 1) * GW;   // WC: every consumer warp owns WS unit slots; GW: k-blocks per W slot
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
template <int NT, int NCT, int NB = 0> struct RAc {
  static constexpr bool on = NT >= 192 || (NCT >= 16 && NT >= 96);
  static constexpr int prod = (on || NB) ? 128 : 64;   // NB: + 2 signaler warps (W, x)
  static constexpr int L = (65536 / (NCT * 32 + prod)) / 8 * 8;
  static constexpr int cons0 = L + ((L - 24) * 128 / (NCT * 32)) / 8 * 8;
  static constexpr int cons = cons0 > 256 ? 256 : cons0;
  static_assert(!on || (cons * NCT * 32 + 24 * 128 <= L * (NCT * 32 + 128)), "register split exceeds the launch allocation");
};
// DPX = DP + 10 (UB - 1): UB k-blocks per wgmma group (UB = 2: 8 wgmma per commit, so one warpgroup's per-group
// chain of barrier waits, loads and decode hides under the other's longer group; needs KBc % (UB KQ) == 0)
template <int NT, int NWG, int CL, int WS, int XS, int ABL = 0, int DPX = 2, int KQ = 1>
__global__ void __launch_bounds__(KQ * NWG * 128 + RAc<NT, KQ * NWG * 4, (DPX / 640) % 2>::prod, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p,
                                                          const __grid_constant__ CUtensorMap omap) {
  // DPX = DP + 10 (UB - 1) + 20 WC; WC: each consumer warp streams its own units through a cp.async ring of WS slots
  // (no W producer, no W mbarriers: a warp-local cp.async.wait_group replaces them)
  // DPX >= 40: x multicast (MC = 2): a cluster of 2 CTAs on adjacent row groups (same token tile, whole K) shares
  // every x tile; CTA r issues the tiles of k-blocks j with j % 2 == r into both CTAs' rings
  // DPX >= 80: the cluster receive buffer aliases the x ring (AL), freeing smem for deeper rings
  // DPX >= 160: ping-pong (PP): the two warpgroups of a K phase take turns issuing their wgmma groups (named barriers),
  // so one decodes its next k-block while the tensor pipe runs the other's group (in lockstep both decode at once and
  // the pipe idles for the whole decode chain)
  // DPX >= 320: look-ahead (LA): k-block j + 2's W wait and unit loads are issued right after k-block j + 1's decode,
  // a whole iteration before that unit is decoded (its LDS latency and the W barrier leave the per-k-block chain)
  // DPX >= 640: named-barrier signaling (NB): two signaler warps wait on the TMA full barriers and release the consumers
  // through hardware named barriers (one per ring slot), so no consumer polls an mbarrier in shared memory (under the
  // wgmma operand traffic a shared-memory poll takes 100-300 clk on the per-k-block chain)
  constexpr int NB = (DPX / 640) % 2;
  constexpr int LA = (DPX / 320) % 2, PP = (DPX / 160) % 2, AL = (DPX / 80) % 2, MC = (DPX / 40) % 2 + 1, DPX0 = DPX % 40;
  constexpr int DP = DPX0 % 10, UB = (DPX0 / 10) % 2 + 1, WC = DPX0 / 20;
  // DPX >= 1280: chunked W (WG): one bulk copy and one ring slot hold GW = 2 ^ ((DPX / 1280) % 4) consecutive k-blocks
  // of the CTA (24 KB at GW = 4, NWG = 1): many small 6 KB TMA copies stream measurably slower on the H200 (probe43b)
  constexpr int GW = 1 << ((DPX / 1280) % 4);
  static_assert(GW == 1 || (WC == 0 && !LA && !NB && !(ABL & 32768)), "chunked W: TMA ring, plain waits");
  static_assert(MC == 1 || (CL == 1 && XS % MC == 0 && UB == 1 && DP != 3), "multicast: CL 1, XS % MC == 0, plain loop");
  static_assert(!PP || (NWG == 2 && UB == 1 && DP != 3 && MC == 1 && !(ABL & 64)), "ping-pong: 2 warpgroups per phase, plain loop");
  static_assert(!LA || (UB == 1 && DP != 3 && WC == 0 && WS >= 3), "look-ahead: plain loop, TMA W ring of >= 3 slots");
  static_assert(!NB || (UB == 1 && DP != 3 && WC == 0 && MC == 1 && !PP && !(ABL & (64 | 16 | 32)) && XS + WS <= 14), "named-barrier signaling: plain loop, <= 14 slots");
  constexpr int XB = 2, WBI = 2 + XS;   // NB: named barrier ids of the x / W ring slots
  using GG = Geo<NT, NWG, CL, WS, XS, KQ, WC, AL, GW>;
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
  if (p.dbg && tid == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[blockIdx.x * 8 + 5] = sm_; }   // (timelines: SM id)
  const bool wprod = warp == NCT && lane == 0 && !(abl & 16), xprod = warp == NCT + 1 && lane == 0 && !(abl & 32);
  const size_t wstride = p.so ? (size_t)p.ngrp * CL * GG::WB * GW : (size_t)GG::WB * GW;   // per W chunk (GW k-blocks)
  const uint8_t* wsrc = p.so ? p.w + (size_t)(rg * CL + kp) * GG::WB * GW : p.w + ((size_t)rg * p.KB + kb0) * GG::WB;
  uint64_t pol = 0;
  // Each producer initializes its own ring's barriers and issues its first full ring of loads before the CTA-wide
  // sync, so DRAM latency overlaps the rest of the setup (a serial init of every barrier by one thread first, then the
  // first loads, cost ~0.3-0.5 us of startup; a per-thread parallel init with many fences was ~1 us worse).
  const size_t ri_g = (size_t)p.ngrp * CL, ri_c = (size_t)(rg * CL + kp);   // RI: W stream CTAs, this CTA's column
  auto wload = [&](const int j) {
    const int slot = j % WS;   // j: W chunk (GW k-blocks)
    mbar_expect_tx(s2u(&wfull[slot]), (abl & 8) ? 0 : GG::WB * GW);
    const uint8_t* src = !p.ri ? wsrc + (size_t)j * wstride
                       : j == 0 ? p.w + ri_c * (GG::WB + GG::RECS)
                                : p.w + ri_g * (GG::WB + GG::RECS) + ((size_t)(j - 1) * ri_g + ri_c) * GG::WB;
    if (!(abl & 8)) bulk_g2s_ef(wring + slot * GG::WB * GW, src, GG::WB * GW, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int j) {
    const int slot = j % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (abl & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, p.xtb);
    tma_2d(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, bar);
  };
  constexpr int WE = WQ_EARLY ? WS : 0, XE = (WQ_EARLY && MC == 1) ? XS : 0;   // loads issued before the sync
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW * GW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if (p.ri && !WC && WE > 0 && KBc > 0) wload(0);   // RI: tile 0, then its records from the next bytes
    if (!(abl & 16384)) {   // ablation 16384 (probe): no escape records at all (no bulk copy, no wait)
      mbar_expect_tx(s2u(recbar), GG::RECS);
      bulk_g2s(recs, p.ri ? p.w + ri_c * (GG::WB + GG::RECS) + GG::WB : (const uint8_t*)(p.esc + (size_t)(rg * CL + kp) * NCT * 40),
               GG::RECS, s2u(recbar));
    }
    if (!WC) for (int j = (p.ri && WE > 0) ? 1 : 0; j < WE && j < KBc / GW; j++) wload(j);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), NWG * MC); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    LAYER_WAIT();
    LAYER_TRIGGER();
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
    if constexpr (RAc<NT, NCT, NB>::on) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if constexpr (NB) {   // signalers: mirror the TMA full barriers onto the slots' named barriers
      constexpr int CNT = NCW * 32 + 32;
      if (warp == NCT + 2 || warp == NCT + 3) {
        const bool isw = warp == NCT + 2;
        const int S = isw ? WS : XS, id0 = isw ? WBI : XB;
        uint64_t* fb = isw ? wfull : xfull;
        for (int j = 0; j < KBc; j++) {
          mbar_wait(s2u(&fb[j % S]), (j / S) & 1);
          asm volatile("bar.arrive %0, %1;" :: "r"(id0 + j % S), "n"(CNT) : "memory");
        }
        return;
      }
    }
    if (wprod && !WC) {
      for (int j = WE; j < KBc / GW; j++) {
        if (j >= WS) mbar_wait_p(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
        wload(j);
      }
    } else if (MC > 1 && warp == NCT + 1) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's x barriers are initialized
      if (xprod) {
        // arm the first phase of every slot here; later phases are armed by this CTA's consumers when they free a slot
        for (int j = 0; j < XS && j < KBc; j++) mbar_expect_tx(s2u(&xfull[j]), p.xtb);
        for (int j = mr; j < KBc; j += MC) {
          const int slot = j % XS;
          if (j >= XS) mbar_wait(s2u(&xempty[slot]), ((j / XS) - 1) & 1);   // both CTAs freed the slot
          tma_2d_mc(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, s2u(&xfull[slot]), (uint16_t)((1u << MC) - 1));
        }
      }
    } else if (xprod) {
      for (int j = XE; j < KBc; j++) {
        if (j >= XS) mbar_wait_p(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
        xload(j);
      }
    }
    return;
  }
  if constexpr (RAc<NT, NCT, NB>::on) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RAc<NT, NCT, NB>::cons) : "memory");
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
#ifdef WQ_CLK
  // diagnostic: per-stage clock sums of this warp's main loop (CTA 0 writes them to dbg[32000 + 16 warp + stage])
  long long ck[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  long long tprev = clock64();
#define CK(k) { const long long t_ = clock64(); ck[k] += t_ - tprev; tprev = t_; }
#else
#define CK(k)
#endif
  auto ldw = [&](const int j) {   // waits for k-block j's weights and loads this warp's unit
    if constexpr (WC) {
      asm volatile("cp.async.wait_group %0;" :: "n"(WS - 1) : "memory");   // this lane's 48 B of the unit landed
      const uint32_t ua = wcring + (((j - q) / KQ) % WS) * 1536;
      wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024);
      return;
    }
    const int slot = (j / GW) % WS;
    if constexpr (NB) asm volatile("bar.sync %0, %1;" :: "r"(WBI + slot), "n"(NCW * 32 + 32) : "memory");
    else if (!(abl & (16 | 4096)) && !((abl & 32768) && (j & 1))) mbar_wait(s2u(&wfull[slot]), ((j / GW) / WS) & 1);
    const uint32_t ua = wring + (slot * GW + j % GW) * GG::WB + sw * 1536 + lane * 16;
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
    if (lane == 0 && !(abl & 16)) mbar_arrive(s2u(&wempty[(j / GW) % WS]));   // this warp's unit is in registers: the slot may refill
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
  auto prep = [&](const int j, uint32_t (&Ab)[16]) {
#ifdef WQ_CLK
    { const long long t_ = clock64(); ck[4] += t_ - tprev; tprev = t_; }
    dec(Ab, 0);
    asm volatile("" :: "r"(Ab[0]), "r"(Ab[1]), "r"(Ab[2]), "r"(Ab[3]), "r"(Ab[4]), "r"(Ab[5]), "r"(Ab[6]), "r"(Ab[7]));
    { const long long t_ = clock64(); ck[8] += t_ - tprev; tprev = t_; }
    dec(Ab, 1);
    asm volatile("" :: "r"(Ab[8]), "r"(Ab[9]), "r"(Ab[10]), "r"(Ab[11]), "r"(Ab[12]), "r"(Ab[13]), "r"(Ab[14]), "r"(Ab[15]));
    { const long long t_ = clock64(); ck[9] += t_ - tprev; tprev = t_; }
    fin(j, Ab);
#else
    dec(Ab, 0); dec(Ab, 1); fin(j, Ab);
#endif
  };
  // k-block jr's x slot is free in this CTA (one thread per warpgroup). MC: the slot's next tile comes from CTA
  // slot % MC: re-arm the local barrier for it (first warpgroup of the phase), then release the slot at the issuer.
  auto xrel = [&](const int jr) {
    const int s = jr % XS;
    if constexpr (MC == 1) {
      mbar_arrive(s2u(&xempty[s]));
    } else {
      if (jr + XS >= KBc) return;   // no later tile uses this slot
      if ((warp % NCW) < 4) mbar_expect_tx(s2u(&xfull[s]), p.xtb);
      if (s % MC == mr) mbar_arrive(s2u(&xempty[s]));
      else mbar_arrive_cl(s2u(&xempty[s]), (uint32_t)(s % MC));
    }
  };
  auto mma = [&](const int j, uint32_t (&Ab)[16]) {
    const int xs = j % XS;
    CK(5)
    if constexpr (NB) asm volatile("bar.sync %0, %1;" :: "r"(XB + xs), "n"(NCW * 32 + 32) : "memory");
    else if (!(abl & (32 | 8192)) && !((abl & 32768) && (j & 1))) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
    CK(0)
    const uint64_t d0 = make_desc(xring + xs * GG::XT);
    if constexpr ((abl & 64) && NWG > 1) asm volatile("bar.sync 2, %0;" :: "n"(NCW * 32) : "memory");   // warpgroups in lockstep
    if constexpr (PP) {   // my turn: warpgroup 0 after warpgroup 1's previous group, warpgroup 1 after warpgroup 0's group
      if (sw < 4) { if (j > q) asm volatile("bar.sync %0, 256;" :: "r"(3 + 2 * q) : "memory"); }
      else asm volatile("bar.sync %0, 256;" :: "r"(4 + 2 * q) : "memory");
    }
    wg_fence();
    if (!(abl & 1)) {
#pragma unroll
      for (int s = 0; s < 4; s++) wgmma_rs<NT>(acc, Ab + 4 * s, d0 + 2 * s, 1);
    } else {
      asm volatile("" :: "r"(Ab[0]), "r"(Ab[5]), "r"(Ab[10]), "r"(Ab[15]));
    }
    wg_commit();
    CK(1)
#ifdef WQ_CLK
#endif
    if constexpr (abl & (512 | 1024 | 2048)) {   // interference probes: extra smem loads / ALU ops / mbarrier polls per k-block
      uint32_t dz = (uint32_t)j;
      if constexpr (abl & 512) {
#pragma unroll
        for (int e = 0; e < 16; e++) dz ^= lds32(wring + ((lane * 4 + e * 128) & 4095));
      }
      if constexpr (abl & 1024) {
#pragma unroll
        for (int e = 0; e < 32; e++) asm volatile("add.u32 %0, %0, %1;" : "+r"(dz) : "r"(e + lane));
      }
      if constexpr (abl & 2048) {
#pragma unroll
        for (int e = 0; e < 8; e++) mbar_wait(s2u(recbar), 0);
      }
      asm volatile("" :: "r"(dz));
    }
    if constexpr (PP) {   // hand the turn over (warpgroup 1 skips its last: warpgroup 0 issues no group after it)
      if (sw < 4) asm volatile("bar.arrive %0, 256;" :: "r"(4 + 2 * q) : "memory");
      else if (j + KQ < KBc) asm volatile("bar.arrive %0, 256;" :: "r"(3 + 2 * q) : "memory");
    }
    wg_wait<DP - 1>();
    CK(2)
    if (j >= (DP - 1) * KQ && (tid & 127) == 0 && !(abl & 32)) xrel(j - (DP - 1) * KQ);   // that k-block retired
  };
  // software pipeline: this phase's next k-block is loaded, decoded and patched while the wgmma group of the current runs
  if (q < KBc) {
    ldw(q);
    WQ_TS(1)
    if (!(abl & (16 | 16384))) {   // the records come with the W producer (ablation 16: no producer, no escapes)
      mbar_wait(s2u(recbar), 0);
      const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
      myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    }
    prep(q, A[0]);
    if constexpr (LA) { if (q + KQ < KBc) ldw(q + KQ); }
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
        if constexpr (LA) {
          if (j + KQ < KBc) { prep(j + KQ, A[(u + 1) % DP]); CK(4) if (j + 2 * KQ < KBc) ldw(j + 2 * KQ); CK(3) }
        } else {
          if (j + KQ < KBc) { ldw(j + KQ); CK(3) prep(j + KQ, A[(u + 1) % DP]); CK(4) }
        }
      }
    }
  }
  }
#ifdef WQ_CLK
  if (blockIdx.x == 0 && lane == 0 && p.dbg)
    for (int k = 0; k < 12; k++) p.dbg[32000 + warp * 16 + k] = ck[k];
#endif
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
  X(16, 1, 11, 2, 4, 2, 1) X(16, 1, 6, 2, 4, 2, 1) X(16, 1, 3, 2, 4, 2, 1) X(32, 1, 2, 2, 4, 2, 1) X(16, 1, 2, 2, 4, 2, 1) \
  X(32, 1, 2, 4, 4, 2, 1) X(32, 1, 3, 2, 4, 2, 1) X(32, 1, 3, 4, 4, 2, 1) X(16, 1, 2, 4, 4, 2, 1) X(16, 1, 3, 4, 4, 2, 1)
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
  const int64_t DP = ((abl_dp >> 16) & 15 ? (abl_dp >> 16) & 15 : 2) + 20 * ((abl_dp >> 25) & 1) + 40 * ((abl_dp >> 26) & 1) + 80 * ((abl_dp >> 27) & 1) + 160 * ((abl_dp >> 29) & 1) + 320 * ((abl_dp >> 30) & 1) + 640 * ((abl_dp >> 31) & 1);   // DPX (+20 WC, +40 MC, +80 AL, +160 PP, +320 LA, +640 NB)
  const int64_t GS = (abl_dp >> 33) & 3;   // chunked W: 2^GS k-blocks per bulk copy / ring slot (DPX + 1280 GS)
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int64_t DPg = DP + 1280 * GS;
  wq::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB;
  p.ngrp = N / (64 * (int)NWG);
  p.base4 = (uint32_t)base * 0x01010101u;
  p.so = (int)((abl_dp >> 24) & 1);
  p.xpf = (int)((abl_dp >> 28) & 1);
  p.ri = (int)((abl_dp >> 32) & 1);
  TORCH_CHECK(!p.ri || p.so, "wq: inline records (RI) need the stream order (SO)");
  TORCH_CHECK(!GS || !p.ri, "wq: chunked W does not support inline records (RI)");
  for (int r = 0; GS && r < CL; r++) TORCH_CHECK((((r + 1) * KB) / CL - (r * KB) / CL) % (1 << GS) == 0, "wq: KBc % GW != 0");
  p.out = (__nv_bfloat16*)out.data_ptr();
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < (int)NT ? ((m + 7) & ~7) : (int)NT;   // x rows per tile (box): ceil8(m) when m < NT
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wq: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    // token rows of a store: ceil8(m) when m < NT (TMA clipping a box past m takes a slow path, like the x loads)
    cuuint32_t box[2] = {16, (cuuint32_t)(m < (int)NT ? ((m + 7) & ~7) : (int)NT)};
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
  if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && abl == ab && DPg == dp && KQ == kq) {             \
    using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, (dp / 80) % 2, 1 << ((dp / 1280) % 4)>;               \
    auto kf = wq::kern<nt, nwg, cl, ws, xs, ab, dp, kq>;                                                              \
    static bool init = false;                                                                                         \
    if (!init) {                                                                                                      \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                \
      if (cl * ((dp / 40) % 2 + 1) > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
      init = true;                                                                                                    \
    }                                                                                                                 \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4, (dp / 640) % 2>::prod); cfg.dynamicSmemBytes = GG::SMEM; cfg.stream = st;     \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl * ((dp / 40) % 2 + 1);         \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = cl * ((dp / 40) % 2 + 1) > 1 ? 1 : 0;                                        \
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
    using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, (dp / 80) % 2, 1 << ((dp / 1280) % 4)>;               \
    auto kf = wq::kern<nt, nwg, cl, ws, xs, 0, dp, kq>;                                                               \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                  \
    if (cl > 1) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                          \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(cl * 64); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4, (dp / 640) % 2>::prod); cfg.dynamicSmemBytes = GG::SMEM;               \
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
#ifdef R8_TL
// per-CTA globaltimer stamps (thread 0 = warp 0 lane 0): 0 start, 1 loads issued, 2 first unit decoded (its data has
// landed), 3 mma loop done, 4 VE done, 5 after the CTA barrier (slowest warp), 6 end; 7 = SM id
__device__ long long r8_tl[4096 * 8];
#define R8T(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); r8_tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define R8T(k)
#endif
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
// OB bit 3 (VE): escapes corrected after the loop by one mma per 8 records (records row | k << 4 | hb << 14 | low << 22,
// k within the warp's range; B = the (w, -v) bf16 pairs of the decoded and true weights at the record's row, A = x[token][k]
// in both k slots), so the unit loop carries no escape code
// OB bit 4 (RS, with VE): each warp's records arrive by one 64-byte TMA bulk copy (own mbarrier) and are read only after
// the loop: a register load of the scattered record words (which DRAM serves late) can share a scoreboard with the
// unit / x loads and hold up the first mma
// OB bit 5 (RI, with VE): records inline: w = [S8][NW][KU 1536 + 64] (each warp's units, then its 16 VE record words),
// loaded right after the units from the same DRAM span (a separate record array is a scattered side read that the
// stream's row hits starve; rd's VEI showed this on the H200)
// OB bit 6 (AC2): two accumulator chains (k-block 2u / 2u + 1 halves of every unit), summed before the CTA reduction: all
// of a warp's data lands at once, so the whole dependent mma chain sits after the last byte (16 mma at KU = 2)
template <int NW, int KU, int OB>
__global__ void __launch_bounds__(NW * 32, OB & 7) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                   __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                   int m, int N, int K, uint32_t base4) {
  constexpr bool VE = (OB >> 3) & 1;
  constexpr bool RS = VE && ((OB >> 4) & 1);
  constexpr bool RI = VE && ((OB >> 5) & 1);
  constexpr bool AC2 = (OB >> 6) & 1;
  static_assert(!(RS && RI), "r8: RS or RI");
  static_assert(!RS || R8_ESR == 16, "r8 RS: 16 records per warp (one 64-byte copy)");
  __shared__ __align__(16) float2 red[NW][32];
  __shared__ __align__(16) uint32_t rsrec[RS ? NW : 1][16];
  __shared__ __align__(8) uint64_t rsbar[RS ? NW : 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int strip = blockIdx.x;
  R8T(0)
#ifdef R8_TL
  if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); r8_tl[blockIdx.x * 8 + 7] = sm_; }
#endif
  const int KH = K / 128;                                     // units (k-block pairs) per strip
  const uint8_t* wb = RI ? w + ((size_t)strip * NW + warp) * (KU * 1536 + 64) : w + ((size_t)strip * KH + warp * KU) * 1536;
  const uint8_t* wl = wb + lane * 16;
  // escape records first (one word per lane), then every unit and its x at t = 0
  uint32_t er = 0xFFFFFFFFu;
  if constexpr (RS) {
    if (lane == 0) {
      const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&rsbar[warp]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], 64;" :: "r"(bar) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 64, [%2];"
                   :: "r"((uint32_t)__cvta_generic_to_shared(&rsrec[warp][0])), "l"(esc + ((size_t)strip * NW + warp) * R8_ESR), "r"(bar) : "memory");
    }
  } else if constexpr (!RI) {
    if (lane < R8_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(esc + ((size_t)strip * NW + warp) * R8_ESR + lane));
  }
  uint4 wv[KU][3];
#pragma unroll
  for (int u = 0; u < KU; u++) {
    const uint8_t* p = wl + (size_t)u * 1536;
    wv[u][0] = ldw(p); wv[u][1] = ldw(p + 512); wv[u][2] = ldw(p + 1024);
  }
  if constexpr (RI) { static_assert(R8_ESR == 16, "r8 RI: 16 records per warp"); if (lane < 16) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(wb + KU * 1536 + lane * 4)); }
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
  R8T(1)
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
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
#ifdef R8_TL
    if (u == 0) { asm volatile("" :: "r"(b[0]), "r"(b[15])); R8T(2) }
#endif
    while (!VE && (rnext & 0xFFu) == (uint32_t)u) {    // this unit's escapes: lane L, element e (register e >> 1, half e & 1)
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
      mma(AC2 ? acc2 : acc, xb[2 * s], xb[2 * s + 1], b[4 * s + 1], b[4 * s + 3]);
    }
  }
  R8T(3)
  if constexpr (VE) {
    if constexpr (RS) {
      __syncwarp();
      const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&rsbar[warp]);
      asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(bar) : "memory");
      er = lane < 16 ? rsrec[warp][lane] : 0xFFFFFFFFu;
    }
    const int ne = __popc(__ballot_sync(0xffffffffu, lane < R8_ESR && er != 0xFFFFFFFFu));
    const uint32_t b7v = base4 & 0x7Fu;
    const __nv_bfloat16* xw = x + (size_t)g * K + (size_t)warp * KU * 128;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, er, (j0 + c) & 31), rb = __shfl_sync(0xffffffffu, er, (j0 + c + 4) & 31);
      const bool va = j0 + c < ne, vb = j0 + c + 4 < ne;
      auto pairof = [&](uint32_t r) {   // (w, -v) as bf16x2: k slots 2 j, 2 j + 1
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t ww = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
        return ww | (nv << 16);
      };
      const uint32_t b0 = (va && (int)(ra & 7u) == g) ? pairof(ra) : 0u;
      const uint32_t b1 = (vb && (int)(rb & 7u) == g) ? pairof(rb) : 0u;
      unsigned short xa = 0, xb = 0;
      if (va && g < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xw + ((ra >> 4) & 1023u)));
      if (vb && g < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xw + ((rb >> 4) & 1023u)));
      mma(acc, (uint32_t)xa | ((uint32_t)xa << 16), (uint32_t)xb | ((uint32_t)xb << 16), b0, b1);
    }
  }
  // acc[0] = D[token g][row 2 c], acc[1] = D[g][2 c + 1] (acc[2..3]: tokens 8..15, zero)
  if constexpr (AC2) { acc[0] += acc2[0]; acc[1] += acc2[1]; }
#ifdef R8_TL
  asm volatile("" :: "f"(acc[0]), "f"(acc[1]));
#endif
  R8T(4)
  red[warp][lane] = make_float2(acc[0], acc[1]);
  __syncthreads();
  R8T(5)
  if (warp == 0) {
    float2 v = red[0][lane];
#pragma unroll
    for (int q = 1; q < NW; q++) { const float2 t = red[q][lane]; v.x += t.x; v.y += t.y; }
    if (g < m) {
      const __nv_bfloat162 o = __floats2bfloat162_rn(v.x, v.y);
      *(__nv_bfloat162*)(out + (size_t)g * N + strip * 8 + 2 * c) = o;
    }
  }
  R8T(6)
}
}  // namespace r8

#ifndef R8_LIST
#define R8_LIST(X) X(8, 4, 1) X(16, 2, 1) X(32, 1, 1) X(8, 4, 2) X(8, 4, 9) X(16, 2, 9) X(32, 1, 9) X(16, 2, 25) X(32, 1, 25) X(16, 2, 41) X(32, 1, 41) X(8, 4, 41) X(16, 2, 73) X(32, 1, 73) X(8, 4, 73) X(16, 2, 105) X(32, 1, 105)
#endif

#ifdef R8_TL
torch::Tensor r8_tl_get(int64_t n) {
  auto t = torch::empty({n * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  void* p_; cudaGetSymbolAddress(&p_, r8::r8_tl);
  cudaMemcpy(t.data_ptr(), p_, n * 8 * sizeof(long long), cudaMemcpyDeviceToDevice);
  return t;
}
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

// rtc2: router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]).
// rtc with a leaner pipeline: one warpgroup per CTA and no producer warp (thread 0 refills a stage right after the
// wgmma group that read it retired, so no empty barriers), the hi and lo tiles of a k-block in one TMA box (packed W
// [4 expert tiles][128 k-blocks][hi 64 rows | lo 64 rows][64 k]), and the cluster's K partials summed in fragment
// order: float4 slot v (= j * 128 + thread) is owned by rank v / OWN; every rank pushes the slots it does not own
// (st.async v4 on the owner's mbarrier) and adds the CS - 1 it receives for its own. Grid: token tiles x 4 expert tiles
// x CS (cluster along K). A = 64 experts of W (hi, lo), B = NT tokens of x: SS wgmma m64nNTk16.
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
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, float* __restrict__ out, int m,
     const __grid_constant__ CUtensorMap xmapt, int xtbt) {
  // xmapt / xtbt: the last token tile when it is partial (box = ceil8 of its rows: a box past m takes TMA's slow
  // out-of-bounds path); the rows past m in that stage stay stale and only feed outputs that are never stored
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
    const bool tl = t0 + NT > m;
    mbar_expect_tx(bar, tl ? (uint32_t)(GG::WT + xtbt) : (uint32_t)GG::STAGE);
    tma_2d(dst, &wmap, 0, (et * 128 + kb0 + s) * 128, bar);
    tma_2d(dst + GG::WT, tl ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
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
  const int mtiles = (m + (int)NT - 1) / (int)NT, rt = m - (mtiles - 1) * (int)NT, bt = rt < (int)NT ? ((rt + 7) & ~7) : (int)NT;
  CUtensorMap xmapt = bt < (int)NT ? rtc2_map(x.data_ptr(), m, K, bt, (int)PROMO) : xmap;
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
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, out.data_ptr<float>(), m, xmapt, bt * 128);             \
    TORCH_CHECK(e == cudaSuccess, "rtc2 launch: ", cudaGetErrorString(e));                                          \
    return;                                                                                                         \
  }
  RTC2L(64, 8, 8) RTC2L(64, 8, 6) RTC2L(64, 16, 8) RTC2L(64, 4, 8) RTC2L(32, 16, 4) RTC2L(32, 16, 8) RTC2L(32, 8, 8)
  RTC2L(16, 16, 4) RTC2L(16, 8, 8)
  TORCH_CHECK(false, "rtc2: no instantiation NT=", NT, " CS=", CS, " STG=", STG);
}

// rx: rd (register-direct 12-bit GEMV / skinny GEMM, src/rd.cu) with x resident in shared memory. The CTA's K slice of
// x (rb = ceil8(m) token rows per k-block, 128B swizzle) arrives by TMA at t = 0, issued before the weight loads so it
// is not queued behind them; the B fragments come from 2 conflict-free LDS.128 per token tile instead of L1-cached
// global loads. Units (rd stream order), escape records (RD_ER4, 16 per warp), decode (d9) and the reduction are rd's:
// CTA = WR strips x WK warps along K (warp = wk WR + wr), cluster of S CTAs along K with an owner-distributed sum, KU
// units per warp (compile time) with ST of them in flight in registers.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rx {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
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
// never taken; ends the basic block so the loads above issue where written (ptxas cannot prove it)
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}

template <int MT, int ST, int WK, int S, int WR, int KU>
__global__ void __launch_bounds__(WR * WK * 32, 1) kern(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ w,
                                                       __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                       int m, int N, int rb, uint32_t base4, int ri) {
  constexpr int NW = WK * WR;                 // warps per CTA
  constexpr int NI = WR * MT * 32;            // float4 slots of one CTA's partial sums
  constexpr int OWN = NI / S;                 // slots owned by each cluster rank
  constexpr int KBc = KU * WK;                // k-blocks of this CTA
  static_assert(NI % S == 0, "owner split");
  static_assert(KU % ST == 0, "whole ST groups");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t xs = s2u(smem);
  const int xbytes = KBc * rb * 128;
  float4* r4 = (float4*)(smem + xbytes);      // [WK][NI] partials, then (S > 1) [S - 1][OWN] received
  uint64_t* bars = (uint64_t*)(smem + xbytes + (WK * NI + (S - 1) * OWN) * 16);
  const uint32_t xbar = s2u(&bars[0]), rbar = s2u(&bars[1]);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, cc = lane & 3;
  const int wk = warp / WR;
  const int strip = (blockIdx.x / S) * WR, rank = blockIdx.x % S;
  const int kb0 = rank * KBc, u0 = wk * KU;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    mbar_init(xbar, 1);
    if (S > 1) { mbar_init(rbar, 1); mbar_expect_tx(rbar, (S - 1) * OWN * 16); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(xbar, (uint32_t)xbytes);
    for (int j = 0; j < KBc; j++) tma_2d(xs + j * rb * 128, &xmap, (kb0 + j) * 64, 0, xbar);
  }
  // escape records of this warp: lane i < 16 holds record i (seq | lane << 8 | elem << 13 | hb << 18). ri: the 16 words
  // sit right after the warp's unit 0 in the stream (step 0 = [G][1536 + 64], then [KU - 1][G][1536]) and are loaded
  // with it: a separate record array is a scattered side read that DRAM serves late, and the unit-0 patch waits for it
  const size_t gw = (size_t)blockIdx.x * NW + warp, G = (size_t)gridDim.x * NW;
  auto uptr = [&](const int n) -> const uint8_t* {   // this lane's 16 B of unit n
    return (ri ? (n == 0 ? w + gw * 1600 : w + G * 1600 + ((size_t)(n - 1) * G + gw) * 1536) : w + ((size_t)n * G + gw) * 1536) + lane * 16;
  };
  uint32_t er = 0xFFFFFFFFu;
  if (!ri && lane < 16) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(esc + gw * 16 + lane));
  order_point(m);
  // units in stream order [KU][G][1536] (G = gridDim.x NW warps)
  uint4 wv[ST][3];
#pragma unroll
  for (int s = 0; s < ST; s++) {
    const uint8_t* p = uptr(s);
    wv[s][0] = ldw(p); wv[s][1] = ldw(p + 512); wv[s][2] = ldw(p + 1024);
    if (s == 0 && ri && lane < 16) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(w + gw * 1600 + 1536 + lane * 4));
  }
  order_point(m);
  __syncthreads();                            // the x barrier is initialized before anyone waits on it
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er, 0);
  int eidx = 0;
  // B fragments: token row t = 8 i + g of k-block j holds its 16 B chunk c at chunk c ^ g (128B swizzle, t & 7 = g)
  const uint32_t xrow = xs + (uint32_t)(u0 * rb + g) * 128, ch0 = (uint32_t)((2 * cc) ^ g) << 4, ch1 = (uint32_t)((2 * cc + 1) ^ g) << 4;
  auto step = [&](const int s, const int n) {
    const uint32_t lg[4] = {wv[s][0].x, wv[s][0].y, wv[s][0].z, wv[s][0].w};
    const uint32_t lg8[4] = {wv[s][1].x, wv[s][1].y, wv[s][1].z, wv[s][1].w};
    const uint32_t cw[4] = {wv[s][2].x, wv[s][2].y, wv[s][2].z, wv[s][2].w};
    uint32_t a[16];
#pragma unroll
    for (int st = 0; st < 4; st++) {
      // d9 code bytes: bits 0-2 offset (row g), bit 7 its sign; bits 4-6 offset (row g + 8), its sign in bit 3 of the
      // next byte (cyclic): one 4-bit rotate lines both sign sets up at bit 7
      const uint32_t hg = (cw[st] & 0x87878787u) + base4;
      const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    if (n + ST < KU) {                        // the slot was decoded: refill it
      const uint8_t* p = uptr(n + ST);
      wv[s][0] = ldw(p); wv[s][1] = ldw(p + 512); wv[s][2] = ldw(p + 1024);
    }
    order_point(m);
    while ((rnext & 0xFFu) == (uint32_t)n) {  // escapes of this unit: the true high byte replaces the decoded one
      const uint32_t r0 = rnext;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t hbv = (r0 >> 18) & 0xFFu;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[q2] & 0xFFFF00FFu) | (hbv << 8));
      }
      eidx++;
      rnext = eidx < 16 ? __shfl_sync(0xffffffffu, er, eidx & 31) : 0xFFFFFFFFu;
    }
    if (n == 0) mbar_wait(xbar, 0);
    const uint32_t xb = xrow + (uint32_t)(n * rb) * 128;
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const uint4 x0 = lds128(xb + i * 1024 + ch0), x1 = lds128(xb + i * 1024 + ch1);
      const uint32_t b[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int st = 0; st < 4; st++) mma16816(acc[i], a + 4 * st, b[2 * st], b[2 * st + 1]);
    }
  };
#pragma unroll 1
  for (int n0 = 0; n0 < KU; n0 += ST) {
#pragma unroll
    for (int s = 0; s < ST; s++) step(s, n0 + s);
  }
  // reduce: r4[warp][i][lane] = r4[wk NI + (wr MT + i) 32 + lane]
#pragma unroll
  for (int i = 0; i < MT; i++) r4[warp * (MT * 32) + i * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = tid; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if constexpr (S > 1) {
      const int o = idx / OWN;
      if (rank != o) {
        uint32_t dst, bar;
        const uint32_t loc = s2u(r4 + WK * NI + (rank < o ? rank : rank - 1) * OWN + idx % OWN);
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
        continue;
      }
      mbar_wait_cl(rbar, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    // idx = (strip-in-CTA r, n-tile i, lane)
    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
  // no closing cluster barrier: an owner's receive barrier completes only after every push into it has landed
}
}  // namespace rx

static PFN_cuTensorMapEncodeTiled_v12000 rx_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

#ifndef RX_LIST   // (MT, ST, WK, CS, WR, KU): o m=8/16/32 (KB 16), unpooler m=16/32 (KB 64, cluster 2), pooler m=16 (KB 128, cluster 2)
#define RX_LIST(X) \
  X(1, 1, 8, 1, 4, 2) X(1, 1, 4, 1, 4, 4) X(2, 1, 8, 1, 4, 2) X(2, 2, 4, 1, 4, 4) X(4, 1, 4, 1, 4, 4) X(4, 2, 4, 1, 4, 4) \
  X(2, 2, 2, 2, 8, 16) X(4, 2, 2, 2, 8, 16) X(2, 2, 4, 2, 4, 16)
#endif

// units / esc: rd's (rd_run with RD_ER4, RD_ESR=16; units [KU][G][1536] in stream order, G = strips / WR * CS * WK * WR)
void rx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t WR_) {
  const int ri = (int)((WR_ >> 8) & 1);       // bit 8 of WR: inline records (w = the step-0 [G][1536 + 64] stream)
  const int64_t WR = WR_ & 255;
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int strips = N / 16, rb = (m + 7) / 8 * 8;
  TORCH_CHECK(rb <= 8 * MT && KB % (CS * WK) == 0 && strips % WR == 0, "rx: shape");
  const int KU = (int)(KB / (CS * WK));
  CUtensorMap xmap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = rx_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "rx: x tensor map failed ", (int)r);
  }
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
  auto st = at::cuda::getCurrentCUDAStream();
#define RXL(mt, stg, wk, cs, wr, ku)                                                                                 \
  if (MT == mt && ST == stg && WK == wk && CS == cs && WR == wr && KU == ku) {                                       \
    auto kf = rx::kern<mt, stg, wk, cs, wr, ku>;                                                                     \
    const int smem = 1024 + ku * wk * rb * 128 + (wk * wr * mt * 32 + (cs - 1) * (wr * mt * 32 / cs)) * 16 + 16;    \
    TORCH_CHECK(smem <= 232448, "rx: shared memory");                                                                \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                     \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / wr * cs)); lc.blockDim = dim3(wr * wk * 32); lc.dynamicSmemBytes = smem;   \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = cs > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wp, op, ep, m, N, rb, b4, ri);                                     \
    TORCH_CHECK(e == cudaSuccess, "rx launch: ", cudaGetErrorString(e));                                             \
    return;                                                                                                          \
  }
  RX_LIST(RXL)
  TORCH_CHECK(false, "rx: no instantiation MT=", MT, " ST=", ST, " WK=", WK, " CS=", CS, " WR=", WR, " KU=", KU);
}

// og (from scratch/agent_o, Oct 27): swap-AB SS-wgmma GEMM for the o projection: CTA = 64 weight rows x NT tokens over
// the whole K (no split-K), producer warp + STG-stage ring (W tile + x tile, 128B swizzle; WP=1: W pre-swizzled k-block
// tiles from prepare(), one 8 KB bulk copy per stage), bf16 epilogue via stmatrix.trans + TMA store. Needs m <= NT.
#ifndef OG_LIST
#define OG_LIST OGL(128, 1, 1, 8, 1, 0, 1, 1) OGL(128, 1, 1, 8, 0, 0, 1, 1) OGL(128, 1, 1, 9, 1, 0, 1, 1) OGL(256, 1, 1, 5, 1, 0, 1, 1)
#endif
// og: swap-AB SS-wgmma GEMM for the o projection (N = 8192, K = 1024): out[m, N] = x W^T, BF16 in, FP32 accumulate.
// CTA = MW x 64 weight rows (wgmma A, M = 64) x NT tokens (wgmma B) over the whole K: no split-K, no cross-CTA reduction.
// Consumer warpgroups = MW row blocks x NWG token blocks (TN = NT / NWG tokens each) x KQ k-phases (phase q takes
// k-blocks s = q mod KQ; phases 1.. add their partials into phase 0 through shared memory at the end). One producer
// warp issues a ring of STG stages (W tile + x tile, 128B swizzle; STG == KB issues everything at t = 0). W through a
// 2D tensor map (WP = 0) or prepacked per CTA in k-block order, pre-swizzled, one 8 KB bulk copy per stage (WP = 1).
// x box = ceil8(m) rows when m < NT (no TMA zero-fill path). Epilogue: stmatrix.trans into a bf16 tile [NT][64] (128B
// swizzle), one TMA store per row block (rows >= m clipped). Scalar bf16 epilogue stores made ptxas serialize the ring
// loop's wgmma (C7514): keep the epilogue in packed bf16x2 / stmatrix form. CL = 2 multicasts x halves across a CTA
// pair (exact, but slower on H100); MW = 2 (128-row CTAs) also slower. Tested configs: MW = CL = 1.
// abl (compile-time ablations): 1 all CTAs load CTA 0's W (L2-hot), 2 no wgmma, 4 no store, 8 no epilogue,
// 32 wait for store completion, 64 shuffle epilogue instead of stmatrix. Timeline stamps with -DOG_TL.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace og {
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
DEV void tma_2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"((uint64_t)src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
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
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DEV void mbar_arrive_remote(uint32_t bar, uint32_t rank) {
  uint32_t rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
}
DEV uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifdef OG_TL
#define TLON 1
#else
#define TLON 0
#endif
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// generated by gen_wg.py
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
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(acc));
}


template <int NT, int NWG, int KQ, int STG, int KB, int MW = 1>
struct Geo {
  static constexpr int TN = NT / NWG;                 // tokens per consumer warpgroup
  static constexpr int NCW = MW * NWG * KQ;           // consumer warpgroups
  static constexpr int THREADS = NCW * 128 + 32;      // + one producer warp
  static constexpr int WT = MW * 64 * 128;            // W tile: MW x 64 rows x 64 k
  static constexpr int XT = NT * 128;                 // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int OUT = MW * NT * 128;           // bf16 output tiles [MW][NT][64], 128B swizzle
  static constexpr int RED = (KQ - 1) * MW * NT * 64 * 4;  // fp32 partials of phases 1 .. KQ-1 (aliases the ring)
  static constexpr int A0 = RING > RED ? RING : RED;
  static constexpr bool SEP = 1024 + A0 + OUT + 2 * STG * 8 + 64 <= 232448;   // output tile after the ring
  static constexpr int OUT0 = SEP ? A0 : RED;         // else it aliases the ring after the partials
  static constexpr int BODY = SEP ? A0 + OUT : (RING > RED + OUT ? RING : RED + OUT);
  static constexpr int SMEM = 1024 + BODY + 2 * STG * 8 + 64;
  static_assert(TN % 16 == 0 && TN <= 256 && NT <= 256, "NT");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG <= KB && KB % KQ == 0, "STG");
};

template <int NT, int NWG, int KQ, int STG, int KB, int WP, int abl, int MW, int CL>
__global__ void __launch_bounds__(Geo<NT, NWG, KQ, STG, KB, MW>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
     const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes) {
  using GG = Geo<NT, NWG, KQ, STG, KB, MW>;
  constexpr int TN = GG::TN;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, r0 = cta * 64 * MW, lc = (abl & 1) ? 0 : cta, lr0 = lc * 64 * MW, ty = blockIdx.y, t0 = ty * NT;
  constexpr int PW = GG::NCW * 4;
  long long t_start = 0;
  if (TLON && dbg && tid == 0) t_start = gtime();
  if (warp == PW && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (!WP) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int s = 0; s < STG; s++) { mbar_init(s2u(&full[s]), 1); if (STG < KB) mbar_init(s2u(&empty[s]), MW * NWG * CL); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    // the first STG stages need no empty wait: issue them before the CTA barrier (with CL > 1 only the own W
    // tiles: the x halves are multicast into the partner, whose barriers must be initialised first)
    for (int s = 0; s < STG; s++) {
      const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE;
      mbar_expect_tx(bar, GG::WT + xbytes);
      if (WP) {
#pragma unroll
        for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
      } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
      if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
    }
  }
  if (CL > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp == PW && lane == 0) {
      const uint32_t rk = cta_rank();
      for (int s = 0; s < STG; s++) {
        const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE + GG::WT + rk * (xbytes / CL);
        tma_2d_mc(dst, &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
      }
    }
  } else {
    __syncthreads();
  }
  if (warp == PW) {
    if (STG < KB && lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int s = STG; s < KB; s++) {
        const int slot = s % STG;
        mbar_wait(s2u(&empty[slot]), ((s / STG) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
        mbar_expect_tx(bar, GG::WT + xbytes);
        if (WP) {
#pragma unroll
          for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
        } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
        if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
        else {
          const uint32_t rk = cta_rank();
          tma_2d_mc(dst + GG::WT + rk * (xbytes / CL), &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
        }
      }
    }
    return;
  }
  const int wg = warp >> 2, kq = wg / (NWG * MW), tq = (wg % (NWG * MW)) / MW, mw = wg % MW, ltid = tid & 127;
  float acc[TN / 2];
#pragma unroll
  for (int i = 0; i < TN / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int it = 0; it < KB / KQ; it++) {
    const int s = it * KQ + kq;
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    if (TLON && dbg && ltid == 0 && wg < 3) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 2 + wg * 16 + s % 16] = gtime();
    const uint32_t wa = sb + slot * GG::STAGE + mw * 8192, xa = sb + slot * GG::STAGE + GG::WT + tq * TN * 128;
    wg_fence();
    if (!(abl & 2)) {
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma_ss<TN>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), 1);
    }
    wg_commit();
    if (STG < KB) {
      wg_wait<1>();
      if (it > 0 && ltid == 0 && s - KQ < KB - STG) {
        const uint32_t eb = s2u(&empty[(s - KQ) % STG]);
        if (CL == 1) mbar_arrive(eb);
        else {
#pragma unroll
          for (int r = 0; r < CL; r++) mbar_arrive_remote(eb, r);
        }
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (TLON && dbg && ltid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 50 + wg] = gtime();
  if (KQ > 1) {
    named_sync(1, GG::NCW * 128);           // every warpgroup is done reading the ring
    float* red = (float*)smem;
    if (kq > 0) {
      float* p = red + ((size_t)(((kq - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
      for (int i = 0; i < TN / 2; i++) p[i * 128] = acc[i];
    }
    named_sync(1, GG::NCW * 128);
    if (kq > 0) return;
#pragma unroll
    for (int q = 1; q < KQ; q++) {
      const float* p = red + ((size_t)(((q - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
      for (int i = 0; i < TN / 2; i++) acc[i] += p[i * 128];
    }
  } else if (!GG::SEP) {
    named_sync(1, GG::NCW * 128);           // the output tile aliases the ring
  }
  // acc[4 j + c]: W row 16 w + l / 4 + 8 (c >> 1) of the tile, token tq TN + 8 j + 2 (l % 4) + (c & 1). Lanes l and l ^ 4
  // hold adjacent rows: swap one value so each lane packs two adjacent rows of one token into a bf16x2 store (scalar
  // bf16 stores of the accumulators make ptxas serialize the main loop's wgmma). Tile [NT][64], 128B swizzle.
  if (abl & 8) return;
  unsigned char* ot = smem + GG::OUT0 + mw * NT * 128;
  const int w4 = warp & 3, g = lane >> 2, odd = g & 1;
  if (abl & 64) {
#pragma unroll
  for (int j = 0; j < TN / 8; j++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float a0 = acc[4 * j + 2 * h], a1 = acc[4 * j + 2 * h + 1];      // row r, tokens t, t + 1
      const float rcv = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
      const float lo = odd ? rcv : a0, hi = odd ? a1 : rcv;                 // rows (r & ~1, r | 1)
      const int t = tq * TN + 8 * j + 2 * (lane & 3) + odd, r = 16 * w4 + (g & ~1) + 8 * h;
      uint32_t pk;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(hi), "f"(lo));
      *(uint32_t*)(ot + t * 128 + ((((r >> 3) ^ (t & 7)) << 4) | ((r & 7) << 1))) = pk;
    }
  }
  } else {
    // stmatrix .trans: matrices (rows 0-7 | 8-15 of the warp's 16 W rows) x (token blocks j, j + 1); lane l gives the
    // address of stored row (token) l & 7 of matrix l >> 3: 8 W rows = one 16 B chunk of the swizzled tile row
    const int mi = lane >> 3, rh = mi & 1, tb = mi >> 1, i8 = lane & 7;
#pragma unroll
    for (int j = 0; j < TN / 8; j += 2) {
      uint32_t p0, p1, p2, p3;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j + 0]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
      const int t = tq * TN + 8 * (j + tb) + i8;
      const uint32_t addr = s2u(ot) + t * 128 + (((2 * w4 + rh) ^ (t & 7)) << 4);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_sync(2, MW * NWG * 128);
  if (TLON && dbg && tid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 60] = gtime();
  if (tid == 0 && !(abl & 4)) {
#pragma unroll
    for (int q = 0; q < MW; q++)
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(r0 + 64 * q), "r"(t0), "r"(sb + GG::OUT0 + q * NT * 128) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    if (abl & 32) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    else asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (TLON && dbg) { dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64] = t_start; dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 1] = gtime(); }
  }
}
}  // namespace og

static PFN_cuTensorMapEncodeTiled_v12000 og_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap og_map(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool swz) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = og_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// w: BF16 [N, K] row-major (WP = 0) or packed [N / 64][KB][64 x 64 swizzled] (WP = 1); x: BF16 [m, K]; out: BF16 [m, N]
// m <= NT (one token tile); dbg: int64 [N / 64, 64] timestamps or an empty tensor
void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP,
            torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % (64 * MW) == 0 && K % 64 == 0 && (m <= NT || (MW > 1 && m % NT == 0)), "og: shape");
  // x box: ceil8(m) rows when m < NT (rows past the box stay stale and only feed output rows the store clips;
  // a box reaching past m makes TMA zero-fill, a slow path)
  const int xrows = m >= NT ? (int)NT : ((m + 7) / 8) * 8;
  TORCH_CHECK(CL == 1 || xrows == NT, "og: CL > 1 needs m == NT");
  CUtensorMap xmap = og_map(x.data_ptr(), m, K, 64, xrows / (int)CL, true);
  CUtensorMap wmap = WP ? xmap : og_map(w.data_ptr(), N, K, 64, 64 * (int)MW, true);
  CUtensorMap omap = og_map(out.data_ptr(), m, N, 64, (int)NT, true);
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define OGL(nt, nwg, kq, stg, wp, ab, mw, cl)                                                                                  \
  if (NT == nt && NWG == nwg && KQ == kq && STG == stg && WP == wp && abl == ab && MW == mw && CL == cl && K == 1024) {                                  \
    using GG = og::Geo<nt, nwg, kq, stg, 16, mw>;                                                                       \
    auto kf = og::kern<nt, nwg, kq, stg, 16, wp, ab, mw, cl>;                                                                   \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    cudaLaunchConfig_t lc{};                                                                                        \
    lc.gridDim = dim3(N / (64 * mw), (m + nt - 1) / nt); lc.blockDim = dim3(GG::THREADS); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaLaunchKernelEx(&lc, kf, xmap, wmap, omap, (const __nv_bfloat16*)w.data_ptr(), dp, xrows * 128);             \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "og launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  OG_LIST
  TORCH_CHECK(false, "og: no instantiation NT=", NT, " NWG=", NWG, " KQ=", KQ, " STG=", STG, " WP=", WP);
}

// rtws (from scratch/agent_router, Oct 27): rtw with hi and lo run as one wgmma (N = 2 NC over the packed tile), so
// x is read from shared memory once instead of twice; same packed W / tick / ready / epoch protocol as rtwp.
#ifndef RTWS_LIST
#define RTWS_LIST RTWL(128, 32, 8) RTWL(128, 16, 6) RTWL(64, 32, 8)
#endif
// agent_router rtws: rtw (src/rtw.cu snapshot) with the packed hi / lo W tile used as ONE wgmma B operand of N = 2 NC
// (rows 0..NC-1 hi, NC..2NC-1 lo of the same experts): one m64n(2NC)k16 per k16 step instead of two m64nNCk16 on the
// same x A tile, so x is read from shared memory once per k16 (rtw: twice). hi and lo columns of an expert sit in the
// same thread (columns c and c + NC), folded before the split-K fp32 red.add. Packed W only: [256/NC][128][2][NC][64].
// Router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]) on wgmma.
// CTA tile: MT tokens x NC experts x one range of KBC x k-blocks; every stage brings the x tile and the hi and lo W
// tiles of one k-block (TMA, 128B swizzle), and each consumer warpgroup (64 tokens) runs the hi and the lo wgmma on the
// same x descriptor, so x is read once for both parts. The KSPL K ranges of a tile are added with fp32 red.add straight
// into the output: the tile's K range 0 CTA zeroes its output block at the start and publishes the call epoch (its
// own call counter, as rt2), the other CTAs wait for that epoch before adding (they finish long after it is published).
// tick holds one call counter per CTA and ready one epoch per tile; both belong to one (MT, NC, KSPL) configuration.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtws {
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
     float* __restrict__ out, unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, int KSPL, int KBC, int pk,
     const __grid_constant__ CUtensorMap xmapt, int xtbt) {
  // xmapt / xtbt: the last token tile when it is partial (box = ceil8 of its rows: a box past m takes TMA's slow
  // out-of-bounds path); the rows past m in that stage stay stale and only feed outputs that are never stored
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
    const bool tl = t0 + MT > m;
    mbar_expect_tx(bar, tl ? (uint32_t)(xtbt + 2 * GG::WT) : (uint32_t)GG::STAGE);
    tma_2d(dst, tl ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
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
  float acc[NC];
#pragma unroll
  for (int i = 0; i < NC; i++) acc[i] = 0.f;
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
        wgmma_ss<2 * NC>(acc, make_desc(xa + k * 32), make_desc(ha + k * 32), (s | k) != 0);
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
      const int jl = j + NCH;   // the lo columns of the same experts
      if (t < m) red_v2(out + (size_t)t * 256 + e, acc[4 * j] + acc[4 * jl], acc[4 * j + 1] + acc[4 * jl + 1]);
      if (t + 8 < m) red_v2(out + (size_t)(t + 8) * 256 + e, acc[4 * j + 2] + acc[4 * jl + 2], acc[4 * j + 3] + acc[4 * jl + 3]);
    }
  }
}
}  // namespace rtws

static PFN_cuTensorMapEncodeTiled_v12000 rtws_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtws_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtws_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// hi, lo: BF16 [256, K]; x: BF16 [m, K]; out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles].
// Packed mode (lo empty): hi = [256 / NC][K / 64][2][NC][64] BF16 (hi and lo of a k-block adjacent, contiguous).
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,
             int64_t MT, int64_t NC, int64_t KSPL, int64_t STG) {
  const int pk = lo.numel() == 0 ? 1 : 0;
  TORCH_CHECK(pk, "rtws: packed W only (lo must be empty)");
  const int m = x.size(0), K = x.size(1);
  const int KB = K / 64, KBC = KB / (int)KSPL;
  TORCH_CHECK(KB % KSPL == 0, "rtw: K must split into KSPL ranges of whole k-blocks");
  const int mtiles = (m + (int)MT - 1) / (int)MT, tiles = mtiles * (256 / (int)NC), G = tiles * (int)KSPL;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= tiles, "rtw: tick / ready too small");
  CUtensorMap xmap = rtws_map(x.data_ptr(), m, K, (int)MT);
  const int rt = m - (mtiles - 1) * (int)MT, bt = rt < (int)MT ? ((rt + 7) & ~7) : (int)MT;
  CUtensorMap xmapt = bt < (int)MT ? rtws_map(x.data_ptr(), m, K, bt) : xmap;
  CUtensorMap hmap = pk ? rtws_map(hi.data_ptr(), (int)hi.numel() / 64, 64, 2 * (int)NC) : rtws_map(hi.data_ptr(), 256, K, (int)NC);
  CUtensorMap lmap = pk ? hmap : rtws_map(lo.data_ptr(), 256, K, (int)NC);
  auto st = at::cuda::getCurrentCUDAStream();
#define RTWL(mt, nc, stg)                                                                                          \
  if (MT == mt && NC == nc && STG == stg) {                                                                         \
    using GG = rtws::Geo<mt, nc, stg>;                                                                               \
    auto kf = rtws::kern<mt, nc, stg>;                                                                               \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, (mt / 64 + 1) * 128, GG::SMEM, st>>>(xmap, hmap, lmap, out.data_ptr<float>(), (unsigned*)tick.data_ptr(),  \
                                                 (unsigned*)ready.data_ptr(), m, (int)KSPL, KBC, pk, xmapt, bt * 128); \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtw launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  RTWS_LIST
  TORCH_CHECK(false, "rtws: no instantiation for MT=", MT, " NC=", NC, " STG=", STG);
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
// HZC bit 0: hi zero code; bit 2: lo without the zero code (host split_nz: no zeros at all); bit 1: ordered loads (signs, x, nibbles, L hi, L lo) and the hi pass before the lo pass, so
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
      const uint32_t hb = h ? hbyte<(HZC & 4) ? 0 : 1>(nb, b4l, sg) : hbyte<HZC & 1>(nb, b4h, sg);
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
// 4096 owners spin with test_wait instead of try_wait; 8192 hi zero code (nibble 0 = exact zero in the hi matrix, which
// random weights hit ~1 seed in 6: the judge's own weights skipped every rqzc candidate in some runs); 16384 signs first (sign words, x, then the units in order, an order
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
  constexpr int HZC = (OPT & 8192) ? 2 : 0;   // 8192: hi nibble 0 = exact zero (pack_z13(.., hi_zero_code=True))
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
      else z13_decode<HZC>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4h);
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
#define RQ_Z1_LIST X(16, 1) X(16, 4)
#endif
#ifndef RQ_ZC_LIST   // (MT, S, WK, P, OPT, WR, MINB)
#define RQ_ZC_LIST X(1, 16, 8, 4, 4224, 1, 3) X(1, 8, 16, 4, 128, 1, 2) X(1, 16, 8, 4, 128, 1, 3) X(2, 16, 8, 4, 136, 1, 3) \
  X(2, 16, 8, 4, 2176, 1, 3) X(4, 16, 8, 8, 2432, 1, 3) \
  X(1, 16, 8, 4, 12416, 1, 3) X(1, 16, 8, 4, 8320, 1, 3) X(2, 16, 8, 4, 8328, 1, 3) X(2, 16, 8, 4, 10368, 1, 3) X(4, 16, 8, 8, 10624, 1, 3) \
  X(1, 16, 8, 4, 4096, 1, 3) X(1, 16, 8, 4, 0, 1, 3) X(2, 16, 8, 4, 8, 1, 3) X(2, 16, 8, 4, 2048, 1, 3) X(4, 16, 8, 8, 2304, 1, 3)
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

// rtx (agent_router3, Oct 27): router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo,
// FP32 accumulation, out FP32 [m, 256]) with W as the wgmma A operand and x as B (N = NT tokens, up to 256), so the
// tensor cores run wide tiles and shared memory is read ~2x less per MAC than with x as A (rtw / rtws).
// A per k-block: ES = 0: 64 experts as two A tiles (hi rows, lo rows; two wgmma into one accumulator);
//                ES = 1: 32 experts interleaved in ONE 64-row A tile: rows 16 g + q = hi, 16 g + 8 + q = lo of expert
//                8 g + q (q < 8), so every thread holds the hi and the lo accumulator of one expert (wgmma D rows r and
//                r + 8 of a warp) and adds them in registers at the end.
// A 5th warp (helper) takes the call epoch, zeroes the output block (K range 0) and publishes the epoch, or polls it
// (other K ranges), during the mainloop; the epilogue only waits on its shared-memory barrier.
// Grid: token tiles x expert tiles x KS K ranges of KBC k-blocks (consecutive blockIdx = K ranges of one tile), one
// warpgroup per CTA, no clusters. Thread 0 issues every stage's TMA (x box + packed W box) and refills a stage as soon
// as the wgmma group that read it retired. Epilogue: the partial tile is staged in shared memory (128B-swizzled
// [rows][32 experts] fp32 boxes) and added into out with TMA bulk tensor reduce-adds (cp.reduce.async.bulk.tensor
// .add.f32, done in L2), each K range starting at a different chunk so the KS CTAs of a tile do not queue on the same
// lines. The tile's K range 0 CTA zeroes its output block at the start and publishes the call epoch (per-CTA call
// counter, as rtw); the other CTAs wait for the epoch before their reduce (published long before they get there).
// x rows past m (partial last token tile) only feed partial rows that the TMA reduce clips (out-of-bounds rows).
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtx {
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
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// D[64 x N] += A[64 x 16] (smem) * B[16 x N] (smem), fp32 accumulate, bf16 inputs, both K-major
template <int N> DEV void wgmma_ss(float* d, uint64_t a, uint64_t b);
#define RTX_WG_REGS8(o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), "+f"(d[o + 7])
template <> DEV void wgmma_ss<64>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0; }"
               : RTX_WG_REGS8(0), RTX_WG_REGS8(8), RTX_WG_REGS8(16), RTX_WG_REGS8(24) : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0; }"
               : RTX_WG_REGS8(0), RTX_WG_REGS8(8), RTX_WG_REGS8(16), RTX_WG_REGS8(24), RTX_WG_REGS8(32), RTX_WG_REGS8(40),
                 RTX_WG_REGS8(48), RTX_WG_REGS8(56)
               : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<256>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
               "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, "
               "%88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, "
               "%110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, 1, 1, 1, 0, 0; }"
               : RTX_WG_REGS8(0), RTX_WG_REGS8(8), RTX_WG_REGS8(16), RTX_WG_REGS8(24), RTX_WG_REGS8(32), RTX_WG_REGS8(40),
                 RTX_WG_REGS8(48), RTX_WG_REGS8(56), RTX_WG_REGS8(64), RTX_WG_REGS8(72), RTX_WG_REGS8(80), RTX_WG_REGS8(88),
                 RTX_WG_REGS8(96), RTX_WG_REGS8(104), RTX_WG_REGS8(112), RTX_WG_REGS8(120)
               : "l"(a), "l"(b));
}

template <int NT, int ES, int KBC, int STG>
struct Geo {
  static constexpr int E = ES ? 32 : 64;               // experts per CTA
  static constexpr int ETL = 256 / E;                  // expert tiles
  static constexpr int WR = ES ? 64 : 128;             // packed W rows per k-block (stacked: 64; hi 64 + lo 64)
  static constexpr int WT = WR * 128;                  // W bytes per k-block
  static constexpr int XT = NT * 128;                  // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int OUTB = E * NT * 4;              // staged partial: [E / 32 halves][NT rows][32 experts] fp32
  static constexpr int EPI = OUTB;                     // epilogue area (aliases the ring)
  static constexpr int AREA = RING > EPI ? RING : EPI;
  static constexpr int SMEM = 1024 + AREA + (STG + 2) * 8 + 64;
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG <= KBC, "ring deeper than the K range");
};

// tl (optional, may be null): per-CTA globaltimer stamps [8]: 0 start, 1 first stage landed, 2 last stage landed,
// 3 mainloop done, 4 staged, 5 epoch seen, 6 reduce complete
template <int NT, int ES, int KBC, int STG>
__global__ void __launch_bounds__(160, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
     float* __restrict__ out, unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, int KS,
     const __grid_constant__ CUtensorMap xmapt, int xtbt, long long* __restrict__ tl, int abl, int opt) {
  // abl (diagnostics, inexact): 1 no wgmma, 2 no epilogue (no reduce), 4 no x loads, 8 no W loads
  // opt: bits 0-3 log2(rows per reduce chunk) (0 = 5: 32 rows), bit 4 x box before the W box
  using GG = Geo<NT, ES, KBC, STG>;
  constexpr int E = GG::E;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::AREA);
  uint64_t* epb = full + STG;                  // the helper warp saw this call's epoch (the output block is zeroed)
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const int ks = blockIdx.x % KS, tile = blockIdx.x / KS;
  const int et = tile % GG::ETL, t0 = (tile / GG::ETL) * NT, e0 = et * E, kb0 = ks * KBC;
  const bool tl_ = tl != nullptr;
  if (tl_ && tid == 0) tl[blockIdx.x * 8 + 0] = gtime();
  const bool tail = t0 + NT > m;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
    const uint32_t xb = (abl & 4) ? 0u : (tail ? (uint32_t)xtbt : (uint32_t)GG::XT), wb = (abl & 8) ? 0u : (uint32_t)GG::WT;
    if (xb + wb == 0) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); return; }
    mbar_expect_tx(bar, xb + wb);
    if (xb && (opt & 16)) tma_2d(dst + GG::WT, tail ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
    if (wb) tma_2d(dst, &wmap, 0, (et * 128 + kb0 + s) * GG::WR, bar);
    if (xb && !(opt & 16)) tma_2d(dst + GG::WT, tail ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int i = 0; i < STG; i++) mbar_init(s2u(&full[i]), 1);
    mbar_init(s2u(epb), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG; s++) issue(s);
  }
  __syncthreads();
  if (w == 4) {
    // helper warp: call epoch (per-CTA counter, no contention); K range 0 zeroes the output block and publishes the
    // epoch, the other K ranges poll for it; then arrive on epb
    unsigned ep = 0;
    if (l == 0) ep = atomicAdd(tick + blockIdx.x, 1u) + 1u;
    ep = __shfl_sync(0xffffffffu, ep, 0);
    if (ks == 0) {
      const int rows = min(NT, m - t0);
      for (int q = l; q < rows * (E / 4); q += 32) {
        const int t = q / (E / 4), c4 = q % (E / 4);
        *(float4*)(out + (size_t)(t0 + t) * 256 + e0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncwarp();
      if (l == 0) {
        __threadfence();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(ep) : "memory");
      }
    } else if (l == 0) {
      unsigned v;
      long long spins = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
        if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
      } while ((int)(v - ep) < 0);
    }
    if (l == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epb)) : "memory");
    return;
  }
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < KBC; s++) {
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    if (tl_ && tid == 0 && s == 0) tl[blockIdx.x * 8 + 1] = gtime();
    if (tl_ && tid == 0 && s == KBC - 1) tl[blockIdx.x * 8 + 2] = gtime();
    const uint32_t wa = sb + slot * GG::STAGE, xa = wa + GG::WT;
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    wg_fence();
    if (!(abl & 1)) {
#pragma unroll
      for (int k = 0; k < 4; k++) {
        wgmma_ss<NT>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32));
        if (!ES) wgmma_ss<NT>(acc, make_desc(wa + 64 * 128 + k * 32), make_desc(xa + k * 32));
      }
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
  if (tl_ && tid == 0) tl[blockIdx.x * 8 + 3] = gtime();
  if (abl & 2) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 2; i++) a += acc[i];
    if (a == -1.2345f) out[tid] = a;   // never: keeps the accumulators live
    return;
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");   // every stage consumed: the ring becomes the epilogue area
  float* stg = (float*)smem;
  if (ES) {
    // d[4j + c] (row 16 w + l / 4: hi) + d[4j + 2 + c] (row + 8: lo) = expert 8 w + l / 4, token 8 j + 2 (l % 4) + c
#pragma unroll
    for (int j = 0; j < NT / 8; j++)
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int e = 8 * w + (l >> 2), t = 8 * j + 2 * (l & 3) + c, ch = e >> 2;
        stg[t * 32 + ((ch ^ (t & 7)) << 2) + (e & 3)] = acc[4 * j + c] + acc[4 * j + 2 + c];
      }
  } else {
    // d[4j + r]: expert row 16 w + l / 4 + 8 (r >> 1), token 8 j + 2 (l % 4) + (r & 1); staged at
    // [hf][t][32] with the 16 B chunk (e % 32) / 4 swizzled by t % 8 (the tensor map's 128B swizzle)
#pragma unroll
    for (int j = 0; j < NT / 8; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int e = 16 * w + (l >> 2) + 8 * (r >> 1), t = 8 * j + 2 * (l & 3) + (r & 1);
        const int hf = e >> 5, ch = (e & 31) >> 2;
        stg[hf * NT * 32 + t * 32 + ((ch ^ (t & 7)) << 2) + (e & 3)] = acc[4 * j + r];
      }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (tid == 0) {
    if (tl_) tl[blockIdx.x * 8 + 4] = gtime();
    mbar_wait(s2u(epb), 0);   // the output block is zeroed for this call (helper warp)
    asm volatile("fence.proxy.async.global;" ::: "memory");
    if (tl_) tl[blockIdx.x * 8 + 5] = gtime();
    const int RB = (opt & 15) ? 1 << (opt & 15) : 32, NRB = NT / RB, NCH = (E / 32) * NRB;   // RB = the omap box rows
    const int rot = ks % NCH;
    for (int i = 0; i < NCH; i++) {
      const int q = (i + rot) % NCH, hf = q / NRB, rb = q % NRB;
      if (t0 + rb * RB >= m) continue;   // chunk entirely past m
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(e0 + 32 * hf), "r"(t0 + rb * RB), "r"(s2u(stg + hf * NT * 32 + rb * RB * 32))
                   : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    if (tl_) tl[blockIdx.x * 8 + 6] = gtime();
  }
}

}  // namespace rtx

static PFN_cuTensorMapEncodeTiled_v12000 rtx_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtx_map(CUtensorMapDataType dt, const void* ptr, int64_t rows, int64_t cols, int esize, int box_c,
                           int box_r, int promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * esize};
  cuuint32_t box[2] = {(cuuint32_t)box_c, (cuuint32_t)box_r};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtx_get_encode()(&map, dt, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                promo == 64 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                : promo == 256 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

#ifndef RTX_LIST   // (NT, ES, KBC, STG): every ("rtx", NT, ES, KBC, STG, PROMO) candidate must be listed here
#define RTX_LIST RTXL(128, 1, 8, 4) RTXL(128, 1, 8, 5) RTXL(128, 1, 8, 3) RTXL(128, 1, 8, 6) RTXL(128, 0, 4, 3) \
                 RTXL(128, 0, 4, 4) RTXL(256, 1, 8, 4) RTXL(256, 1, 8, 3) RTXL(256, 1, 8, 5) RTXL(128, 0, 8, 4) \
                 RTXL(128, 0, 8, 5) RTXL(128, 1, 16, 8)
#endif

// wp: packed BF16 rows: ES = 1: [8 expert tiles][128 k-blocks][4 groups][hi 8 rows | lo 8 rows][64 k];
//                       ES = 0: [4 expert tiles][128 k-blocks][hi 64 rows | lo 64 rows][64 k] (rtc2's router_pk64)
// x: BF16 [m, 8192]; out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles]; tl: int64 [grid * 8] or empty
void rtx_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t NT, int64_t ES, int64_t KBC, int64_t STG, int64_t PROMO, int64_t ABL) {
  // PROMO: bits 0-11 L2 promotion of the x / W maps (0, 64, 128, 256); bits 12+ the kernel's opt word
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 8192 && wp.numel() == (int64_t)256 * 8192 * 2, "rtx: router shape");
  TORCH_CHECK(128 % KBC == 0, "rtx: KBC must divide 128");
  const int KS = 128 / (int)KBC, E = ES ? 32 : 64, ETL = 256 / E;
  const int mtiles = (m + (int)NT - 1) / (int)NT, tiles = mtiles * ETL, G = tiles * KS;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= tiles, "rtx: tick / ready too small");
  const int opt = (int)(PROMO >> 12), promo = (int)(PROMO & 4095), rbr = (opt & 15) ? 1 << (opt & 15) : 32;
  TORCH_CHECK(rbr <= NT && rbr <= 256, "rtx: reduce chunk rows");
  CUtensorMap xmap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x.data_ptr(), m, K, 2, 64, (int)NT, promo);
  const int rt = m - (mtiles - 1) * (int)NT, bt = rt < (int)NT ? ((rt + 7) & ~7) : (int)NT;
  CUtensorMap xmapt = bt < (int)NT ? rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x.data_ptr(), m, K, 2, 64, bt, promo) : xmap;
  const int WR = ES ? 64 : 128;
  CUtensorMap wmap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, wp.data_ptr(), (int64_t)256 * 8192 * 2 / 64, 64, 2, 64, WR, promo);
  CUtensorMap omap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, out.data_ptr(), m, 256, 4, 32, rbr, 0);
  long long* tlp = tl.numel() >= (int64_t)G * 8 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTXL(nt, es, kbc, stg)                                                                                     \
  if (NT == nt && ES == es && KBC == kbc && STG == stg) {                                                           \
    using GG = rtx::Geo<nt, es, kbc, stg>;                                                                          \
    auto kf = rtx::kern<nt, es, kbc, stg>;                                                                          \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, 160, GG::SMEM, st>>>(xmap, wmap, omap, out.data_ptr<float>(), (unsigned*)tick.data_ptr(),               \
                                 (unsigned*)ready.data_ptr(), m, KS, xmapt, bt * 128, tlp, (int)ABL, opt);                         \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtx launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  RTX_LIST
  TORCH_CHECK(false, "rtx: no instantiation for NT=", NT, " ES=", ES, " KBC=", KBC, " STG=", STG);
}


// wqx + GX (Oct 29: K split S >= 3 with a global reduce-scatter epilogue, see the GX branch) (agent_m128b, Oct 28): m <= 128 GEMM on the 12-bit compressed BF16 weights (natural-k units: compress_nat +
// wg_units(units, 2), stream order per K rank: scratch/agent_m128/wqg_host.py wqg_stream), wgmma m64n128k16 with
// A = decoded weights in registers, B = x tile (TMA, 128B swizzle, all 128 tokens; rows past m are stale and only
// feed tokens >= m, which are never stored).
// CTA = 128 weight rows x all 128 tokens over one of S K ranges (S = 1, or S = 2 on a cluster pair). 2 consumer
// warpgroups (64 rows each, every k-block of the range: no K-phase sum) at 240 registers + 1 producer warpgroup (24).
// Per consumer warpgroup: two A buffers; while group j runs on A[j & 1], k-block j + 1 (raw unit already in
// registers) is decoded into A[(j + 1) & 1] BETWEEN the 4 wgmma issues of group j (the issue of wgmma i + 1 blocks
// until wgmma i starts, so the decode rides in that shadow), then k-block j + 2's raw unit is loaded (LDS).
// S = 2 epilogue: CTA c (cluster rank) owns tokens 64c .. 64c + 63; every consumer thread sends the 32 accumulators of
// the other token half to the same thread of the partner (st.async into a dedicated 32 KB receive buffer, mbarrier
// complete_tx), adds the partner's 32 FP32 values to its own, converts once to BF16 and the warpgroup TMA-stores its
// 64 rows x 64 tokens. No partial is ever summed in BF16.
// Loop (per consumer warpgroup, DP = 2): issue group j on A[j & 1], then wait<1> (group j - 1 retired), decode k-block
// j + 1 (raw unit loaded one k-block earlier) into A[(j + 1) & 1], patch its escapes, release its W slot and load k-block
// j + 2's raw unit. The x / W "full" barriers of k-blocks j + 1 / j + 2 are probed with a non-blocking test_wait right
// after the fence of group j (their smem round trip overlaps the wgmma issue); only a failed probe waits later.
// ABL (diagnostics, inexact unless only exact options are set): 1 no wgmma, 2 no x data, 4 fake decode input (no LDS),
// 8 no W data, 16 no K-split reduction (own half stored), 32 NOWAIT (no consumer barrier waits / arrives, producers
// load nothing), 64 no decode ALU (A = raw words), 256 no escape patch; exact options: 2048 no early test_wait probes,
// 4096 UB = 2 (two k-blocks per wgmma group: 8 wgmma per commit; needs an even k-block count per K rank),
// 8192 IL (decode of the next group interleaved between the wgmma issues), 65536 DS (direct BF16 stores),
// 131072 ST (stmatrix tile in an old W slot, S = 2), 262144 CH = 2 (2 k-blocks per ring slot), 524288 JT (escape
// patch by jump table). Diagnostics: 1048576 WATCH (W / x chunk arrival stamps, dbg rows of 160),
// exact options 2097152 EV (escape test by mask shift + warp vote), 4194304 EQ (2-deep record queue), 8388608 STAG
// (staggered W start), 16384 no full-barrier waits /
// probes in the loop (empty arrives kept), 32768 (with NOWAIT) early probes issued but ignored.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>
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

namespace wqx {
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
DEV uint32_t mbar_test(uint32_t bar, uint32_t phase) {   // non-blocking probe: 1 if the phase with this parity completed
  uint32_t r;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r;
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {   // acquire at cluster scope (data pushed by the partner CTA)
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV float4 lds128f(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v; }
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
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void st_async4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

constexpr int NCW = 8, WB = NCW * 1536, XT = 128 * 128, HALF = 16384;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqg_stream(wg_units(units, 2), starts))
  const uint32_t* esc;           // plan_wqx: [RT * S * 8][44]
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
  __nv_bfloat16* out;            // [m, N] (DS: direct stores)
  int nsub;                      // XM: 32-token x sub-boxes per tile (ceil(m / 32))
  const __nv_bfloat16* x;        // XPF: x [m, K] (token rows prefetched into L2 at kernel start)
  int K;
  float* stg;                    // S = 4: LL staging [RT][4 dest][2 src slot][2 h][128 t][16 x (FP32 data, epoch)]
  unsigned* tick;                // S = 4: per-CTA call counters [G] (epoch), monotonic, zeroed once
  unsigned* flg;                 // S = 4: per (CTA, warpgroup) release flags [G][2] (= epoch once its staging is written)
};

template <int WS, int XS, int CH = 1, bool NORECV = false, int RB = 2 * 16384>
struct Geo {   // CH = k-blocks per ring slot (x and W); NORECV: no receive buffer (no-reduction diagnostic with ST); RB: receive bytes
  static constexpr int XR = XS * XT * CH, WR = WS * WB * CH;
  static constexpr int RECS = NCW * 176;   // per consumer warp: 32 linked records, 8 first-index words, 2 mask words, 2 pad
  static constexpr int RECV = NORECV ? 0 : RB;                 // [2 warpgroups][parts][128 threads][16 B]; also the store tiles
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 16 + 1;     // x full/empty, W full/empty, records, receive [2][8], epoch
  static constexpr int OFF_EPW = OFF_BAR + NBAR * 8;
  static constexpr int SMEM = 1024 + OFF_EPW + 16;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 384, RCONS = 240;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap,
     const __grid_constant__ CUtensorMap xmap2) {
  // CH (ABL 262144): 2 consecutive k-blocks per x / W ring slot (one barrier wait / probe / arrive per 2 k-blocks, 24 KB
  // W bulk copies; W stream order wqg_stream(.., GW = 2)); WS / XS then count 2-k-block slots
  constexpr int CH = (ABL & 262144) ? 2 : 1;
  constexpr bool NORECV = (ABL & 16) && (ABL & 131072);
  using GG = Geo<WS, XS, CH, NORECV, S >= 3 ? 16384 : 32768>;
  // WATCH (ABL 1048576, diagnostic): two idle producer-warpgroup threads stamp the arrival (globaltimer) of every W / x
  // chunk into dbg[b][16 + c] / dbg[b][80 + c] (dbg rows of 160 words; the host allocates them)
  constexpr bool WATCH = ABL & 1048576;
  constexpr bool XPF = ABL & 4096;        // exact option: x rows prefetched into L2 at kernel start
  constexpr bool STAG = ABL & 8388608;   // exact option: staggered W start (chunk 0 first, rest of the ring after it lands)
  // PR (ABL 1073741824, with ST): pipelined receive: one barrier per 2 KB part of the partner's data; each part is added,
  // and every 2 parts converted + stmatrix'ed, as soon as they land (overlaps the DSMEM transfer)
  constexpr bool PR = (ABL & 1073741824) && (ABL & 131072);
  constexpr int DBGW = WATCH ? 160 : 16;
  static_assert(S >= 1 && S <= 8, "wqx: S = 1 .. 8");
  constexpr bool GX = S >= 3;   // global reduce-scatter K split (plain launch)
  static_assert(!GX || !(ABL & (1048576 | 536870912 | 1073741824 | 16)), "GX: no WATCH / XM / PR / no-reduction diagnostic (warp 10 takes the epoch)");
  constexpr bool NOW = ABL & 32;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recv = sb + GG::OFF_RECV, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [2][8]: per consumer warpgroup (the partner's half of its tile); PR: per 2 KB part
  uint64_t* epbar = rbar + 16;    // S = 4: the call epoch is in smem (epw)
  uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQX_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
  if (tid == 0) {
    WQX_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
  }
  // XM (ABL 536870912): every x tile is loaded as 32-token sub-boxes (xmap2) issued by 3 producer warps (9, 10, 11) on
  // one barrier (a single issuing thread caps a shared small L2 footprint at ~7 TB/s on H100)
  constexpr bool XM = ABL & 536870912;
  static_assert(!(XM && WATCH), "XM uses the watcher warps");
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const int xi = warp - (NCW + 1);   // XM issuer index (0..2) for warps 9..11
  const int NCH = KBc / CH;                       // ring slots (chunks) of this CTA
  const size_t wstride = (size_t)p.RT * S * WB * CH;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * CH;
  uint64_t pol = 0;
  auto wload = [&](const int c) {   // chunk c = k-blocks c CH .. c CH + CH - 1
    const int slot = c % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB * CH);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB * CH, wsrc + (size_t)c * wstride, WB * CH, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int c) {
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    if constexpr (XM) {
      mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
      for (int sb = 0; sb < 4 * CH; sb++)
        if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
      return;
    }
    mbar_expect_tx(bar, p.xtb * CH);
#pragma unroll
    for (int u = 0; u < CH; u++) tma_2d(xring + (slot * CH + u) * XT, &xmap, (kb0 + c * CH + u) * 64, 0, bar);
  };
  auto xload_part = [&](const int c, const int who) {   // XM steady state: issuer who's share of chunk c
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (who == 0) mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
    for (int sb = who; sb < 4 * CH; sb += 3)
      if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if constexpr (XPF) {
      // XPF (ABL 4096): x token rows b, b + G, .. into L2 before the W burst (x's first DRAM misses otherwise queue
      // behind ~12 MB of initial W requests and the x ring lags W by ~1 us for the whole loop)
      for (int r = b; r < p.m; r += (int)gridDim.x)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x + (size_t)r * p.K), "r"((uint32_t)(p.K * 2)) : "memory");
    }
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 44), GG::RECS, s2u(recbar));
    if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < NCH; c++) wload(c);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (XM) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap2) : "memory");
    if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);
  }
  if (tid == 0) {
    // receive barriers: the partner's 16 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      if constexpr (PR) {
        for (int k = 0; k < 8; k++) {
          mbar_init(s2u(&rbar[8 * i + k]), 1);
          mbar_expect_tx(s2u(&rbar[8 * i + k]), (S == 2 && !(ABL & 16)) ? HALF / 8 : 0);
        }
      } else {
        mbar_init(s2u(&rbar[8 * i]), 1);
        mbar_expect_tx(s2u(&rbar[8 * i]), (S == 2 && !(ABL & 16)) ? HALF : 0);
      }
    }
    if (GX) mbar_init(s2u(epbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (GX && warp == NCW + 2 && lane == 0) {
      // call epoch: this CTA's call count (all CTAs of a row tile run the same calls: equal epochs)
      const unsigned ep = atomicAdd(p.tick + b, 1u) + 1u;
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(s2u(epw)), "r"(ep) : "memory");
      asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epbar)) : "memory");
    }
    if (!NOW) {
      if (wprod) {
        if constexpr (STAG) {   // the rest of the initial W ring only after chunk 0 landed (first chunks arrive sooner)
          mbar_wait(s2u(&wfull[0]), 0);
          for (int c = 1; c < WS && c < NCH; c++) wload(c);
        }
        for (int c = WS; c < NCH; c++) {
          mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
          wload(c);
        }
      } else if (XM && lane == 0 && xi >= 0 && xi < 3 && !(ABL & 2)) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload_part(c, xi);
        }
      } else if (xprod) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload(c);
        }
      } else if (WATCH && p.dbg && lane == 0 && (warp == NCW + 2 || warp == NCW + 3)) {
        const bool wx = warp == NCW + 2;   // warp 10: W chunks, warp 11: x chunks
        for (int c = 0; c < NCH && c < 64; c++) {
          const int n_ = wx ? WS : XS;
          mbar_wait(s2u(wx ? &wfull[c % n_] : &xfull[c % n_]), (uint32_t)((c / n_) & 1));
          long long t_;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
          p.dbg[b * DBGW + (wx ? 16 : 80) + c] = t_;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  // Ring state is kept incrementally (slot, phase per CH-k-block chunk) instead of j % XS arithmetic on the chain.
  static_assert(!(ABL & 8192), "IL was dropped (slower on H100 / H200); bit 4096 is now XPF");
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 176;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;   // em: warp-uniform mask of local k-blocks with escapes
  uint32_t nxrec = 0xFFFFFFFFu;                        // EQ: the lane's record after myrec (loaded one event ahead)
  uint32_t A0[16], A1[16];
  uint4 wr[3];
  // LF (ABL 134217728): raw units double-buffered (wq2[k-block parity]), the LDS of k-block j + 2 issued right after the
  // fence of step j (wgmma.fence waits for in-flight register loads: an LDS at the end of a step stalls the next fence)
  constexpr bool LF = ABL & 134217728;
  // RQ (ABL 268435456): the lane's next escape records in registers q0..q3 (no LDS at an escape event; refill only for
  // lanes with more than 4 records)
  constexpr bool RQ = (ABL & 268435456) && false;   // (RQ retired: bit 268435456 is now FCS, the final cluster sync)
  uint4 wq2[LF ? 2 : 1][3];
  uint32_t q0 = 0xFFFFFFFFu, q1 = 0xFFFFFFFFu, q2 = 0xFFFFFFFFu, q3 = 0xFFFFFFFFu;
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_unit = [&](const uint32_t slot, const int sub, const int j) {   // k-block j = sub-th of the chunk in slot
    if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int sub, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  // decode the raw unit w (default: wr) into Ab (4 slices of 16 k)
  auto decw = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) {
      const uint32_t lg = s_ == 0 ? w[0].x : s_ == 1 ? w[0].y : s_ == 2 ? w[0].z : w[0].w;
      const uint32_t lg8 = s_ == 0 ? w[1].x : s_ == 1 ? w[1].y : s_ == 2 ? w[1].z : w[1].w;
      const uint32_t cw = s_ == 0 ? w[2].x : s_ == 1 ? w[2].y : s_ == 2 ? w[2].z : w[2].w;
      if constexpr (ABL & 64) {
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 0]) : "r"(lg));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 1]) : "r"(lg8));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 2]) : "r"(cw));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 3]) : "r"(lg ^ cw));
      } else {
        HG2(cw, b4, hg, hg8)
        Ab[4 * s_ + 0] = prmt(lg, hg, 0x5140);
        Ab[4 * s_ + 1] = prmt(lg8, hg8, 0x5140);
        Ab[4 * s_ + 2] = prmt(lg, hg, 0x7362);
        Ab[4 * s_ + 3] = prmt(lg8, hg8, 0x7362);
      }
    }
  };
  auto dec = [&](uint32_t (&Ab)[16]) { decw(Ab, wr); };
  // patch this lane's escapes of k-block j into Ab. Records (scratch/agent_m128b/wqx_host.py plan_wqx):
  // n | same << 8 | elem << 13 | hb << 18 | next << 26 (same = the lane's next record has the same n: only then is the
  // next record's LDS waited on here)
  // EV (ABL 2097152): the warp-uniform mask is consumed by a per-k-block shift and a warp vote (uniform branch: no
  // convergence barrier on the common path); the per-lane record test only runs inside
  constexpr bool EV = ABL & 2097152;
  constexpr bool EQ = ABL & 4194304;   // EQ: 2-deep per-lane record queue (no LDS stall per escape event)
  // EC (ABL 33554432): converged patch: a warp-vote-driven uniform loop in which every lane runs the predicated select
  // (no divergent branch / reconvergence per escape event)
  constexpr bool EC = ABL & 33554432;
  auto patch = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (RQ && !(ABL & 256)) {
      const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
      if ((em & 1u) && (q0 & 0xFFu) == (uint32_t)j) {
        uint32_t more;
        do {
          const int e = (q0 >> 13) & 31;
          const uint32_t hb = (q0 >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int r = 0; r < 16; r++)
            if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          more = (q0 >> 8) & 1u;
          q0 = q1; q1 = q2; q2 = q3;
          const uint32_t nx = q2 >> 26;   // refill: the record after the new q2 (lanes with > 4 records only)
          q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
      return;
    }
    if constexpr (EC && !(ABL & 256)) {
      if (!__any_sync(0xffffffffu, (myrec & 0xFFu) == (uint32_t)j)) return;
      bool hit = (myrec & 0xFFu) == (uint32_t)j;
      while (true) {
        const uint32_t e = (myrec >> 13) & 31u;
        const uint32_t sel = hit ? (e >> 1) : 99u;          // 99: no register selected
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1u) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1u) ? (hb << 24) : (hb << 8);
        // predicated lop3 per register (inline asm: no runtime-indexed access for NVVM to turn into local memory)
#define WQX_PU(r) asm("{ .reg .pred q; setp.eq.u32 q, %1, " #r "; @q lop3.b32 %0, %0, %2, %3, 0xEA; }" : "+r"(Ab[r]) : "r"(sel), "r"(msk), "r"(val));
        WQX_PU(0) WQX_PU(1) WQX_PU(2) WQX_PU(3) WQX_PU(4) WQX_PU(5) WQX_PU(6) WQX_PU(7)
        WQX_PU(8) WQX_PU(9) WQX_PU(10) WQX_PU(11) WQX_PU(12) WQX_PU(13) WQX_PU(14) WQX_PU(15)
#undef WQX_PU
        const bool more = hit && ((myrec >> 8) & 1u);
        if (hit) {
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        }
        if (!__any_sync(0xffffffffu, more)) break;
        hit = more;
      }
      return;
    }
    if constexpr (!(ABL & 256)) {
      bool hit;
      if constexpr (EV) {
        hit = __any_sync(0xffffffffu, em0 & 1u);
        em0 = (em0 >> 1) | (em1 << 31); em1 >>= 1;
        if (!hit) return;
        hit = (myrec & 0xFFu) == (uint32_t)j;
      } else {
        const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
        hit = (em & 1u) && (myrec & 0xFFu) == (uint32_t)j;
      }
      if (hit) {
        uint32_t more;
        do {
          const int e = (myrec >> 13) & 31;
          const uint32_t hb = (myrec >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
          if constexpr (ABL & 524288) {   // JT: brx.idx jump table on the register index (one LOP3 per case)
            const uint32_t ri = (uint32_t)(e >> 1);
            asm volatile("{\n"
                "T%=: .branchtargets L0%=, L1%=, L2%=, L3%=, L4%=, L5%=, L6%=, L7%=, L8%=, L9%=, L10%=, L11%=, L12%=, L13%=, L14%=, L15%=;\n"
                "brx.idx %16, T%=;\n"
                "L0%=: lop3.b32 %0, %0, %17, %18, 0xEA; bra.uni E%=;\n"
                "L1%=: lop3.b32 %1, %1, %17, %18, 0xEA; bra.uni E%=;\n"
                "L2%=: lop3.b32 %2, %2, %17, %18, 0xEA; bra.uni E%=;\n"
                "L3%=: lop3.b32 %3, %3, %17, %18, 0xEA; bra.uni E%=;\n"
                "L4%=: lop3.b32 %4, %4, %17, %18, 0xEA; bra.uni E%=;\n"
                "L5%=: lop3.b32 %5, %5, %17, %18, 0xEA; bra.uni E%=;\n"
                "L6%=: lop3.b32 %6, %6, %17, %18, 0xEA; bra.uni E%=;\n"
                "L7%=: lop3.b32 %7, %7, %17, %18, 0xEA; bra.uni E%=;\n"
                "L8%=: lop3.b32 %8, %8, %17, %18, 0xEA; bra.uni E%=;\n"
                "L9%=: lop3.b32 %9, %9, %17, %18, 0xEA; bra.uni E%=;\n"
                "L10%=: lop3.b32 %10, %10, %17, %18, 0xEA; bra.uni E%=;\n"
                "L11%=: lop3.b32 %11, %11, %17, %18, 0xEA; bra.uni E%=;\n"
                "L12%=: lop3.b32 %12, %12, %17, %18, 0xEA; bra.uni E%=;\n"
                "L13%=: lop3.b32 %13, %13, %17, %18, 0xEA; bra.uni E%=;\n"
                "L14%=: lop3.b32 %14, %14, %17, %18, 0xEA; bra.uni E%=;\n"
                "L15%=: lop3.b32 %15, %15, %17, %18, 0xEA;\n"
                "E%=:\n}\n"
                : "+r"(Ab[0]), "+r"(Ab[1]), "+r"(Ab[2]), "+r"(Ab[3]), "+r"(Ab[4]), "+r"(Ab[5]), "+r"(Ab[6]), "+r"(Ab[7]),
                  "+r"(Ab[8]), "+r"(Ab[9]), "+r"(Ab[10]), "+r"(Ab[11]), "+r"(Ab[12]), "+r"(Ab[13]), "+r"(Ab[14]), "+r"(Ab[15])
                : "r"(ri), "r"(msk), "r"(val));
          } else {
#pragma unroll
            for (int r = 0; r < 16; r++)
              if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          }
          more = (myrec >> 8) & 1u;
          if constexpr (EQ) {
            // 2-deep queue: nxrec was loaded at the previous event (available); the load issued here is consumed only at
            // the lane's next event (no stall on the LDS here, unless two escapes share this k-block: "more")
            myrec = nxrec;
            const uint32_t nx = myrec >> 26;
            nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          } else {
            const uint32_t nx = myrec >> 26;
            myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          }
        } while (more);
      }
    }
  };
  constexpr bool NF = ABL & 16384;                            // diagnostic: no full waits / probes (arrives kept)
  constexpr bool EP = (!(ABL & 2048) && !NOW && !NF) || ((ABL & 32768) && NOW);
  Ring xc = {0, 0};          // x chunk of the current k-block
  Ring xr = {0, 0};          // next x chunk to release
  Ring wrl = {0, 0};         // next W chunk to release
  Ring wl = {0, 0};          // W chunk of the next k-block to load (LDS)
  uint32_t xok = 0, wok = 0; // early probes: x of the next chunk, W of the chunk loaded at the end of this step
  // one k-block j (sub-index par = j % CH of its chunk, a literal at both call sites): group j on Ac, then decode k-block
  // j + 1 (raw unit in wr) into An, patch it, release its W chunk if complete, load k-block j + 2's raw unit
  auto step = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc;
        adv(x, XS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[wl.s]), wl.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {                                                 // k-block j - 1 closed its x chunk
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    dec(An);
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {                                                        // k-block j + 1 closed its W chunk
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
      if (j + 2 < KBc) {
        if (cfirst && !NOW && !NF && !(EP && wok)) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
        lds_unit(wl.s, par, j + 2);
        if (clast) adv(wl, WS);
      }
    }
  };
  // LF step: k-block j (sp = j & 1, a literal at both call sites)
  // late (literal): the W full wait for k-block j + 2 sits after the commit (used for the two peeled first steps, so the
  // first group only needs W chunk 0); otherwise before the fence (no branch between the commit and the LDS: ptxas then
  // hoists the LDS in between the wgmma issues)
  auto stepLF = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par, const int sp, const bool late) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    const uint32_t wok_now = wok;   // probe result for the chunk of k-block j + 2 (taken at the previous cfirst step)
    if (!late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc, w = wl;
        adv(x, XS); adv(w, WS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[w.s]), w.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    // raw unit of k-block j + 2, right after the issue (ptxas sinks wgmma.fence to the first wgmma, so an LDS placed
    // between them is waited on; here it has the whole decode / patch / barrier window to land before the next fence).
    // Its W full wait sits here too (not before the fence: the first group must not wait for chunk 1). Unconditional
    // LDS: past the last k-block it re-reads a valid slot (unused).
    if (late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[sp], wl.s, par, j + 2);
    if (clast) adv(wl, WS);
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    decw(An, wq2[1 - sp]);                                                 // k-block j + 1 (loaded at step j - 1)
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
    }
  };
  if (LF && KBc > 0) {
    // LF prologue: k-block 0 decoded into A0 (raw via wq2[0]), k-block 1's raw unit in wq2[1]
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[0], wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    if constexpr (RQ) {
      q0 = myrec;
      uint32_t nx = q0 >> 26; q1 = (q0 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      nx = q1 >> 26; q2 = (q1 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      nx = q2 >> 26; q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
    }
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; q0 = q1 = q2 = q3 = 0xFFFFFFFFu; em0 = 0; em1 = 0; }
    decw(A0, wq2[0]);
    patch(0, A0);
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_into(wq2[1], wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  } else if (KBc > 0) {
    // prologue: k-block 0 decoded into A0, k-block 1's raw unit loaded
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_unit(wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    if constexpr (EQ) { const uint32_t nx = myrec >> 26; nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu; }
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; nxrec = 0xFFFFFFFFu; em0 = 0; em1 = 0; }   // diagnostic: records ignored
    dec(A0);
    patch(0, A0);   // (EV: consumes mask bit 0; patch(j) is then called for j = 1, 2, .. in order)
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_unit(wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  }
  if (tid == 0) WQX_TS(1)
  long long lc0 = 0;   // loop cycles of thread 0 (dbg[b][15] in TL mode): precise per-CTA loop length
  if (tid == 0 && p.dbg) asm volatile("mov.u64 %0, %%clock64;" : "=l"(lc0) :: "memory");
  // two k-blocks per iteration, unconditionally (KBc even, checked on the host): a conditional second step made NVVM
  // carry the accumulators across the back-edge as integer registers, which ptxas answers by serializing every wgmma
  if constexpr (LF) {
    stepLF(0, A0, A1, 0, 0, true);
    stepLF(1, A1, A0, 1 % CH, 1, true);
  }
#pragma unroll 1
  for (int j0 = LF ? 2 : 0; j0 < KBc; j0 += 2) {
    if constexpr (LF) {
      stepLF(j0, A0, A1, 0, 0, false);
      stepLF(j0 + 1, A1, A0, 1 % CH, 1, false);
    } else {
      step(j0, A0, A1, 0);
      step(j0 + 1, A1, A0, 1 % CH);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQX_TS(2)
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 15] = c_ - lc0; }
  if (tid == 128) WQX_TS(7)
  // ---------------- epilogue ----------------
#ifdef WQX_ECLK
  // epilogue stage clocks of thread 0 (dbg[8..14] as cycle deltas): 8 cluster wait, 9 sends, 10 receive wait, 11 adds,
  // 12 bar + BF16 tile, 13 TMA store issue + read wait, 14 total
  long long ec0, ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ec0) :: "memory");
  ecl = ec0;
#define ECK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK(k)
#endif
  const uint32_t myrecv = recv + (uint32_t)(h * (GG::RECV / 2));   // this warpgroup's receive area (16 KB, S = 4: 8 KB)
  // DS (ABL 65536): BF16 row pairs straight from registers to global (no tile, no barrier, no TMA read wait)
  constexpr bool DS = ABL & 65536;
  // ST (ABL 131072): stmatrix.x4.trans writes the BF16 tile (4 instructions per thread) into the W slot of k-block
  // KBc - WS + h (its last use is long consumed: wait for its empty phase), so the receive slots need no barrier
  constexpr bool STM = ABL & 131072;
  constexpr bool DSW = STM && (ABL & 16777216);   // ST tile + per-warp 16 B global stores instead of the TMA store
  static_assert(!STM || WS >= 2, "ST needs 2 W slots");
  auto stm_tile = [&]() -> uint32_t {
    // W chunk whose (long consumed) slot holds this warpgroup's tile: CH = 1 one 12 KB slot per warpgroup, CH = 2 one
    // 24 KB slot for both (8 KB each)
    const int jt = NCH - WS + (CH == 1 ? h : 0);
    const uint32_t tslot = (uint32_t)(jt % WS);
    if (!NOW) mbar_wait(s2u(&wempty[tslot]), (uint32_t)((jt / WS) & 1));
    return wring + tslot * WB * CH + (CH == 1 ? 0u : (uint32_t)(h * 8192));
  };
  auto stm_pair = [&](const float* v, const uint32_t tile, const int k) {   // n8 blocks 2k, 2k + 1 of the owned half
    const int q = lane >> 3, r_ = lane & 7;
    const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
    // lane l addresses stored row r_ (token 8 (2k + (q >> 1)) + r_) of matrix q (rows 16 w4 + 8 (q & 1) ..)
    const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
    const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
                    "r"(*(const uint32_t*)&m3) : "memory");
  };
  auto stm_finish = [&](const int hf, const uint32_t tile) {
    if constexpr (DSW) {
      // each warp reads back its own two 16 B chunks (rows 16 w4 .. 16 w4 + 15) of every token row and stores them with
      // 16 B global stores (a warp instruction covers 16 tokens x 32 contiguous bytes): no CTA barrier, no TMA wait
      __syncwarp();
      ECK(12)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int tok = 16 * i + (lane >> 1), chunk = 2 * w4 + (lane & 1);
        const uint4 v = lds128(tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)));
        const int gt = 64 * hf + tok;
        if (gt < p.m) {
          uint4* o = (uint4*)(p.out + (size_t)gt * p.N + rt * 128 + 64 * h + chunk * 8);
          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    } else {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECK(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  };
  auto store_stm = [&](const int hf) {
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 4; k++) stm_pair(acc + 32 * hf + 8 * k, tile, k);
    stm_finish(hf, tile);
  };
  auto store_half = [&](const int hf, const uint32_t tile) {
    // BF16 (one rounding of the FP32 sum). Lanes g, g ^ 1 swap one value so that each holds a row pair (2 rp, 2 rp + 1)
    // of one token: tile mode writes a [64 tokens][64 rows] 128B-swizzled tile + one TMA store, DS mode 4-byte stores
    const int g = lane >> 2, cc = lane & 3;
    const bool odd = g & 1;
    const int rp = 8 * w4 + (g >> 1);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float* v = acc + 32 * hf + 4 * i;
      const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
      if constexpr (DS) {
        const int tok = 64 * hf + tk;
        if (tok < p.m) {
          uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
        }
      } else {
        const uint32_t row = tile + (uint32_t)(tk * 128);
        const uint32_t a0 = row + (uint32_t)((((rp >> 2) ^ (tk & 7)) << 4) + ((rp & 3) << 2));
        const uint32_t a1 = row + (uint32_t)(((((rp + 4) >> 2) ^ (tk & 7)) << 4) + (((rp + 4) & 3) << 2));
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a0), "r"(*(const uint32_t*)&lo) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1), "r"(*(const uint32_t*)&hi) : "memory");
      }
    }
    if constexpr (!DS) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECK(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    } else {
      ECK(12)
    }
  };
  // PR receive: parts k = 0..7 (n8 block k of the owned half) are added as they land; blocks 2m, 2m + 1 are converted
  // and stmatrix'ed right after part 2m + 1 (HF: the owned half, a compile-time constant in both branches)
  auto recv_pipe = [&](auto hfc) {
    constexpr int HF = decltype(hfc)::value;
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 8; k++) {
      mbar_wait_cl(s2u(&rbar[8 * h + k]), 0);
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      acc[32 * HF + 4 * k] += r.x; acc[32 * HF + 4 * k + 1] += r.y; acc[32 * HF + 4 * k + 2] += r.z; acc[32 * HF + 4 * k + 3] += r.w;
      if (k & 1) stm_pair(acc + 32 * HF + 8 * (k >> 1), tile, k >> 1);
    }
    ECK(11)
    stm_finish(HF, tile);
  };
  // S = 4 (pooler): CTA (p = ks >> 1, c = ks & 1) of a row tile owns token quarter 2c + p. Its warpgroup h sends the
  // pair partner's quarter (2 (1 - c) + p) by st.async (8 KB) and the two cross-pair CTAs' quarters through the FP32
  // staging buffer + a release flag (epoch); it adds the 3 received FP32 partials to its own, rounds once to BF16.
#ifdef WQX_S4DBG
#define S4ST(v) if (p.dbg && t == 0) { *(volatile long long*)(p.dbg + b * DBGW + 8 + h) = (v); }
#else
#define S4ST(v)
#endif
  auto epi4 = [&](auto ksc) {
    constexpr int KS = decltype(ksc)::value, P = KS >> 1, C = KS & 1;
    S4ST(1)
    constexpr int UOWN = 2 * C + P, UPP = 2 * (1 - C) + P, UX1 = 2 * C + 1 - P, UX2 = 2 * (1 - C) + 1 - P;
    constexpr int KS1 = 2 * (1 - P) + C, KS2 = 2 * (1 - P) + 1 - C;   // cross-pair CTAs: same c (slot 0), other c (slot 1)
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
    ECK(8)
    {
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), (uint32_t)(C ^ 1)), bar = mapa(s2u(&rbar[8 * h]), (uint32_t)(C ^ 1));
#pragma unroll
      for (int k = 0; k < 4; k++) st_async4(dst + k * 2048, acc[16 * UPP + 4 * k], acc[16 * UPP + 4 * k + 1], acc[16 * UPP + 4 * k + 2], acc[16 * UPP + 4 * k + 3], bar);
    }
    // LL exchange through global memory (NCCL "LL" style): every 8-byte word = 4 B FP32 data + 4 B call epoch, written
    // with 16 B stores; the reader re-loads a 16 B pair until both epochs match (each aligned 8 B word is single-copy
    // atomic), so no fence / flag round trip is needed. The spin loads are ld.volatile: weak loads in a polling loop may
    // be hoisted by ptxas (the second launch then spun forever on the previous call's epoch). Staging [RT][4 dest][2 slot][2 h][128 t][16 x 8 B]: this CTA
    // is slot 0 (same c) for KS1 and slot 1 for KS2.
    S4ST(2)
    mbar_wait(s2u(epbar), 0);
    const unsigned ep = lds32(s2u(epw));
    S4ST(3)
#ifdef WQX_S4DBG
    if (p.dbg && t == 0) { *(volatile long long*)(p.dbg + b * DBGW + 10 + h) = ep; }
#endif
    {
      // coalesced: 16 B piece k of thread t at word (128 k + t) * 4 of the 16 KB region (a warp's store = 512 B)
      uint32_t* d1 = (uint32_t*)p.stg + ((((size_t)rt * 4 + KS1) * 2 + 0) * 2 + h) * 4096 + t * 4;
      uint32_t* d2 = (uint32_t*)p.stg + ((((size_t)rt * 4 + KS2) * 2 + 1) * 2 + h) * 4096 + t * 4;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(d1 + 512 * k), "r"(__float_as_uint(acc[16 * UX1 + 2 * k])), "r"(ep),
                     "r"(__float_as_uint(acc[16 * UX1 + 2 * k + 1])), "r"(ep) : "memory");
        asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(d2 + 512 * k), "r"(__float_as_uint(acc[16 * UX2 + 2 * k])), "r"(ep),
                     "r"(__float_as_uint(acc[16 * UX2 + 2 * k + 1])), "r"(ep) : "memory");
      }
    }
    ECK(9)
    if (tid == 0) WQX_TS(3)
    S4ST(4)
    mbar_wait_cl(s2u(&rbar[8 * h]), 0);   // the pair partner's quarter (DSMEM) first
    ECK(10)
    S4ST(6)
    if (t == 0) {
      // one poller per warpgroup (all-thread spinning floods L2 while slower CTAs still stream): wait until the last
      // 16 B written by both senders' thread 127 carry this call's epoch, with nanosleep backoff
      const uint32_t* q1 = (const uint32_t*)p.stg + ((((size_t)rt * 4 + KS) * 2 + 0) * 2 + h) * 4096 + (7 * 128 + 127) * 4;
      const uint32_t* q2 = (const uint32_t*)p.stg + ((((size_t)rt * 4 + KS) * 2 + 1) * 2 + h) * 4096 + (7 * 128 + 127) * 4;
      asm volatile("{ .reg .pred P, Q; .reg .u32 n, e0, e1, a, b; mov.u32 n, 0;\n"
                   "R_%=: ld.volatile.global.v2.u32 {a, e0}, [%0];\n"
                   "ld.volatile.global.v2.u32 {b, e1}, [%1];\n"
                   "setp.ne.u32 P, e0, %2; setp.ne.or.u32 P, e1, %2, P;\n"
                   "@!P bra D_%=;\n"
                   "nanosleep.u32 200;\n"
                   "add.u32 n, n, 1; setp.gt.u32 Q, n, 16777216; @Q trap; bra R_%=;\n"
                   "D_%=: }" :: "l"(q1), "l"(q2), "r"(ep) : "memory");
    }
    S4ST(5)
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    {
      const uint32_t* s1 = (const uint32_t*)p.stg + ((((size_t)rt * 4 + KS) * 2 + 0) * 2 + h) * 4096 + t * 4;
      const uint32_t* s2 = (const uint32_t*)p.stg + ((((size_t)rt * 4 + KS) * 2 + 1) * 2 + h) * 4096 + t * 4;
      float g[16];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        uint32_t a0, e0, a1, e1, b0, f0, b1, f1;
        asm volatile("{ .reg .pred P, Q; .reg .u32 n; mov.u32 n, 0;\n"
                     "R_%=: ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%8];\n"
                     "ld.volatile.global.v4.u32 {%4, %5, %6, %7}, [%9];\n"
                     "setp.ne.u32 P, %1, %10; setp.ne.or.u32 P, %3, %10, P; setp.ne.or.u32 P, %5, %10, P; setp.ne.or.u32 P, %7, %10, P;\n"
                     "@!P bra D_%=;\n"
                     "nanosleep.u32 64;\n"
                     "add.u32 n, n, 1; setp.gt.u32 Q, n, 16777216; @Q trap; bra R_%=;\n"
                     "D_%=: }"
                     : "=r"(a0), "=r"(e0), "=r"(a1), "=r"(e1), "=r"(b0), "=r"(f0), "=r"(b1), "=r"(f1)
                     : "l"(s1 + 512 * k), "l"(s2 + 512 * k), "r"(ep) : "memory");
        // fixed per-element order: cross same c + cross other c (added to own + pair partner below)
        g[2 * k] = __uint_as_float(a0) + __uint_as_float(b0);
        g[2 * k + 1] = __uint_as_float(a1) + __uint_as_float(b1);
      }
      ECK(11)
      if (tid == 0) WQX_TS(4)
      S4ST(7)
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
        acc[16 * UOWN + 4 * k] = (acc[16 * UOWN + 4 * k] + r.x) + g[4 * k];
        acc[16 * UOWN + 4 * k + 1] = (acc[16 * UOWN + 4 * k + 1] + r.y) + g[4 * k + 1];
        acc[16 * UOWN + 4 * k + 2] = (acc[16 * UOWN + 4 * k + 2] + r.z) + g[4 * k + 2];
        acc[16 * UOWN + 4 * k + 3] = (acc[16 * UOWN + 4 * k + 3] + r.w) + g[4 * k + 3];
      }
    }
    ECK(12)
    const uint32_t tile = stm_tile();
    stm_pair(acc + 16 * UOWN, tile, 0);
    stm_pair(acc + 16 * UOWN + 8, tile, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    if (t == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(32 * UOWN), "r"(tile) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  };
  if constexpr (GX) {
    mbar_wait(s2u(epbar), 0);
    const unsigned ep = lds32(s2u(epw));
    const int own0 = (ks * 16) / S, own1 = ((ks + 1) * 16) / S;
    // send: the 16 B of every non-owned n8 block (acc[4 i .. 4 i + 3]) to stg[rt][ks][i][h][t]
    float* sp = p.stg + ((size_t)(rt * S + ks) * 32 + h) * 512 + t * 4;
#pragma unroll
    for (int i = 0; i < 16; i++) {
      if (i < own0 || i >= own1)
        asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(sp + i * 1024), "f"(acc[4 * i]), "f"(acc[4 * i + 1]),
                     "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]) : "memory");
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    if (tid == 0) WQX_TS(3)
    if (t == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p.flg + (rt * S + ks) * 2 + h), "r"(ep) : "memory");
      // acquire every partner's flag of this warpgroup half (bounded spin: a stuck partner gives wrong output, no hang)
      for (int s2 = 0; s2 < S; s2++) {
        if (s2 == ks) continue;
        const unsigned* fp = p.flg + (rt * S + s2) * 2 + h;
        unsigned v, n = 0;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(fp) : "memory"); } while (v != ep && ++n < (1u << 26));
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    if (tid == 0) WQX_TS(4)
    // receive: owned blocks, partners in rank order
#pragma unroll
    for (int i = 0; i < 16; i++) {
      if (i >= own0 && i < own1) {
        for (int s2 = 0; s2 < S; s2++) {
          if (s2 == ks) continue;
          float4 r;
          asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                       : "l"(p.stg + ((size_t)(rt * S + s2) * 32 + h) * 512 + t * 4 + i * 1024) : "memory");
          acc[4 * i] += r.x; acc[4 * i + 1] += r.y; acc[4 * i + 2] += r.z; acc[4 * i + 3] += r.w;
        }
      }
    }
    // BF16 (one rounding of the FP32 sum): lanes g, g ^ 1 swap one value so each holds a row pair of one token
    {
      const int g = lane >> 2, cc = lane & 3;
      const bool odd = g & 1;
      const int rp = 8 * w4 + (g >> 1);
#pragma unroll
      for (int i = 0; i < 16; i++) {
        if (i >= own0 && i < own1) {
          const float* v = acc + 4 * i;
          const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
          const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
          const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
          const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
          const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
          if (tk < p.m) {
            uint32_t* o = (uint32_t*)(p.out + (size_t)tk * p.N + rt * 128 + 64 * h) + rp;
            asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
            asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
          }
        }
      }
    }
  } else if constexpr (S == 4) {
    if constexpr (ABL & 16) {   // diagnostic: no reduction, every CTA stores its own partial of its quarter
      const int u = 2 * (ks & 1) + (ks >> 1);
      const uint32_t tile = stm_tile();
      if (u == 0) { stm_pair(acc + 0, tile, 0); stm_pair(acc + 8, tile, 1); }
      else if (u == 1) { stm_pair(acc + 16, tile, 0); stm_pair(acc + 24, tile, 1); }
      else if (u == 2) { stm_pair(acc + 32, tile, 0); stm_pair(acc + 40, tile, 1); }
      else { stm_pair(acc + 48, tile, 0); stm_pair(acc + 56, tile, 1); }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(32 * u), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    } else {
      if (ks == 0) epi4(std::integral_constant<int, 0>{});
      else if (ks == 1) epi4(std::integral_constant<int, 1>{});
      else if (ks == 2) epi4(std::integral_constant<int, 2>{});
      else epi4(std::integral_constant<int, 3>{});
    }
  } else if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
      ECK(8)
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[8 * h]), c ^ 1u);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[32 + 4 * k], acc[33 + 4 * k], acc[34 + 4 * k], acc[35 + 4 * k], PR ? bar + 8 * k : bar);
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], PR ? bar + 8 * k : bar);
      }
      ECK(9)
      if (tid == 0) WQX_TS(3)
      if constexpr (PR) {
        if (c == 0) recv_pipe(std::integral_constant<int, 0>{}); else recv_pipe(std::integral_constant<int, 1>{});
        goto epi_done;
      }
      mbar_wait_cl(s2u(&rbar[8 * h]), 0);
      ECK(10)
      if (tid == 0) WQX_TS(4)
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[32 + 4 * k] += r.x; acc[33 + 4 * k] += r.y; acc[34 + 4 * k] += r.z; acc[35 + 4 * k] += r.w;
        }
      }
      ECK(11)
      if constexpr (!DS && !STM) asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread read its slots
    }
    if constexpr (STM) { if (c == 0) store_stm(0); else store_stm(1); }
    else { if (c == 0) store_half(0, myrecv); else store_half(1, myrecv); }
  epi_done:;
  } else {
    store_half(0, myrecv);
    store_half(1, myrecv + 8192);
  }
  if (!GX && !DS && !DSW && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
  // FCS: a CTA must not exit while its outgoing DSMEM stores (st.async to the partner) may still be in flight: final
  // cluster barrier among the consumer threads (the producer warps have exited). Always for S = 4 (the early st.async
  // is followed by unrelated global waits: a launch hung with the sender gone); option 268435456 for S = 2.
  if constexpr (S == 2 && (ABL & 268435456)) {
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
  ECK(13)
#ifdef WQX_ECLK
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 14] = c_ - ec0; }
#endif
  if (tid == 0) WQX_TS(6)
}
}  // namespace wqx

#ifndef WQX_LIST   // (WS, XS, S, ABL)
#define WQX_LIST(X) X(7, 6, 2, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqx_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqg_stream(wg_units(units, 2), starts) uint8; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wqg(.., KQ = 1)
void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg,
             torch::Tensor sync) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqx: m <= 128");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqx: shape");
  const int RT = N / 128;
  const int G = RT * (int)S;
  wqx::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.K = K;
  TORCH_CHECK(S >= 1 && S <= 8, "wqx: S = 1 .. 8");
  if (S >= 3) {
    TORCH_CHECK(stg.numel() >= (int64_t)RT * S * 16384 && stg.scalar_type() == torch::kFloat32, "wqx: GX staging buffer [RT][S][16][2][128][4] FP32");
    TORCH_CHECK(sync.numel() >= (int64_t)G * 3 && sync.scalar_type() == torch::kInt32, "wqx: GX sync buffer: G ticks + 2 G flags (zeroed once; epoch 0 never matches)");
    p.stg = (float*)stg.data_ptr();
    p.tick = (unsigned*)sync.data_ptr();
    p.flg = (unsigned*)sync.data_ptr() + G;
  } else {
    p.stg = nullptr; p.tick = nullptr; p.flg = nullptr;
  }
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqx: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqx: kbs must span [0, KB]");
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 4 && (p.kb[r + 1] - p.kb[r]) % 2 == 0,
                                          "wqx: each rank needs an even k-block count >= 4");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap, xmap2;
  p.nsub = (m + 31) / 32;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, 32};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&xmap2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: x sub-box tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 128 ? ((m + 7) & ~7) : 128;   // x rows per tile: ceil8(m) (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)(S == 4 ? 32 : 64)};   // S = 4 stores 32-token quarters
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQXL(ws, xs, s, ab)                                                                                            \
  if (WS == ws && XS == xs && S == s && abl == ab) {                                                                  \
    using GG = wqx::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), (s) >= 3 ? 16384 : 32768>;                                                           \
    auto kf = wqx::kern<ws, xs, s, ab>;                                                                               \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqx::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (s) == 2 ? 2 : 1;                       \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = (s) == 2 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap, xmap2);                                               \
    TORCH_CHECK(e == cudaSuccess, "wqx launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQX_LIST(WQXL)
  TORCH_CHECK(false, "wqx: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}

#define RTZ_LIST RTZL(1, 8, 8, 1, 3, 1, 0, 129) RTZL(1, 8, 8, 1, 3, 1, 0, 1) RTZL(1, 8, 8, 1, 0, 1, 0, 0) RTZL(1, 8, 8, 1, 0, 1, 0, 1) RTZL(1, 8, 8, 1, 3, 1, 0, 128) RTZL(1, 8, 8, 1, 0, 1, 0, 129) RTZL(2, 8, 6, 2, 3, 1, 0, 129) RTZL(2, 8, 6, 2, 3, 1, 0, 1) RTZL(2, 8, 7, 2, 3, 1, 0, 129) RTZL(2, 8, 6, 2, 3, 1, 0, 128) RTZL(2, 8, 6, 1, 0, 1, 0, 129)
// rtz (agent_router4): router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, FP32 out).
// The router kernels before (rtw / rtws / rtc2 / rtx) feed their tiles by TMA, whose per-SM rate is capped at ~50 GB/s
// for L2-resident data (H100 micro-benchmark: 128 KB per SM in 2.8 us vs 1.3 us by cp.async / LDG). rtz moves both
// operands with per-thread cp.async 16 B copies into 128B-swizzled K-major shared-memory tiles (SS wgmma):
//  - W hi / lo, pre-packed in prepare() as [8 m64 tiles][128 k-blocks][64 rows][64 k] where tile row 16 w + g is the
//    hi of expert 32 tile + 8 w + g and row 16 w + 8 + g its lo (A operand, M = 64);
//  - x (128 tokens x the CTA's K range) as the B operand (N = 128 tokens). Rows past m are zero-filled.
// CTA = 128 tokens x RW m64 W tiles (RW consumer warpgroups) x KBC k-blocks, STG ring stages of one k-block each
// (STG >= KBC: everything resident, all copies issued at t = 0). Every consumer thread copies its share of each stage
// and signals the stage's mbarrier with cp.async.mbarrier.arrive.noinc. hi and lo of an expert land in one thread's
// accumulator (rows g, g + 8) and are added before the epilogue, which stages the CTA's fp32 partial
// [128 tokens][32 RW experts] in shared memory and adds it into the output with red.global.add.v4.f32. K range 0 of
// each output tile zeroes the tile at the start and publishes the call epoch (rtw's protocol: tick = per-CTA call
// counter, ready = per-tile epoch); a helper warpgroup does that while the consumers load and compute.
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

namespace rtz {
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
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
template <int PF> DEV void cp16x(uint32_t dst, const void* src, uint32_t n) {
  if constexpr (PF == 2) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
  else if constexpr (PF == 4) asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory"); }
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
DEV void red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

#define RTZ_F8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
// D[64 x 128] += A[64 x 16] (smem) * B[16 x 128] (smem), both K-major 128B-swizzled
DEV void wgmma_ss128(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
               "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
               "%64, %65, 1, 1, 1, 0, 0; }"
               : RTZ_F8(0), RTZ_F8(8), RTZ_F8(16), RTZ_F8(24), RTZ_F8(32), RTZ_F8(40), RTZ_F8(48), RTZ_F8(56)
               : "l"(a), "l"(b));
}

// D[64 x 128] += A[64 x 16] (registers, m16n8k16 A-fragment layout per warp) * B[16 x 128] (smem)
DEV void wgmma_rs128(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
               "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
               "{%64, %65, %66, %67}, %68, 1, 1, 1, 0; }"
               : RTZ_F8(0), RTZ_F8(8), RTZ_F8(16), RTZ_F8(24), RTZ_F8(32), RTZ_F8(40), RTZ_F8(48), RTZ_F8(56)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
DEV void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

template <int RW, int KBC, int STG, int NH, int LDR, int CL>
struct Geo {
  static constexpr int NCT = RW * 128, NTH = NCT + NH * 128;   // consumer warpgroups (one per m64 W tile) + NH helpers
  static constexpr int XT = 128 * 128;                    // x tile of one k-block: 128 tokens x 64 k bf16
  static constexpr int WT = 64 * 128;                     // one m64 W tile of one k-block
  static constexpr int STAGE = XT + RW * WT;
  static constexpr int NS = STG < KBC ? STG : KBC;        // stages actually allocated
  static constexpr int RING = NS * STAGE;
  // epilogue: CL = 2 pairs K ranges 2 i, 2 i + 1 in a cluster; rank r keeps half of the tile (RW = 2: W tile r's 32
  // experts, RW = 1: tokens 64 r .. 64 r + 63), receives the partner's partial of that half by st.async (RECV bytes)
  // and red.adds only its half: half the red traffic
  static constexpr int OT = (CL == 2 && RW == 1) ? 64 : 128;           // tokens of the tile this CTA adds
  static constexpr int OE = (CL == 2 && RW == 2) ? 32 : 32 * RW;       // experts of the tile this CTA adds
  static constexpr int PS = OE + 4;                       // staging row stride (floats): conflict-free fragment stores
  static constexpr int PB = OT * PS * 4;                  // staging (aliases the ring after the main loop)
  static constexpr int RECV = CL == 2 ? 128 * (RW == 2 ? 32 : 16) * 4 : 0;   // [thread][floats of the half]
  static constexpr int OFF_RECV = RING > PB ? RING : PB;
  static constexpr int OFF_BAR = OFF_RECV + RECV;
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * NS + 3) * 8 + 16;
  // copy issuers: LDR 0 = consumers, 1 = helper warpgroups, 2 = both. Loader li owns chunk column li & 7 and rows
  // (li >> 3) + i NLD / 8 of the x tile (XI per stage) and of the W tiles (WI per stage): with NLD a multiple of 64
  // every chunk of a thread has the same column and swizzle phase, so its copies are base + compile-time offsets
  // LDR 3: the helpers issue the first NS stages, the consumers the refills (so helper warp 0 is free for the epoch
  // right after its first issue round); both sets must be the same size (full[] counts NLD arrivals per phase)
  static constexpr int NLC = (LDR == 0 || LDR == 2) ? NCT : 0, NLH = LDR != 0 ? NH * 128 : 0, NLD = NLC + NLH;
  static_assert(LDR != 3 || NH * 128 == NCT, "LDR 3 needs as many helper threads as consumer threads");
  static constexpr int XI = 1024 / NLD, WI = RW * 512 / NLD;
  static constexpr int HR = NLH ? 64 : 48;                 // helper registers after the split
  static_assert(128 % KBC == 0 && (RW == 1 || RW == 2) && NH >= 1 && NH <= 3, "shape");
  static_assert(NLD % 64 == 0 && 1024 % NLD == 0 && (RW * 512) % NLD == 0, "loader count");
  static_assert(SMEM <= 232448, "shared memory");
  // register split when the launch allocation is short (>= 384 threads): helpers drop to HR, consumers grow by what
  // they free *within the launch allocation* (L per thread), or setmaxnreg.inc waits forever
  static constexpr int L = (65536 / NTH) / 8 * 8 > 255 ? 255 : (65536 / NTH) / 8 * 8;
  static constexpr int CR0 = L + ((L - HR) * NH * 128 / NCT) / 8 * 8;
  static constexpr int CR = CR0 > 240 ? 240 : CR0;
  static constexpr bool SPLIT = NTH >= 384;
  static_assert(!SPLIT || CR * NCT + HR * NH * 128 <= L * NTH, "register split exceeds the launch allocation");
};

// ABL (timing ablations, inexact): 1 no wgmma, 2 no reds, 4 no W copies, 8 no x copies; 16 epilogue stamps
// (diagnostic, exact; overwrite the k-block stamps 4-7)
// OPT: 1 = A (W) by ldmatrix into registers (RS wgmma: only B uses the wgmma smem path), 2 / 4 = L2::128B / L2::256B
// prefetch qualifier on the x copies
template <int RW, int KBC, int STG, int NH, int LDR, int CL, int ABL, int OPT>
__global__ void __launch_bounds__((RW + NH) * 128, 1)
kern(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ tick,
     unsigned* __restrict__ ready, int m, long long* __restrict__ tl) {
  using GG = Geo<RW, KBC, STG, NH, LDR, CL>;
  static_assert(!(OPT & 128) || CL == 1, "tile-fastest CTA order needs CL == 1");
  constexpr int NCT = GG::NCT, NS = GG::NS, RG = 8 / RW, S = 128 / KBC, Q = 8 * RW;
  constexpr int NLC = GG::NLC, NLD = GG::NLD, XI = GG::XI, WI = GG::WI;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  float* P = (float*)smem;
  uint64_t* full = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* empty = full + NS;
  uint64_t* rdy = empty + NS;
  uint64_t* rbar = rdy + 1;   // CL = 2: the partner's half-partial landed
  const int tid = threadIdx.x;
  // OPT & 512: 4 extra CTAs (blockIdx 0..3, dispatched first, on the otherwise idle SMs) zero the output tiles and
  // count each call into ready[tile] (red.release.add, no epoch atomic); every work CTA's helper thread 0 waits for
  // ready[tile] >= its own call number. Otherwise K range 0 zeroes its tile (after its helper warp 0's copies).
  constexpr int NZC = (OPT & 512) ? 4 : 0;
  if (NZC && (int)blockIdx.x < NZC) {
    const int ntl = ((int)gridDim.x - NZC) / S, per = ntl / NZC;   // tiles, tiles per zeroing CTA
    for (int t = (int)blockIdx.x * per; t < ((int)blockIdx.x + 1) * per; t++) {
      const int zt0 = (t / RG) * 128, ze0 = (t % RG) * 32 * RW, rows = min(128, m - zt0);
      for (int q = tid; q < rows * Q; q += GG::NTH)
        *(float4*)(out + (size_t)(zt0 + q / Q) * 256 + ze0 + 4 * (q % Q)) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      for (int t = (int)blockIdx.x * per; t < ((int)blockIdx.x + 1) * per; t++)
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ready + t) : "memory");
      if (tl) tl[(size_t)blockIdx.x * 16 + 6] = gtime();
    }
    return;
  }
  const int bw = (int)blockIdx.x - NZC;   // work CTA index
  // CTA order: OPT & 128 (CL = 1 only): tile fastest (the CTAs sharing an x tile are consecutive), else K range fastest
  const int ntile = ((int)gridDim.x - NZC) / S;
  const int ks = (OPT & 128) ? bw / ntile : bw % S;
  const int tile = (OPT & 128) ? bw % ntile : bw / S;   // tile = tt * RG + rg
  const int rg = tile % RG, tt = tile / RG;
  const int t0 = tt * 128, e0 = rg * 32 * RW, kb0 = ks * KBC;
  long long* tlc = tl ? tl + (size_t)blockIdx.x * 16 : nullptr;
  if (tlc && tid == 0) tlc[0] = gtime();
  // call epoch: K range 0 (zc) zeroes the output tile and publishes the epoch; the other K ranges' helper thread 0
  // waits for it; both after helper warp 0 issued its copies
  const bool zc = NZC == 0 && ks == 0;
  unsigned epf = 0;   // call epoch - 1 (the atomic is in flight while the copies go out)
  if (tid == NCT) epf = atomicAdd(tick + bw, 1u);
  auto zero_tile = [&](const int i0, const int stride) {
    const int rows = min(128, m - t0);
    for (int q = i0; q < rows * Q; q += stride)
      *(float4*)(out + (size_t)(t0 + q / Q) * 256 + e0 + 4 * (q % Q)) = make_float4(0.f, 0.f, 0.f, 0.f);
  };
  auto publish = [&]() {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(epf + 1u) : "memory");
    if (tlc) tlc[6] = gtime();
    mbar_arrive(s2u(rdy));
  };
  if (tid == 0) {
    for (int j = 0; j < NS; j++) { mbar_init(s2u(&full[j]), NLD); mbar_init(s2u(&empty[j]), NCT); }
    mbar_init(s2u(rdy), 1);
    if (CL == 2) { mbar_init(s2u(rbar), 1); mbar_expect_tx(s2u(rbar), GG::RECV); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // the receive barrier is set up
  // loader li: chunk column xc = li & 7, rows r_i = (li >> 3) + i NLD / 8 of the stage's x tile (i < XI) and of its W
  // rows (i < WI); smem row r at r * 128, chunk c at ((c ^ (r & 7)) << 4) (the 128B swizzle; r & 7 == (li >> 3) & 7)
  auto issue_all = [&](const int li, const int j0, const int j1, const bool wait_empty) {
    const int xr0 = li >> 3, xc = li & 7;
    const uint32_t cofs = (uint32_t)((xc ^ (xr0 & 7)) << 4);
    const __nv_bfloat16* xs[XI];
    uint32_t xz[XI];
#pragma unroll
    for (int i = 0; i < XI; i++) {
      const int tok = t0 + xr0 + i * (NLD / 8);
      xs[i] = x + (size_t)(tok < m ? tok : 0) * 8192 + (size_t)kb0 * 64 + xc * 8;
      xz[i] = tok < m ? 16u : 0u;
    }
    const __nv_bfloat16* ws = wp + ((size_t)(rg * RW) * 128 + kb0) * 4096 + (size_t)xr0 * 64 + xc * 8;
    for (int j = j0; j < j1; j++) {
      const int slot = j % NS;
      if (wait_empty && j >= NS) mbar_wait(s2u(&empty[slot]), ((j / NS) - 1) & 1);
      const uint32_t st = sb + slot * GG::STAGE + (uint32_t)xr0 * 128 + cofs;
      if (!(ABL & 8)) {
#pragma unroll
        for (int i = 0; i < XI; i++) cp16x<(OPT & 6)>(st + i * (NLD / 8) * 128, xs[i] + j * 64, xz[i]);
      }
      if (!(ABL & 4)) {
#pragma unroll
        for (int i = 0; i < WI; i++) {
          // W row r = xr0 + i NLD / 8 of the stage: tile r >> 6 (+ 128 k-blocks x 4096 elements), row r & 63
          const int r = xr0 + i * (NLD / 8);
          cp16(st + GG::XT + i * (NLD / 8) * 128, ws + (size_t)(r >> 6) * 128 * 4096 - (size_t)(r >> 6) * 64 * 64 + (size_t)j * 4096 + (size_t)i * (NLD / 8) * 64, 16u);
        }
      }
      cp_arrive(s2u(&full[slot]));
    }
  };
  if (tid >= NCT) {
    if constexpr (GG::SPLIT) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(GG::HR) : "memory");
    const int h = tid - NCT, hw = h >> 5, hl = h & 31;
    // OPT & 256: the zeroing CTA's helper warp 0 zeroes and publishes before issuing its copies (its share of the
    // stages goes out ~1 fence later) instead of after its whole issue loop (refill waits included)
    if ((OPT & 256) && zc && hw == 0) {
      zero_tile(hl, 32);
      __threadfence();
      __syncwarp();
      if (hl == 0) publish();
    }
    if (LDR != 0) issue_all(NLC + h, 0, LDR == 3 ? NS : KBC, LDR != 3);
    if (hw == 0) {
      if (zc) {   // (zeroing by the consumers instead cost the zeroing CTA up to 4 us: its fence waits behind the copies)
        if (!(OPT & 256)) {
          zero_tile(hl, 32);
          __threadfence();
          __syncwarp();
          if (hl == 0) publish();
        }
      } else if (hl == 0) {
        unsigned v;
        long long spins = 0;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
          if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
        } while ((int)(v - (epf + 1u)) < 0);
        if (tlc) tlc[6] = gtime();
        mbar_arrive(s2u(rdy));
      }
    }
    return;
  }
  if constexpr (GG::SPLIT) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(GG::CR) : "memory");
  const int rw = tid >> 7, w = (tid >> 5) & 3, l = tid & 31;
  if (LDR == 0 || LDR == 2) issue_all(tid, 0, NS, false);
  if (tlc && tid == 0) tlc[1] = gtime();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  // ldmatrix.x4 of this warp's 16 W rows x one k16 step: lane i addresses row 8 ((i >> 3) & 1) + (i & 7) of the warp's
  // rows, 16 B chunk 2 s + (i >> 4) -> registers = the m16n8k16 A fragment (a0 rows 0-7 / k 0-7, a1 rows 8-15, a2 / a3 k 8-15)
  const int lrow = 16 * w + ((l >> 3) & 1) * 8 + (l & 7), lch = l >> 4;
  uint32_t af[2][4][4];
  auto lda = [&](const int j, uint32_t (&A)[4][4]) {
    const uint32_t wa = sb + (j % NS) * GG::STAGE + GG::XT + rw * GG::WT + lrow * 128;
#pragma unroll
    for (int s = 0; s < 4; s++) ldsm4(A[s], wa + (((2 * s + lch) ^ (lrow & 7)) << 4));
  };
  // slot of k-block j - 1 is free once every consumer warpgroup retired that group: refill it (consumers issue) or
  // tell the loaders (empty barrier)
  auto release = [&](const int j) {
    if (NS < KBC && j >= 1 && j - 1 + NS < KBC) {
      if (LDR == 1 || LDR == 2) mbar_arrive(s2u(&empty[(j - 1) % NS]));
      if (LDR != 1) {
        asm volatile("bar.sync 3, %0;" :: "n"(NCT) : "memory");
        issue_all(tid, j - 1 + NS, j + NS, false);
      }
    }
  };
  if constexpr (OPT & 1) {
    // RS path: fully unrolled (static register buffers, no divergent code between the ldmatrix and the wgmma, or
    // ptxas serializes every wgmma: C7520)
    mbar_wait(s2u(&full[0]), 0);
    if (tlc && tid == 0) { tlc[2] = gtime(); tlc[8] = tlc[2]; }
    lda(0, af[0]);
#pragma unroll
    for (int j = 0; j < KBC; j++) {
      const uint32_t xa = sb + (j % NS) * GG::STAGE;
      if (!(ABL & 1)) {
#pragma unroll
        for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; s++) wgmma_rs128(acc, af[j & 1][s], make_desc(xa + s * 32));
        wg_commit();
      }
      if (j + 1 < KBC) {   // A of k-block j + 1 (its stage landed; the group that read that register buffer retired)
        mbar_wait(s2u(&full[(j + 1) % NS]), ((j + 1) / NS) & 1);
        if (tlc && tid == 0 && j + 1 < 8) tlc[8 + j + 1] = gtime();
        wg_wait<1>();
        lda(j + 1, af[(j + 1) & 1]);
      }
      release(j);
    }
  } else {
#pragma unroll 1
    for (int j = 0; j < KBC; j++) {
      const int slot = j % NS;
      mbar_wait(s2u(&full[slot]), (j / NS) & 1);
      if (tlc && tid == 0) { if (j == 0) tlc[2] = gtime(); if (j < 8) tlc[8 + j] = gtime(); }
      const uint32_t xa = sb + slot * GG::STAGE, wa = xa + GG::XT + rw * GG::WT;
      if (!(ABL & 1)) {
#pragma unroll
        for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; s++) wgmma_ss128(acc, make_desc(wa + s * 32), make_desc(xa + s * 32));
        wg_commit();
      }
      if (NS < KBC && j >= 1 && j - 1 + NS < KBC) wg_wait<1>();
      release(j);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tlc && tid == 0) tlc[3] = gtime();
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");   // every warpgroup is done reading the ring (staging aliases it)
  {
    // fold hi + lo (rows g and g + 8): f[2 j + h] = expert 32 rw + 8 w + g, token 8 j + 2 t + h
    const int g = l >> 2, t = l & 3;
    float f[32];
#pragma unroll
    for (int j = 0; j < 16; j++) { f[2 * j] = acc[4 * j] + acc[4 * j + 2]; f[2 * j + 1] = acc[4 * j + 1] + acc[4 * j + 3]; }
    int col = 32 * rw + 8 * w + g;
    bool stage_me = true;
    int jlo = 0, jn = 16;
    if constexpr (CL == 2) {
      uint32_t rank;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
      const uint32_t rv = s2u(smem + GG::OFF_RECV) + (uint32_t)(tid & 127) * (RW == 2 ? 128 : 64);
      // RW = 2: warpgroup rw != rank sends all 32 values; RW = 1: every thread sends the 16 of the other token half
      const bool sender = RW == 2 ? (rw != (int)rank) : true;
      if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[12 + (tid >> 7)] = gtime();   // epilogue stamps (diagnostic)
      if (sender) {
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // partner's receive barrier is initialized
        if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[14] = gtime();
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(rv), "r"(rank ^ 1u));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(rank ^ 1u));
        // values f[2 j0 .. 2 j0 + 4 nv) (static indices per branch: no local-memory array)
        auto push = [&](const int j0, const int nv) {
#pragma unroll
          for (int v = 0; v < nv; v++)
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                         :: "r"(dst + v * 16), "f"(f[2 * j0 + 4 * v]), "f"(f[2 * j0 + 4 * v + 1]), "f"(f[2 * j0 + 4 * v + 2]),
                            "f"(f[2 * j0 + 4 * v + 3]), "r"(bar) : "memory");
        };
        if (RW == 2) push(0, 8);
        else if (rank == 0) push(8, 4);
        else push(0, 4);
      }
      if (RW == 2) stage_me = !sender;
      if (stage_me) {
        jlo = RW == 2 ? 0 : 8 * (int)rank;
        jn = RW == 2 ? 16 : 8;
        mbar_wait(s2u(rbar), 0);   // the partner's values for my half (fragment order of the same thread index)
        if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[15] = gtime();
        const float4* rp = (const float4*)(smem + GG::OFF_RECV + (size_t)(tid & 127) * (RW == 2 ? 128 : 64));
        auto addr = [&](const int j0, const int nv) {
#pragma unroll
          for (int v = 0; v < nv; v++) {
            const float4 u = rp[v];
            f[2 * j0 + 4 * v] += u.x; f[2 * j0 + 4 * v + 1] += u.y; f[2 * j0 + 4 * v + 2] += u.z; f[2 * j0 + 4 * v + 3] += u.w;
          }
        };
        if (RW == 2) addr(0, 8);
        else if (rank == 0) addr(0, 4);
        else addr(8, 4);
        if (RW == 2) col = 8 * w + g;
      }
    }
    if (stage_me) {   // stage P[token - token0 of the half][expert col of the half]
#pragma unroll
      for (int j = 0; j < 16; j++) {
        if (j >= jlo && j < jlo + jn) {
          const int tok = 8 * (j - jlo) + 2 * t;
          P[tok * GG::PS + col] = f[2 * j];
          P[(tok + 1) * GG::PS + col] = f[2 * j + 1];
        }
      }
    }
  }
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");
  mbar_wait(s2u(rdy), 0);
  if (tlc && tid == 0) tlc[4] = gtime();
  if (!(ABL & 2)) {
    int tb = t0, eb = e0;
    if constexpr (CL == 2) {
      uint32_t rank;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
      if (RW == 2) eb += 32 * (int)rank; else tb += 64 * (int)rank;
    }
    constexpr int OQ = GG::OE / 4;
#pragma unroll
    for (int idx = tid; idx < GG::OT * OQ; idx += NCT) {
      const int tok = idx / OQ, q = idx % OQ;
      const float4 v = *(const float4*)(P + tok * GG::PS + 4 * q);
      if (tb + tok < m) red4(out + (size_t)(tb + tok) * 256 + eb + 4 * q, v);
    }
  }
  if (tlc && tid == 0) { tlc[5] = gtime(); unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); tlc[7] = sm; }
}
}  // namespace rtz

// wp: packed BF16 hi / lo [8 m64 tiles][128 k-blocks][64 rows][64 k] (see pack_rtz in the harness); x: BF16 [m, 8192];
// out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles]; tl: int64 [grid * 16] or empty.
void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && wp.numel() == (int64_t)256 * 8192 * 2 && m >= 1 && m <= 256, "rtz: router shape");
  const int TT = (m + 127) / 128, RG = 8 / (int)RW, S = 128 / (int)KBC, G = TT * RG * S + ((OPT & 512) ? 4 : 0);
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= TT * RG, "rtz: tick / ready too small");
  long long* tlp = tl.numel() >= (int64_t)G * 16 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTZL(rw, kbc, stg, nh, ldr, cl, abl, opt)                                                                 \
  if (RW == rw && KBC == kbc && STG == stg && NH == nh && LDR == ldr && CL == cl && ABL == abl && (OPT & ~64) == opt) { \
    using GG = rtz::Geo<rw, kbc, stg, nh, ldr, cl>;                                                                 \
    auto kf = rtz::kern<rw, kbc, stg, nh, ldr, cl, abl, opt>;                                                       \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    if (cl == 1 && !(OPT & 64)) {   /* plain launch: a cluster attribute (even of size 1) halves shared-data ingress */ \
      kf<<<G, GG::NTH, GG::SMEM, st>>>((const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(),   \
                                       out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
      cudaError_t e = cudaGetLastError();                                                                           \
      TORCH_CHECK(e == cudaSuccess, "rtz launch: ", cudaGetErrorString(e));                                         \
      return;                                                                                                       \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(GG::NTH); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;   \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(), \
                                       out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
    TORCH_CHECK(e == cudaSuccess, "rtz launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
#ifndef RTZ_LIST
#define RTZ_LIST RTZL(1, 8, 8, 2, 1, 1, 0, 1) RTZL(2, 8, 6, 2, 1, 1, 0, 1)
#endif
  RTZ_LIST
  TORCH_CHECK(false, "rtz: no instantiation RW=", RW, " KBC=", KBC, " STG=", STG, " NH=", NH, " LDR=", LDR, " CL=", CL, " ABL=", ABL, " OPT=", OPT);
}

#define RTZY_LIST RTZYL(2, 8, 7, 2, 3, 1, 0, 641) RTZYL(2, 8, 6, 2, 3, 1, 0, 1152)
// rtzy (agent_m256, Oct 29): copy of src/rtz.cu (agent_router4) with OPT 512 = NZ = 4 dedicated zeroing CTAs (blockIdx
// 0..3, the otherwise idle SMs: zero the output and publish every tile's call epoch at t ~ 0; no work CTA zeroes, the
// helper warp 0 of every work CTA only polls) and OPT 1024 = staged first issue (every loader issues stage 0, sleeps
// ~0.3 us, then the other initial stages: all CTAs' first-k-block requests reach the memory system before the bulk).
// rtz (agent_router4): router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, FP32 out).
// The router kernels before (rtw / rtws / rtc2 / rtx) feed their tiles by TMA, whose per-SM rate is capped at ~50 GB/s
// for L2-resident data (H100 micro-benchmark: 128 KB per SM in 2.8 us vs 1.3 us by cp.async / LDG). rtz moves both
// operands with per-thread cp.async 16 B copies into 128B-swizzled K-major shared-memory tiles (SS wgmma):
//  - W hi / lo, pre-packed in prepare() as [8 m64 tiles][128 k-blocks][64 rows][64 k] where tile row 16 w + g is the
//    hi of expert 32 tile + 8 w + g and row 16 w + 8 + g its lo (A operand, M = 64);
//  - x (128 tokens x the CTA's K range) as the B operand (N = 128 tokens). Rows past m are zero-filled.
// CTA = 128 tokens x RW m64 W tiles (RW consumer warpgroups) x KBC k-blocks, STG ring stages of one k-block each
// (STG >= KBC: everything resident, all copies issued at t = 0). Every consumer thread copies its share of each stage
// and signals the stage's mbarrier with cp.async.mbarrier.arrive.noinc. hi and lo of an expert land in one thread's
// accumulator (rows g, g + 8) and are added before the epilogue, which stages the CTA's fp32 partial
// [128 tokens][32 RW experts] in shared memory and adds it into the output with red.global.add.v4.f32. K range 0 of
// each output tile zeroes the tile at the start and publishes the call epoch (rtw's protocol: tick = per-CTA call
// counter, ready = per-tile epoch); a helper warpgroup does that while the consumers load and compute.
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

namespace rtzy {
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
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
template <int PF> DEV void cp16x(uint32_t dst, const void* src, uint32_t n) {
  if constexpr (PF == 2) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
  else if constexpr (PF == 4) asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory"); }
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
DEV void red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEV void bulk_red_f32(float* g, uint32_t s, uint32_t bytes) {   // TMA-engine FP32 add of a smem row into global memory
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(g), "r"(s), "r"(bytes) : "memory");
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

#define RTZ_F8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
// D[64 x 128] += A[64 x 16] (smem) * B[16 x 128] (smem), both K-major 128B-swizzled
DEV void wgmma_ss128(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
               "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
               "%64, %65, 1, 1, 1, 0, 0; }"
               : RTZ_F8(0), RTZ_F8(8), RTZ_F8(16), RTZ_F8(24), RTZ_F8(32), RTZ_F8(40), RTZ_F8(48), RTZ_F8(56)
               : "l"(a), "l"(b));
}

// D[64 x 128] += A[64 x 16] (registers, m16n8k16 A-fragment layout per warp) * B[16 x 128] (smem)
DEV void wgmma_rs128(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
               "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
               "{%64, %65, %66, %67}, %68, 1, 1, 1, 0; }"
               : RTZ_F8(0), RTZ_F8(8), RTZ_F8(16), RTZ_F8(24), RTZ_F8(32), RTZ_F8(40), RTZ_F8(48), RTZ_F8(56)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
DEV void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

template <int RW, int KBC, int STG, int NH, int LDR, int CL>
struct Geo {
  static constexpr int NCT = RW * 128, NTH = NCT + NH * 128;   // consumer warpgroups (one per m64 W tile) + NH helpers
  static constexpr int XT = 128 * 128;                    // x tile of one k-block: 128 tokens x 64 k bf16
  static constexpr int WT = 64 * 128;                     // one m64 W tile of one k-block
  static constexpr int STAGE = XT + RW * WT;
  static constexpr int NS = STG < KBC ? STG : KBC;        // stages actually allocated
  static constexpr int RING = NS * STAGE;
  // epilogue: CL = 2 pairs K ranges 2 i, 2 i + 1 in a cluster; rank r keeps half of the tile (RW = 2: W tile r's 32
  // experts, RW = 1: tokens 64 r .. 64 r + 63), receives the partner's partial of that half by st.async (RECV bytes)
  // and red.adds only its half: half the red traffic
  static constexpr int OT = (CL == 2 && RW == 1) ? 64 : 128;           // tokens of the tile this CTA adds
  static constexpr int OE = (CL == 2 && RW == 2) ? 32 : 32 * RW;       // experts of the tile this CTA adds
  static constexpr int PS = OE + 4;                       // staging row stride (floats): conflict-free fragment stores
  static constexpr int PB = OT * PS * 4;                  // staging (aliases the ring after the main loop)
  static constexpr int RECV = CL == 2 ? 128 * (RW == 2 ? 32 : 16) * 4 : 0;   // [thread][floats of the half]
  static constexpr int OFF_RECV = RING > PB ? RING : PB;
  static constexpr int OFF_BAR = OFF_RECV + RECV;
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * NS + 3) * 8 + 16;
  // copy issuers: LDR 0 = consumers, 1 = helper warpgroups, 2 = both. Loader li owns chunk column li & 7 and rows
  // (li >> 3) + i NLD / 8 of the x tile (XI per stage) and of the W tiles (WI per stage): with NLD a multiple of 64
  // every chunk of a thread has the same column and swizzle phase, so its copies are base + compile-time offsets
  // LDR 3: the helpers issue the first NS stages, the consumers the refills (so helper warp 0 is free for the epoch
  // right after its first issue round); both sets must be the same size (full[] counts NLD arrivals per phase)
  static constexpr int NLC = (LDR == 0 || LDR == 2) ? NCT : 0, NLH = LDR != 0 ? NH * 128 : 0, NLD = NLC + NLH;
  static_assert(LDR != 3 || NH * 128 == NCT, "LDR 3 needs as many helper threads as consumer threads");
  static constexpr int XI = 1024 / NLD, WI = RW * 512 / NLD;
  static constexpr int HR = NLH ? 64 : 48;                 // helper registers after the split
  static_assert(128 % KBC == 0 && (RW == 1 || RW == 2) && NH >= 1 && NH <= 3, "shape");
  static_assert(NLD % 64 == 0 && 1024 % NLD == 0 && (RW * 512) % NLD == 0, "loader count");
  static_assert(SMEM <= 232448, "shared memory");
  // register split when the launch allocation is short (>= 384 threads): helpers drop to HR, consumers grow by what
  // they free *within the launch allocation* (L per thread), or setmaxnreg.inc waits forever
  static constexpr int L = (65536 / NTH) / 8 * 8 > 255 ? 255 : (65536 / NTH) / 8 * 8;
  static constexpr int CR0 = L + ((L - HR) * NH * 128 / NCT) / 8 * 8;
  static constexpr int CR = CR0 > 240 ? 240 : CR0;
  static constexpr bool SPLIT = NTH >= 384;
  static_assert(!SPLIT || CR * NCT + HR * NH * 128 <= L * NTH, "register split exceeds the launch allocation");
};

// ABL (timing ablations, inexact): 1 no wgmma, 2 no reds, 4 no W copies, 8 no x copies; 16 epilogue stamps
// (diagnostic, exact; overwrite the k-block stamps 4-7)
// OPT: 1 = A (W) by ldmatrix into registers (RS wgmma: only B uses the wgmma smem path), 2 / 4 = L2::128B / L2::256B
// prefetch qualifier on the x copies, 512 = zeroing CTAs (grid + 4), 1024 = staged first issue, 2048 = bulk-reduce
// epilogue (one cp.reduce.async.bulk .add.f32 per staged token row instead of element-wise red.global.add.v4)
template <int RW, int KBC, int STG, int NH, int LDR, int CL, int ABL, int OPT>
__global__ void __launch_bounds__((RW + NH) * 128, 1)
kern(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ tick,
     unsigned* __restrict__ ready, int m, long long* __restrict__ tl) {
  using GG = Geo<RW, KBC, STG, NH, LDR, CL>;
  static_assert(!(OPT & 128) || CL == 1, "tile-fastest CTA order needs CL == 1");
  constexpr int NCT = GG::NCT, NS = GG::NS, RG = 8 / RW, S = 128 / KBC, Q = 8 * RW;
  constexpr int NLC = GG::NLC, NLD = GG::NLD, XI = GG::XI, WI = GG::WI;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  float* P = (float*)smem;
  uint64_t* full = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* empty = full + NS;
  uint64_t* rdy = empty + NS;
  uint64_t* rbar = rdy + 1;   // CL = 2: the partner's half-partial landed
  const int tid = threadIdx.x;
  constexpr bool ZCTA = OPT & 512;          // 4 zeroing CTAs (blockIdx 0..3) in front of the work CTAs
  static_assert(!ZCTA || CL == 1, "zeroing CTAs need CL == 1");
  long long* tlc = tl ? tl + (size_t)blockIdx.x * 16 : nullptr;
  if (tlc && tid == 0) tlc[0] = gtime();
  if constexpr (ZCTA) {
    if ((int)blockIdx.x < 4) {
      // zeroing CTA z: output columns [64 z, 64 z + 64) of rows < m, then publish the epoch of every tile they cover
      // (RW = 1: rg = 2 z, 2 z + 1; RW = 2: rg = z; all token tiles)
      // publish = one release increment of each covered tile's ready counter (no tick round trip on this path: the
      // ready counters advance once per call, like every work CTA's tick, so ready >= epoch <=> zeroed for this call);
      // one fence (thread 0 after the CTA barrier: cumulative over the CTA's zeroing stores)
      const int z = (int)blockIdx.x;
      for (int q = tid; q < m * 16; q += (int)blockDim.x)
        *(float4*)(out + (size_t)(q >> 4) * 256 + 64 * z + 4 * (q & 15)) = make_float4(0.f, 0.f, 0.f, 0.f);
      __syncthreads();
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        const int TTn = (m + 127) / 128;
        for (int tt_ = 0; tt_ < TTn; tt_++)
          for (int r_ = (64 * z) / (32 * RW); r_ < (64 * z + 64) / (32 * RW); r_++)
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ready + tt_ * RG + r_) : "memory");
        if (tlc) tlc[6] = gtime();
      }
      return;
    }
  }
  const int bw = ZCTA ? (int)blockIdx.x - 4 : (int)blockIdx.x;   // work CTA index
  const int nwork = ZCTA ? (int)gridDim.x - 4 : (int)gridDim.x;
  // CTA order: OPT & 128 (CL = 1 only): tile fastest (the CTAs sharing an x tile are consecutive), else K range fastest
  const int ntile = nwork / S;
  const int ks = (OPT & 128) ? bw / ntile : bw % S;
  const int tile = (OPT & 128) ? bw % ntile : bw / S;   // tile = tt * RG + rg
  const int rg = tile % RG, tt = tile / RG;
  const int t0 = tt * 128, e0 = rg * 32 * RW, kb0 = ks * KBC;
  // call epoch: K range 0 (zc) zeroes the output tile and publishes the epoch; the other K ranges' helper thread 0
  // waits for it; both after helper warp 0 issued its copies
  const bool zc = !ZCTA && ks == 0;
  unsigned epf = 0;   // call epoch - 1 (the atomic is in flight while the copies go out)
  if (tid == NCT) epf = atomicAdd(tick + blockIdx.x, 1u);
  auto zero_tile = [&](const int i0, const int stride) {
    const int rows = min(128, m - t0);
    for (int q = i0; q < rows * Q; q += stride)
      *(float4*)(out + (size_t)(t0 + q / Q) * 256 + e0 + 4 * (q % Q)) = make_float4(0.f, 0.f, 0.f, 0.f);
  };
  auto publish = [&]() {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(epf + 1u) : "memory");
    if (tlc) tlc[6] = gtime();
    mbar_arrive(s2u(rdy));
  };
  if (tid == 0) {
    for (int j = 0; j < NS; j++) { mbar_init(s2u(&full[j]), NLD); mbar_init(s2u(&empty[j]), NCT); }
    mbar_init(s2u(rdy), 1);
    if (CL == 2) { mbar_init(s2u(rbar), 1); mbar_expect_tx(s2u(rbar), GG::RECV); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // the receive barrier is set up
  // loader li: chunk column xc = li & 7, rows r_i = (li >> 3) + i NLD / 8 of the stage's x tile (i < XI) and of its W
  // rows (i < WI); smem row r at r * 128, chunk c at ((c ^ (r & 7)) << 4) (the 128B swizzle; r & 7 == (li >> 3) & 7)
  auto issue_all = [&](const int li, const int j0, const int j1, const bool wait_empty) {
    const int xr0 = li >> 3, xc = li & 7;
    const uint32_t cofs = (uint32_t)((xc ^ (xr0 & 7)) << 4);
    const __nv_bfloat16* xs[XI];
    uint32_t xz[XI];
#pragma unroll
    for (int i = 0; i < XI; i++) {
      const int tok = t0 + xr0 + i * (NLD / 8);
      xs[i] = x + (size_t)(tok < m ? tok : 0) * 8192 + (size_t)kb0 * 64 + xc * 8;
      xz[i] = tok < m ? 16u : 0u;
    }
    const __nv_bfloat16* ws = wp + ((size_t)(rg * RW) * 128 + kb0) * 4096 + (size_t)xr0 * 64 + xc * 8;
    for (int j = j0; j < j1; j++) {
      const int slot = j % NS;
      if (wait_empty && j >= NS) mbar_wait(s2u(&empty[slot]), ((j / NS) - 1) & 1);
      const uint32_t st = sb + slot * GG::STAGE + (uint32_t)xr0 * 128 + cofs;
      if (!(ABL & 8)) {
#pragma unroll
        for (int i = 0; i < XI; i++) cp16x<(OPT & 6)>(st + i * (NLD / 8) * 128, xs[i] + j * 64, xz[i]);
      }
      if (!(ABL & 4)) {
#pragma unroll
        for (int i = 0; i < WI; i++) {
          // W row r = xr0 + i NLD / 8 of the stage: tile r >> 6 (+ 128 k-blocks x 4096 elements), row r & 63
          const int r = xr0 + i * (NLD / 8);
          cp16(st + GG::XT + i * (NLD / 8) * 128, ws + (size_t)(r >> 6) * 128 * 4096 - (size_t)(r >> 6) * 64 * 64 + (size_t)j * 4096 + (size_t)i * (NLD / 8) * 64, 16u);
        }
      }
      cp_arrive(s2u(&full[slot]));
    }
  };
  if (tid >= NCT) {
    if constexpr (GG::SPLIT) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(GG::HR) : "memory");
    const int h = tid - NCT, hw = h >> 5, hl = h & 31;
    // OPT & 256: the zeroing CTA's helper warp 0 zeroes and publishes before issuing its copies (its share of the
    // stages goes out ~1 fence later) instead of after its whole issue loop (refill waits included)
    if ((OPT & 256) && zc && hw == 0) {
      zero_tile(hl, 32);
      __threadfence();
      __syncwarp();
      if (hl == 0) publish();
    }
    if (LDR != 0) {
      if (OPT & 1024) {   // stage 0 first; the rest after the whole grid's first requests went out
        issue_all(NLC + h, 0, 1, false);
        __nanosleep(300);
        issue_all(NLC + h, 1, LDR == 3 ? NS : KBC, LDR != 3);
      } else {
        issue_all(NLC + h, 0, LDR == 3 ? NS : KBC, LDR != 3);
      }
    }
    if (hw == 0) {
      if (zc) {   // (zeroing by the consumers instead cost the zeroing CTA up to 4 us: its fence waits behind the copies)
        if (!(OPT & 256)) {
          zero_tile(hl, 32);
          __threadfence();
          __syncwarp();
          if (hl == 0) publish();
        }
      } else if (hl == 0) {
        unsigned v;
        long long spins = 0;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
          if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
        } while ((int)(v - (epf + 1u)) < 0);
        if (tlc) tlc[6] = gtime();
        mbar_arrive(s2u(rdy));
      }
    }
    return;
  }
  if constexpr (GG::SPLIT) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(GG::CR) : "memory");
  const int rw = tid >> 7, w = (tid >> 5) & 3, l = tid & 31;
  if (LDR == 0 || LDR == 2) {
    if (OPT & 1024) { issue_all(tid, 0, 1, false); __nanosleep(300); issue_all(tid, 1, NS, false); }
    else issue_all(tid, 0, NS, false);
  }
  if (tlc && tid == 0) tlc[1] = gtime();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  // ldmatrix.x4 of this warp's 16 W rows x one k16 step: lane i addresses row 8 ((i >> 3) & 1) + (i & 7) of the warp's
  // rows, 16 B chunk 2 s + (i >> 4) -> registers = the m16n8k16 A fragment (a0 rows 0-7 / k 0-7, a1 rows 8-15, a2 / a3 k 8-15)
  const int lrow = 16 * w + ((l >> 3) & 1) * 8 + (l & 7), lch = l >> 4;
  uint32_t af[2][4][4];
  auto lda = [&](const int j, uint32_t (&A)[4][4]) {
    const uint32_t wa = sb + (j % NS) * GG::STAGE + GG::XT + rw * GG::WT + lrow * 128;
#pragma unroll
    for (int s = 0; s < 4; s++) ldsm4(A[s], wa + (((2 * s + lch) ^ (lrow & 7)) << 4));
  };
  // slot of k-block j - 1 is free once every consumer warpgroup retired that group: refill it (consumers issue) or
  // tell the loaders (empty barrier)
  auto release = [&](const int j) {
    if (NS < KBC && j >= 1 && j - 1 + NS < KBC) {
      if (LDR == 1 || LDR == 2) mbar_arrive(s2u(&empty[(j - 1) % NS]));
      if (LDR != 1) {
        asm volatile("bar.sync 3, %0;" :: "n"(NCT) : "memory");
        issue_all(tid, j - 1 + NS, j + NS, false);
      }
    }
  };
  if constexpr (OPT & 1) {
    // RS path: fully unrolled (static register buffers, no divergent code between the ldmatrix and the wgmma, or
    // ptxas serializes every wgmma: C7520)
    mbar_wait(s2u(&full[0]), 0);
    if (tlc && tid == 0) { tlc[2] = gtime(); tlc[8] = tlc[2]; }
    lda(0, af[0]);
#pragma unroll
    for (int j = 0; j < KBC; j++) {
      const uint32_t xa = sb + (j % NS) * GG::STAGE;
      if (!(ABL & 1)) {
#pragma unroll
        for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; s++) wgmma_rs128(acc, af[j & 1][s], make_desc(xa + s * 32));
        wg_commit();
      }
      if (j + 1 < KBC) {   // A of k-block j + 1 (its stage landed; the group that read that register buffer retired)
        mbar_wait(s2u(&full[(j + 1) % NS]), ((j + 1) / NS) & 1);
        if (tlc && tid == 0 && j + 1 < 8) tlc[8 + j + 1] = gtime();
        wg_wait<1>();
        lda(j + 1, af[(j + 1) & 1]);
      }
      release(j);
    }
  } else {
#pragma unroll 1
    for (int j = 0; j < KBC; j++) {
      const int slot = j % NS;
      mbar_wait(s2u(&full[slot]), (j / NS) & 1);
      if (tlc && tid == 0) { if (j == 0) tlc[2] = gtime(); if (j < 8) tlc[8 + j] = gtime(); }
      const uint32_t xa = sb + slot * GG::STAGE, wa = xa + GG::XT + rw * GG::WT;
      if (!(ABL & 1)) {
#pragma unroll
        for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; s++) wgmma_ss128(acc, make_desc(wa + s * 32), make_desc(xa + s * 32));
        wg_commit();
      }
      if (NS < KBC && j >= 1 && j - 1 + NS < KBC) wg_wait<1>();
      release(j);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tlc && tid == 0) tlc[3] = gtime();
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");   // every warpgroup is done reading the ring (staging aliases it)
  {
    // fold hi + lo (rows g and g + 8): f[2 j + h] = expert 32 rw + 8 w + g, token 8 j + 2 t + h
    const int g = l >> 2, t = l & 3;
    float f[32];
#pragma unroll
    for (int j = 0; j < 16; j++) { f[2 * j] = acc[4 * j] + acc[4 * j + 2]; f[2 * j + 1] = acc[4 * j + 1] + acc[4 * j + 3]; }
    int col = 32 * rw + 8 * w + g;
    bool stage_me = true;
    int jlo = 0, jn = 16;
    if constexpr (CL == 2) {
      uint32_t rank;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
      const uint32_t rv = s2u(smem + GG::OFF_RECV) + (uint32_t)(tid & 127) * (RW == 2 ? 128 : 64);
      // RW = 2: warpgroup rw != rank sends all 32 values; RW = 1: every thread sends the 16 of the other token half
      const bool sender = RW == 2 ? (rw != (int)rank) : true;
      if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[12 + (tid >> 7)] = gtime();   // epilogue stamps (diagnostic)
      if (sender) {
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // partner's receive barrier is initialized
        if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[14] = gtime();
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(rv), "r"(rank ^ 1u));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(rank ^ 1u));
        // values f[2 j0 .. 2 j0 + 4 nv) (static indices per branch: no local-memory array)
        auto push = [&](const int j0, const int nv) {
#pragma unroll
          for (int v = 0; v < nv; v++)
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                         :: "r"(dst + v * 16), "f"(f[2 * j0 + 4 * v]), "f"(f[2 * j0 + 4 * v + 1]), "f"(f[2 * j0 + 4 * v + 2]),
                            "f"(f[2 * j0 + 4 * v + 3]), "r"(bar) : "memory");
        };
        if (RW == 2) push(0, 8);
        else if (rank == 0) push(8, 4);
        else push(0, 4);
      }
      if (RW == 2) stage_me = !sender;
      if (stage_me) {
        jlo = RW == 2 ? 0 : 8 * (int)rank;
        jn = RW == 2 ? 16 : 8;
        mbar_wait(s2u(rbar), 0);   // the partner's values for my half (fragment order of the same thread index)
        if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[15] = gtime();
        const float4* rp = (const float4*)(smem + GG::OFF_RECV + (size_t)(tid & 127) * (RW == 2 ? 128 : 64));
        auto addr = [&](const int j0, const int nv) {
#pragma unroll
          for (int v = 0; v < nv; v++) {
            const float4 u = rp[v];
            f[2 * j0 + 4 * v] += u.x; f[2 * j0 + 4 * v + 1] += u.y; f[2 * j0 + 4 * v + 2] += u.z; f[2 * j0 + 4 * v + 3] += u.w;
          }
        };
        if (RW == 2) addr(0, 8);
        else if (rank == 0) addr(0, 4);
        else addr(8, 4);
        if (RW == 2) col = 8 * w + g;
      }
    }
    if (stage_me) {   // stage P[token - token0 of the half][expert col of the half]
#pragma unroll
      for (int j = 0; j < 16; j++) {
        if (j >= jlo && j < jlo + jn) {
          const int tok = 8 * (j - jlo) + 2 * t;
          P[tok * GG::PS + col] = f[2 * j];
          P[(tok + 1) * GG::PS + col] = f[2 * j + 1];
        }
      }
    }
    if constexpr (OPT & 2048) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // P is read by the async proxy
  }
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");
  mbar_wait(s2u(rdy), 0);
  if (tlc && tid == 0) tlc[4] = gtime();
  if (!(ABL & 2)) {
    int tb = t0, eb = e0;
    if constexpr (CL == 2) {
      uint32_t rank;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
      if (RW == 2) eb += 32 * (int)rank; else tb += 64 * (int)rank;
    }
    if constexpr (OPT & 2048) {
      static_assert(CL == 1 && (GG::PS * 4) % 16 == 0 && (GG::OE * 4) % 16 == 0, "bulk reduce rows");
      if (tid < GG::OT && tb + tid < m) {
        bulk_red_f32(out + (size_t)(tb + tid) * 256 + eb, s2u(P + tid * GG::PS), GG::OE * 4);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // P stays valid until read
      }
    } else {
      constexpr int OQ = GG::OE / 4;
#pragma unroll
      for (int idx = tid; idx < GG::OT * OQ; idx += NCT) {
        const int tok = idx / OQ, q = idx % OQ;
        const float4 v = *(const float4*)(P + tok * GG::PS + 4 * q);
        if (tb + tok < m) red4(out + (size_t)(tb + tok) * 256 + eb + 4 * q, v);
      }
    }
  }
  if (tlc && tid == 0) { tlc[5] = gtime(); unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); tlc[7] = sm; }
}
}  // namespace rtzy

// wp: packed BF16 hi / lo [8 m64 tiles][128 k-blocks][64 rows][64 k] (see pack_rtz in the harness); x: BF16 [m, 8192];
// out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles]; tl: int64 [grid * 16] or empty.
void rtzy_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && wp.numel() == (int64_t)256 * 8192 * 2 && m >= 1 && m <= 256, "rtzy: router shape");
  const int TT = (m + 127) / 128, RG = 8 / (int)RW, S = 128 / (int)KBC, G = TT * RG * S + ((OPT & 512) ? 4 : 0);
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= TT * RG, "rtzy: tick / ready too small");
  long long* tlp = tl.numel() >= (int64_t)G * 16 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTZYL(rw, kbc, stg, nh, ldr, cl, abl, opt)                                                                 \
  if (RW == rw && KBC == kbc && STG == stg && NH == nh && LDR == ldr && CL == cl && ABL == abl && (OPT & ~64) == opt) { \
    using GG = rtzy::Geo<rw, kbc, stg, nh, ldr, cl>;                                                                 \
    auto kf = rtzy::kern<rw, kbc, stg, nh, ldr, cl, abl, opt>;                                                       \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    if (cl == 1 && !(OPT & 64)) {   /* plain launch: a cluster attribute (even of size 1) halves shared-data ingress */ \
      kf<<<G, GG::NTH, GG::SMEM, st>>>((const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(),   \
                                       out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
      cudaError_t e = cudaGetLastError();                                                                           \
      TORCH_CHECK(e == cudaSuccess, "rtzy launch: ", cudaGetErrorString(e));                                         \
      return;                                                                                                       \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(GG::NTH); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;   \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(), \
                                       out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
    TORCH_CHECK(e == cudaSuccess, "rtzy launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
#ifndef RTZY_LIST
#define RTZY_LIST RTZYL(1, 8, 8, 2, 1, 1, 0, 1) RTZYL(2, 8, 6, 2, 1, 1, 0, 1)
#endif
  RTZY_LIST
  TORCH_CHECK(false, "rtzy: no instantiation RW=", RW, " KBC=", KBC, " STG=", STG, " NH=", NH, " LDR=", LDR, " CL=", CL, " ABL=", ABL, " OPT=", OPT);
}


// ---- mq (scratch/mq/add_mq.py) ----
#define MQ_LIST(X) X(1, 1, 8, 2, 8, 1, 256, 1) X(1, 1, 8, 2, 8, 1, 1280, 1) X(1, 1, 8, 8, 3, 1, 768, 1) X(1, 1, 8, 8, 3, 1, 1280, 1) X(1, 1, 8, 8, 3, 1, 1792, 1) X(1, 2, 4, 2, 4, 1, 256, 3) X(2, 1, 8, 2, 8, 1, 256, 1) X(2, 1, 8, 2, 8, 1, 1280, 1) X(2, 1, 8, 8, 3, 1, 768, 1) X(2, 1, 8, 8, 3, 1, 1792, 1) X(2, 1, 8, 8, 4, 1, 256, 1) X(2, 1, 8, 8, 4, 1, 1280, 1) X(2, 1, 12, 2, 12, 1, 256, 1) X(2, 2, 4, 2, 4, 1, 256, 1) X(2, 2, 4, 2, 4, 1, 256, 3) X(2, 2, 4, 2, 8, 1, 256, 1) X(2, 2, 4, 8, 2, 1, 256, 1) X(2, 2, 6, 2, 6, 1, 256, 1) X(4, 1, 8, 2, 8, 1, 256, 1) X(4, 1, 8, 2, 8, 1, 1280, 1) X(4, 1, 8, 4, 4, 1, 256, 1) X(4, 1, 8, 4, 4, 1, 1280, 1) X(4, 1, 8, 4, 6, 1, 256, 1) X(4, 1, 8, 4, 6, 1, 1280, 1) X(4, 1, 8, 8, 3, 1, 256, 1) X(4, 1, 8, 8, 3, 1, 768, 1) X(4, 1, 8, 8, 3, 1, 1280, 1) X(4, 1, 8, 8, 3, 1, 1792, 1) X(4, 1, 12, 2, 12, 1, 256, 1) X(4, 2, 4, 2, 4, 1, 256, 1) X(4, 2, 4, 2, 4, 1, 256, 3) X(4, 2, 4, 2, 8, 1, 256, 1) X(4, 2, 4, 4, 3, 1, 256, 1) X(4, 2, 4, 8, 2, 1, 256, 1) X(4, 2, 6, 2, 6, 1, 256, 1)
// mq (v12: + MINI (ABL 512): 18-row CTAs = 16-row strip + 2-row mini (virtual rows 0 / 8, lanes 0-3), qkv N = 2304 on 128 CTAs; v11: Q > P allowed (slot of Q k-blocks, each warp takes Q / P consecutive ones, every warp uses every slot); v10: S = 1 epilogue = swizzled [token][row] FP32 partial tiles + LDS.128 phase sums + direct 8 B stores; v9 = v8 + phase-group sub-rings: slot s -> group s % (P/Q), physical slot group * NSG + (s / (P/Q)) % NSG;
// v14: S > 1 epilogue without the staging pass (tiles -> phase-sum chunks -> owner). v13: cluster arrive relaxed at start, wait only before the DSMEM sends, no exit sync.
// every consumer waits on every slot of its sub-ring in order, so a parity wait never aliases an older pending fill): m <= 32 GEMM on 12-bit d9 units with mma.sync m16n8k16 per warp (A = decoded W, B = x).
// CTA = R = NRG * 32 weight rows over one of S K ranges (S > 1: a cluster of S CTAs, rank r takes k-blocks
// [kb_begin(r), kb_end(r)), whole Q-slots). 1 producer warp (TMA: W bulk copy + x tiles per slot), C = NRG * P
// consumer warps (warp (g, ph): row group g, k-blocks kb_begin + ph, + P, ...), ESC: 1 side warp that gathers
// x[token][k] of this CTA's escaped weights and accumulates delta * x into an FP32 correction tile.
// A ring slot holds Q consecutive k-blocks: W [Q][NRG][2 strips][1536] + x [Q][8 MT tokens][128 B] (128B swizzle);
// the NRG * Q warps that use a slot release it right after copying their k-block into registers.
// Epilogue: K-phase partials summed through smem (+ corrections); S = 1: BF16 tile, coalesced 16 B stores;
// S > 1: rank r owns 16-row strips [r NSTR / S, (r + 1) NSTR / S): FP32 partials of non-owned rows go to their owner
// by st.async (mbarrier complete_tx), the owner sums the S contributions and stores its rows. One BF16 rounding.
// ABL: 256 ESC (exact), 1024 X3 (one 3D x copy per slot instead of Q 2D copies: the single producer thread issues
// one TMA copy per ~80-145 clk, too slow for 1 + Q copies per slot at the H200 stream rate); diagnostics 1 no mma,
// 2 no x loads, 8 no W loads, 16 no stores, 64 timeline (dbg).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace mq {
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
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV void st_async4(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}

struct Params {
  const uint8_t* w;        // ILV: [KB / Q][G][WSLOT], else [G][KB / Q][WSLOT]; WSLOT = [Q][NRG][2][1536]
  __nv_bfloat16* out;      // [m, N]
  long long* dbg;          // [G S][C + 1][4]
  const uint2* esc;        // ESC: per-warp records [G S][C][32] uint32 (mq_records8), 0xFFFFFFFF pads
  const int* nesc;         // unused
  const __nv_bfloat16* x;  // x [m, K]
  int m, N, K, KB, G, maxe;
  uint32_t base4;
};

template <int MT, int NRG, int P, int Q, int NS, int ILV, int ABL, int S>
struct Cfg {
  static constexpr bool ESC = ABL & 256;
  static constexpr bool MINI = ABL & 512;                      // CTA = 18 rows (NRG must be 1)
  static constexpr int R = MINI ? 18 : NRG * 32, NSTR = MINI ? 1 : R / 16;
  static constexpr int WKB = MINI ? 1728 : NRG * 2 * 1536;    // W bytes per k-block
  static constexpr int C = NRG * P, THREADS = (C + 1) * 32;
  static constexpr int WDATA = Q * WKB;                         // W bytes copied per slot
  static constexpr int WSLOT = (WDATA + 1023) / 1024 * 1024;    // padded: the x tiles after it stay 1024 B aligned
  static_assert(!MINI || (NRG == 1 && S == 1), "MINI: NRG 1, S 1");
  static constexpr int XT = 8 * MT * 128;
  static constexpr int XSLOT = Q * XT;
  static constexpr int SLOT = WSLOT + XSLOT;
  static constexpr int OWNMAX = 16 * ((NSTR + S - 1) / S);
  static constexpr int OFF_CORR = NS * SLOT;                     // ESC: per-warp records [C][MAXR] uint32
  static constexpr int MAXR = 32;
  static constexpr int OFF_RCV = OFF_CORR + (ESC ? C * MAXR * 4 : 0);
  static constexpr int OFF_BAR = OFF_RCV + (S > 1 ? S * OWNMAX * 8 * MT * 4 : 0);   // [src][8 MT tokens][OWNMAX rows]
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * NS + 2) * 8;
  static constexpr int E = 2 * MT * 4;
  static constexpr int RED = C * 32 * (E > 32 ? E : 32) * 4;
  static constexpr int FIN = RED;                               // FP32 [R rows][32 tokens] (S > 1)
  static constexpr int OST = FIN + (S > 1 ? R * 32 * 4 : 0);    // BF16 [32 tokens][R rows]
  static_assert(P % Q == 0 || Q % P == 0, "P % Q or Q % P");
  static constexpr int NG = P >= Q ? P / Q : 1, NSG = NS / NG;  // phase groups, slots per group sub-ring
  static constexpr int UPS = P >= Q ? NRG * Q : NRG * P;        // warps using one slot (empty arrivals)
  static constexpr int KPW = Q > P ? Q / P : 1;                 // k-blocks of one warp in one slot
  static_assert(NS % NG == 0 && NSG >= 1, "NS % (P / Q)");
  static_assert(S >= 1 && S <= NSTR, "S");
  static_assert(OST + 32 * R * 2 <= OFF_CORR, "epilogue buffers");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int MT, int NRG, int P, int Q, int NS, int ILV, int ABL, int S>
__global__ void __launch_bounds__(Cfg<MT, NRG, P, Q, NS, ILV, ABL, S>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap3, const __grid_constant__ Params p) {
  using CF = Cfg<MT, NRG, P, Q, NS, ILV, ABL, S>;
  constexpr int R = CF::R;
  extern __shared__ uint8_t smraw[];
  const uint32_t sb = (s2u(smraw) + 1023) & ~1023u;
  uint8_t* smp = smraw + (sb - s2u(smraw));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rank = S > 1 ? (int)cl_rank() : 0;
  const int blk = blockIdx.x / S;
  const int NSQ = p.KB / Q;
  const int kb_begin = Q * ((rank * NSQ) / S), kb_end = Q * (((rank + 1) * NSQ) / S);
  const int nsl = (kb_end - kb_begin) / Q, sg0 = kb_begin / Q;
  const int own0 = 16 * ((rank * CF::NSTR) / S), own1 = 16 * (((rank + 1) * CF::NSTR) / S);
  const uint32_t bar_full = sb + CF::OFF_BAR, bar_empty = bar_full + NS * 8, bar_rcv = bar_empty + NS * 8;
  const uint32_t bar_rec = bar_rcv + 8;
  const long long tstart = (p.dbg && (ABL & 64)) ? gtime() : 0;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(bar_full + i * 8, 1); mbar_init(bar_empty + i * 8, CF::UPS); }
    mbar_init(bar_rcv, 1);
    mbar_init(bar_rec, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (S > 1) mbar_expect_tx(bar_rcv, (uint32_t)((S - 1) * (own1 - own0) * 8 * MT * 4));
  }
  __syncthreads();
  if (S > 1) cl_arrive();   // waited for only before the first remote write (epilogue)
  if (warp == CF::C) {   // producer
    if (lane == 0) {
      uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      constexpr uint32_t BYTES = ((ABL & 8) ? 0 : CF::WDATA) + ((ABL & 2) ? 0 : CF::XSLOT);
      if (CF::ESC) {
        mbar_expect_tx(bar_rec, CF::C * CF::MAXR * 4);
        bulk_g2s(sb + CF::OFF_CORR, (const uint8_t*)p.esc + (size_t)blockIdx.x * CF::C * CF::MAXR * 4, CF::C * CF::MAXR * 4, bar_rec, pol);
      }
      for (int s = 0; s < nsl; s++) {
        const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + s;
        if (u >= CF::NSG) mbar_wait(bar_empty + slot * 8, ((u / CF::NSG) - 1) & 1);
        const uint32_t dst = sb + slot * CF::SLOT;
        if (BYTES) mbar_expect_tx(bar_full + slot * 8, BYTES); else mbar_arrive(bar_full + slot * 8);
        const uint8_t* src = ILV ? p.w + ((size_t)sg * p.G + blk) * CF::WDATA : p.w + ((size_t)blk * NSQ + sg) * CF::WDATA;
        if (!(ABL & 8)) bulk_g2s(dst, src, CF::WDATA, bar_full + slot * 8, pol);
        if (!(ABL & 2)) {
#pragma unroll 1
          if constexpr (ABL & 1024) {   // X3: the slot's Q x tiles in ONE 3D copy ([64 k][8 MT tokens][Q k-blocks] view of x)
            tma_3d(dst + CF::WSLOT, &xmap3, 0, 0, sg * Q, bar_full + slot * 8);
          } else {
            for (int q = 0; q < Q; q++) tma_2d(dst + CF::WSLOT + q * CF::XT, &xmap, (sg * Q + q) * 64, 0, bar_full + slot * 8);
          }
        }
      }
      if (p.dbg && (ABL & 64)) p.dbg[((size_t)blockIdx.x * (CF::C + 1) + CF::C) * 4 + 0] = gtime() - tstart;
    }
    __syncwarp();
    return;   // no remote smem traffic targets the producer's state; each rank waits for its own incoming bytes
  }
  // consumer warp (g, ph)
  const int g = warp / P, ph = warp % P;
  const int g8 = lane >> 2, t = lane & 3;
  float acc[2][MT][4];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  const uint32_t woff0 = CF::MINI ? lane * 16 : (g * 2) * 1536 + lane * 16;
  uint32_t xoff[MT][2];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) xoff[i][j] = CF::WSLOT + (8 * i + g8) * 128 + (((2 * t + j) ^ g8) << 4);
  long long tfirst = 0;
  uint32_t recv = 0xFFFFFFFFu, rnext = 0xFFFFFFFFu;
  int eidx = 0, it = 0;
  bool recw = CF::ESC;
  for (int kb = kb_begin + ph; kb < kb_end; kb += P, it++) {
    const int s = (kb - kb_begin) / Q, u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG;
    const int qpos = (kb - kb_begin) % Q;
    const bool first_in_slot = CF::KPW == 1 || qpos < P, last_in_slot = CF::KPW == 1 || qpos + P >= Q || kb + P >= kb_end;
    if (first_in_slot) mbar_wait(bar_full + slot * 8, (u / CF::NSG) & 1);
    const uint32_t woff = woff0 + qpos * CF::WKB;
    const uint32_t xq = qpos * CF::XT;
    if ((ABL & 64) && kb == kb_begin + ph) tfirst = gtime();
    const uint32_t base = sb + slot * CF::SLOT;
    uint4 wv[2][3], xv[MT][2];
    if (CF::MINI) {
#pragma unroll
      for (int q = 0; q < 3; q++) wv[0][q] = lds128(base + woff + q * 512);
      const uint32_t mo = base + (woff - lane * 16) + 1536 + (lane & 3) * 16;
#pragma unroll
      for (int q = 0; q < 3; q++) wv[1][q] = lane < 4 ? lds128(mo + q * 64) : make_uint4(0u, 0u, 0u, 0u);
    } else {
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int q = 0; q < 3; q++) wv[r][q] = lds128(base + woff + r * 1536 + q * 512);
    }
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) xv[i][j] = lds128(base + xq + xoff[i][j]);
    if (last_in_slot) {
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_empty + slot * 8);
    }
    uint32_t a[4][2][4];   // [st][strip][reg]
#pragma unroll
    for (int st = 0; st < 4; st++) {
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const uint32_t lg = (&wv[r][0].x)[st], lg8 = (&wv[r][1].x)[st], cw = (&wv[r][2].x)[st];
        const uint32_t hg = (cw & 0x87878787u) + p.base4;
        const uint32_t hg8 = (__funnelshift_r(cw, cw, 4) & 0x87878787u) + p.base4;
        a[st][r][0] = prmt(lg, hg, 0x5140); a[st][r][1] = prmt(lg8, hg8, 0x5140);
        a[st][r][2] = prmt(lg, hg, 0x7362); a[st][r][3] = prmt(lg8, hg8, 0x7362);
      }
    }
    if (CF::ESC) {
      if (recw) {   // this warp's records landed with the ring head (one bulk copy)
        recw = false;
        mbar_wait(bar_rec, 0);
        recv = *(const volatile uint32_t*)(smp + CF::OFF_CORR + (warp * CF::MAXR + lane) * 4);
        rnext = __shfl_sync(0xffffffffu, recv, 0);
      }
      while ((rnext >> 24) == (uint32_t)it) {   // uniform; rare: patch this k-block's escaped high bytes
        // rec = it << 24 | idx << 16 (idx = (st * 2 + strip) * 4 + reg, 5 bits) | half << 13 | lane << 8 | high byte
        const uint32_t idx = (rnext >> 16) & 31u, L = (rnext >> 8) & 31u, sh = ((rnext >> 13) & 1u) ? 24u : 8u;
        const uint32_t msk = (uint32_t)(lane == (int)L) * (0xFFu << sh), v = (rnext & 0xFFu) << sh;
        switch (idx) {
#define MQ_PC(I) case I: a[(I) >> 3][((I) >> 2) & 1][(I) & 3] = (a[(I) >> 3][((I) >> 2) & 1][(I) & 3] & ~msk) | (v & msk); break;
          MQ_PC(0) MQ_PC(1) MQ_PC(2) MQ_PC(3) MQ_PC(4) MQ_PC(5) MQ_PC(6) MQ_PC(7)
          MQ_PC(8) MQ_PC(9) MQ_PC(10) MQ_PC(11) MQ_PC(12) MQ_PC(13) MQ_PC(14) MQ_PC(15)
          MQ_PC(16) MQ_PC(17) MQ_PC(18) MQ_PC(19) MQ_PC(20) MQ_PC(21) MQ_PC(22) MQ_PC(23)
          MQ_PC(24) MQ_PC(25) MQ_PC(26) MQ_PC(27) MQ_PC(28) MQ_PC(29) MQ_PC(30) MQ_PC(31)
#undef MQ_PC
        }
        eidx++;
        rnext = eidx < CF::MAXR ? __shfl_sync(0xffffffffu, recv, eidx & 31) : 0xFFFFFFFFu;
      }
    }
#pragma unroll
    for (int st = 0; st < 4; st++) {
#pragma unroll
      for (int r = 0; r < 2; r++) {
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint32_t b0 = (&xv[i][st >> 1].x)[2 * (st & 1)], b1 = (&xv[i][st >> 1].x)[2 * (st & 1) + 1];
          if (ABL & 1) acc[r][i][0] += __int_as_float((a[st][r][0] ^ a[st][r][3] ^ b0 ^ b1) & 0x3f00ffffu);
          else mma16816(acc[r][i], a[st][r], b0, b1);
        }
      }
    }
  }
  const long long tloop = (ABL & 64) ? gtime() : 0;
  asm volatile("bar.sync 1, %0;" :: "n"(CF::C * 32));
  float* red = (float*)smp;
  constexpr int E = CF::E;
  if (S == 1) {
    // partial tile of warp (g, ph): [32 tok][32 rows] FP32, physical row = row ^ (8 * ((tok >> 1) & 3)) (conflict-free STS)
    float* tile = red + (g * P + ph) * 1024;
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int row = CF::MINI && r == 1 ? 16 + ((q & 2) ? 1 : 0) : r * 16 + g8 + ((q & 2) ? 8 : 0);
          const int tok = 8 * i + 2 * t + (q & 1);
          if (!CF::MINI || r == 0 || g8 == 0) tile[tok * 32 + (row ^ (8 * ((tok >> 1) & 3)))] = acc[r][i][q];
        }
    asm volatile("bar.sync 2, %0;" :: "n"(CF::C * 32));
    if (CF::MINI) {   // 18 rows: 2-row chunks (4 B stores), 9 per token
      const int j = ph * 32 + lane;
      for (int c = j; c < 8 * MT * 9; c += 32 * P) {
        const int tok = c / 9, row0 = (c % 9) * 2;
        if (tok >= p.m) continue;
        const int sw = 8 * ((tok >> 1) & 3);
        float v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int q = 0; q < P; q++) {
          const float* tq = red + (g * P + q) * 1024 + tok * 32;
          v0 += tq[row0 ^ sw]; v1 += tq[(row0 + 1) ^ sw];
        }
        __nv_bfloat162 pr = __floats2bfloat162_rn(v0, v1);
        if (!(ABL & 16)) *(__nv_bfloat162*)(p.out + (size_t)tok * p.N + blk * R + row0) = pr;
      }
    } else {
    // thread (g, j) of the row group sums chunks c = j, j + 32 P, .. of 4 rows x 1 token (256 chunks / group)
    const int j = ph * 32 + lane;
    for (int c = j; c < 8 * MT * 8; c += 32 * P) {
      const int tok = c >> 3, row0 = (c & 7) * 4;
      if (tok >= p.m) continue;
      const int prow = row0 ^ (8 * ((tok >> 1) & 3));
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int q = 0; q < P; q++) {
        const float4 u = *(const float4*)(red + (g * P + q) * 1024 + tok * 32 + prow);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&lo2; pk.y = *(uint32_t*)&hi2;
      if (!(ABL & 16)) *(uint2*)(p.out + (size_t)tok * p.N + blk * R + g * 32 + row0) = pk;
    }
    }
  } else {
    // S > 1 (v14): swizzled [token][row] tiles as for S = 1, phase sums of 4-row x 1-token chunks with LDS.128, and each
    // chunk goes straight to the rank owning its rows (st.async into the owner's [src][token][row] receive slots; own
    // rows by a plain store). The owner sums the S float4 of a chunk and stores 4 BF16 (8 B). No staging pass.
    constexpr int NTOK = 8 * MT;
    float* tile = red + (g * P + ph) * 1024;
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int row = r * 16 + g8 + ((q & 2) ? 8 : 0);
          const int tok = 8 * i + 2 * t + (q & 1);
          tile[tok * 32 + (row ^ (8 * ((tok >> 1) & 3)))] = acc[r][i][q];
        }
    asm volatile("bar.sync 2, %0;" :: "n"(CF::C * 32));
    cl_wait();   // every rank has initialised its receive barrier (arrived at kernel start)
    const uint32_t rcv = sb + CF::OFF_RCV;
    const int j = ph * 32 + lane;
    for (int c = j; c < NTOK * 8; c += 32 * P) {
      const int tok = c >> 3, row0 = (c & 7) * 4;
      const int prow = row0 ^ (8 * ((tok >> 1) & 3));
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int q = 0; q < P; q++) {
        const float4 u = *(const float4*)(red + (g * P + q) * 1024 + tok * 32 + prow);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      const int rloc = g * 32 + row0;
      int ow = 0;
#pragma unroll
      for (int r2 = 1; r2 < S; r2++) ow += rloc >= 16 * ((r2 * CF::NSTR) / S);
      const int o0 = 16 * ((ow * CF::NSTR) / S);
      const uint32_t off = (uint32_t)(((rank * NTOK + tok) * CF::OWNMAX + (rloc - o0)) * 4);
      if (ow == rank) *(float4*)(smp + CF::OFF_RCV + off) = v;
      else st_async4(mapa(rcv + off, ow), v, mapa(bar_rcv, ow));
    }
    asm volatile("bar.sync 3, %0;" :: "n"(CF::C * 32));   // own-rank chunks stored by other threads of this CTA
    mbar_wait_cl(bar_rcv, 0);                               // the other ranks' chunks landed
    const int nq = (own1 - own0) >> 2;
    for (int idx = threadIdx.x; idx < NTOK * nq; idx += CF::C * 32) {
      const int tok = idx / nq, ch = idx - tok * nq;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int src = 0; src < S; src++) {
        const float4 u = *(const float4*)(smp + CF::OFF_RCV + ((src * NTOK + tok) * CF::OWNMAX + ch * 4) * 4);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&lo2; pk.y = *(uint32_t*)&hi2;
      if (!(ABL & 16) && tok < p.m) *(uint2*)(p.out + (size_t)tok * p.N + blk * R + own0 + ch * 4) = pk;
    }
  }
  if (p.dbg && (ABL & 64) && lane == 0) {
    long long* d = p.dbg + ((size_t)blockIdx.x * (CF::C + 1) + warp) * 4;
    d[0] = tfirst - tstart; d[1] = tloop - tstart; d[2] = gtime() - tstart; d[3] = tstart;
  }
}
}  // namespace mq

static PFN_cuTensorMapEncodeTiled_v12000 mq_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

#ifndef MQ_LIST
#define MQ_LIST(X) X(4, 2, 4, 4, 5, 1, 256, 1)
#endif

void mq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t MT, int64_t NRG,
            int64_t P, int64_t Q, int64_t NS, int64_t ILV, int64_t abl, int64_t S, torch::Tensor dbg, torch::Tensor esc,
            torch::Tensor nesc) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 8 * MT && K == KB * 64 && KB % Q == 0 && (P % Q == 0 || Q % P == 0) && (KB / Q) >= S, "mq: shape");
  TORCH_CHECK((abl & 512) ? (N % 18 == 0 && NRG == 1) : N % (NRG * 32) == 0, "mq: N");
  mq::Params p;
  p.w = (const uint8_t*)w.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.esc = esc.numel() ? (const uint2*)esc.data_ptr() : nullptr;
  p.nesc = nesc.numel() ? (const int*)nesc.data_ptr() : nullptr;
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.m = m; p.N = N; p.K = K; p.KB = (int)KB; p.G = (abl & 512) ? N / 18 : N / (NRG * 32);
  p.maxe = nesc.numel() ? (int)(esc.numel() / 2 / nesc.numel()) : 0;
  TORCH_CHECK(!(abl & 256) || esc.numel() == (int64_t)p.G * S * NRG * P * 32, "mq: escape records");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(8 * MT)};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = mq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "mq: x tensor map failed ", (int)r);
  // X3 (abl 1024): x viewed as [KB][m][64] (dims {64, m, KB}, strides {K * 2, 128} B): one copy = Q tiles of 64 k x 8 MT
  // tokens in the same 128B-swizzled [q][token][64] layout as Q separate 2D copies (XT = 8 MT * 128 B, 1024 B aligned)
  CUtensorMap xmap3;
  {
    cuuint64_t d3[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)};
    cuuint64_t s3[2] = {(cuuint64_t)K * 2, 128};
    cuuint32_t b3[3] = {64, (cuuint32_t)(8 * MT), (cuuint32_t)Q};
    cuuint32_t e3[3] = {1, 1, 1};
    CUresult r3 = mq_get_encode()(&xmap3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), d3, s3, b3, e3,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(!(abl & 1024) || r3 == CUDA_SUCCESS, "mq: 3D x tensor map failed ", (int)r3);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define MQL(mt, nrg, pp, qq, ns, ilv, ab, ss)                                                           \
  if (MT == mt && NRG == nrg && P == pp && Q == qq && NS == ns && ILV == ilv && abl == ab && S == ss) {  \
    using CF = mq::Cfg<mt, nrg, pp, qq, ns, ilv, ab, ss>;                                               \
    auto kf = mq::kern<mt, nrg, pp, qq, ns, ilv, ab, ss>;                                               \
    static bool init = false;                                                                           \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, CF::SMEM); init = true; } \
    cudaLaunchConfig_t cfg = {};                                                                        \
    cfg.gridDim = dim3(p.G * ss); cfg.blockDim = dim3(CF::THREADS); cfg.dynamicSmemBytes = CF::SMEM;    \
    cfg.stream = st;                                                                                    \
    cudaLaunchAttribute at[1];                                                                          \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = ss;                        \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                             \
    cfg.attrs = at; cfg.numAttrs = ss > 1 ? 1 : 0;                                                      \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, xmap3, p);                                              \
    TORCH_CHECK(e == cudaSuccess, "mq launch failed: ", cudaGetErrorString(e));                         \
    return;                                                                                             \
  }
  MQ_LIST(MQL)
  TORCH_CHECK(false, "mq: no instantiation");
}


// ---- wqxp (scratch/a2a/swap_wqxp2.py, src/wqx_px2.cu) ----
#define WQXP_LIST(X) X(4, 3, 4, 134616576)
// wqxp (agent_m128b, Oct 28): m <= 128 GEMM on the 12-bit compressed BF16 weights (natural-k units: compress_nat +
// wg_units(units, 2), stream order per K rank: scratch/agent_m128/wqg_host.py wqg_stream), wgmma m64n128k16 with
// A = decoded weights in registers, B = x tile (TMA, 128B swizzle, all 128 tokens; rows past m are stale and only
// feed tokens >= m, which are never stored).
// CTA = 128 weight rows x all 128 tokens over one of S K ranges (S = 1, or S = 2 on a cluster pair). 2 consumer
// warpgroups (64 rows each, every k-block of the range: no K-phase sum) at 240 registers + 1 producer warpgroup (24).
// Per consumer warpgroup: two A buffers; while group j runs on A[j & 1], k-block j + 1 (raw unit already in
// registers) is decoded into A[(j + 1) & 1] BETWEEN the 4 wgmma issues of group j (the issue of wgmma i + 1 blocks
// until wgmma i starts, so the decode rides in that shadow), then k-block j + 2's raw unit is loaded (LDS).
// S = 2 epilogue: CTA c (cluster rank) owns tokens 64c .. 64c + 63; every consumer thread sends the 32 accumulators of
// the other token half to the same thread of the partner (st.async into a dedicated 32 KB receive buffer, mbarrier
// complete_tx), adds the partner's 32 FP32 values to its own, converts once to BF16 and the warpgroup TMA-stores its
// 64 rows x 64 tokens. No partial is ever summed in BF16.
// Loop (per consumer warpgroup, DP = 2): issue group j on A[j & 1], then wait<1> (group j - 1 retired), decode k-block
// j + 1 (raw unit loaded one k-block earlier) into A[(j + 1) & 1], patch its escapes, release its W slot and load k-block
// j + 2's raw unit. The x / W "full" barriers of k-blocks j + 1 / j + 2 are probed with a non-blocking test_wait right
// after the fence of group j (their smem round trip overlaps the wgmma issue); only a failed probe waits later.
// ABL (diagnostics, inexact unless only exact options are set): 1 no wgmma, 2 no x data, 4 fake decode input (no LDS),
// 8 no W data, 16 no K-split reduction (own half stored), 32 NOWAIT (no consumer barrier waits / arrives, producers
// load nothing), 64 no decode ALU (A = raw words), 256 no escape patch; exact options: 2048 no early test_wait probes,
// 4096 UB = 2 (two k-blocks per wgmma group: 8 wgmma per commit; needs an even k-block count per K rank),
// 8192 IL (decode of the next group interleaved between the wgmma issues), 65536 DS (direct BF16 stores),
// 131072 ST (stmatrix tile in an old W slot, S = 2), 262144 CH = 2 (2 k-blocks per ring slot), 524288 JT (escape
// patch by jump table). Diagnostics: 1048576 WATCH (W / x chunk arrival stamps, dbg rows of 160),
// exact options 2097152 EV (escape test by mask shift + warp vote), 4194304 EQ (2-deep record queue), 8388608 STAG
// (staggered W start), 16384 no full-barrier waits /
// probes in the loop (empty arrives kept), 32768 (with NOWAIT) early probes issued but ignored.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>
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

namespace wqxp {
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
DEV uint32_t mbar_test(uint32_t bar, uint32_t phase) {   // non-blocking probe: 1 if the phase with this parity completed
  uint32_t r;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r;
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {   // acquire at cluster scope (data pushed by the partner CTA)
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV float4 lds128f(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
DEV uint32_t lds16(uint32_t a) { unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return (uint32_t)v; }
DEV void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
DEV void sts16(uint32_t a, uint32_t v) { asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"((unsigned short)v) : "memory"); }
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
DEV uint64_t make_desc32(uint32_t saddr) {   // K-major, 32B swizzle (16 k per row), SBO = 256 B (8 rows of 32 B)
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(256 >> 4) << 32;
  d |= (uint64_t)3 << 62;
  return d;
}
DEV void sts128z(uint32_t a) { asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(a), "r"(0u) : "memory"); }
DEV void bulk_s2c(uint32_t dst_cl, uint32_t src, uint32_t bytes, uint32_t bar_cl) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cl), "r"(src), "r"(bytes), "r"(bar_cl) : "memory");
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void st_async4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

constexpr int NCW = 8, WB = NCW * 1536, XT = 128 * 128, HALF = 16384;

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqg_stream(wg_units(units, 2), starts))
  const uint32_t* esc;           // plan_wqx: [RT * S * 8][44]
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
  __nv_bfloat16* out;            // [m, N] (DS: direct stores)
  int nsub;                      // XM: 32-token x sub-boxes per tile (ceil(m / 32))
  const __nv_bfloat16* x;        // XPF: x [m, K] (token rows prefetched into L2 at kernel start)
  int K;
  float* stg;                    // S = 4: LL staging [RT][4 dest][2 src slot][2 h][128 t][16 x (FP32 data, epoch)]
  unsigned* tick;                // S = 4: per-CTA call counters [G] (epoch), monotonic, zeroed once
  unsigned* flg;                 // S = 4: per (CTA, warpgroup) release flags [G][2] (= epoch once its staging is written)
};

template <int WS, int XS, int CH = 1, bool NORECV = false, int RB = 2 * 16384>
struct Geo {   // CH = k-blocks per ring slot (x and W); NORECV: no receive buffer (no-reduction diagnostic with ST); RB: receive bytes
  static constexpr int XR = XS * XT * CH, WR = WS * WB * CH;
  static constexpr int RECS = NCW * 176;   // per consumer warp: 32 linked records, 8 first-index words, 2 mask words, 2 pad
  static constexpr int RECV = NORECV ? 0 : RB;                 // [2 warpgroups][parts][128 threads][16 B]; also the store tiles
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 16 + 1 + 3; // x full/empty, W full/empty, records, receive [2][8], epoch, VEB stash + rfree[2]
  static constexpr int OFF_EPW = OFF_BAR + NBAR * 8;
  static constexpr int SMEM = 1024 + OFF_EPW + 16;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 384, RCONS = 240;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap,
     const __grid_constant__ CUtensorMap xmap2) {
  // CH (ABL 262144): 2 consecutive k-blocks per x / W ring slot (one barrier wait / probe / arrive per 2 k-blocks, 24 KB
  // W bulk copies; W stream order wqg_stream(.., GW = 2)); WS / XS then count 2-k-block slots
  constexpr int CH = (ABL & 262144) ? 2 : 1;
  constexpr bool NORECV = (ABL & 16) && (ABL & 131072);
  using GG = Geo<WS, XS, CH, NORECV, 32768>;
  // WATCH (ABL 1048576, diagnostic): two idle producer-warpgroup threads stamp the arrival (globaltimer) of every W / x
  // chunk into dbg[b][16 + c] / dbg[b][80 + c] (dbg rows of 160 words; the host allocates them)
  constexpr bool WATCH = ABL & 1048576;
  constexpr bool XPF = ABL & 4096;        // exact option: x rows prefetched into L2 at kernel start
  constexpr bool STAG = ABL & 8388608;   // exact option: staggered W start (chunk 0 first, rest of the ring after it lands)
  // PR (ABL 1073741824, with ST): pipelined receive: one barrier per 2 KB part of the partner's data; each part is added,
  // and every 2 parts converted + stmatrix'ed, as soon as they land (overlaps the DSMEM transfer)
  constexpr bool PR = (ABL & 1073741824) && (ABL & 131072);
  // R0 (ABL 1024, S >= 4): pair 0 reads both token halves (the other pairs only write): with more k-blocks for ranks
  // 0, 1 (skewed K boundaries) the writers finish early and their LL data is waiting when the readers get there
  constexpr bool R0 = ABL & 1024;
  // A2A (ABL 128, S = 4): symmetric all-to-all split-K exchange. CTA ks of a row tile owns token quarter ks; every
  // consumer thread sends quarter ks ^ 1 to its cluster partner (DSMEM st.async) and the other pair's two quarters
  // through L2 staging (plain FP32 stores, then one release flag per warpgroup and destination, CUTLASS-barrier
  // style); the receiver adds the 4 contributions in rank order (deterministic) and rounds once to BF16. No skew.
  constexpr bool A2A = (ABL & 128) && S == 4;
  // PL (ABL 512, S = 4 with R0): the R0 one-way cross-pair exchange as plain FP32 + one release flag per warpgroup
  // instead of LL words: the writer pair finishes early (skew), so its store-completion fence is hidden behind the
  // readers' extra k-blocks; readers poll one flag and read half the bytes of the LL scheme
  constexpr bool PL = (ABL & 512) && S == 4;
  static_assert(!PL || (R0 && !A2A), "PL: R0 reader pair, not A2A");
  static_assert(!A2A || !R0, "A2A is symmetric (no R0 reader pair)");
  constexpr int DBGW = WATCH ? 160 : 16;
  static_assert(S == 1 || S == 2 || S == 4 || S == 6, "wqxp: S = 1, 2, 4 or 6");
  static_assert(S < 4 || ((ABL & 131072) && !(ABL & (16 | 1048576 | 536870912 | 1073741824 | 65536 | 16777216))),
                "S >= 4 needs ST and no no-reduction / WATCH / XM / PR / DS / DSW (the epoch helper uses warp 10)");
  constexpr bool NOW = ABL & 32;
  // VEB (ABL 8192; the bit of the dropped IL option): no escape work by the consumers inside the loop (in the H200
  // regime any consumer-side escape work there - patch or x stash - costs ~1 us, H100 L2H; scattered cp.async gathers
  // of x from global cost far more). Producer warp 11 (stash warp) copies each escape's x column (128 tokens) out of its
  // landed x ring slot into the idle receive area and is a third xempty arrival (the slot cannot be refilled before);
  // after the loop each warpgroup adds w x - v x for its escapes: B = a duplicated-x tile written into a free x ring
  // slot, A = (w, -v) pairs, one RS wgmma per 8 escapes (exact, fused, as rd VE); a second cluster phase among the
  // consumers then guards the receive area. Consumers never wait for the records before k-block 0. Records
  // (plan_wqx_veb): per warpgroup [32][row | kk << 6 | n << 12, hb | lb << 8], k-block mask, count (272 B each).
  constexpr bool VEB = ABL & 8192;
  static_assert(!VEB || ((ABL & 134217728) && !(ABL & (1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 536870912 | 1048576))), "VEB: LF pipeline, real x loads, stash warp 11 free, pair exchange (S <= 2 or PL)");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recv = sb + GG::OFF_RECV, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [2][8]: per consumer warpgroup (the partner's half of its tile); PR: per 2 KB part
  uint64_t* epbar = rbar + 16;    // S = 4: the call epoch is in smem (epw)
  uint64_t* stbar = epbar + 1;    // VEB: the stash warp copied every escape x column
  uint64_t* rfree = stbar + 1;    // VEB [2]: the partner's warpgroup h finished reading its receive half (remote arrive)
  uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQXP_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
  if (tid == 0) {
    WQXP_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
  }
  // XM (ABL 536870912): every x tile is loaded as 32-token sub-boxes (xmap2) issued by 3 producer warps (9, 10, 11) on
  // one barrier (a single issuing thread caps a shared small L2 footprint at ~7 TB/s on H100)
  constexpr bool XM = ABL & 536870912;
  static_assert(!(XM && WATCH), "XM uses the watcher warps");
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const int xi = warp - (NCW + 1);   // XM issuer index (0..2) for warps 9..11
  const int NCH = KBc / CH;                       // ring slots (chunks) of this CTA
  const size_t wstride = (size_t)p.RT * S * WB * CH;
#ifdef WQX_L2H
  const uint8_t* wsrc = p.w;   // diagnostic (wrong output): every CTA streams CTA 0's W chunks (L2 hits, no DRAM bound)
#else
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * CH;
#endif
  uint64_t pol = 0;
  auto wload = [&](const int c) {   // chunk c = k-blocks c CH .. c CH + CH - 1
    const int slot = c % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB * CH);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB * CH, wsrc + (size_t)c * wstride, WB * CH, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int c) {
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    if constexpr (XM) {
      mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
      for (int sb = 0; sb < 4 * CH; sb++)
        if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
      return;
    }
    mbar_expect_tx(bar, p.xtb * CH);
#pragma unroll
    for (int u = 0; u < CH; u++) tma_2d(xring + (slot * CH + u) * XT, &xmap, (kb0 + c * CH + u) * 64, 0, bar);
  };
  auto xload_part = [&](const int c, const int who) {   // XM steady state: issuer who's share of chunk c
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (who == 0) mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
    for (int sb = who; sb < 4 * CH; sb += 3)
      if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if constexpr (XPF) {
      // XPF (ABL 4096): x token rows b, b + G, .. into L2 before the W burst (x's first DRAM misses otherwise queue
      // behind ~12 MB of initial W requests and the x ring lags W by ~1 us for the whole loop)
      for (int r = b; r < p.m; r += (int)gridDim.x)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x + (size_t)r * p.K), "r"((uint32_t)(p.K * 2)) : "memory");
    }
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 44), GG::RECS, s2u(recbar));
    if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < NCH; c++) wload(c);
  }
  if (xprod) {
#ifdef WQX_VEB_NOWARP
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }   // diagnostic: no stash warp
#else
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), VEB ? 3 : 2); }   // VEB: + stash warp
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (XM) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap2) : "memory");
    if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);
  }
  if (tid == 0) {
    // receive barriers: the partner's 16 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      if constexpr (PR) {
        for (int k = 0; k < 8; k++) {
          mbar_init(s2u(&rbar[8 * i + k]), 1);
          mbar_expect_tx(s2u(&rbar[8 * i + k]), (S == 2 && !(ABL & 16)) ? HALF / 8 : 0);
        }
      } else {
        mbar_init(s2u(&rbar[8 * i]), 1);
        mbar_expect_tx(s2u(&rbar[8 * i]), (S >= 2 && !(ABL & 16)) ? (A2A ? HALF / 2 : HALF) : 0);
      }
    }
    if (S >= 4) mbar_init(s2u(epbar), 1);
    if (VEB) { mbar_init(s2u(stbar), 1); mbar_init(s2u(&rfree[0]), 1); mbar_init(s2u(&rfree[1]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S >= 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (S >= 4 && warp == NCW + 2 && lane == 0) {
      // call epoch: this CTA's call count (all CTAs of a row tile run the same calls: equal epochs)
      const unsigned ep = atomicAdd(p.tick + b, 1u) + 1u;
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(s2u(epw)), "r"(ep) : "memory");
      asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epbar)) : "memory");
    }
    if (!NOW) {
      if (wprod) {
        if constexpr (STAG) {   // the rest of the initial W ring only after chunk 0 landed (first chunks arrive sooner)
          mbar_wait(s2u(&wfull[0]), 0);
          for (int c = 1; c < WS && c < NCH; c++) wload(c);
        }
        for (int c = WS; c < NCH; c++) {
          mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
          wload(c);
        }
      } else if (XM && lane == 0 && xi >= 0 && xi < 3 && !(ABL & 2)) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload_part(c, xi);
        }
      } else if (xprod) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload(c);
        }
      } else if (VEB && warp == NCW + 3) {
        // VEB stash warp: copy every escape's x column (128 tokens) out of its landed x ring slot into the B tiles of the
        // correction in the idle receive area, before the slot can be refilled (third xempty arrival), then signal stbar
#ifdef WQX_VEB_NOWARP
        if constexpr (false) {   // diagnostic: no stash warp (xempty count 2; wrong correction values)
#else
        {
#endif
        mbar_wait(s2u(recbar), 0);
        // per-CTA list (plan_wqx_veb words 136..199, sorted by k-block) and per-k-block start indices (words 200..264):
        // one batch of up to 2 escapes = 8 independent LDS then 8 STS, so a chunk costs ~3 smem round trips; the
        // xempty arrival (which gates the slot's refill) follows the batch loads of the chunk
        const uint32_t fl = recs + 136u * 4u, ksw = recs + 200u * 4u;
        const uint32_t lrow = (uint32_t)lane * 128u, l7 = (uint32_t)(lane & 7);
        // VEB data in warpgroup h's own receive half (recv + 16 KB h, filled by the partner only after this warpgroup's
        // rfree handshake): B tiles [2 sub-blocks][128 t][16 k] (32B swizzle, 4 KB each) at +0, A tables
        // [sub-block][w | -v][128 threads][4 regs] (2 KB each) at +8 KB
        for (int c = 0; c < NCH; c++) {
          const int sl = c % XS;
          const int i0 = (int)lds32(ksw + (uint32_t)(c * CH) * 4u), i1 = (int)lds32(ksw + (uint32_t)((c + 1) * CH) * 4u);
          mbar_wait(s2u(&xfull[sl]), (uint32_t)((c / XS) & 1));
#ifdef WQX_VEB_NOCOPY
          if constexpr (false)   // diagnostic: the stash warp only gates the slots (wrong correction values)
#endif
          for (int i = i0; i < i1; i += 2) {
            const bool two = i + 1 < i1;
            const uint32_t w0 = lds32(fl + (uint32_t)i * 4u), w1 = two ? lds32(fl + (uint32_t)(i + 1) * 4u) : w0;
            const uint32_t sb0 = xring + (uint32_t)((sl * CH + (int)((w0 >> 12) & 63u) - c * CH) * XT);
            const uint32_t sb1 = xring + (uint32_t)((sl * CH + (int)((w1 >> 12) & 63u) - c * CH) * XT);
            const uint32_t k0 = (w0 >> 6) & 63u, k1 = (w1 >> 6) & 63u;
            const uint32_t A0 = sb0 + lrow + ((((k0 >> 3) ^ l7) & 7u) << 4) + (k0 & 7u) * 2u;
            const uint32_t A1 = sb1 + lrow + ((((k1 >> 3) ^ l7) & 7u) << 4) + (k1 & 7u) * 2u;
            const uint32_t e0 = (w0 >> 1) & 31u, e1 = (w1 >> 1) & 31u, l2 = ((uint32_t)lane >> 2) & 1u;
            const uint32_t D0 = recv + (w0 & 1u) * 16384u + (e0 >> 4) * 4096u + (uint32_t)lane * 32u + (((((e0 & 15u) >> 3) ^ l2) & 1u) << 4) + (e0 & 7u) * 2u;
            const uint32_t D1 = recv + (w1 & 1u) * 16384u + (e1 >> 4) * 4096u + (uint32_t)lane * 32u + (((((e1 & 15u) >> 3) ^ l2) & 1u) << 4) + (e1 & 7u) * 2u;
            const uint32_t a0 = lds16(A0), a1 = lds16(A0 + 4096u), a2 = lds16(A0 + 8192u), a3 = lds16(A0 + 12288u);
            const uint32_t b0 = lds16(A1), b1 = lds16(A1 + 4096u), b2 = lds16(A1 + 8192u), b3 = lds16(A1 + 12288u);
            sts16(D0, a0); sts16(D0 + 1024u, a1); sts16(D0 + 2048u, a2); sts16(D0 + 3072u, a3);   // rows t = lane + 32 i
            sts16(D1, b0); sts16(D1 + 1024u, b1); sts16(D1 + 2048u, b2); sts16(D1 + 3072u, b3);   // two == false: same again
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(s2u(&xempty[sl]));
        }
        __syncwarp();
        }
        {   // tail work (the last chunk landed ~2 chunks before the consumers finish): zero the unused B columns of each
            // warpgroup's last sub-block, zero the used A tables, then write the escapes' (w, -v) entries
          const uint32_t b7 = p.base4 & 0x7Fu, l2 = ((uint32_t)lane >> 2) & 1u;
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            const uint32_t vr = recs + (uint32_t)(hh * 272), half = recv + (uint32_t)(hh * 16384);
            const int ne = (int)lds32(vr + 264u);
            if (ne > 0) {
              const int sbl = (ne - 1) >> 4;
              const uint32_t tb = half + (uint32_t)(sbl * 4096) + (uint32_t)lane * 32u;
              for (int k = ne - sbl * 16; k < 16; k++) {
                const uint32_t ad = tb + (((((uint32_t)k >> 3) ^ l2) & 1u) << 4) + ((uint32_t)k & 7u) * 2u;
                sts16(ad, 0u); sts16(ad + 1024u, 0u); sts16(ad + 2048u, 0u); sts16(ad + 3072u, 0u);
              }
              for (int j = 0; j < (sbl + 1) * 8; j++) sts128z(half + 8192u + (uint32_t)(j * 32 + lane) * 16u);   // 4 KB per sub-block
            }
          }
          __syncwarp();
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            const uint32_t vr = recs + (uint32_t)(hh * 272);
            if (lane < (int)lds32(vr + 264u)) {   // lane = escape index e of warpgroup hh
              const uint2 r_ = lds64(vr + (uint32_t)(lane * 8));
              const uint32_t row = r_.x & 63u, hb = r_.y & 0xFFu, lb = (r_.y >> 8) & 0xFFu;
              const uint32_t i = (uint32_t)lane & 15u, sb = (uint32_t)lane >> 4;
              const uint32_t th = (row >> 4) * 32u + (row & 7u) * 4u + ((i & 7u) >> 1);
              const uint32_t reg = ((i >> 3) << 1) | ((row >> 3) & 1u);
              const uint32_t aw = recv + (uint32_t)(hh * 16384) + 8192u + sb * 4096u + th * 16u + reg * 4u + (i & 1u) * 2u;
              sts16(aw, (hb << 8) | lb);                                              // w
              sts16(aw + 2048u, ((((hb & 0x80u) | b7) << 8) | lb) ^ 0x8000u);         // -v (decoded value, sign flipped)
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // B tiles: generic writes -> async-proxy reads (wgmma)
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(stbar)) : "memory");
      } else if (WATCH && p.dbg && lane == 0 && (warp == NCW + 2 || warp == NCW + 3)) {
        const bool wx = warp == NCW + 2;   // warp 10: W chunks, warp 11: x chunks
        for (int c = 0; c < NCH && c < 64; c++) {
          const int n_ = wx ? WS : XS;
          mbar_wait(s2u(wx ? &wfull[c % n_] : &xfull[c % n_]), (uint32_t)((c / n_) & 1));
          long long t_;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
          p.dbg[b * DBGW + (wx ? 16 : 80) + c] = t_;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  // Ring state is kept incrementally (slot, phase per CH-k-block chunk) instead of j % XS arithmetic on the chain.
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 176;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;   // em: warp-uniform mask of local k-blocks with escapes
  uint32_t nxrec = 0xFFFFFFFFu;                        // EQ: the lane's record after myrec (loaded one event ahead)
  uint32_t A0[16], A1[16];
  uint4 wr[3];
  // LF (ABL 134217728): raw units double-buffered (wq2[k-block parity]), the LDS of k-block j + 2 issued right after the
  // fence of step j (wgmma.fence waits for in-flight register loads: an LDS at the end of a step stalls the next fence)
  constexpr bool LF = ABL & 134217728;
  // RQ (ABL 268435456): the lane's next escape records in registers q0..q3 (no LDS at an escape event; refill only for
  // lanes with more than 4 records)
  constexpr bool RQ = (ABL & 268435456) && false;   // (RQ retired: bit 268435456 is now FCS, the final cluster sync)
  uint4 wq2[LF ? 2 : 1][3];
  uint32_t q0 = 0xFFFFFFFFu, q1 = 0xFFFFFFFFu, q2 = 0xFFFFFFFFu, q3 = 0xFFFFFFFFu;
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_unit = [&](const uint32_t slot, const int sub, const int j) {   // k-block j = sub-th of the chunk in slot
    if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int sub, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  // decode the raw unit w (default: wr) into Ab (4 slices of 16 k)
  auto decw = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) {
      const uint32_t lg = s_ == 0 ? w[0].x : s_ == 1 ? w[0].y : s_ == 2 ? w[0].z : w[0].w;
      const uint32_t lg8 = s_ == 0 ? w[1].x : s_ == 1 ? w[1].y : s_ == 2 ? w[1].z : w[1].w;
      const uint32_t cw = s_ == 0 ? w[2].x : s_ == 1 ? w[2].y : s_ == 2 ? w[2].z : w[2].w;
      if constexpr (ABL & 64) {
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 0]) : "r"(lg));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 1]) : "r"(lg8));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 2]) : "r"(cw));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 3]) : "r"(lg ^ cw));
      } else {
        HG2(cw, b4, hg, hg8)
        Ab[4 * s_ + 0] = prmt(lg, hg, 0x5140);
        Ab[4 * s_ + 1] = prmt(lg8, hg8, 0x5140);
        Ab[4 * s_ + 2] = prmt(lg, hg, 0x7362);
        Ab[4 * s_ + 3] = prmt(lg8, hg8, 0x7362);
      }
    }
  };
  auto dec = [&](uint32_t (&Ab)[16]) { decw(Ab, wr); };
  // patch this lane's escapes of k-block j into Ab. Records (scratch/agent_m128b/wqx_host.py plan_wqx):
  // n | same << 8 | elem << 13 | hb << 18 | next << 26 (same = the lane's next record has the same n: only then is the
  // next record's LDS waited on here)
  // EV (ABL 2097152): the warp-uniform mask is consumed by a per-k-block shift and a warp vote (uniform branch: no
  // convergence barrier on the common path); the per-lane record test only runs inside
  constexpr bool EV = ABL & 2097152;
  constexpr bool EQ = ABL & 4194304;   // EQ: 2-deep per-lane record queue (no LDS stall per escape event)
  // EC (ABL 33554432): converged patch: a warp-vote-driven uniform loop in which every lane runs the predicated select
  // (no divergent branch / reconvergence per escape event)
  constexpr bool EC = ABL & 33554432;
  auto patch = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (VEB) return;
    if constexpr (RQ && !(ABL & 256)) {
      const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
      if ((em & 1u) && (q0 & 0xFFu) == (uint32_t)j) {
        uint32_t more;
        do {
          const int e = (q0 >> 13) & 31;
          const uint32_t hb = (q0 >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int r = 0; r < 16; r++)
            if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          more = (q0 >> 8) & 1u;
          q0 = q1; q1 = q2; q2 = q3;
          const uint32_t nx = q2 >> 26;   // refill: the record after the new q2 (lanes with > 4 records only)
          q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
      return;
    }
    if constexpr (EC && !(ABL & 256)) {
      if (!__any_sync(0xffffffffu, (myrec & 0xFFu) == (uint32_t)j)) return;
      bool hit = (myrec & 0xFFu) == (uint32_t)j;
      while (true) {
        const uint32_t e = (myrec >> 13) & 31u;
        const uint32_t sel = hit ? (e >> 1) : 99u;          // 99: no register selected
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1u) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1u) ? (hb << 24) : (hb << 8);
        // predicated lop3 per register (inline asm: no runtime-indexed access for NVVM to turn into local memory)
#define WQXP_PU(r) asm("{ .reg .pred q; setp.eq.u32 q, %1, " #r "; @q lop3.b32 %0, %0, %2, %3, 0xEA; }" : "+r"(Ab[r]) : "r"(sel), "r"(msk), "r"(val));
        WQXP_PU(0) WQXP_PU(1) WQXP_PU(2) WQXP_PU(3) WQXP_PU(4) WQXP_PU(5) WQXP_PU(6) WQXP_PU(7)
        WQXP_PU(8) WQXP_PU(9) WQXP_PU(10) WQXP_PU(11) WQXP_PU(12) WQXP_PU(13) WQXP_PU(14) WQXP_PU(15)
#undef WQXP_PU
        const bool more = hit && ((myrec >> 8) & 1u);
        if (hit) {
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        }
        if (!__any_sync(0xffffffffu, more)) break;
        hit = more;
      }
      return;
    }
    if constexpr (!(ABL & 256)) {
      bool hit;
      if constexpr (EV) {
        hit = __any_sync(0xffffffffu, em0 & 1u);
        em0 = (em0 >> 1) | (em1 << 31); em1 >>= 1;
        if (!hit) return;
        hit = (myrec & 0xFFu) == (uint32_t)j;
      } else {
        const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
        hit = (em & 1u) && (myrec & 0xFFu) == (uint32_t)j;
      }
      if (hit) {
        uint32_t more;
        do {
          const int e = (myrec >> 13) & 31;
          const uint32_t hb = (myrec >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
          if constexpr (ABL & 524288) {   // JT: brx.idx jump table on the register index (one LOP3 per case)
            const uint32_t ri = (uint32_t)(e >> 1);
            asm volatile("{\n"
                "T%=: .branchtargets L0%=, L1%=, L2%=, L3%=, L4%=, L5%=, L6%=, L7%=, L8%=, L9%=, L10%=, L11%=, L12%=, L13%=, L14%=, L15%=;\n"
                "brx.idx %16, T%=;\n"
                "L0%=: lop3.b32 %0, %0, %17, %18, 0xEA; bra.uni E%=;\n"
                "L1%=: lop3.b32 %1, %1, %17, %18, 0xEA; bra.uni E%=;\n"
                "L2%=: lop3.b32 %2, %2, %17, %18, 0xEA; bra.uni E%=;\n"
                "L3%=: lop3.b32 %3, %3, %17, %18, 0xEA; bra.uni E%=;\n"
                "L4%=: lop3.b32 %4, %4, %17, %18, 0xEA; bra.uni E%=;\n"
                "L5%=: lop3.b32 %5, %5, %17, %18, 0xEA; bra.uni E%=;\n"
                "L6%=: lop3.b32 %6, %6, %17, %18, 0xEA; bra.uni E%=;\n"
                "L7%=: lop3.b32 %7, %7, %17, %18, 0xEA; bra.uni E%=;\n"
                "L8%=: lop3.b32 %8, %8, %17, %18, 0xEA; bra.uni E%=;\n"
                "L9%=: lop3.b32 %9, %9, %17, %18, 0xEA; bra.uni E%=;\n"
                "L10%=: lop3.b32 %10, %10, %17, %18, 0xEA; bra.uni E%=;\n"
                "L11%=: lop3.b32 %11, %11, %17, %18, 0xEA; bra.uni E%=;\n"
                "L12%=: lop3.b32 %12, %12, %17, %18, 0xEA; bra.uni E%=;\n"
                "L13%=: lop3.b32 %13, %13, %17, %18, 0xEA; bra.uni E%=;\n"
                "L14%=: lop3.b32 %14, %14, %17, %18, 0xEA; bra.uni E%=;\n"
                "L15%=: lop3.b32 %15, %15, %17, %18, 0xEA;\n"
                "E%=:\n}\n"
                : "+r"(Ab[0]), "+r"(Ab[1]), "+r"(Ab[2]), "+r"(Ab[3]), "+r"(Ab[4]), "+r"(Ab[5]), "+r"(Ab[6]), "+r"(Ab[7]),
                  "+r"(Ab[8]), "+r"(Ab[9]), "+r"(Ab[10]), "+r"(Ab[11]), "+r"(Ab[12]), "+r"(Ab[13]), "+r"(Ab[14]), "+r"(Ab[15])
                : "r"(ri), "r"(msk), "r"(val));
          } else {
#pragma unroll
            for (int r = 0; r < 16; r++)
              if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          }
          more = (myrec >> 8) & 1u;
          if constexpr (EQ) {
            // 2-deep queue: nxrec was loaded at the previous event (available); the load issued here is consumed only at
            // the lane's next event (no stall on the LDS here, unless two escapes share this k-block: "more")
            myrec = nxrec;
            const uint32_t nx = myrec >> 26;
            nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          } else {
            const uint32_t nx = myrec >> 26;
            myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          }
        } while (more);
      }
    }
  };
  constexpr bool NF = ABL & 16384;                            // diagnostic: no full waits / probes (arrives kept)
  constexpr bool EP = (!(ABL & 2048) && !NOW && !NF) || ((ABL & 32768) && NOW);
  Ring xc = {0, 0};          // x chunk of the current k-block
  Ring xr = {0, 0};          // next x chunk to release
  Ring wrl = {0, 0};         // next W chunk to release
  Ring wl = {0, 0};          // W chunk of the next k-block to load (LDS)
  uint32_t xok = 0, wok = 0; // early probes: x of the next chunk, W of the chunk loaded at the end of this step
  const uint32_t vrec = recs + (uint32_t)(h * 272);   // VEB: this warpgroup's records
  int vne = 0;
  // one k-block j (sub-index par = j % CH of its chunk, a literal at both call sites): group j on Ac, then decode k-block
  // j + 1 (raw unit in wr) into An, patch it, release its W chunk if complete, load k-block j + 2's raw unit
  auto step = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc;
        adv(x, XS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[wl.s]), wl.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {                                                 // k-block j - 1 closed its x chunk
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    dec(An);
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {                                                        // k-block j + 1 closed its W chunk
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
      if (j + 2 < KBc) {
        if (cfirst && !NOW && !NF && !(EP && wok)) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
        lds_unit(wl.s, par, j + 2);
        if (clast) adv(wl, WS);
      }
    }
  };
  // LF step: k-block j (sp = j & 1, a literal at both call sites)
  // late (literal): the W full wait for k-block j + 2 sits after the commit (used for the two peeled first steps, so the
  // first group only needs W chunk 0); otherwise before the fence (no branch between the commit and the LDS: ptxas then
  // hoists the LDS in between the wgmma issues)
  auto stepLF = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par, const int sp, const bool late) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    const uint32_t wok_now = wok;   // probe result for the chunk of k-block j + 2 (taken at the previous cfirst step)
    if (!late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc, w = wl;
        adv(x, XS); adv(w, WS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[w.s]), w.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    // raw unit of k-block j + 2, right after the issue (ptxas sinks wgmma.fence to the first wgmma, so an LDS placed
    // between them is waited on; here it has the whole decode / patch / barrier window to land before the next fence).
    // Its W full wait sits here too (not before the fence: the first group must not wait for chunk 1). Unconditional
    // LDS: past the last k-block it re-reads a valid slot (unused).
    if (late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[sp], wl.s, par, j + 2);
    if (clast) adv(wl, WS);
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    decw(An, wq2[1 - sp]);                                                 // k-block j + 1 (loaded at step j - 1)
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
    }
  };
  if (LF && KBc > 0) {
    // LF prologue: k-block 0 decoded into A0 (raw via wq2[0]), k-block 1's raw unit in wq2[1]
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[0], wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    if constexpr (!VEB) {   // VEB: no in-loop patch, the records are first needed after the peeled steps (no start wait)
      mbar_wait(s2u(recbar), 0);
      const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
      myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
      if constexpr (RQ) {
        q0 = myrec;
        uint32_t nx = q0 >> 26; q1 = (q0 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        nx = q1 >> 26; q2 = (q1 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        nx = q2 >> 26; q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      }
      em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    }
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; q0 = q1 = q2 = q3 = 0xFFFFFFFFu; em0 = 0; em1 = 0; }
    decw(A0, wq2[0]);
    patch(0, A0);
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_into(wq2[1], wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  } else if (KBc > 0) {
    // prologue: k-block 0 decoded into A0, k-block 1's raw unit loaded
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_unit(wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    if constexpr (EQ) { const uint32_t nx = myrec >> 26; nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu; }
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; nxrec = 0xFFFFFFFFu; em0 = 0; em1 = 0; }   // diagnostic: records ignored
    dec(A0);
    patch(0, A0);   // (EV: consumes mask bit 0; patch(j) is then called for j = 1, 2, .. in order)
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_unit(wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  }
  if (tid == 0) WQXP_TS(1)
  long long lc0 = 0;   // loop cycles of thread 0 (dbg[b][15] in TL mode): precise per-CTA loop length
  if (tid == 0 && p.dbg) asm volatile("mov.u64 %0, %%clock64;" : "=l"(lc0) :: "memory");
  // two k-blocks per iteration, unconditionally (KBc even, checked on the host): a conditional second step made NVVM
  // carry the accumulators across the back-edge as integer registers, which ptxas answers by serializing every wgmma
  if constexpr (LF) {
    stepLF(0, A0, A1, 0, 0, true);
    stepLF(1, A1, A0, 1 % CH, 1, true);
  }
#pragma unroll 1
  for (int j0 = LF ? 2 : 0; j0 < KBc; j0 += 2) {
    if constexpr (LF) {
      stepLF(j0, A0, A1, 0, 0, false);
      stepLF(j0 + 1, A1, A0, 1 % CH, 1, false);
    } else {
      step(j0, A0, A1, 0);
      step(j0 + 1, A1, A0, 1 % CH);
    }
  }
  wg_wait<0>();
  if (tid == 0) WQXP_TS(5)
  if constexpr (VEB) {
    // escape correction: A tables (w | -v pairs as two half-tables) and B tiles (x of the escape columns) were built in
    // the receive area by the stash warp; up to 2 sub-blocks of 16 escapes, two RS wgmmas each (+w x, then -v x)
    mbar_wait(s2u(stbar), 0);
    mbar_wait(s2u(recbar), 0);
    vne = (int)lds32(vrec + 264);
    if (tid == 0) WQXP_TS(9)
    if (vne > 0) {   // uniform per warpgroup
      const uint32_t at = recv + (uint32_t)(h * 16384) + 8192u + (uint32_t)t * 16u, bt = recv + (uint32_t)(h * 16384);
      const uint4 w0 = lds128(at), v0 = lds128(at + 2048u);
      const uint32_t Aw0[4] = {w0.x, w0.y, w0.z, w0.w}, Av0[4] = {v0.x, v0.y, v0.z, v0.w};
      if (vne > 16) {
        const uint4 w1 = lds128(at + 4096u), v1 = lds128(at + 6144u);
        const uint32_t Aw1[4] = {w1.x, w1.y, w1.z, w1.w}, Av1[4] = {v1.x, v1.y, v1.z, v1.w};
        wg_fence();
        wgmma128(acc, Aw0, make_desc32(bt));
        wgmma128(acc, Av0, make_desc32(bt));
        wgmma128(acc, Aw1, make_desc32(bt + 4096u));
        wgmma128(acc, Av1, make_desc32(bt + 4096u));
        wg_commit();
      } else {
        wg_fence();
        wgmma128(acc, Aw0, make_desc32(bt));
        wgmma128(acc, Av0, make_desc32(bt));
        wg_commit();
      }
      wg_wait<0>();
      if (tid == 0) WQXP_TS(11)
    }
    // this warpgroup's receive half held its correction data: tell the partner's warpgroup h it may send now (one
    // remote mbarrier arrive after the whole warpgroup's wgmma reads; phase 0 wait = the partner's barriers exist)
    if constexpr (S >= 2) {
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      if (t == 0) {
        uint32_t cr;
        asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(s2u(&rfree[h]), cr ^ 1u)) : "memory");
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQXP_TS(2)
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 15] = c_ - lc0; }
  if (tid == 128) WQXP_TS(7)
  // ---------------- epilogue ----------------
#ifdef WQXP_ECLK
  // epilogue stage clocks of thread 0 (dbg[8..14] as cycle deltas): 8 cluster wait, 9 sends, 10 receive wait, 11 adds,
  // 12 bar + BF16 tile, 13 TMA store issue + read wait, 14 total
  long long ec0, ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ec0) :: "memory");
  ecl = ec0;
#define ECKP(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECKP(k)
#endif
  const uint32_t myrecv = recv + (uint32_t)(h * (GG::RECV / 2));   // this warpgroup's receive area (16 KB, S = 4: 8 KB)
  // DS (ABL 65536): BF16 row pairs straight from registers to global (no tile, no barrier, no TMA read wait)
  constexpr bool DS = ABL & 65536;
  // ST (ABL 131072): stmatrix.x4.trans writes the BF16 tile (4 instructions per thread) into the W slot of k-block
  // KBc - WS + h (its last use is long consumed: wait for its empty phase), so the receive slots need no barrier
  constexpr bool STM = ABL & 131072;
  constexpr bool DSW = STM && (ABL & 16777216);   // ST tile + per-warp 16 B global stores instead of the TMA store
  static_assert(!STM || WS >= 2, "ST needs 2 W slots");
  auto stm_tile = [&]() -> uint32_t {
    // W chunk whose (long consumed) slot holds this warpgroup's tile: CH = 1 one 12 KB slot per warpgroup, CH = 2 one
    // 24 KB slot for both (8 KB each)
    const int jt = NCH - WS + (CH == 1 ? h : 0);
    const uint32_t tslot = (uint32_t)(jt % WS);
    if (!NOW) mbar_wait(s2u(&wempty[tslot]), (uint32_t)((jt / WS) & 1));
    return wring + tslot * WB * CH + (CH == 1 ? 0u : (uint32_t)(h * 8192));
  };
  auto stm_pair = [&](const float* v, const uint32_t tile, const int k) {   // n8 blocks 2k, 2k + 1 of the owned half
    const int q = lane >> 3, r_ = lane & 7;
    const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
    // lane l addresses stored row r_ (token 8 (2k + (q >> 1)) + r_) of matrix q (rows 16 w4 + 8 (q & 1) ..)
    const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
    const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
                    "r"(*(const uint32_t*)&m3) : "memory");
  };
  auto stm_finish = [&](const int hf, const uint32_t tile) {
    if constexpr (DSW) {
      // each warp reads back its own two 16 B chunks (rows 16 w4 .. 16 w4 + 15) of every token row and stores them with
      // 16 B global stores (a warp instruction covers 16 tokens x 32 contiguous bytes): no CTA barrier, no TMA wait
      __syncwarp();
      ECKP(12)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int tok = 16 * i + (lane >> 1), chunk = 2 * w4 + (lane & 1);
        const uint4 v = lds128(tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)));
        const int gt = 64 * hf + tok;
        if (gt < p.m) {
          uint4* o = (uint4*)(p.out + (size_t)gt * p.N + rt * 128 + 64 * h + chunk * 8);
          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    } else {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECKP(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  };
  auto store_stm = [&](const int hf) {
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 4; k++) stm_pair(acc + 32 * hf + 8 * k, tile, k);
    stm_finish(hf, tile);
  };
  auto store_half = [&](const int hf, const uint32_t tile) {
    // BF16 (one rounding of the FP32 sum). Lanes g, g ^ 1 swap one value so that each holds a row pair (2 rp, 2 rp + 1)
    // of one token: tile mode writes a [64 tokens][64 rows] 128B-swizzled tile + one TMA store, DS mode 4-byte stores
    const int g = lane >> 2, cc = lane & 3;
    const bool odd = g & 1;
    const int rp = 8 * w4 + (g >> 1);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float* v = acc + 32 * hf + 4 * i;
      const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
      if constexpr (DS) {
        const int tok = 64 * hf + tk;
        if (tok < p.m) {
          uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
        }
      } else {
        const uint32_t row = tile + (uint32_t)(tk * 128);
        const uint32_t a0 = row + (uint32_t)((((rp >> 2) ^ (tk & 7)) << 4) + ((rp & 3) << 2));
        const uint32_t a1 = row + (uint32_t)(((((rp + 4) >> 2) ^ (tk & 7)) << 4) + (((rp + 4) & 3) << 2));
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a0), "r"(*(const uint32_t*)&lo) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1), "r"(*(const uint32_t*)&hi) : "memory");
      }
    }
    if constexpr (!DS) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECKP(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    } else {
      ECKP(12)
    }
  };
  // PR receive: parts k = 0..7 (n8 block k of the owned half) are added as they land; blocks 2m, 2m + 1 are converted
  // and stmatrix'ed right after part 2m + 1 (HF: the owned half, a compile-time constant in both branches)
  auto recv_pipe = [&](auto hfc) {
    constexpr int HF = decltype(hfc)::value;
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 8; k++) {
      mbar_wait_cl(s2u(&rbar[8 * h + k]), 0);
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      acc[32 * HF + 4 * k] += r.x; acc[32 * HF + 4 * k + 1] += r.y; acc[32 * HF + 4 * k + 2] += r.z; acc[32 * HF + 4 * k + 3] += r.w;
      if (k & 1) stm_pair(acc + 32 * HF + 8 * (k >> 1), tile, k >> 1);
    }
    ECKP(11)
    stm_finish(HF, tile);
  };
  // S = 2P >= 4 (PX: P cluster pairs per row tile, ks = 2 p + c): the pair reduces in DSMEM as for S = 2 (CTA c keeps
  // token half c), then half c is summed across the pairs one way: pair rp = c % P reads, the other pairs write their
  // FP32 pair sums as LL words (4 B data + 4 B call epoch per 8 B word, 16 B stores) into staging
  // [RT][2 c][2 h][P - 1 writer slots][16 pieces][128 t][4 words]. Writers never wait (only on their own pair's
  // DSMEM data) and fewer than half of the CTAs read, so the readers' spins cannot deadlock even without co-residency.
  // The reader adds the pair sums in pair order (deterministic) and rounds once to BF16.
  auto epiP = [&](auto cc) {
    constexpr int C = decltype(cc)::value, P = S / 2, RP = R0 ? 0 : C % P;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
    if constexpr (VEB) mbar_wait_cl(s2u(&rfree[h]), 0);            // the partner's warpgroup h read its correction data
    ECKP(8)
    {
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), (uint32_t)(C ^ 1)), bar = mapa(s2u(&rbar[8 * h]), (uint32_t)(C ^ 1));
#pragma unroll
      for (int k = 0; k < 8; k++)
        st_async4(dst + k * 2048, acc[32 * (1 - C) + 4 * k], acc[32 * (1 - C) + 4 * k + 1], acc[32 * (1 - C) + 4 * k + 2],
                  acc[32 * (1 - C) + 4 * k + 3], bar);
    }
    ECKP(9)
    if (tid == 0) WQXP_TS(3)
    mbar_wait(s2u(epbar), 0);
    const unsigned ep = lds32(s2u(epw));
    float4 rq[PL ? 8 : 1];   // PL reader: the writer pair's sums, loaded while the partner's DSMEM data is in flight
    if constexpr (PL) {
      if ((ks >> 1) == RP) {
        const unsigned* fl0 = p.flg + (size_t)(rt * 2 + C) * 2 + h;
        const float* pg0 = p.stg + (size_t)((rt * 2 + C) * 2 + h) * 4096;
        if (t == 0) {
          asm volatile("{ .reg .pred P, Q; .reg .u32 v, n; mov.u32 n, 0;\n"
                       "R_%=: ld.acquire.gpu.global.u32 v, [%0];\n"
#if defined(WQX_PLREL) && WQX_PLREL == 3
                       "setp.ge.u32 P, v, %1;\n"
#else
                       "setp.eq.u32 P, v, %1;\n"
#endif
                       "@P bra D_%=;\n"
                       "add.u32 n, n, 1; setp.gt.u32 Q, n, 67108864; @Q trap; bra R_%=;\n"
#if defined(WQX_PLREL) && WQX_PLREL == 3
                       "D_%=: }" :: "l"(fl0), "r"(ep * 128u) : "memory");   // 128 thread releases per call
#else
                       "D_%=: }" :: "l"(fl0), "r"(ep) : "memory");
#endif
        }
        asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
#pragma unroll
        for (int k = 0; k < 8; k++)
          asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(rq[k].x), "=f"(rq[k].y), "=f"(rq[k].z), "=f"(rq[k].w)
                       : "l"(pg0 + (k * 128 + t) * 4) : "memory");
      }
    }
    mbar_wait_cl(s2u(&rbar[8 * h]), 0);
    #ifdef WQX_FCS_EARLY
    if constexpr (!(ABL & 16)) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // FCS arrive: this CTA received
    #endif
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      acc[32 * C + 4 * k] += r.x; acc[32 * C + 4 * k + 1] += r.y; acc[32 * C + 4 * k + 2] += r.z; acc[32 * C + 4 * k + 3] += r.w;
    }
    ECKP(10)
    if (tid == 0) WQXP_TS(4)
    uint32_t* sg = (uint32_t*)p.stg + (size_t)((rt * 2 + C) * 2 + h) * (P - 1) * 8192;
    const int pme = ks >> 1;
    if constexpr (PL) {
      // staging [RT][2 C][2 h][8 k][128 t][4 floats] (k-major: a warp's store / load = 512 B contiguous); flags [RT][2][2]
      float* const pg = p.stg + (size_t)((rt * 2 + C) * 2 + h) * 4096;
      unsigned* const fl = p.flg + (size_t)(rt * 2 + C) * 2 + h;
      if (pme != RP) {   // writer pair: plain FP32 pair sums, then one release flag per warpgroup
#pragma unroll
        for (int k = 0; k < 8; k++)
          asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(pg + (k * 128 + t) * 4), "f"(acc[32 * C + 4 * k]),
                       "f"(acc[32 * C + 4 * k + 1]), "f"(acc[32 * C + 4 * k + 2]), "f"(acc[32 * C + 4 * k + 3]) : "memory");
#if defined(WQX_PLREL) && WQX_PLREL == 3
        // per-thread release: each thread's red.release orders only its own 8 stores; the reader waits for 128 ep
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(fl) : "memory");
#else
        asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
        if (t == 0) {
#if defined(WQX_PLREL) && WQX_PLREL == 2
          asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(fl), "r"(ep) : "memory");
#else
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(fl), "r"(ep) : "memory");
#endif
        }
#endif
        ECKP(11)
        return;
      }
#pragma unroll
      for (int k = 0; k < 8; k++) {   // pair order 0 (reader, R0) then 1 (writer); rq prefetched before the DSMEM wait
        acc[32 * C + 4 * k] += rq[k].x; acc[32 * C + 4 * k + 1] += rq[k].y;
        acc[32 * C + 4 * k + 2] += rq[k].z; acc[32 * C + 4 * k + 3] += rq[k].w;
      }
      ECKP(11)
      const uint32_t tile = stm_tile();
#pragma unroll
      for (int k = 0; k < 4; k++) stm_pair(acc + 32 * C + 8 * k, tile, k);
      stm_finish(C, tile);
      return;
    }
    if (pme != RP) {   // writer: piece k = floats 2k, 2k + 1 of the owned half (a warp's store = 512 B contiguous)
      uint32_t* d = sg + (size_t)(pme - (pme > RP ? 1 : 0)) * 8192 + t * 4;
#pragma unroll
      for (int k = 0; k < 16; k++)
        asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(d + 512 * k), "r"(__float_as_uint(acc[32 * C + 2 * k])),
                     "r"(ep), "r"(__float_as_uint(acc[32 * C + 2 * k + 1])), "r"(ep) : "memory");
      ECKP(11)
      return;
    }
    if (t == 0) {
      // one poller per warpgroup: the last piece written by every writer's thread 127 carries this call's epoch
#pragma unroll
      for (int q = 0; q < P - 1; q++) {
        const uint32_t* a = sg + (size_t)q * 8192 + (15 * 128 + 127) * 4;
        asm volatile("{ .reg .pred P, Q; .reg .u32 n, e0, e1, a, b; mov.u32 n, 0;\n"
                     "R_%=: ld.volatile.global.v4.u32 {a, e0, b, e1}, [%0];\n"
                     "setp.ne.u32 P, e0, %1; setp.ne.or.u32 P, e1, %1, P;\n"
                     "@!P bra D_%=;\n"
                     "nanosleep.u32 100;\n"
                     "add.u32 n, n, 1; setp.gt.u32 Q, n, 33554432; @Q trap; bra R_%=;\n"
                     "D_%=: }" :: "l"(a), "r"(ep) : "memory");
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    // every piece of every writer in flight at once (one L2 round trip), then the epochs are verified; a stale piece
    // (rare: thread 0 saw the last pieces) is re-loaded until it carries this call's epoch
    uint4 r_[P - 1][16];
#pragma unroll
    for (int q = 0; q < P - 1; q++)
#pragma unroll
      for (int k = 0; k < 16; k++)
        asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r_[q][k].x), "=r"(r_[q][k].y), "=r"(r_[q][k].z), "=r"(r_[q][k].w)
                     : "l"(sg + (size_t)q * 8192 + t * 4 + 512 * k) : "memory");
#pragma unroll
    for (int q = 0; q < P - 1; q++)
#pragma unroll
      for (int k = 0; k < 16; k++) {
        if (r_[q][k].y != ep || r_[q][k].w != ep) {
          uint32_t a0, e0, a1, e1;
          asm volatile("{ .reg .pred P, Q; .reg .u32 n; mov.u32 n, 0;\n"
                       "R_%=: ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                       "setp.ne.u32 P, %1, %5; setp.ne.or.u32 P, %3, %5, P;\n"
                       "@!P bra D_%=;\n"
                       "nanosleep.u32 32;\n"
                       "add.u32 n, n, 1; setp.gt.u32 Q, n, 33554432; @Q trap; bra R_%=;\n"
                       "D_%=: }"
                       : "=r"(a0), "=r"(e0), "=r"(a1), "=r"(e1) : "l"(sg + (size_t)q * 8192 + t * 4 + 512 * k), "r"(ep) : "memory");
          r_[q][k].x = a0; r_[q][k].z = a1;
        }
      }
#pragma unroll
    for (int k = 0; k < 16; k++) {
      // pair order 0 .. P - 1 (writer slot q = p - (p > RP))
      float s0 = RP == 0 ? acc[32 * C + 2 * k] : __uint_as_float(r_[0][k].x);
      float s1 = RP == 0 ? acc[32 * C + 2 * k + 1] : __uint_as_float(r_[0][k].z);
#pragma unroll
      for (int pp = 1; pp < P; pp++) {
        if (pp == RP) { s0 += acc[32 * C + 2 * k]; s1 += acc[32 * C + 2 * k + 1]; }
        else { const int q = pp - (pp > RP ? 1 : 0); s0 += __uint_as_float(r_[q][k].x); s1 += __uint_as_float(r_[q][k].z); }
      }
      acc[32 * C + 2 * k] = s0; acc[32 * C + 2 * k + 1] = s1;
    }
    ECKP(11)
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 4; k++) stm_pair(acc + 32 * C + 8 * k, tile, k);
    stm_finish(C, tile);
  };
  // A2A epilogue (see the A2A note at the top of the kernel); KS = this CTA's rank in its row tile (compile time, so
  // every accumulator index is a literal)
  auto epiA = [&](auto kc) {
    constexpr int KS = decltype(kc)::value, C = KS & 1, PO = (KS >> 1) ^ 1, QP = KS ^ 1, QX0 = 2 * PO, QX1 = 2 * PO + 1;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
    {
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), (uint32_t)(C ^ 1)), bar = mapa(s2u(&rbar[8 * h]), (uint32_t)(C ^ 1));
#pragma unroll
      for (int k = 0; k < 4; k++)
        st_async4(dst + k * 2048, acc[16 * QP + 4 * k], acc[16 * QP + 4 * k + 1], acc[16 * QP + 4 * k + 2],
                  acc[16 * QP + 4 * k + 3], bar);
    }
    // L2 legs: staging [RT][4 dest][2 src slot = sender's cluster rank][2 h][128 t][16 floats]
    float* const sgb = p.stg + (size_t)rt * 32768;
    {
      float* d0 = sgb + (size_t)(((QX0 * 2 + C) * 2 + h) * 128 + t) * 16;
      float* d1 = sgb + (size_t)(((QX1 * 2 + C) * 2 + h) * 128 + t) * 16;
#pragma unroll
      for (int k = 0; k < 4; k++)
        asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d0 + 4 * k), "f"(acc[16 * QX0 + 4 * k]),
                     "f"(acc[16 * QX0 + 4 * k + 1]), "f"(acc[16 * QX0 + 4 * k + 2]), "f"(acc[16 * QX0 + 4 * k + 3]) : "memory");
#pragma unroll
      for (int k = 0; k < 4; k++)
        asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d1 + 4 * k), "f"(acc[16 * QX1 + 4 * k]),
                     "f"(acc[16 * QX1 + 4 * k + 1]), "f"(acc[16 * QX1 + 4 * k + 2]), "f"(acc[16 * QX1 + 4 * k + 3]) : "memory");
    }
    mbar_wait(s2u(epbar), 0);
    const unsigned ep = lds32(s2u(epw));
    unsigned* const fb = p.flg + (size_t)rt * 16;   // flags [RT][4 dest][2 src slot][2 h]
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread of the warpgroup stored its pieces
    if (t == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(fb + (QX0 * 2 + C) * 2 + h), "r"(ep) : "memory");
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(fb + (QX1 * 2 + C) * 2 + h), "r"(ep) : "memory");
    }
    if (tid == 0) WQXP_TS(3)
    // partner quarter (DSMEM)
    mbar_wait_cl(s2u(&rbar[8 * h]), 0);
    float sp[16];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      sp[4 * k] = r.x; sp[4 * k + 1] = r.y; sp[4 * k + 2] = r.z; sp[4 * k + 3] = r.w;
    }
    if (tid == 0) WQXP_TS(4)
    // other pair (L2): one poller per warpgroup, then every thread loads its two 64 B pieces
    if (t == 0) {
#pragma unroll
      for (int s_ = 0; s_ < 2; s_++) {
        const unsigned* f = fb + (KS * 2 + s_) * 2 + h;
        asm volatile("{ .reg .pred P, Q; .reg .u32 v, n; mov.u32 n, 0;\n"
                     "R_%=: ld.acquire.gpu.global.u32 v, [%0];\n"
                     "setp.eq.u32 P, v, %1;\n"
                     "@P bra D_%=;\n"
                     "add.u32 n, n, 1; setp.gt.u32 Q, n, 67108864; @Q trap; bra R_%=;\n"
                     "D_%=: }" :: "l"(f), "r"(ep) : "memory");
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    if (tid == 0) WQXP_TS(8)
    float sx[2][16];
#pragma unroll
    for (int s_ = 0; s_ < 2; s_++) {
      const float* q = sgb + (size_t)(((KS * 2 + s_) * 2 + h) * 128 + t) * 16;
#pragma unroll
      for (int k = 0; k < 4; k++)
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(sx[s_][4 * k]), "=f"(sx[s_][4 * k + 1]),
                     "=f"(sx[s_][4 * k + 2]), "=f"(sx[s_][4 * k + 3]) : "l"(q + 4 * k) : "memory");
    }
    // rank order 0..3: own (KS), partner (QP), pair PO's ranks 2 PO (slot 0) and 2 PO + 1 (slot 1)
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
      float s0 = 0.f;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const float c_ = r == KS ? acc[16 * KS + i] : r == QP ? sp[i] : r == QX0 ? sx[0][i] : sx[1][i];
        s0 = r == 0 ? c_ : s0 + c_;
      }
      v[i] = s0;
    }
    // BF16 row pairs straight to global (as store_half's DS branch): tokens 32 KS .. 32 KS + 31
    const int g = lane >> 2, cc = lane & 3;
    const bool odd = g & 1;
    const int rp = 8 * w4 + (g >> 1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float* u = v + 4 * i;
      const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? u[0] : u[1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? u[2] : u[3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, u[1]) : __floats2bfloat162_rn(u[0], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, u[3]) : __floats2bfloat162_rn(u[2], x2);
      const int tok = 32 * KS + tk;
      if (tok < p.m) {
        uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
        asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
        asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
      }
    }
  };
  if constexpr (A2A) {
    if (ks == 0) epiA(std::integral_constant<int, 0>{});
    else if (ks == 1) epiA(std::integral_constant<int, 1>{});
    else if (ks == 2) epiA(std::integral_constant<int, 2>{});
    else epiA(std::integral_constant<int, 3>{});
  } else if constexpr (S >= 4) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if (c == 0) epiP(std::integral_constant<int, 0>{}); else epiP(std::integral_constant<int, 1>{});
  } else if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
      if constexpr (VEB) mbar_wait_cl(s2u(&rfree[h]), 0);            // the partner's warpgroup h read its correction data
      ECKP(8)
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[8 * h]), c ^ 1u);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[32 + 4 * k], acc[33 + 4 * k], acc[34 + 4 * k], acc[35 + 4 * k], PR ? bar + 8 * k : bar);
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], PR ? bar + 8 * k : bar);
      }
      ECKP(9)
      if (tid == 0) WQXP_TS(3)
      if constexpr (PR) {
        if (c == 0) recv_pipe(std::integral_constant<int, 0>{}); else recv_pipe(std::integral_constant<int, 1>{});
        goto epi_done;
      }
      mbar_wait_cl(s2u(&rbar[8 * h]), 0);
      ECKP(10)
      if (tid == 0) WQXP_TS(4)
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[32 + 4 * k] += r.x; acc[33 + 4 * k] += r.y; acc[34 + 4 * k] += r.z; acc[35 + 4 * k] += r.w;
        }
      }
      ECKP(11)
      if constexpr (!DS && !STM) asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread read its slots
    }
    if constexpr (STM) { if (c == 0) store_stm(0); else store_stm(1); }
    else { if (c == 0) store_half(0, myrecv); else store_half(1, myrecv); }
  epi_done:;
  } else {
    store_half(0, myrecv);
    store_half(1, myrecv + 8192);
  }
  if (!DS && !DSW && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
  // FCS: a CTA must not exit while its outgoing DSMEM stores (st.async to the partner) may still be in flight: final
  // cluster barrier among the consumer threads (the producer warps have exited). Always for S = 4 (the early st.async
  // is followed by unrelated global waits: a launch hung with the sender gone); option 268435456 for S = 2.
  if constexpr (S >= 4 || (S == 2 && (ABL & 268435456))) {
    if constexpr (!(ABL & 16)) {
#ifdef WQX_FCS_EARLY
      // S >= 4: the arrive was issued right after this CTA's receive wait (epiP): only the wait is left here, so the
      // barrier's round trip overlaps the adds / BF16 tile / store
      if constexpr (S < 4) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#else
#ifdef WQX_FCS_RELAXED
      // keep-alive only: the partner arrives after its receive barrier saw this CTA's st.async data, so no release
      // ordering is needed (a release arrive waits for this thread's earlier global stores to be acknowledged)
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#else
      asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
#endif
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    }
  }
  ECKP(13)
#ifdef WQXP_ECLK
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 14] = c_ - ec0; }
#endif
  if (tid == 0) WQXP_TS(6)
}
}  // namespace wqxp

#ifndef WQXP_LIST   // (WS, XS, S, ABL)
#define WQXP_LIST(X) X(7, 6, 2, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqxp_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqg_stream(wg_units(units, 2), starts) uint8; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wqg(.., KQ = 1)
void wqxp_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg,
             torch::Tensor sync) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqxp: m <= 128");
  TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqxp: shape");
  const int RT = N / 128;
  const int G = RT * (int)S;
  wqxp::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.K = K;
  TORCH_CHECK(S == 1 || S == 2 || S == 4 || S == 6, "wqxp: S = 1, 2, 4 or 6");
  if (S >= 4) {
    TORCH_CHECK(stg.numel() >= (int64_t)RT * 2 * 2 * (S / 2 - 1) * 8192 && stg.scalar_type() == torch::kFloat32, "wqxp: S >= 4 staging buffer (LL words; zeroed once: epoch 0 never matches)");
    TORCH_CHECK(sync.numel() >= (int64_t)G && sync.scalar_type() == torch::kInt32, "wqxp: S >= 4 tick buffer [G] (zeroed once)");
    p.stg = (float*)stg.data_ptr();
    p.tick = (unsigned*)sync.data_ptr();
    p.flg = nullptr;
    if (abl & (128 | 512)) {
      TORCH_CHECK(S == 4 && sync.numel() >= (int64_t)G + (int64_t)RT * 16, "wqxp: A2A / PL need S = 4 and sync [G + RT * 16]");
      p.flg = (unsigned*)sync.data_ptr() + G;
    }
  } else {
    p.stg = nullptr; p.tick = nullptr; p.flg = nullptr;
  }
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqxp: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqxp: kbs must span [0, KB]");
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 4 && (p.kb[r + 1] - p.kb[r]) % 2 == 0,
                                          "wqxp: each rank needs an even k-block count >= 4");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap, xmap2;
  p.nsub = (m + 31) / 32;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, 32};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqxp_get_encode()(&xmap2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqxp: x sub-box tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 128 ? ((m + 7) & ~7) : 128;   // x rows per tile: ceil8(m) (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqxp_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqxp: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 64};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqxp_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqxp: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQXPL(ws, xs, s, ab)                                                                                            \
  if (WS == ws && XS == xs && S == s && abl == ab) {                                                                  \
    using GG = wqxp::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), 32768>;                                                           \
    auto kf = wqxp::kern<ws, xs, s, ab>;                                                                               \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqxp::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (s) >= 2 ? 2 : 1;                       \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap, xmap2);                                               \
    TORCH_CHECK(e == cudaSuccess, "wqxp launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQXP_LIST(WQXPL)
  TORCH_CHECK(false, "wqxp: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}


// ---- occ (scratch/occ): cluster co-residency of a 1-CTA/SM footprint (dummy kernel), logged in prepare ----
__global__ void __launch_bounds__(384, 1) occ_dummy_k(int* p) { extern __shared__ int occ_sm[]; if (p) p[threadIdx.x] = occ_sm[threadIdx.x]; }
std::vector<int64_t> occ_info(int64_t threads, int64_t smem) {
  std::vector<int64_t> r;
  cudaFuncSetAttribute(occ_dummy_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(occ_dummy_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  for (int cs = 1; cs <= 16; cs++) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cs * 64); cfg.blockDim = dim3((unsigned)threads); cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    int n = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)occ_dummy_k, &cfg);
    r.push_back(e == cudaSuccess ? n : -(int)e);
    cudaGetLastError();
  }
  return r;
}


// ---- wqx64 (scratch/wqxp/add_wqx64.py, src/wqx64.cu) ----
#define WQX64_LIST(X) X(4, 4, 1, 134615040) X(4, 4, 2, 134615040) X(6, 3, 1, 134615040) X(6, 3, 2, 134615040)
// wqx64 (agent_m128b, Oct 28): m <= 128 GEMM on the 12-bit compressed BF16 weights (natural-k units: compress_nat +
// wg_units(units, 2), stream order per K rank: scratch/agent_m128/wqg_host.py wqg_stream), wgmma m64n128k16 with
// A = decoded weights in registers, B = x tile (TMA, 128B swizzle, all 128 tokens; rows past m are stale and only
// feed tokens >= m, which are never stored).
// CTA = 128 weight rows x all 128 tokens over one of S K ranges (S = 1, or S = 2 on a cluster pair). 2 consumer
// warpgroups (64 rows each, every k-block of the range: no K-phase sum) at 240 registers + 1 producer warpgroup (24).
// Per consumer warpgroup: two A buffers; while group j runs on A[j & 1], k-block j + 1 (raw unit already in
// registers) is decoded into A[(j + 1) & 1] BETWEEN the 4 wgmma issues of group j (the issue of wgmma i + 1 blocks
// until wgmma i starts, so the decode rides in that shadow), then k-block j + 2's raw unit is loaded (LDS).
// S = 2 epilogue: CTA c (cluster rank) owns tokens 64c .. 64c + 63; every consumer thread sends the 32 accumulators of
// the other token half to the same thread of the partner (st.async into a dedicated 32 KB receive buffer, mbarrier
// complete_tx), adds the partner's 32 FP32 values to its own, converts once to BF16 and the warpgroup TMA-stores its
// 64 rows x 64 tokens. No partial is ever summed in BF16.
// Loop (per consumer warpgroup, DP = 2): issue group j on A[j & 1], then wait<1> (group j - 1 retired), decode k-block
// j + 1 (raw unit loaded one k-block earlier) into A[(j + 1) & 1], patch its escapes, release its W slot and load k-block
// j + 2's raw unit. The x / W "full" barriers of k-blocks j + 1 / j + 2 are probed with a non-blocking test_wait right
// after the fence of group j (their smem round trip overlaps the wgmma issue); only a failed probe waits later.
// ABL (diagnostics, inexact unless only exact options are set): 1 no wgmma, 2 no x data, 4 fake decode input (no LDS),
// 8 no W data, 16 no K-split reduction (own half stored), 32 NOWAIT (no consumer barrier waits / arrives, producers
// load nothing), 64 no decode ALU (A = raw words), 256 no escape patch; exact options: 2048 no early test_wait probes,
// 4096 UB = 2 (two k-blocks per wgmma group: 8 wgmma per commit; needs an even k-block count per K rank),
// 8192 IL (decode of the next group interleaved between the wgmma issues), 65536 DS (direct BF16 stores),
// 131072 ST (stmatrix tile in an old W slot, S = 2), 262144 CH = 2 (2 k-blocks per ring slot), 524288 JT (escape
// patch by jump table). Diagnostics: 1048576 WATCH (W / x chunk arrival stamps, dbg rows of 160),
// exact options 2097152 EV (escape test by mask shift + warp vote), 4194304 EQ (2-deep record queue), 8388608 STAG
// (staggered W start), 16384 no full-barrier waits /
// probes in the loop (empty arrives kept), 32768 (with NOWAIT) early probes issued but ignored.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <type_traits>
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

namespace wqx64 {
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
DEV uint32_t mbar_test(uint32_t bar, uint32_t phase) {   // non-blocking probe: 1 if the phase with this parity completed
  uint32_t r;
  asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r;
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {   // acquire at cluster scope (data pushed by the partner CTA)
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV float4 lds128f(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v; }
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
DEV void bulk_s2c(uint32_t dst_cl, uint32_t src, uint32_t bytes, uint32_t bar_cl) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cl), "r"(src), "r"(bytes), "r"(bar_cl) : "memory");
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void st_async4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

constexpr int NCW = 4, WB = NCW * 1536, R = NCW * 16, XT = 128 * 128, HALF = 16384;   // R64: 64-row CTAs, 1 consumer warpgroup

struct Params {
  const uint8_t* w;              // stream order [KBmax][RT * S][WB] (wqg_stream(wg_units(units, 2), starts))
  const uint32_t* esc;           // plan_wqx: [RT * S * 8][44]
  long long* dbg;                // timelines [G][16] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
  int kb[16];                    // K rank boundaries: rank r takes k-blocks [kb[r], kb[r + 1])
  __nv_bfloat16* out;            // [m, N] (DS: direct stores)
  int nsub;                      // XM: 32-token x sub-boxes per tile (ceil(m / 32))
  const __nv_bfloat16* x;        // XPF: x [m, K] (token rows prefetched into L2 at kernel start)
  int K;
  float* stg;                    // S = 4: LL staging [RT][4 dest][2 src slot][2 h][128 t][16 x (FP32 data, epoch)]
  unsigned* tick;                // S = 4: per-CTA call counters [G] (epoch), monotonic, zeroed once
  unsigned* flg;                 // S = 4: per (CTA, warpgroup) release flags [G][2] (= epoch once its staging is written)
};

template <int WS, int XS, int CH = 1, bool NORECV = false, int RB = 2 * 16384>
struct Geo {   // CH = k-blocks per ring slot (x and W); NORECV: no receive buffer (no-reduction diagnostic with ST); RB: receive bytes
  static constexpr int XR = XS * XT * CH, WR = WS * WB * CH;
  static constexpr int RECS = NCW * 176;   // per consumer warp: 32 linked records, 8 first-index words, 2 mask words, 2 pad
  static constexpr int RECV = NORECV ? 0 : RB;                 // [2 warpgroups][parts][128 threads][16 B]; also the store tiles
  static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 16 + 1;     // x full/empty, W full/empty, records, receive [2][8], epoch
  static constexpr int OFF_EPW = OFF_BAR + NBAR * 8;
  static constexpr int SMEM = 1024 + OFF_EPW + 16;
  static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
  static_assert(SMEM <= 232448, "shared memory");
};

// 384 threads: launch 168 registers, producer warpgroup 24, consumers 240
constexpr int THREADS = 256, RCONS = 240;

template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap,
     const __grid_constant__ CUtensorMap xmap2) {
  // CH (ABL 262144): 2 consecutive k-blocks per x / W ring slot (one barrier wait / probe / arrive per 2 k-blocks, 24 KB
  // W bulk copies; W stream order wqg_stream(.., GW = 2)); WS / XS then count 2-k-block slots
  constexpr int CH = (ABL & 262144) ? 2 : 1;
  constexpr bool NORECV = (ABL & 16) && (ABL & 131072);
  using GG = Geo<WS, XS, CH, NORECV, 32768>;
  // WATCH (ABL 1048576, diagnostic): two idle producer-warpgroup threads stamp the arrival (globaltimer) of every W / x
  // chunk into dbg[b][16 + c] / dbg[b][80 + c] (dbg rows of 160 words; the host allocates them)
  constexpr bool WATCH = ABL & 1048576;
  constexpr bool XPF = ABL & 4096;        // exact option: x rows prefetched into L2 at kernel start
  constexpr bool STAG = ABL & 8388608;   // exact option: staggered W start (chunk 0 first, rest of the ring after it lands)
  // PR (ABL 1073741824, with ST): pipelined receive: one barrier per 2 KB part of the partner's data; each part is added,
  // and every 2 parts converted + stmatrix'ed, as soon as they land (overlaps the DSMEM transfer)
  constexpr bool PR = (ABL & 1073741824) && (ABL & 131072);
  // R0 (ABL 1024, S >= 4): pair 0 reads both token halves (the other pairs only write): with more k-blocks for ranks
  // 0, 1 (skewed K boundaries) the writers finish early and their LL data is waiting when the readers get there
  constexpr bool R0 = ABL & 1024;
  constexpr int DBGW = WATCH ? 160 : 16;
  static_assert(S == 1 || S == 2, "wqx64: S = 1 or 2 (64-row CTAs)");
  static_assert(S < 4 || ((ABL & 131072) && !(ABL & (16 | 1048576 | 536870912 | 1073741824 | 65536 | 16777216))),
                "S >= 4 needs ST and no no-reduction / WATCH / XM / PR / DS / DSW (the epoch helper uses warp 10)");
  constexpr bool NOW = ABL & 32;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recv = sb + GG::OFF_RECV, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  uint64_t* rbar = recbar + 1;    // [2][8]: per consumer warpgroup (the partner's half of its tile); PR: per 2 KB part
  uint64_t* epbar = rbar + 16;    // S = 4: the call epoch is in smem (epw)
  uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x, rt = b / S, ks = b % S;
  const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQX64_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
  if (tid == 0) {
    WQX64_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
  }
  // XM (ABL 536870912): every x tile is loaded as 32-token sub-boxes (xmap2) issued by 3 producer warps (9, 10, 11) on
  // one barrier (a single issuing thread caps a shared small L2 footprint at ~7 TB/s on H100)
  constexpr bool XM = ABL & 536870912;
  static_assert(!(XM && WATCH), "XM uses the watcher warps");
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const int xi = warp - (NCW + 1);   // XM issuer index (0..2) for warps 9..11
  const int NCH = KBc / CH;                       // ring slots (chunks) of this CTA
  const size_t wstride = (size_t)p.RT * S * WB * CH;
  const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * CH;
  uint64_t pol = 0;
  auto wload = [&](const int c) {   // chunk c = k-blocks c CH .. c CH + CH - 1
    const int slot = c % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB * CH);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB * CH, wsrc + (size_t)c * wstride, WB * CH, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int c) {
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    if constexpr (XM) {
      mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
      for (int sb = 0; sb < 4 * CH; sb++)
        if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
      return;
    }
    mbar_expect_tx(bar, p.xtb * CH);
#pragma unroll
    for (int u = 0; u < CH; u++) tma_2d(xring + (slot * CH + u) * XT, &xmap, (kb0 + c * CH + u) * 64, 0, bar);
  };
  auto xload_part = [&](const int c, const int who) {   // XM steady state: issuer who's share of chunk c
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (who == 0) mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
    for (int sb = who; sb < 4 * CH; sb += 3)
      if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if constexpr (XPF) {
      // XPF (ABL 4096): x token rows b, b + G, .. into L2 before the W burst (x's first DRAM misses otherwise queue
      // behind ~12 MB of initial W requests and the x ring lags W by ~1 us for the whole loop)
      for (int r = b; r < p.m; r += (int)gridDim.x)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x + (size_t)r * p.K), "r"((uint32_t)(p.K * 2)) : "memory");
    }
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 44), GG::RECS, s2u(recbar));
    if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < NCH; c++) wload(c);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), NCW / 4); }   // one arrival per consumer warpgroup
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (XM) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap2) : "memory");
    if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);
  }
  if (tid == 0) {
    // receive barriers: the partner's 16 KB per warpgroup arrive by st.async (complete_tx)
    for (int i = 0; i < 2; i++) {
      if constexpr (PR) {
        for (int k = 0; k < 8; k++) {
          mbar_init(s2u(&rbar[8 * i + k]), 1);
          mbar_expect_tx(s2u(&rbar[8 * i + k]), (S == 2 && !(ABL & 16)) ? HALF / 8 : 0);
        }
      } else {
        mbar_init(s2u(&rbar[8 * i]), 1);
        mbar_expect_tx(s2u(&rbar[8 * i]), (S >= 2 && !(ABL & 16)) ? HALF : 0);
      }
    }
    if (S >= 4) mbar_init(s2u(epbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (S >= 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (S >= 4 && warp == NCW + 2 && lane == 0) {
      // call epoch: this CTA's call count (all CTAs of a row tile run the same calls: equal epochs)
      const unsigned ep = atomicAdd(p.tick + b, 1u) + 1u;
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(s2u(epw)), "r"(ep) : "memory");
      asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epbar)) : "memory");
    }
    if (!NOW) {
      if (wprod) {
        if constexpr (STAG) {   // the rest of the initial W ring only after chunk 0 landed (first chunks arrive sooner)
          mbar_wait(s2u(&wfull[0]), 0);
          for (int c = 1; c < WS && c < NCH; c++) wload(c);
        }
        for (int c = WS; c < NCH; c++) {
          mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
          wload(c);
        }
      } else if (XM && lane == 0 && xi >= 0 && xi < 3 && !(ABL & 2)) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload_part(c, xi);
        }
      } else if (xprod) {
        for (int c = XS; c < NCH; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload(c);
        }
      } else if (WATCH && p.dbg && lane == 0 && (warp == NCW + 2 || warp == NCW + 3)) {
        const bool wx = warp == NCW + 2;   // warp 10: W chunks, warp 11: x chunks
        for (int c = 0; c < NCH && c < 64; c++) {
          const int n_ = wx ? WS : XS;
          mbar_wait(s2u(wx ? &wfull[c % n_] : &xfull[c % n_]), (uint32_t)((c / n_) & 1));
          long long t_;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
          p.dbg[b * DBGW + (wx ? 16 : 80) + c] = t_;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  // Ring state is kept incrementally (slot, phase per CH-k-block chunk) instead of j % XS arithmetic on the chain.
  static_assert(!(ABL & 8192), "IL was dropped (slower on H100 / H200); bit 4096 is now XPF");
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 176;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;   // em: warp-uniform mask of local k-blocks with escapes
  uint32_t nxrec = 0xFFFFFFFFu;                        // EQ: the lane's record after myrec (loaded one event ahead)
  uint32_t A0[16], A1[16];
  uint4 wr[3];
  // LF (ABL 134217728): raw units double-buffered (wq2[k-block parity]), the LDS of k-block j + 2 issued right after the
  // fence of step j (wgmma.fence waits for in-flight register loads: an LDS at the end of a step stalls the next fence)
  constexpr bool LF = ABL & 134217728;
  // RQ (ABL 268435456): the lane's next escape records in registers q0..q3 (no LDS at an escape event; refill only for
  // lanes with more than 4 records)
  constexpr bool RQ = (ABL & 268435456) && false;   // (RQ retired: bit 268435456 is now FCS, the final cluster sync)
  uint4 wq2[LF ? 2 : 1][3];
  uint32_t q0 = 0xFFFFFFFFu, q1 = 0xFFFFFFFFu, q2 = 0xFFFFFFFFu, q3 = 0xFFFFFFFFu;
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + warp * 1536 + lane * 16;
  struct Ring { uint32_t s, ph; };
  auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
  auto lds_unit = [&](const uint32_t slot, const int sub, const int j) {   // k-block j = sub-th of the chunk in slot
    if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int sub, const int j) {
    if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
    else { const uint32_t ua = wlane + (slot * CH + sub) * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  // decode the raw unit w (default: wr) into Ab (4 slices of 16 k)
  auto decw = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) {
      const uint32_t lg = s_ == 0 ? w[0].x : s_ == 1 ? w[0].y : s_ == 2 ? w[0].z : w[0].w;
      const uint32_t lg8 = s_ == 0 ? w[1].x : s_ == 1 ? w[1].y : s_ == 2 ? w[1].z : w[1].w;
      const uint32_t cw = s_ == 0 ? w[2].x : s_ == 1 ? w[2].y : s_ == 2 ? w[2].z : w[2].w;
      if constexpr (ABL & 64) {
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 0]) : "r"(lg));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 1]) : "r"(lg8));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 2]) : "r"(cw));
        asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 3]) : "r"(lg ^ cw));
      } else {
        HG2(cw, b4, hg, hg8)
        Ab[4 * s_ + 0] = prmt(lg, hg, 0x5140);
        Ab[4 * s_ + 1] = prmt(lg8, hg8, 0x5140);
        Ab[4 * s_ + 2] = prmt(lg, hg, 0x7362);
        Ab[4 * s_ + 3] = prmt(lg8, hg8, 0x7362);
      }
    }
  };
  auto dec = [&](uint32_t (&Ab)[16]) { decw(Ab, wr); };
  // patch this lane's escapes of k-block j into Ab. Records (scratch/agent_m128b/wqx_host.py plan_wqx):
  // n | same << 8 | elem << 13 | hb << 18 | next << 26 (same = the lane's next record has the same n: only then is the
  // next record's LDS waited on here)
  // EV (ABL 2097152): the warp-uniform mask is consumed by a per-k-block shift and a warp vote (uniform branch: no
  // convergence barrier on the common path); the per-lane record test only runs inside
  constexpr bool EV = ABL & 2097152;
  constexpr bool EQ = ABL & 4194304;   // EQ: 2-deep per-lane record queue (no LDS stall per escape event)
  // EC (ABL 33554432): converged patch: a warp-vote-driven uniform loop in which every lane runs the predicated select
  // (no divergent branch / reconvergence per escape event)
  constexpr bool EC = ABL & 33554432;
  auto patch = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (RQ && !(ABL & 256)) {
      const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
      if ((em & 1u) && (q0 & 0xFFu) == (uint32_t)j) {
        uint32_t more;
        do {
          const int e = (q0 >> 13) & 31;
          const uint32_t hb = (q0 >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int r = 0; r < 16; r++)
            if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          more = (q0 >> 8) & 1u;
          q0 = q1; q1 = q2; q2 = q3;
          const uint32_t nx = q2 >> 26;   // refill: the record after the new q2 (lanes with > 4 records only)
          q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
      return;
    }
    if constexpr (EC && !(ABL & 256)) {
      if (!__any_sync(0xffffffffu, (myrec & 0xFFu) == (uint32_t)j)) return;
      bool hit = (myrec & 0xFFu) == (uint32_t)j;
      while (true) {
        const uint32_t e = (myrec >> 13) & 31u;
        const uint32_t sel = hit ? (e >> 1) : 99u;          // 99: no register selected
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1u) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1u) ? (hb << 24) : (hb << 8);
        // predicated lop3 per register (inline asm: no runtime-indexed access for NVVM to turn into local memory)
#define WQX64_PU(r) asm("{ .reg .pred q; setp.eq.u32 q, %1, " #r "; @q lop3.b32 %0, %0, %2, %3, 0xEA; }" : "+r"(Ab[r]) : "r"(sel), "r"(msk), "r"(val));
        WQX64_PU(0) WQX64_PU(1) WQX64_PU(2) WQX64_PU(3) WQX64_PU(4) WQX64_PU(5) WQX64_PU(6) WQX64_PU(7)
        WQX64_PU(8) WQX64_PU(9) WQX64_PU(10) WQX64_PU(11) WQX64_PU(12) WQX64_PU(13) WQX64_PU(14) WQX64_PU(15)
#undef WQX64_PU
        const bool more = hit && ((myrec >> 8) & 1u);
        if (hit) {
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        }
        if (!__any_sync(0xffffffffu, more)) break;
        hit = more;
      }
      return;
    }
    if constexpr (!(ABL & 256)) {
      bool hit;
      if constexpr (EV) {
        hit = __any_sync(0xffffffffu, em0 & 1u);
        em0 = (em0 >> 1) | (em1 << 31); em1 >>= 1;
        if (!hit) return;
        hit = (myrec & 0xFFu) == (uint32_t)j;
      } else {
        const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
        hit = (em & 1u) && (myrec & 0xFFu) == (uint32_t)j;
      }
      if (hit) {
        uint32_t more;
        do {
          const int e = (myrec >> 13) & 31;
          const uint32_t hb = (myrec >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
          if constexpr (ABL & 524288) {   // JT: brx.idx jump table on the register index (one LOP3 per case)
            const uint32_t ri = (uint32_t)(e >> 1);
            asm volatile("{\n"
                "T%=: .branchtargets L0%=, L1%=, L2%=, L3%=, L4%=, L5%=, L6%=, L7%=, L8%=, L9%=, L10%=, L11%=, L12%=, L13%=, L14%=, L15%=;\n"
                "brx.idx %16, T%=;\n"
                "L0%=: lop3.b32 %0, %0, %17, %18, 0xEA; bra.uni E%=;\n"
                "L1%=: lop3.b32 %1, %1, %17, %18, 0xEA; bra.uni E%=;\n"
                "L2%=: lop3.b32 %2, %2, %17, %18, 0xEA; bra.uni E%=;\n"
                "L3%=: lop3.b32 %3, %3, %17, %18, 0xEA; bra.uni E%=;\n"
                "L4%=: lop3.b32 %4, %4, %17, %18, 0xEA; bra.uni E%=;\n"
                "L5%=: lop3.b32 %5, %5, %17, %18, 0xEA; bra.uni E%=;\n"
                "L6%=: lop3.b32 %6, %6, %17, %18, 0xEA; bra.uni E%=;\n"
                "L7%=: lop3.b32 %7, %7, %17, %18, 0xEA; bra.uni E%=;\n"
                "L8%=: lop3.b32 %8, %8, %17, %18, 0xEA; bra.uni E%=;\n"
                "L9%=: lop3.b32 %9, %9, %17, %18, 0xEA; bra.uni E%=;\n"
                "L10%=: lop3.b32 %10, %10, %17, %18, 0xEA; bra.uni E%=;\n"
                "L11%=: lop3.b32 %11, %11, %17, %18, 0xEA; bra.uni E%=;\n"
                "L12%=: lop3.b32 %12, %12, %17, %18, 0xEA; bra.uni E%=;\n"
                "L13%=: lop3.b32 %13, %13, %17, %18, 0xEA; bra.uni E%=;\n"
                "L14%=: lop3.b32 %14, %14, %17, %18, 0xEA; bra.uni E%=;\n"
                "L15%=: lop3.b32 %15, %15, %17, %18, 0xEA;\n"
                "E%=:\n}\n"
                : "+r"(Ab[0]), "+r"(Ab[1]), "+r"(Ab[2]), "+r"(Ab[3]), "+r"(Ab[4]), "+r"(Ab[5]), "+r"(Ab[6]), "+r"(Ab[7]),
                  "+r"(Ab[8]), "+r"(Ab[9]), "+r"(Ab[10]), "+r"(Ab[11]), "+r"(Ab[12]), "+r"(Ab[13]), "+r"(Ab[14]), "+r"(Ab[15])
                : "r"(ri), "r"(msk), "r"(val));
          } else {
#pragma unroll
            for (int r = 0; r < 16; r++)
              if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          }
          more = (myrec >> 8) & 1u;
          if constexpr (EQ) {
            // 2-deep queue: nxrec was loaded at the previous event (available); the load issued here is consumed only at
            // the lane's next event (no stall on the LDS here, unless two escapes share this k-block: "more")
            myrec = nxrec;
            const uint32_t nx = myrec >> 26;
            nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          } else {
            const uint32_t nx = myrec >> 26;
            myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
          }
        } while (more);
      }
    }
  };
  constexpr bool NF = ABL & 16384;                            // diagnostic: no full waits / probes (arrives kept)
  constexpr bool EP = (!(ABL & 2048) && !NOW && !NF) || ((ABL & 32768) && NOW);
  Ring xc = {0, 0};          // x chunk of the current k-block
  Ring xr = {0, 0};          // next x chunk to release
  Ring wrl = {0, 0};         // next W chunk to release
  Ring wl = {0, 0};          // W chunk of the next k-block to load (LDS)
  uint32_t xok = 0, wok = 0; // early probes: x of the next chunk, W of the chunk loaded at the end of this step
  // one k-block j (sub-index par = j % CH of its chunk, a literal at both call sites): group j on Ac, then decode k-block
  // j + 1 (raw unit in wr) into An, patch it, release its W chunk if complete, load k-block j + 2's raw unit
  auto step = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc;
        adv(x, XS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[wl.s]), wl.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {                                                 // k-block j - 1 closed its x chunk
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    dec(An);
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {                                                        // k-block j + 1 closed its W chunk
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
      if (j + 2 < KBc) {
        if (cfirst && !NOW && !NF && !(EP && wok)) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
        lds_unit(wl.s, par, j + 2);
        if (clast) adv(wl, WS);
      }
    }
  };
  // LF step: k-block j (sp = j & 1, a literal at both call sites)
  // late (literal): the W full wait for k-block j + 2 sits after the commit (used for the two peeled first steps, so the
  // first group only needs W chunk 0); otherwise before the fence (no branch between the commit and the LDS: ptxas then
  // hoists the LDS in between the wgmma issues)
  auto stepLF = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par, const int sp, const bool late) {
    const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
    if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    const uint32_t wok_now = wok;   // probe result for the chunk of k-block j + 2 (taken at the previous cfirst step)
    if (!late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    wg_fence();
    if constexpr (EP) {
      if (cfirst) {
        Ring x = xc, w = wl;
        adv(x, XS); adv(w, WS);
        xok = mbar_test(s2u(&xfull[x.s]), x.ph);
        wok = mbar_test(s2u(&wfull[w.s]), w.ph);
        if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
      }
    }
    {
      const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
      if constexpr (!(ABL & 1)) {
        wgmma128(acc, Ac + 0, d0 + 0);
        wgmma128(acc, Ac + 4, d0 + 2);
        wgmma128(acc, Ac + 8, d0 + 4);
        wgmma128(acc, Ac + 12, d0 + 6);
      } else {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      }
    }
    wg_commit();
    // raw unit of k-block j + 2, right after the issue (ptxas sinks wgmma.fence to the first wgmma, so an LDS placed
    // between them is waited on; here it has the whole decode / patch / barrier window to land before the next fence).
    // Its W full wait sits here too (not before the fence: the first group must not wait for chunk 1). Unconditional
    // LDS: past the last k-block it re-reads a valid slot (unused).
    if (late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[sp], wl.s, par, j + 2);
    if (clast) adv(wl, WS);
    wg_wait<1>();                                                          // group j - 1 retired (An free)
    if (clast) adv(xc, XS);
    if (cfirst && j > 0) {
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv(xr, XS);
    }
    decw(An, wq2[1 - sp]);                                                 // k-block j + 1 (loaded at step j - 1)
    if (j + 1 < KBc) {
      patch(j + 1, An);
      if (cfirst) {
        if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
        adv(wrl, WS);
      }
    }
  };
  if (LF && KBc > 0) {
    // LF prologue: k-block 0 decoded into A0 (raw via wq2[0]), k-block 1's raw unit in wq2[1]
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[0], wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    if constexpr (RQ) {
      q0 = myrec;
      uint32_t nx = q0 >> 26; q1 = (q0 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      nx = q1 >> 26; q2 = (q1 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      nx = q2 >> 26; q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
    }
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; q0 = q1 = q2 = q3 = 0xFFFFFFFFu; em0 = 0; em1 = 0; }
    decw(A0, wq2[0]);
    patch(0, A0);
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_into(wq2[1], wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  } else if (KBc > 0) {
    // prologue: k-block 0 decoded into A0, k-block 1's raw unit loaded
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_unit(wl.s, 0, 0);
    if constexpr (CH == 1) adv(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    if constexpr (EQ) { const uint32_t nx = myrec >> 26; nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu; }
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; nxrec = 0xFFFFFFFFu; em0 = 0; em1 = 0; }   // diagnostic: records ignored
    dec(A0);
    patch(0, A0);   // (EV: consumes mask bit 0; patch(j) is then called for j = 1, 2, .. in order)
    if constexpr (CH == 1) {
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv(wrl, WS);
    }
    if (KBc > 1) {
      if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_unit(wl.s, 1 % CH, 1);
      adv(wl, WS);
    }
  }
  if (tid == 0) WQX64_TS(1)
  long long lc0 = 0;   // loop cycles of thread 0 (dbg[b][15] in TL mode): precise per-CTA loop length
  if (tid == 0 && p.dbg) asm volatile("mov.u64 %0, %%clock64;" : "=l"(lc0) :: "memory");
  // two k-blocks per iteration, unconditionally (KBc even, checked on the host): a conditional second step made NVVM
  // carry the accumulators across the back-edge as integer registers, which ptxas answers by serializing every wgmma
  if constexpr (LF) {
    stepLF(0, A0, A1, 0, 0, true);
    stepLF(1, A1, A0, 1 % CH, 1, true);
  }
#pragma unroll 1
  for (int j0 = LF ? 2 : 0; j0 < KBc; j0 += 2) {
    if constexpr (LF) {
      stepLF(j0, A0, A1, 0, 0, false);
      stepLF(j0 + 1, A1, A0, 1 % CH, 1, false);
    } else {
      step(j0, A0, A1, 0);
      step(j0 + 1, A1, A0, 1 % CH);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQX64_TS(2)
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 15] = c_ - lc0; }
  if (tid == 128) WQX64_TS(7)
  // ---------------- epilogue ----------------
#ifdef WQX64_ECLK
  // epilogue stage clocks of thread 0 (dbg[8..14] as cycle deltas): 8 cluster wait, 9 sends, 10 receive wait, 11 adds,
  // 12 bar + BF16 tile, 13 TMA store issue + read wait, 14 total
  long long ec0, ecl;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(ec0) :: "memory");
  ecl = ec0;
#define ECK64(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK64(k)
#endif
  const uint32_t myrecv = recv + (uint32_t)(h * (GG::RECV / 2));   // this warpgroup's receive area (16 KB, S = 4: 8 KB)
  // DS (ABL 65536): BF16 row pairs straight from registers to global (no tile, no barrier, no TMA read wait)
  constexpr bool DS = ABL & 65536;
  // ST (ABL 131072): stmatrix.x4.trans writes the BF16 tile (4 instructions per thread) into the W slot of k-block
  // KBc - WS + h (its last use is long consumed: wait for its empty phase), so the receive slots need no barrier
  constexpr bool STM = ABL & 131072;
  constexpr bool DSW = STM && (ABL & 16777216);   // ST tile + per-warp 16 B global stores instead of the TMA store
  static_assert(!STM || WS >= 2, "ST needs 2 W slots");
  auto stm_tile = [&]() -> uint32_t {
    // W chunk whose (long consumed) slot holds this warpgroup's tile: CH = 1 one 12 KB slot per warpgroup, CH = 2 one
    // 24 KB slot for both (8 KB each)
    const int jt = NCH - WS + (CH == 1 ? h : 0);
    const uint32_t tslot = (uint32_t)(jt % WS);
    if (!NOW) mbar_wait(s2u(&wempty[tslot]), (uint32_t)((jt / WS) & 1));
    return wring + tslot * WB * CH + (CH == 1 ? 0u : (uint32_t)(h * 8192));
  };
  auto stm_pair = [&](const float* v, const uint32_t tile, const int k) {   // n8 blocks 2k, 2k + 1 of the owned half
    const int q = lane >> 3, r_ = lane & 7;
    const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
    // lane l addresses stored row r_ (token 8 (2k + (q >> 1)) + r_) of matrix q (rows 16 w4 + 8 (q & 1) ..)
    const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
    const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
                    "r"(*(const uint32_t*)&m3) : "memory");
  };
  auto stm_finish = [&](const int hf, const uint32_t tile) {
    if constexpr (DSW) {
      // each warp reads back its own two 16 B chunks (rows 16 w4 .. 16 w4 + 15) of every token row and stores them with
      // 16 B global stores (a warp instruction covers 16 tokens x 32 contiguous bytes): no CTA barrier, no TMA wait
      __syncwarp();
      ECK64(12)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int tok = 16 * i + (lane >> 1), chunk = 2 * w4 + (lane & 1);
        const uint4 v = lds128(tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)));
        const int gt = 64 * hf + tok;
        if (gt < p.m) {
          uint4* o = (uint4*)(p.out + (size_t)gt * p.N + rt * R + 64 * h + chunk * 8);
          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    } else {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECK64(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * R + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  };
  auto store_stm = [&](const int hf) {
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 4; k++) stm_pair(acc + 32 * hf + 8 * k, tile, k);
    stm_finish(hf, tile);
  };
  auto store_half = [&](const int hf, const uint32_t tile) {
    // BF16 (one rounding of the FP32 sum). Lanes g, g ^ 1 swap one value so that each holds a row pair (2 rp, 2 rp + 1)
    // of one token: tile mode writes a [64 tokens][64 rows] 128B-swizzled tile + one TMA store, DS mode 4-byte stores
    const int g = lane >> 2, cc = lane & 3;
    const bool odd = g & 1;
    const int rp = 8 * w4 + (g >> 1);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float* v = acc + 32 * hf + 4 * i;
      const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
      if constexpr (DS) {
        const int tok = 64 * hf + tk;
        if (tok < p.m) {
          uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * R + 64 * h) + rp;
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
          asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
        }
      } else {
        const uint32_t row = tile + (uint32_t)(tk * 128);
        const uint32_t a0 = row + (uint32_t)((((rp >> 2) ^ (tk & 7)) << 4) + ((rp & 3) << 2));
        const uint32_t a1 = row + (uint32_t)(((((rp + 4) >> 2) ^ (tk & 7)) << 4) + (((rp + 4) & 3) << 2));
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a0), "r"(*(const uint32_t*)&lo) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1), "r"(*(const uint32_t*)&hi) : "memory");
      }
    }
    if constexpr (!DS) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
      ECK64(12)
      if (t == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(rt * R + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    } else {
      ECK64(12)
    }
  };
  // PR receive: parts k = 0..7 (n8 block k of the owned half) are added as they land; blocks 2m, 2m + 1 are converted
  // and stmatrix'ed right after part 2m + 1 (HF: the owned half, a compile-time constant in both branches)
  auto recv_pipe = [&](auto hfc) {
    constexpr int HF = decltype(hfc)::value;
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 8; k++) {
      mbar_wait_cl(s2u(&rbar[8 * h + k]), 0);
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      acc[32 * HF + 4 * k] += r.x; acc[32 * HF + 4 * k + 1] += r.y; acc[32 * HF + 4 * k + 2] += r.z; acc[32 * HF + 4 * k + 3] += r.w;
      if (k & 1) stm_pair(acc + 32 * HF + 8 * (k >> 1), tile, k >> 1);
    }
    ECK64(11)
    stm_finish(HF, tile);
  };
  // S = 2P >= 4 (PX: P cluster pairs per row tile, ks = 2 p + c): the pair reduces in DSMEM as for S = 2 (CTA c keeps
  // token half c), then half c is summed across the pairs one way: pair rp = c % P reads, the other pairs write their
  // FP32 pair sums as LL words (4 B data + 4 B call epoch per 8 B word, 16 B stores) into staging
  // [RT][2 c][2 h][P - 1 writer slots][16 pieces][128 t][4 words]. Writers never wait (only on their own pair's
  // DSMEM data) and fewer than half of the CTAs read, so the readers' spins cannot deadlock even without co-residency.
  // The reader adds the pair sums in pair order (deterministic) and rounds once to BF16.
  auto epiP = [&](auto cc) {
    constexpr int C = decltype(cc)::value, P = S / 2, RP = R0 ? 0 : C % P;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
    ECK64(8)
    {
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), (uint32_t)(C ^ 1)), bar = mapa(s2u(&rbar[8 * h]), (uint32_t)(C ^ 1));
#pragma unroll
      for (int k = 0; k < 8; k++)
        st_async4(dst + k * 2048, acc[32 * (1 - C) + 4 * k], acc[32 * (1 - C) + 4 * k + 1], acc[32 * (1 - C) + 4 * k + 2],
                  acc[32 * (1 - C) + 4 * k + 3], bar);
    }
    ECK64(9)
    if (tid == 0) WQX64_TS(3)
    mbar_wait(s2u(epbar), 0);
    const unsigned ep = lds32(s2u(epw));
    mbar_wait_cl(s2u(&rbar[8 * h]), 0);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
      acc[32 * C + 4 * k] += r.x; acc[32 * C + 4 * k + 1] += r.y; acc[32 * C + 4 * k + 2] += r.z; acc[32 * C + 4 * k + 3] += r.w;
    }
    ECK64(10)
    if (tid == 0) WQX64_TS(4)
    uint32_t* sg = (uint32_t*)p.stg + (size_t)((rt * 2 + C) * 2 + h) * (P - 1) * 8192;
    const int pme = ks >> 1;
    if (pme != RP) {   // writer: piece k = floats 2k, 2k + 1 of the owned half (a warp's store = 512 B contiguous)
      uint32_t* d = sg + (size_t)(pme - (pme > RP ? 1 : 0)) * 8192 + t * 4;
#pragma unroll
      for (int k = 0; k < 16; k++)
        asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(d + 512 * k), "r"(__float_as_uint(acc[32 * C + 2 * k])),
                     "r"(ep), "r"(__float_as_uint(acc[32 * C + 2 * k + 1])), "r"(ep) : "memory");
      ECK64(11)
      return;
    }
    if (t == 0) {
      // one poller per warpgroup: the last piece written by every writer's thread 127 carries this call's epoch
#pragma unroll
      for (int q = 0; q < P - 1; q++) {
        const uint32_t* a = sg + (size_t)q * 8192 + (15 * 128 + 127) * 4;
        asm volatile("{ .reg .pred P, Q; .reg .u32 n, e0, e1, a, b; mov.u32 n, 0;\n"
                     "R_%=: ld.volatile.global.v4.u32 {a, e0, b, e1}, [%0];\n"
                     "setp.ne.u32 P, e0, %1; setp.ne.or.u32 P, e1, %1, P;\n"
                     "@!P bra D_%=;\n"
                     "nanosleep.u32 100;\n"
                     "add.u32 n, n, 1; setp.gt.u32 Q, n, 33554432; @Q trap; bra R_%=;\n"
                     "D_%=: }" :: "l"(a), "r"(ep) : "memory");
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    // every piece of every writer in flight at once (one L2 round trip), then the epochs are verified; a stale piece
    // (rare: thread 0 saw the last pieces) is re-loaded until it carries this call's epoch
    uint4 r_[P > 1 ? P - 1 : 1][16];
#pragma unroll
    for (int q = 0; q < P - 1; q++)
#pragma unroll
      for (int k = 0; k < 16; k++)
        asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r_[q][k].x), "=r"(r_[q][k].y), "=r"(r_[q][k].z), "=r"(r_[q][k].w)
                     : "l"(sg + (size_t)q * 8192 + t * 4 + 512 * k) : "memory");
#pragma unroll
    for (int q = 0; q < P - 1; q++)
#pragma unroll
      for (int k = 0; k < 16; k++) {
        if (r_[q][k].y != ep || r_[q][k].w != ep) {
          uint32_t a0, e0, a1, e1;
          asm volatile("{ .reg .pred P, Q; .reg .u32 n; mov.u32 n, 0;\n"
                       "R_%=: ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                       "setp.ne.u32 P, %1, %5; setp.ne.or.u32 P, %3, %5, P;\n"
                       "@!P bra D_%=;\n"
                       "nanosleep.u32 32;\n"
                       "add.u32 n, n, 1; setp.gt.u32 Q, n, 33554432; @Q trap; bra R_%=;\n"
                       "D_%=: }"
                       : "=r"(a0), "=r"(e0), "=r"(a1), "=r"(e1) : "l"(sg + (size_t)q * 8192 + t * 4 + 512 * k), "r"(ep) : "memory");
          r_[q][k].x = a0; r_[q][k].z = a1;
        }
      }
#pragma unroll
    for (int k = 0; k < 16; k++) {
      // pair order 0 .. P - 1 (writer slot q = p - (p > RP))
      float s0 = RP == 0 ? acc[32 * C + 2 * k] : __uint_as_float(r_[0][k].x);
      float s1 = RP == 0 ? acc[32 * C + 2 * k + 1] : __uint_as_float(r_[0][k].z);
#pragma unroll
      for (int pp = 1; pp < P; pp++) {
        if (pp == RP) { s0 += acc[32 * C + 2 * k]; s1 += acc[32 * C + 2 * k + 1]; }
        else { const int q = pp - (pp > RP ? 1 : 0); s0 += __uint_as_float(r_[q][k].x); s1 += __uint_as_float(r_[q][k].z); }
      }
      acc[32 * C + 2 * k] = s0; acc[32 * C + 2 * k + 1] = s1;
    }
    ECK64(11)
    const uint32_t tile = stm_tile();
#pragma unroll
    for (int k = 0; k < 4; k++) stm_pair(acc + 32 * C + 8 * k, tile, k);
    stm_finish(C, tile);
  };
  if constexpr (S >= 4) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if (c == 0) epiP(std::integral_constant<int, 0>{}); else epiP(std::integral_constant<int, 1>{});
  } else if constexpr (S == 2) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's receive barriers are initialized
      ECK64(8)
      const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[8 * h]), c ^ 1u);
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[32 + 4 * k], acc[33 + 4 * k], acc[34 + 4 * k], acc[35 + 4 * k], PR ? bar + 8 * k : bar);
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], PR ? bar + 8 * k : bar);
      }
      ECK64(9)
      if (tid == 0) WQX64_TS(3)
      if constexpr (PR) {
        if (c == 0) recv_pipe(std::integral_constant<int, 0>{}); else recv_pipe(std::integral_constant<int, 1>{});
        goto epi_done;
      }
      mbar_wait_cl(s2u(&rbar[8 * h]), 0);
      ECK64(10)
      if (tid == 0) WQX64_TS(4)
      if (c == 0) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
          acc[32 + 4 * k] += r.x; acc[33 + 4 * k] += r.y; acc[34 + 4 * k] += r.z; acc[35 + 4 * k] += r.w;
        }
      }
      ECK64(11)
      if constexpr (!DS && !STM) asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");   // every thread read its slots
    }
    if constexpr (STM) { if (c == 0) store_stm(0); else store_stm(1); }
    else { if (c == 0) store_half(0, myrecv); else store_half(1, myrecv); }
  epi_done:;
  } else {
    store_half(0, myrecv);
    store_half(1, myrecv + 8192);
  }
  if (!DS && !DSW && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out
  // FCS: a CTA must not exit while its outgoing DSMEM stores (st.async to the partner) may still be in flight: final
  // cluster barrier among the consumer threads (the producer warps have exited). Always for S = 4 (the early st.async
  // is followed by unrelated global waits: a launch hung with the sender gone); option 268435456 for S = 2.
  if constexpr (S >= 4 || (S == 2 && (ABL & 268435456))) {
    if constexpr (!(ABL & 16)) {
      asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
  ECK64(13)
#ifdef WQX64_ECLK
  if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 14] = c_ - ec0; }
#endif
  if (tid == 0) WQX64_TS(6)
}
}  // namespace wqx64

#ifndef WQX64_LIST   // (WS, XS, S, ABL)
#define WQX64_LIST(X) X(7, 6, 2, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqx64_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqg_stream(wg_units(units, 2), starts) uint8; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wqg(.., KQ = 1)
void wqx64_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg,
             torch::Tensor sync) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqx64: m <= 128");
  TORCH_CHECK(N % wqx64::R == 0 && K == KB * 64, "wqx64: shape");
  const int RT = N / wqx64::R;
  const int G = RT * (int)S;
  wqx64::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.K = K;
  TORCH_CHECK(S == 1 || S == 2 || S == 4 || S == 6, "wqx64: S = 1, 2, 4 or 6");
  if (S >= 4) {
    TORCH_CHECK(stg.numel() >= (int64_t)RT * 2 * 2 * (S / 2 - 1) * 8192 && stg.scalar_type() == torch::kFloat32, "wqx64: S >= 4 staging buffer (LL words; zeroed once: epoch 0 never matches)");
    TORCH_CHECK(sync.numel() >= (int64_t)G && sync.scalar_type() == torch::kInt32, "wqx64: S >= 4 tick buffer [G] (zeroed once)");
    p.stg = (float*)stg.data_ptr();
    p.tick = (unsigned*)sync.data_ptr();
    p.flg = nullptr;
  } else {
    p.stg = nullptr; p.tick = nullptr; p.flg = nullptr;
  }
  TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqx64: kbs");
  for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
  for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
  TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqx64: kbs must span [0, KB]");
  for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 4 && (p.kb[r + 1] - p.kb[r]) % 2 == 0,
                                          "wqx64: each rank needs an even k-block count >= 4");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap, xmap2;
  p.nsub = (m + 31) / 32;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, 32};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx64_get_encode()(&xmap2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx64: x sub-box tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 128 ? ((m + 7) & ~7) : 128;   // x rows per tile: ceil8(m) (stale rows feed only unstored tokens)
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx64_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx64: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 64};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wqx64_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wqx64: out tensor map failed ", (int)r);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQX64L(ws, xs, s, ab)                                                                                            \
  if (WS == ws && XS == xs && S == s && abl == ab) {                                                                  \
    using GG = wqx64::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), 32768>;                                                           \
    auto kf = wqx64::kern<ws, xs, s, ab>;                                                                               \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqx64::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
    cfg.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (s) >= 2 ? 2 : 1;                       \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap, xmap2);                                               \
    TORCH_CHECK(e == cudaSuccess, "wqx64 launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQX64_LIST(WQX64L)
  TORCH_CHECK(false, "wqx64: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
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
void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);
void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);
void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t WR);
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);
void rq_f32_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t RPC);
void rq_z1_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t HZC, int64_t base_hi, int64_t base_lo);
void rq_zc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rq_zs_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t MH, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rtx_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t NT, int64_t ES, int64_t KBC, int64_t STG, int64_t PROMO, int64_t ABL);
void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg, torch::Tensor sync);
void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);
void rtzy_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);
void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);
void rrc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base_hi, int64_t base_lo, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,
             int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);
void rr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t baseb, int64_t MT, int64_t CS, int64_t WK);
void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);
void mq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t MT, int64_t NRG, int64_t P, int64_t Q, int64_t NS, int64_t ILV, int64_t abl, int64_t S, torch::Tensor dbg, torch::Tensor esc, torch::Tensor nesc);
void wqxp_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg, torch::Tensor sync);
std::vector<int64_t> occ_info(int64_t threads, int64_t smem);
void wqx64_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg, torch::Tensor sync);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ext = load_inline("muse_proj_v137bqx", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "dg_run", "rtw_run", "lts_run", "rd_run", "rr_run", "rrb_run", "rrt_run", "wq_run", "wq_maxclusters", "ol_run", "rrc_run", "r8_run", "rtc2_run", "rx_run", "og_run", "rtws_run", "rrz_run", "rq_f32_run", "rq_z1_run", "rq_zc_run", "rq_zs_run", "rtx_run", "wqx_run", "rtz_run", "rtzy_run", "mq_run", "wqxp_run", "occ_info", "wqx64_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_NO_LEGACY", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_KUC", "-DRD_SMALLM", "-DRD_ESR=16", "-DRRC_POST", "-DWQX_FCS_RELAXED"],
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
    return dict(units=d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=lb[rows, cols].long(), S8=S8, KH=KH)


def plan_r8_ve(S8, KH, NW, rows, cols, hb, lb, ESR=16):
    """r8 VE records [S8 * NW, ESR] int32: row % 8 | k << 4 | hb << 14 | low << 22, k within the warp's k range."""
    KU = KH // NW
    rows, cols, hb, lb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long(), lb.cpu().long()
    strip = rows // 8
    warp = (cols // 128) // KU
    kloc = cols - warp * KU * 128
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "r8 VE: warp k range above 1024"
    rec = (rows % 8) | (kloc << 4) | (hb << 14) | (lb << 22)
    gid = strip * NW + warp
    order = torch.argsort(gid, stable=True)
    rec, gid = rec[order], gid[order]
    G = S8 * NW
    counts = torch.bincount(gid, minlength=G)
    assert int(counts.max()) <= ESR, f"r8 VE: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G, ESR), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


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


def compress_bf16_al(w: torch.Tensor):
    """ALN: compress_bf16 of W 2^k, k even so that the 8-value exponent window starts at a multiple of 8 (exact)."""
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    cnt = torch.bincount(((u >> 8) & 0x7F).flatten(), minlength=128).cpu()
    base = int(torch.stack([cnt[b:b + 8].sum() for b in range(121)]).argmax())
    k = 2 * ((8 - base % 8) % 8)
    ws = (w.float() * (2.0 ** k)).to(torch.bfloat16)
    assert torch.equal(ws.float() * (2.0 ** -k), w.float()), "ALN: scaling not exact"
    c = compress_bf16(ws)
    assert c["base"] % 8 == 0, ("ALN: window not aligned", base, k, c["base"])
    c["k"] = k
    return c


def bq_pieces(KB=128):
    """BQ: CTA c (< 132) -> (extra strip 132 + c % 12, first k-block, length) of its piece (11 pieces per strip)."""
    return [(132 + c % 12, ((c // 12) * KB) // 11, (((c // 12) + 1) * KB) // 11 - ((c // 12) * KB) // 11) for c in range(132)]


def bq_build(comp, rows, cols, hb, lb, WK, KB, plan_main):
    """BQ units ([KU][132 WK] main, then [132 WK] extra) and plan (main records, 32 extra records per CTA, FP32
    scratch [12][16][8], counters [12])."""
    KU = KB // WK
    u = comp["units"]
    main = u[:132].view(132, 1, 1, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, 132 * WK, 1536)
    extra = torch.zeros(132 * WK, 1536, dtype=torch.uint8, device=u.device)
    pcs = bq_pieces(KB)
    for c, (s, k0, ln) in enumerate(pcs):
        assert ln <= WK
        extra[c * WK:c * WK + ln] = u[s, k0:k0 + ln]
    units = torch.cat([main.flatten(), extra.flatten()]).contiguous()
    xr = torch.full((132, 32), -1, dtype=torch.int64)
    cnt = [0] * 132
    sel = (rows >= 132 * 16).nonzero().flatten().tolist()
    for i in sel:
        r, k = int(rows[i]), int(cols[i])
        s, kb = r // 16, k // 64
        p = next(q for q in range(11) if ((q * KB) // 11) <= kb < (((q + 1) * KB) // 11))
        c = p * 12 + (s - 132)
        assert pcs[c][0] == s and cnt[c] < 32, ("BQ: more than 32 escape records in a piece", c)
        rec = (r % 16) | ((k - pcs[c][1] * 64) << 4) | (int(hb[i]) << 14) | (int(lb[i]) << 22)
        xr[c, cnt[c]] = rec
        cnt[c] += 1
    xr = torch.where(xr >= 2**31, xr - 2**32, xr).to(torch.int32)
    plan = torch.cat([plan_main.flatten().cpu().to(torch.int32), xr.flatten(), torch.zeros(12 * 256 * 2 + 16, dtype=torch.int32)])
    return units, plan.contiguous().to(u.device)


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



# 11-bit units for rd (code bit 21): per 1024-weight unit [low bytes rows g: 512][rows g + 8: 512][code words A0, A1 per
# lane: 256][code word B per lane: 128]; code = sign + 2-bit offset of exp >> 1 from base b (window b .. b + 3);
# escapes stored as offset 0, fixed in the kernel by xor-ing b ^ e7 into the decoded high byte (per-warp records)
def compress11(w: torch.Tensor, shift=False):
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    e7, sign = hb & 0x7F, hb >> 7
    if shift:   # shifted pairing: s = (e8 + 1) >> 1 = e7 + exp0 (exp0 = top bit of the low byte)
        e7 = e7 + (lb >> 7)
    cnt = torch.bincount(e7.flatten(), minlength=129).cpu()
    b = int(max(range(125), key=lambda i: int(cnt[i:i + 4].sum())))
    off = e7 - b
    ok = (off >= 0) & (off <= 3)
    assert int(e7.max()) <= b + 4, "F11: exponent range"
    code = torch.where(ok, off, torch.zeros_like(off))
    def lanes(t):
        t5 = t.view(S, 16, KB, 4, 16)
        return torch.stack([t5[:, 0:8], t5[:, 8:16]]).permute(0, 1, 3, 2, 4, 5).reshape(2, S, KB, 32, 4, 4).long()
    C, Sg = lanes(code), lanes(sign)
    j = torch.arange(4, device=w.device)
    def word(st_, extra):
        v = (C[0, :, :, :, st_] << (8 * j)) | (Sg[0, :, :, :, st_] << (8 * j + 7)) | (C[1, :, :, :, st_] << (8 * j + 3)) \
            | (Sg[1, :, :, :, st_] << ((8 * j + 10) % 32)) | extra
        return v.sum(-1)
    cA0 = word(0, C[0, :, :, :, 3] << (8 * j + 5))
    cA1 = word(1, C[1, :, :, :, 3] << (8 * j + 5))
    cB = word(2, (Sg[0, :, :, :, 3] << (8 * j + 5)) | (Sg[1, :, :, :, 3] << (8 * j + 6)))
    def bytes_le(v):
        return torch.stack([(v >> (8 * i)) & 0xFF for i in range(4)], -1)
    lb5 = lb.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4).reshape(S, KB, 512)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4).reshape(S, KB, 512)
    pa = torch.stack([bytes_le(cA0), bytes_le(cA1)], 3).reshape(S, KB, 256)
    pb = bytes_le(cB).reshape(S, KB, 128)
    units = torch.cat([p0, p1, pa, pb], -1).to(torch.uint8).contiguous()
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    c11 = dict(units=units, base=b, rows=rows.cpu(), cols=cols.cpu(), e7=e7[rows, cols].long().cpu(), N=N, K=K, S=S, KB=KB, shift=shift)
    assert torch.equal(_decode11(c11).view(torch.int16), w.contiguous().view(torch.int16)), "F11: not lossless"
    return c11


def _esc_rec11(rows, cols, e7, b):
    r16, c64 = rows % 16, cols % 64
    h, g = r16 // 8, r16 % 8
    c4, b16 = c64 // 16, c64 % 16
    st_, jj = b16 // 4, b16 % 4
    t = e7 - b + 59
    assert bool(((t >= 0) & (t <= 63)).all())
    return (g * 4 + c4) | (jj << 5) | ((2 * st_ + h) << 7) | (t << 10)


def _decode11(c11):
    """the kernel's decode (bit ops + escape xor) on the GPU -> bf16 [N, K] (lossless check)."""
    S, KB, b = c11["S"], c11["KB"], c11["base"]
    u = c11["units"].long().view(S, KB, 1408)
    def w32(t):
        t = t.view(*t.shape[:-1], -1, 4)
        return t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16) | (t[..., 3] << 24)
    A = w32(u[:, :, 1024:1280]).view(S, KB, 32, 2)
    cA0, cA1, cB = A[..., 0], A[..., 1], w32(u[:, :, 1280:1408])
    M = 0xFFFFFFFF
    rotr = lambda x, k: ((x >> k) | (x << (32 - k))) & M
    rotl = lambda x, k: ((x << k) | (x >> (32 - k))) & M
    b4 = b * 0x01010101
    h = [(cA0 & 0x83838383) + b4, (rotr(cA0, 3) & 0x83838383) + b4, (cA1 & 0x83838383) + b4, (rotr(cA1, 3) & 0x83838383) + b4,
         (cB & 0x83838383) + b4, (rotr(cB, 3) & 0x83838383) + b4,
         ((rotr(cA0, 5) & 0x03030303) + b4) | (rotl(cB, 2) & 0x80808080), ((rotr(cA1, 5) & 0x03030303) + b4) | (rotl(cB, 1) & 0x80808080)]
    H = torch.stack(h, -1)
    Hb = torch.stack([(H >> (8 * i)) & 0xFF for i in range(4)], -1)
    rec = _esc_rec11(c11["rows"], c11["cols"], c11["e7"], b).to(Hb.device)
    lane, jj, q, t = rec & 31, (rec >> 5) & 3, (rec >> 7) & 7, rec >> 10
    sidx, kidx = (c11["rows"] // 16).to(Hb.device), (c11["cols"] // 64).to(Hb.device)
    Hb[sidx, kidx, lane, q, jj] ^= (b ^ (b - 59 + t)) & 0x7F
    Hb = Hb.view(S, KB, 8, 4, 4, 2, 4)
    hbN = Hb.permute(0, 5, 2, 1, 3, 4, 6).reshape(S * 16, KB * 64)
    lbt = u[:, :, :1024].view(S, KB, 2, 8, 4, 16).permute(0, 2, 3, 1, 4, 5).reshape(S * 16, KB * 64)
    if c11.get("shift"):   # shifted pairing: the decoded byte is sign | s, exp0 is subtracted
        hbN = hbN - (lbt >> 7)
    return ((hbN << 8) | lbt).to(torch.int32).to(torch.int16).view(torch.bfloat16)


def plan_rd11(S, KB, WK, CS, WR, c11):
    """per-warp record blocks (warp ((sg CS + rank) WK + wk) WR + wr): [G, rs] uint8 = 16 count bytes (one per unit),
    then the u16 records in unit order; rs multiple of 16."""
    rows, cols, e7, b = c11["rows"], c11["cols"], c11["e7"], c11["base"]
    keep = rows < S * 16
    rows, cols, e7 = rows[keep], cols[keep], e7[keep]
    KU = KB // (CS * WK)
    assert KU * CS * WK == KB and KU <= 16 and S % WR == 0
    G = S * CS * WK
    strip, kb = rows // 16, cols // 64
    KBc = KB // CS
    rank, loc = kb // KBc, kb % KBc
    wk, n = loc // KU, loc % KU
    gw = ((strip // WR * CS + rank) * WK + wk) * WR + strip % WR
    rec = _esc_rec11(rows, cols, e7, b)
    key = gw * 16 + n
    order = torch.argsort(key, stable=True)
    key, rec, gw = key[order], rec[order], gw[order]
    counts = torch.bincount(key, minlength=G * 16).view(G, 16)
    assert int(counts.max()) <= 255
    tot = counts.sum(1)
    rs = (16 + 2 * int(tot.max()) + 15) // 16 * 16
    start = torch.zeros(G + 1, dtype=torch.long)
    start[1:] = torch.cumsum(tot, 0)
    pos = torch.arange(rec.numel()) - start[gw]
    blk = torch.zeros((G, rs // 2), dtype=torch.int32)
    blk[gw, 8 + pos] = rec.int()
    out = torch.zeros((G, rs), dtype=torch.uint8)
    out.view(G, rs // 2, 2)[:, :, 0] = (blk & 0xFF).to(torch.uint8)
    out.view(G, rs // 2, 2)[:, :, 1] = (blk >> 8).to(torch.uint8)
    out[:, :16] = counts.to(torch.uint8)
    return out, rs



def pack_w_og(w):
    """og (WP=1): [N, K] bf16 -> [N / 64][K / 64][64 rows][64 k] k-block tiles in the 128B-swizzle layout (16 B chunk c of
    row r stored at chunk c ^ (r % 8)), one 8 KB bulk copy per stage. A lossless permutation of the weights."""
    N, K = w.shape
    KB = K // 64
    t = w.contiguous().view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()



def plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16, by_unit=False):
    """VE escape records for rd (code bit 23): per (CTA, warp) as plan_rd, record = row % 16 | k << 4 | hb << 14 |
    low << 22 with k within the warp's k range; [G * NW, ESR] int32, -1 sentinels."""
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
    G, NW = (S // WR) * CS, WK * WR
    gid = ((strip // WR) * CS + rank) * NW + w * WR + strip % WR
    kloc = n * 64 + cols % 64
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "VE: warp k range above 1024"
    rec = (rows % 16) | (kloc << 4) | (hb.long() << 14) | (lb.long() << 22)
    order = torch.argsort(gid * 1024 + kloc) if by_unit else torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]
    cnt = torch.bincount(gid, minlength=G * NW)
    assert cnt.numel() == G * NW and int(cnt.max()) <= ESR, "VE: too many escapes in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * NW, ESR), -1, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()



# 13-bit lossless hi / lo units for rrz (router, m=16/32): low bytes verbatim, exponent >> 1 nibble over a 16-value window
# (no escapes: the candidate is skipped if a matrix does not fit), lo nibble 0 codes an exact zero, sign bit planes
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
    lowE = base + (1 if zero_code else 0)
    clamp = nzm & (E < lowE)
    if bool(clamp.any()):   # rare values below the window -> smallest in-window magnitude (same sign, low byte 0)
        if int(clamp.sum()) > 64:
            raise ValueError("z13: exponent range wider than the window")
        u = torch.where(clamp, (u & 0x8000) | (lowE << 8), u)
        E = (u >> 8) & 0x7F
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


def pack_z13(hi, lo, CS, WK, WR=1, lo_zero_code=True, hi_zero_code=False):
    KU = 128 // CS // WK
    NU = 2 * KU
    parts = [_z13_planes(_z13_lanes(hi), hi_zero_code), _z13_planes(_z13_lanes(lo), lo_zero_code)]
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



# src/rq.cu host packing (scratch/agent_router2/rq_host.py)
def pack_f32(w, NW, RPC):
    """f32k: W FP32 [256, 8192] -> [256 / RPC][RPC][KL / 4][NW][32] float4 (lane (w, l) covers k in [(32 w + l) KL, + KL))."""
    KL = 8192 // (32 * NW)
    return w.contiguous().view(256 // RPC, RPC, NW, 32, KL // 4, 4).permute(0, 1, 4, 2, 3, 5).contiguous()


def _rq_fields(t, zero_code):
    u = t.contiguous().view(torch.int16).int() & 0xFFFF
    E = (u >> 8) & 0x7F
    nz = (u & 0x7FFF) != 0
    if not zero_code and not bool(nz.all()):
        raise ValueError("13-bit: exact zero in a matrix without the zero code")
    En = E[nz]
    base = int(En.max()) - 15
    lowE = base + (1 if zero_code else 0)
    clamp = nz & (E < lowE)
    if bool(clamp.any()):   # rare values below the window -> smallest in-window magnitude (same sign, low byte 0)
        if int(clamp.sum()) > 64:
            raise ValueError("13-bit: exponent range wider than the window")
        u = torch.where(clamp, (u & 0x8000) | (lowE << 8), u)
        E = (u >> 8) & 0x7F
    return u & 0xFF, torch.where(nz, E - base, torch.zeros_like(E)), (u >> 15) & 1, base


def split_nz(r):
    """FP32 router W -> a BF16 hi + lo pair with no zeros in either (so both 13-bit windows keep all 16 exponent
    values): SGLang's split hi = bf16(w), lo = bf16(w - hi), except where lo == 0 (w exactly a bf16 value: hi' = the
    next bf16 toward zero, lo' = hi - hi', a power of two) or w == 0 (hi' = s, lo' = -s). hi' + lo' == w exactly there."""
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    hu = hi.view(torch.int16).int() & 0xFFFF
    rz = r == 0
    m = (lo.float() == 0) & ~rz
    hu2 = torch.where(m, hu - 1, hu)
    hu2 = torch.where(hu2 >= 32768, hu2 - 65536, hu2).to(torch.int16)
    hi2 = hu2.view(torch.bfloat16)
    lo2 = torch.where(m, (hi.float() - hi2.float()).to(torch.bfloat16), lo)
    if bool(rz.any()):   # s: a power of two inside both windows (below hi's top by 13 binades, near lo's top)
        e_hi = (hu[~rz] >> 7) & 0xFF
        s = 2.0 ** (int(e_hi.max()) - 127 - 13)
        hi2 = torch.where(rz, torch.full_like(hi2, s), hi2)
        lo2 = torch.where(rz, torch.full_like(lo2, -s), lo2)
    chg = m | rz
    assert bool((hi2.float()[chg] + lo2.float()[chg] == r[chg]).all()), "split_nz: inexact"
    assert not bool(((hi2.float() == 0) | (lo2.float() == 0)).any()), "split_nz: zeros left"
    return hi2, lo2


def pack_z1(hi, lo, NW, hzc=False, lzc=True):
    """z1k: per row [L hi planes][L lo planes][nibble planes][sign words] (see src/rq.cu) -> (uint8 [256, 26624], bases)."""
    KL = 8192 // (32 * NW)
    NL, NLN = KL // 16, NW * 32
    Lh, Nh, Sh, bh = _rq_fields(hi, hzc)
    Ll, Nl, Sl, bl = _rq_fields(lo, lzc)
    lpl = lambda L: L.view(256, NLN, NL, 16).permute(0, 2, 1, 3)

    def nbytes(N):
        N = N.view(256, NLN, KL // 8, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(256, NLN, KL // 2)

    def sword(S, off):
        S = S.view(256, NLN, KL // 4, 4).long()
        q = torch.arange(KL // 4, device=S.device).view(1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(2, 3))
    parts = [lpl(Lh).reshape(256, -1), lpl(Ll).reshape(256, -1)]
    if NL == 1:
        parts.append(torch.cat([nbytes(Nh), nbytes(Nl)], dim=2).reshape(256, -1))
        sw = sword(Sh, 0) | sword(Sl, 4)
        sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=2).reshape(256, -1)
    else:
        parts += [nbytes(Nh).reshape(256, -1), nbytes(Nl).reshape(256, -1)]
        sh, sl = sword(Sh, 0), sword(Sl, 0)
        sbytes = torch.stack([(s_ >> (8 * i)) & 0xFF for s_ in (sh, sl) for i in range(4)], dim=2).reshape(256, -1)
    blk = torch.cat([p_.to(torch.int32) for p_ in parts] + [sbytes.to(torch.int32)], dim=1).to(torch.uint8)
    assert blk.shape[1] == 26624
    return blk.contiguous(), bh, bl


def pack_zs(hi, lo, CS, WK, hzc=False):
    """zsk: CTA (8-row strip, rank) -> warp -> KU k-blocks; per k-block [L hi | L lo | nibbles] (32 lanes x 16 B; lane
    4g + c = row g, k in [64 kb + 16 c, + 16)), then the warp's [32 lanes][KU] sign words."""
    KU = 128 // CS // WK
    Lh, Nh, Sh, bh = _rq_fields(hi, hzc)
    Ll, Nl, Sl, bl = _rq_fields(lo, True)
    lanes = lambda t: t.view(32, 8, 128, 4, 16).permute(0, 2, 1, 3, 4).reshape(32, 128, 32, 16)

    def nbytes(N):
        N = N.view(32, 128, 32, 2, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(32, 128, 32, 8)

    def sword(S, off):
        S = S.view(32, 128, 32, 4, 4).long()
        q = torch.arange(4, device=S.device).view(1, 1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(3, 4))
    Lh, Ll, Nh, Nl, Sh, Sl = lanes(Lh), lanes(Ll), lanes(Nh), lanes(Nl), lanes(Sh), lanes(Sl)
    unit = torch.stack([Lh, Ll, torch.cat([nbytes(Nh), nbytes(Nl)], dim=3)], dim=2).view(32, CS, WK, KU, 1536).to(torch.int32)
    sw = (sword(Sh, 0) | sword(Sl, 4)).view(32, CS, WK, KU, 32).permute(0, 1, 2, 4, 3)
    sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(32, CS, WK, KU * 128)
    blk = torch.cat([unit.reshape(32, CS, WK, KU * 1536), sbytes.to(torch.int32)], dim=3).to(torch.uint8)
    return blk.reshape(32 * CS * WK, KU * 1664).contiguous(), bh, bl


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
# wqx host side (scratch/agent_m128/wqg_host.py: K ranks + stream order; scratch/agent_m128b/wqx_host.py: records)
def wqg_starts(KB, S, CL=2, skew=0):
    """K rank boundaries [S + 1]: equal split, then `skew` k-blocks moved (one at a time, round robin) from the writer
    ranks to the owner ranks (ranks 0, 1 for cluster pairs, rank 0 for CL = 1), so writers finish their loops early."""
    cnt = [((r + 1) * KB) // S - (r * KB) // S for r in range(S)]
    owners = [0, 1] if CL == 2 else [0]
    writers = [r for r in range(S) if r not in owners]
    for i in range(skew * len(owners) if writers else 0):
        o = owners[i % len(owners)]
        w = max(writers, key=lambda r: (cnt[r], -r))
        if cnt[w] <= 2:
            break
        cnt[o] += 1
        cnt[w] -= 1
    st = [0]
    for c in cnt:
        st.append(st[-1] + c)
    assert st[-1] == KB
    return st


def wqg_stream(un, starts, GW=1):
    """wg_units [RG, KB, 8, 1536] -> stream order [KBmax, RG * S, 8 * 1536]: step j holds k-block starts[ks] + j of every
    (row tile, K rank), so the whole grid reads one contiguous span per step. GW > 1 (chunked W): [KBmax / GW][RG * S]
    [GW][WB], a CTA's GW consecutive k-blocks contiguous (one bulk copy); KBmax is padded to a multiple of GW (zeros)."""
    RG, KB = un.shape[0], un.shape[1]
    S = len(starts) - 1
    WB = un.shape[2] * un.shape[3]
    u3 = un.reshape(RG, KB, WB)
    KBm = max(starts[r + 1] - starts[r] for r in range(S))
    KBm = (KBm + GW - 1) // GW * GW
    st_ = torch.zeros((KBm, RG * S, WB), dtype=un.dtype, device=un.device)
    for kp in range(S):
        kb0, kb1 = starts[kp], starts[kp + 1]
        st_[:kb1 - kb0, kp::S] = u3[:, kb0:kb1].permute(1, 0, 2)
    if GW > 1:
        st_ = st_.view(KBm // GW, GW, RG * S, WB).permute(0, 2, 1, 3)
    return st_.contiguous()


def _nat_lane_elem(rows, cols):
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    return g * 4 + c, s * 8 + (p + 2 * hi8) * 2 + h


def plan_wqx(S_strips, KB, starts, rows, cols, hb, NCW=8, UB=1):
    """Linked escape records [RG * S * NCW warps, 40] int32 for wqx (one warp = one 16-row strip over all k-blocks of its
    K rank). Words 0..31: the warp's records sorted by local k-block n:
      n | same << 8 | elem << 13 | hb << 18 | next << 26
    (same = the lane's next record is in the same group of UB k-blocks (n // UB equal); next = index of the lane's next
    record, 63 = none); words 32..39:
    each lane's first record index (byte table, 255 = none); words 40..41: 64-bit mask of local k-blocks with any
    escape in this warp (warp-uniform test in the kernel); words 42..43 padding (176 B per warp)."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    S = len(starts) - 1
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    st = torch.tensor(starts, dtype=torch.int64)
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    lane, elem = _nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S
    gid = (rg * S + ks) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wqx: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 64, "wqx: local k-block index must be < 64 (escape mask)"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    same_l = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same_l, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    samek_sorted = torch.zeros_like(pos)
    samek_sorted[:-1] = (same_l & (n[o2][1:] // UB == n[o2][:-1] // UB)).long()
    nxt = torch.full_like(pos, 63)
    samek = torch.zeros_like(pos)
    nxt[o2] = nxt_sorted
    samek[o2] = samek_sorted
    rec = n | (samek << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    km = torch.zeros(G * NCW, dtype=torch.int64)
    for g_, n_ in zip(gid.tolist(), n.tolist()):
        km[g_] |= (1 << n_)
    lo = km & 0xFFFFFFFF
    hi = (km >> 32) & 0xFFFFFFFF
    out = torch.cat([tab, fw, lo[:, None], hi[:, None], torch.zeros((G * NCW, 2), dtype=torch.int64)], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()



# ---- mq host side (scratch/mq/add_mq.py) ----
def mq_pack(units, N, KB, NRG, Q, ILV):
    """units [N/16, KB, 1536] -> mq stream: slot = Q k-blocks x NRG row groups x 2 strips (ILV: [NSL][G][...])."""
    G, NSL = N // (NRG * 32), KB // Q
    u = units.view(G, NRG, 2, NSL, Q, 1536)
    u = u.permute(3, 0, 4, 1, 2, 5) if ILV else u.permute(0, 3, 4, 1, 2, 5)
    return u.contiguous().view(-1)


def mq_records8(N, K, base, rows, cols, hb, NRG, P, S=1, Q=1, MAXR=32):
    """mq v8 escape records per consumer warp: int32 [G S, NRG P, MAXR] (0xFFFFFFFF pads), sorted by iteration;
    rec = it << 24 | idx << 16 | half << 13 | lane << 8 | high byte, idx = (st * 2 + strip) * 4 + reg.
    Returns None when a warp has more than MAXR escapes."""
    R = NRG * 32
    KB = K // 64
    NSQ = KB // Q
    G = N // R
    rows, cols, hb = rows.long(), cols.long(), hb.long()
    kbb = torch.tensor([Q * ((r * NSQ) // S) for r in range(S + 1)])
    kb = cols // 64
    rank = torch.bucketize(kb, kbb[1:], right=True)
    kbl = kb - kbb[rank]
    ph, it = kbl % P, kbl // P
    rin = rows % R
    g, r, row16 = rin // 32, (rin % 32) // 16, rin % 16
    g8, hi = row16 & 7, row16 >> 3
    kk = cols % 64
    t, b = kk // 16, kk % 16
    st, bb = b // 4, b % 4
    q = hi + 2 * (bb >> 1)
    half = bb & 1
    lane = g8 * 4 + t
    idx = (st * 2 + r) * 4 + q
    rec = (it << 24) | (idx << 16) | (half << 13) | (lane << 8) | (hb & 0xFF)
    wid = ((rows // R) * S + rank) * (NRG * P) + g * P + ph
    NW = G * S * NRG * P
    out = torch.full((NW, MAXR), 0xFFFFFFFF, dtype=torch.int64)
    if len(wid):
        order = torch.argsort(wid * (1 << 32) + rec)
        wid_s, rec_s = wid[order], rec[order]
        cnt = torch.bincount(wid_s, minlength=NW)
        if int(cnt.max()) > MAXR:
            return None
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(wid_s)) - start[wid_s]
        out[wid_s, pos] = rec_s
    return (((out & 0xFFFFFFFF) + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)

# ---- mq18: 18-row CTAs for qkv (N = 2304 = 128 x 18): strip (16 rows) + mini (2 rows) per CTA ----
def mq18_perm(N):
    """row order of the compressed matrix W': [128 CTA strips x 16 rows][16 virtual strips x 16 rows] where virtual strip
    v holds the mini rows of CTAs 8v .. 8v + 7: CTA c (g = c % 8) -> virtual rows g (row 18c + 16) and g + 8 (18c + 17)."""
    G = N // 18
    assert G * 18 == N and G % 8 == 0
    perm = []
    for c in range(G):
        perm += list(range(18 * c, 18 * c + 16))
    for v in range(G // 8):
        vr = [0] * 16
        for g in range(8):
            c = 8 * v + g
            vr[g] = 18 * c + 16
            vr[g + 8] = 18 * c + 17
        perm += vr
    return torch.tensor(perm)


def mq18_pack(units, N, KB, Q, ILV):
    """units of W' [N / 16, KB, 1536] -> stream [slot][CTA][Q][1536 strip + 192 mini] (ILV) or [CTA][slot][Q][1728]."""
    G = N // 18
    NSL = KB // Q
    strips = units[:G]                                    # [G, KB, 1536]
    vs = units[G:].view(G // 8, KB, 3, 8, 64)             # [v, KB, plane, g, 4 lanes x 16 B]
    mini = vs.permute(0, 3, 1, 2, 4).reshape(G, KB, 192)  # CTA c = 8 v + g: its g's 4 lanes of each plane
    blk = torch.cat([strips, mini], dim=2).view(G, NSL, Q, 1728)
    blk = blk.permute(1, 0, 2, 3) if ILV else blk
    return blk.contiguous().view(-1)


def mq18_records(N, K, base, rows_p, cols, hb, P, MAXR=32):
    """escape records of W' (rows_p = row indices in W') per consumer warp (CTA, ph) like mq_records8 with strip index
    r = 0 (strip) / 1 (mini; virtual row g8 = 0, hi = 0 / 1)."""
    G = N // 18
    rows_p, cols, hb = rows_p.long(), cols.long(), hb.long()
    is_mini = rows_p >= 16 * G
    cta_s = rows_p // 16
    vrow = rows_p - 16 * G
    cta_m = (vrow // 16) * 8 + (vrow % 16) % 8
    cta = torch.where(is_mini, cta_m, cta_s)
    row16 = torch.where(is_mini, ((vrow % 16) >= 8).long() * 8, rows_p % 16)   # mini rows -> virtual rows 0 / 8
    r = is_mini.long()
    g8, hi = row16 & 7, row16 >> 3
    kb = cols // 64
    ph, it = kb % P, kb // P
    kk = cols % 64
    t, b = kk // 16, kk % 16
    st, bb = b // 4, b % 4
    q = hi + 2 * (bb >> 1)
    half = bb & 1
    lane = g8 * 4 + t
    idx = (st * 2 + r) * 4 + q
    rec = (it << 24) | (idx << 16) | (half << 13) | (lane << 8) | (hb & 0xFF)
    wid = cta * P + ph
    NW = G * P
    out = torch.full((NW, MAXR), 0xFFFFFFFF, dtype=torch.int64)
    if len(wid):
        order = torch.argsort(wid * (1 << 32) + rec)
        wid_s, rec_s = wid[order], rec[order]
        cnt = torch.bincount(wid_s, minlength=NW)
        if int(cnt.max()) > MAXR:
            return None
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(wid_s)) - start[wid_s]
        out[wid_s, pos] = rec_s
    return (((out & 0xFFFFFFFF) + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)

MQ_TL = []

def _mq_timelines(st, weights):
    """MQ_TL: per-CTA globaltimer timelines (us from the first CTA start, min/median/p90/max) of mq candidates."""
    if not MQ_TL:
        return
    ext = _get_ext()
    dev = weights["qkv_gate"].device
    fl = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    for (layer, m, ch) in MQ_TL:
        try:
            base_ch = ch[:7] + (ch[7] & ~64,) + ch[8:]
            wst_, el_, en_ = st["plans"][(layer, base_ch)]
            w = weights[layer]
            N, K = w.shape
            NRG, P, S_ = ch[2], ch[3], (ch[8] if len(ch) > 8 else 1)
            G, C = N // (NRG * 32) * S_, NRG * P
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            out = torch.empty(m, N, device=dev, dtype=torch.bfloat16)
            dbg = torch.zeros(G * (C + 1) * 4, dtype=torch.int64, device=dev)
            res = []
            for rep in range(3):
                fl.sum()
                ext.mq_run(wst_, x, out, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], S_, dbg, el_, en_)
                torch.cuda.synchronize()
                d = dbg.view(G, C + 1, 4).double().cpu()
                t0 = d[:, 0, 3].min()
                off = (d[:, 0, 3] - t0) / 1e3
                first = d[:, :C, 0].min(dim=1).values / 1e3 + off
                loop = d[:, :C, 1].max(dim=1).values / 1e3 + off
                end = d[:, :C, 2].max(dim=1).values / 1e3 + off
                prod = d[:, C, 0] / 1e3 + off
                res.append((off, first, prod, loop, end))
            q = lambda v: "/".join(f"{v.quantile(z).item():.2f}" for z in (0.0, 0.5, 0.9, 1.0))
            for (off, first, prod, loop, end) in res[1:]:
                print(f"[mqtl] {layer} m={m} {ch}: start {q(off)} | first {q(first)} | producer done {q(prod)} | loop end {q(loop)} | end {q(end)}", flush=True)
        except Exception as e:
            print(f"[mqtl] {layer} m={m} {ch} failed: {str(e)[:200]}", flush=True)


def wqxp_starts(KB, S, sk=0):
    """wqxp K rank boundaries: even k-block counts (pairs spread evenly, extras to the first ranks); sk pairs of
    k-blocks moved round robin from the writer ranks 2.. to ranks 0 and 1 (the R0 reader pair)"""
    pairs = KB // 2
    cnt = [2 * (pairs // S + (1 if r < pairs % S else 0)) for r in range(S)]
    for i in range(sk):
        w_ = max(range(2, S), key=lambda r: (cnt[r], -r))
        cnt[i % 2] += 2
        cnt[w_] -= 2
    st_ = [0]
    for c_ in cnt:
        st_.append(st_[-1] + c_)
    assert st_[-1] == KB and min(cnt) >= 4
    return st_

CANDS = {
    ('o', 1): [('rd', 1, 2, 8, 1, 274890490085), ('rd', 1, 2, 8, 1, 8388837), ('rd', 1, 2, 8, 1, 12583141), ('rd', 1, 2, 8, 1, 283476230373), ('rd', 1, 2, 8, 1, 8804691345637), ('rd', 1, 2, 8, 1, 4503874517860581), ('rd', 1, 2, 8, 1, 9007474145231077), ('rd', 1, 2, 8, 1, 13511073772601573), ('rd', 1, 2, 8, 1, 4503599635759333), ('rd', 1, 2, 8, 1, 9007199263129829), ('rd', 1, 2, 8, 1, 13510798890500325), ('rd', 1, 2, 8, 1, 4503599639953637), ('rd', 1, 2, 8, 1, 9007199267324133), ('rd', 1, 2, 8, 1, 13510798894694629), ('rd', 1, 2, 8, 1, 4503883103600869), ('rd', 1, 2, 8, 1, 9007482730971365), ('rd', 1, 2, 8, 1, 13511082358341861), ('rd', 1, 2, 8, 1, 4512404318716133), ('rd', 1, 2, 8, 1, 9016003946086629), ('rd', 1, 2, 8, 1, 13519603573457125)],
    ('o', 8): [('rd', 1, 2, 8, 1, 274890490085), ('rd', 1, 2, 8, 1, 8388837), ('rd', 1, 2, 8, 1, 283476230373), ('rd', 1, 2, 8, 1, 8804691345637), ('rd', 1, 2, 8, 1, 13511073772601573), ('rd', 1, 2, 8, 1, 4503599635759333), ('rd', 1, 2, 8, 1, 9007199263129829), ('rd', 1, 2, 8, 1, 13510798890500325), ('rd', 1, 2, 8, 1, 4503883103600869), ('rd', 1, 2, 8, 1, 9007482730971365), ('rd', 1, 2, 8, 1, 13511082358341861), ('rd', 1, 2, 8, 1, 4512404318716133), ('rd', 1, 2, 8, 1, 9016003946086629), ('rd', 1, 2, 8, 1, 13519603573457125)],
    ('o', 16): [('rd', 2, 4, 4, 1, 274886299745), ('rd', 2, 4, 4, 1, 8392801), ('rd', 2, 4, 4, 1, 4503874513670241), ('rd', 2, 4, 4, 1, 13511073768411233), ('rd', 2, 4, 4, 1, 4503599635763297), ('rd', 2, 4, 4, 1, 9007199263133793), ('rd', 2, 4, 4, 1, 13510798890504289)],
    ('o', 32): [('ol', 32), ('rd', 4, 1, 4, 1, 8391779), ('rd', 4, 1, 4, 1, 4503599635762275), ('rd', 4, 1, 4, 1, 9007199263132771), ('rd', 4, 1, 4, 1, 13510798890503267)],
    ('o', 128): [('og', 128, 1, 1, 8, 1)],
    ('o', 256): [('og', 256, 1, 1, 5, 1), ('lt', 1, (66, 21, 1, 0, 0, 4, 35, 0, 2))],
    ('pooler', 1): [('rd', 1, 1, 16, 1, 274886296293), ('rd', 1, 1, 16, 1, 274890490597), ('rd', 1, 1, 16, 1, 8389349), ('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 16, 1, 37), ('rd', 1, 1, 16, 1, 283476230885), ('rd', 1, 1, 16, 1, 8804691346149), ('rd', 1, 1, 16, 1, 4503874513666789), ('rd', 1, 1, 16, 1, 13511073768407781), ('rd', 1, 1, 16, 1, 4503874517861093), ('rd', 1, 1, 16, 1, 9007474145231589), ('rd', 1, 1, 16, 1, 13511073772602085), ('rd', 1, 1, 16, 1, 4503599635759845), ('rd', 1, 1, 16, 1, 9007199263130341), ('rd', 1, 1, 16, 1, 13510798890500837), ('rd', 1, 1, 16, 1, 4503599627370725), ('rd', 1, 1, 16, 1, 9007199254741221), ('rd', 1, 1, 16, 1, 13510798882111717), ('rd', 1, 1, 16, 1, 4503599627370533), ('rd', 1, 1, 16, 1, 9007199254741029), ('rd', 1, 1, 16, 1, 13510798882111525), ('rd', 1, 1, 16, 1, 4503883103601381), ('rd', 1, 1, 16, 1, 9007482730971877), ('rd', 1, 1, 16, 1, 13511082358342373), ('rd', 1, 1, 16, 1, 4512404318716645), ('rd', 1, 1, 16, 1, 9016003946087141), ('rd', 1, 1, 16, 1, 13519603573457637)],
    ('pooler', 8): [('rd', 1, 1, 16, 1, 274886297829), ('rd', 1, 1, 16, 1, 274890492133), ('rd', 1, 1, 16, 1, 8390885), ('rd', 1, 1, 16, 1, 2277), ('rd', 1, 1, 16, 1, 37), ('rd', 1, 1, 16, 1, 283476232421), ('rd', 1, 1, 16, 1, 8804691347685), ('rd', 1, 1, 16, 1, 4503874513668325), ('rd', 1, 1, 16, 1, 9007474141038821), ('rd', 1, 1, 16, 1, 13511073768409317), ('rd', 1, 1, 16, 1, 4503883103602917), ('rd', 1, 1, 16, 1, 9007482730973413)],
    ('pooler', 16): [('rd', 2, 2, 8, 1, 274886295665), ('rd', 2, 2, 8, 1, 8388721), ('rd', 2, 2, 8, 1, 8804691345521), ('rd', 2, 2, 8, 1, 283476230257), ('rd', 2, 2, 8, 1, 13519603573457009)],
    ('pooler', 32): [('mq', 4, 1, 8, 4, 6, 1, 256), ('mq', 4, 1, 8, 2, 8, 1, 256)],
    ('pooler', 128): [('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5)), ('lt', 1, (66, 15, 1, 0, 0, 5, 35, 0, 5)), ('wqxp', 4, 3, 4, 134616576, 1), ('wqxp', 4, 3, 4, 134616576, 2), ('wqxp', 4, 3, 4, 134616576, 3), ('wqxp', 4, 3, 4, 134616576, 4)],
    ('pooler', 256): [('lt', 1, (66, 18, 1, 0, 0, 0, 35, 0, 2)), ('lt', 3, (66, 18, 1, 0, 0, 0, 35, 0, 2))],
    ('qkv_gate', 1): [('rd', 1, 1, 16, 1, 274886296165), ('rd', 1, 1, 16, 1, 274890490469), ('rd', 1, 1, 16, 1, 274890489973), ('rd', 1, 1, 16, 1, 8389221), ('rd', 1, 1, 16, 1, 137447342197), ('rd', 1, 1, 16, 1, 8388725), ('rd', 1, 1, 16, 1, 283476230757), ('rd', 1, 1, 16, 1, 8804691346021), ('rd', 1, 1, 16, 1, 9007474145230965), ('rd', 1, 1, 16, 1, 13511073772601461), ('rd', 1, 1, 16, 1, 4503599635759717), ('rd', 1, 1, 16, 1, 13510798890500709), ('rd', 1, 1, 16, 1, 13510936346230897), ('rd', 1, 1, 16, 1, 13510798907277921), ('rd', 1, 1, 16, 1, 9007199279907425), ('rd', 1, 1, 16, 1, 13510798907278049), ('rd', 1, 1, 16, 1, 9007199279907553), ('rd', 1, 2, 16, 1, 13510936346230897)],
    ('qkv_gate', 8): [('rd', 1, 1, 16, 1, 274886296293), ('rd', 1, 1, 16, 1, 274890490597), ('rd', 1, 1, 16, 1, 8389349), ('rd', 1, 1, 16, 1, 283476230885), ('rd', 1, 1, 16, 1, 8804691346149), ('rd', 1, 1, 16, 1, 9007199263130341), ('rd', 1, 1, 16, 1, 4503874513666789), ('rd', 1, 1, 16, 1, 13511073768407781), ('rd', 1, 1, 16, 1, 13510936346230897), ('rd', 1, 1, 16, 1, 13510798907277921), ('rd', 1, 1, 16, 1, 9007199279907425), ('rd', 1, 1, 16, 1, 13510798907278049), ('rd', 1, 1, 16, 1, 9007199279907553), ('rd', 1, 2, 16, 1, 13510936346230897)],
    ('qkv_gate', 16): [('rd', 2, 1, 4, 4, 274886345827), ('rd', 2, 1, 4, 4, 8438883), ('rd', 2, 1, 4, 4, 9007474141086819), ('rd', 2, 1, 4, 4, 13511073768457315)],
    ('qkv_gate', 32): [('wq', 32, 1, 3, 16, 16, 1, 4, 1), ('wq', 32, 1, 3, 16, 12, 1, 4, 1)],
    ('qkv_gate', 128): [('dg', 128, 80, 4, 1107), ('dg', 128, 80, 4, 107)],
    ('qkv_gate', 256): [('lt', 0, (66, 124, 1, 0, 0, 0, 35, 0, 2))],
    ('router', 1): [('rqz1', 16, 4), ('rqf', 16, 2)],
    ('router', 8): [('rqzc', 1, 16, 8, 4, 4096, 1, 3), ('rrt', 16, 8, 1)],
    ('router', 16): [('rrt', 16, 8, 2820), ('rrt', 16, 8, 2308)],
    ('router', 32): [('rqzc', 4, 16, 8, 8, 2304, 1, 3), ('rtc2', 32, 16, 8, 64)],
    ('router', 128): [('rtz', 1, 8, 8, 1, 3, 1, 0, 128), ('rtz', 1, 8, 8, 1, 3, 1, 0, 129)],
    ('router', 256): [('rtzy', 2, 8, 7, 2, 3, 1, 0, 641), ('rtz', 2, 8, 6, 2, 3, 1, 0, 128)],
    ('unpooler', 1): [('rd', 1, 2, 8, 4, 274890489957), ('rd', 1, 2, 8, 4, 8388709), ('rd', 1, 2, 8, 4, 283476230245), ('rd', 1, 2, 8, 4, 8804691345509), ('rd', 1, 2, 8, 4, 9007474145230949), ('rd', 1, 2, 8, 4, 13511073772601445)],
    ('unpooler', 8): [('rd', 1, 2, 8, 4, 274890489957), ('rd', 1, 2, 8, 4, 8388709), ('rd', 1, 2, 8, 4, 283476230245), ('rd', 1, 2, 8, 4, 8804691345509), ('rd', 1, 2, 8, 4, 4503874517860453), ('rd', 1, 2, 8, 4, 9007474145230949), ('rd', 1, 2, 8, 4, 13511073772601445)],
    ('unpooler', 16): [('rd', 2, 2, 4, 1, 274886295601), ('rd', 2, 2, 4, 1, 274886297649), ('mq', 2, 2, 6, 2, 6, 1, 256), ('rd', 2, 2, 4, 1, 8388657), ('rd', 2, 2, 4, 1, 8390705), ('rd', 2, 2, 4, 1, 4503874513666097), ('rd', 2, 2, 4, 1, 4503874513668145), ('rd', 2, 2, 4, 1, 4503599635761201)],
    ('unpooler', 32): [('wq', 32, 1, 1, 12, 12, 1, 4, 1), ('wq', 32, 1, 1, 16, 8, 1, 4, 1, 1, 0, 1), ('wq', 32, 1, 1, 12, 16, 1, 4, 1)],
    ('unpooler', 128): [('wqx', 4, 3, 2, 134615040), ('wqx', 5, 5, 2, 134352896), ('wqx', 5, 6, 2, 134352896)],
    ('unpooler', 256): [('lt', 1, (66, 20, 1, 0, 0, 0, 35, 0, 2))],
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


def _time(graphs, reps=101):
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
    if ch[0] == "mq":   # ("mq", MT, NRG, P, Q, NS, ILV, ABL): m <= 8 MT, N % (32 NRG) == 0
        wst_, el_, en_ = st["plans"][(layer, ch)]
        ext.mq_run(wst_, x, out, st[layer + "_KB"], st[layer + ("_mq18base" if ch[7] & 512 else "_base")], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8] if len(ch) > 8 else 1, st["nodbg"], el_, en_)
        return
    if ch[0] == "og":   # ("og", NT, NWG, KQ, STG, WP): m <= NT
        ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], 0, 1, 1)
        return
    if ch[0] == "wqxp":   # ("wqxp", WS, XS, S, ABL, SKEW): m <= 128, N % 128 == 0, S = 4 / 6
        ust_, esc_, kbs_, stg_, tick_ = st["plans"][(layer, ch)]
        ext.wqxp_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], st["nodbg"], ch[4], kbs_, stg_, tick_)
        return
    if ch[0] == "wqx64":   # ("wqx64", WS, XS, S, ABL): m <= 128, N % 64 == 0, S = 1 / 2
        ust_, esc_, kbs_ = st["plans"][(layer, ch)]
        ext.wqx64_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], st["nodbg"], ch[4], kbs_, st["wqx_dumf"], st["wqx_dumi"])
        return
    if ch[0] == "wqx":   # ("wqx", WS, XS, S, ABL): m <= 128, N % 128 == 0
        ust_, esc_, kbs_ = st["plans"][(layer, ch)]
        ext.wqx_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], st["nodbg"], ch[4], kbs_, *(st[f"{layer}_wqxg{ch[3]}"] if ch[3] >= 3 else (st["wqx_dumf"], st["wqx_dumi"])))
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
    if ch[0] == "rtws":   # ("rtws", MT, NC, KSPL, STG)
        tk, rd = st["rtw_sync"][ch]
        ext.rtws_run(st[f"router_pk{ch[2]}"], st["router_empty"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rqf":    # ("rqf", NW, RPC): m = 1, FP32 W, CTA = RPC whole rows, no cluster (src/rq.cu f32k)
        ext.rq_f32_run(st[f"router_rqf_{ch[1]}_{ch[2]}"], x, out, ch[1], ch[2])
        return
    if ch[0] == "rqz1":   # ("rqz1", NW, HZC): m = 1, 13-bit hi / lo lane runs, FMA (z1k)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_z1_run(u_, x, out, ch[1], ch[2], bh_, bl_)
        return
    if ch[0] == "rqzc":   # ("rqzc", MT, CS, WK, P, OPT, WR, MINB): rrz with min blocks per SM (zck)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_zc_run(u_, x, out, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], bh_, bl_)
        return
    if ch[0] == "rqzs":   # ("rqzs", MT, MH, CS, WK, P, OPT, MINB): swapped operands, 8-row strips (zsk)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rq_zs_run(u_, x, out, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], bh_, bl_)
        return
    if ch[0] == "rrz":    # ("rrz", MT, CS, WK, P, OPT)
        u_, bh_, bl_ = st["plans"][("router", ch)]
        ext.rrz_run(u_, x, out, ch[1], ch[2], ch[3], ch[4] | (ch[5] << 8), bh_, bl_, 1)
        return
    if ch[0] == "rtwp":
        tk, rd = st["rtw_sync"][ch]
        ext.rtw_run(st[f"router_pk{ch[2]}"], st["router_empty"], x, out, tk, rd, ch[1], ch[2], ch[3], ch[4])
        return
    if ch[0] == "rtx":    # ("rtx", NT, ES, KBC, STG, PROMO): W as A, x as B, K split + TMA reduce-add (src/rtx.cu)
        tk, rd = st["rtw_sync"][ch]
        ext.rtx_run(st["router_pkx"] if ch[2] else st["router_pk64"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4], ch[5], 0)
        return
    if ch[0] == "rtzy":   # ("rtzy", RW, KBC, STG, NH, LDR, CL, ABL, OPT): rtz + zeroing CTAs / staged issue (src/rtzy.cu)
        tk, rd = st["rtw_sync"][ch]
        ext.rtzy_run(st["router_pkz"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8])
        return
    if ch[0] == "rtz":    # ("rtz", RW, KBC, STG, NH, LDR, CL, ABL, OPT): cp.async-fed wgmma, K split + red.add (src/rtz.cu)
        tk, rd = st["rtw_sync"][ch]
        ext.rtz_run(st["router_pkz"], x, out, tk, rd, st["nodbg"], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8])
        return
    if ch[0] == "rtc2":   # packed hi / lo of 64-expert tiles, cluster K split
        ext.rtc2_run(st["router_pk64"], x, out, ch[1], ch[2], ch[3], ch[4])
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
        ri = ch[11] if len(ch) > 11 else 0
        gs = ch[12] if len(ch) > 12 else 0
        wsrc_ = st[f"{layer}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] if ri else st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "") + (f"_g{gs}" if gs else "")]
        ext.wq_run(wsrc_, x, out, st["plans"][(layer, ch)], st[layer + "_KB"],
                   st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"],
                   ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25) | ((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32) | (gs << 33))
        return
    sliced = layer == "unpooler" and m <= 8
    if ch[0] == "r8":   # 8-row strips over the whole K: no cross-CTA reduction
        ext.r8_run(st[layer + (f"_r8ri{ch[1]}" if (ch[2] >> 5) & 1 else "_r8u") + ("_s" if sliced else "")], x, out, st["plans"][(layer + ("_s" if sliced else ""), ch)],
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
        if (d9 >> 21) & 1:   # 11-bit units (F11; code bit 30: shifted pairing)
            blk, rs = esc
            sx = "s" if (d9 >> 30) & 1 else ""
            ext.rd_run(st[f"{layer}_rdu11{sx}_{ch[3]}_{ch[4]}_{wr}"], x, out, blk, KB, st[layer + "_base11" + sx] | (rs << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        sfa = ""
        if (d9 >> 55) & 1:   # ALN: aligned W 2^k units, k in base bits 40-44
            sfa, ca = "_al", st[layer + "_alc"]
            base = ca["base"] | (ca["k"] << 40)
        if (d9 >> 33) & 1:   # VEI: inline record words (rs = 64 bytes per warp in base bits 8+)
            ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + sfa + ("_veis" if (d9 >> 43) & 1 else "_vei")], x, out, esc, KB, base | (64 << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + sfa + ("_bq" if (d9 >> 24) & 1 else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)
    elif ch[0] == "rx":   # rd units and records, x resident in shared memory
        rxi_ = len(ch) > 6 and ch[6]
        ext.rx_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{ch[5]}" + ("_s" if sliced else "") + ("_vei" if rxi_ else "")], x, out, esc, KB, base,
                   ch[1], ch[2], ch[3], ch[4], ch[5] | (256 if rxi_ else 0))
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
              try:
                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "og":
                      if ch[5] and name + "_ogpk" not in st:
                          st[name + "_ogpk"] = pack_w_og(w)
                      continue
                  if ch[0] == "lt":
                      if "lt_cfg" not in st:
                          st["lt_cfg"], st["lt_ws"] = {}, torch.empty(32 << 20, dtype=torch.uint8, device=dev)
                      st["lt_cfg"][ch] = torch.tensor(list(ch[2]) + [32 << 20], dtype=torch.int64)
                      if ch[1] & 1 and name + "_t" not in st:
                          st[name + "_t"] = w.t().contiguous()
                      continue
                  if ch[0] == "mq" and ch[7] & 512:   # mq18: 18-row CTAs (qkv N = 2304)
                      assert not sliced and (S * 16) % 144 == 0 and KB % ch[4] == 0 and (ch[3] % ch[4] == 0 or ch[4] % ch[3] == 0)
                      if key not in st["plans"]:
                          if name + "_mq18c" not in st:
                              perm_ = mq18_perm(S * 16)
                              st[name + "_mq18c"] = compress_bf16(w[perm_.to(w.device)])
                              st[name + "_mq18base"] = st[name + "_mq18c"]["base"]
                          c18_ = st[name + "_mq18c"]
                          wst_ = mq18_pack(c18_["units"], S * 16, KB, ch[4], ch[6])
                          rec_ = mq18_records(S * 16, KB * 64, c18_["base"], c18_["rows"].cpu(), c18_["cols"].cpu(), c18_["hb"].cpu(), ch[3])
                          assert rec_ is not None, "mq18: more than 32 escapes in one warp"
                          st["plans"][key] = (wst_, rec_.to(dev), torch.zeros(0, dtype=torch.int32, device=dev))
                      continue
                  if ch[0] == "mq":
                      assert not sliced and S % (2 * ch[2]) == 0 and KB % ch[4] == 0 and (ch[3] % ch[4] == 0 or ch[4] % ch[3] == 0) and KB // ch[4] >= (ch[8] if len(ch) > 8 else 1)
                      assert ch[5] % max(1, ch[3] // ch[4]) == 0, "mq: NS % (P / Q)"
                      if key not in st["plans"]:
                          skey_ = f"{name}_mq_{ch[2]}_{ch[4]}_{ch[6]}"
                          if skey_ not in st:
                              st[skey_] = mq_pack(st[name + "_units"], S * 16, KB, ch[2], ch[4], ch[6])
                          s_ = ch[8] if len(ch) > 8 else 1
                          ekey_ = f"{name}_mqr_{ch[2]}_{ch[3]}_{s_}_{ch[4]}"
                          if ekey_ not in st:
                              el_ = mq_records8(S * 16, KB * 64, st[name + "_base"], r_, c_, h_, ch[2], ch[3], s_, ch[4])
                              assert el_ is not None, "mq: more than 32 escapes in one warp"
                              st[ekey_] = (el_.to(dev), torch.zeros(0, dtype=torch.int32, device=dev))
                          st["plans"][key] = (st[skey_],) + st[ekey_]
                      continue
                  if ch[0] == "wqxp":
                      assert not sliced and ch[3] in (4, 6) and ch[4] & 131072
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu2" not in st:
                              st[f"{name}_wqu2"] = wg_units(st[name + "_nunits"], 2)
                          gw_ = 2 if ch[4] & 262144 else 1
                          starts_ = wqxp_starts(KB, ch[3], ch[5])
                          skey_ = f"{name}_wqx_" + "_".join(map(str, starts_)) + f"_g{gw_}"
                          if skey_ not in st:
                              st[skey_] = wqg_stream(st[f"{name}_wqu2"], starts_, gw_)
                          bkey_ = f"{name}_wqxp{ch[3]}"
                          if bkey_ not in st:   # LL staging + per-CTA call ticks: zeroed once, persistent (epoch 0 never matches)
                              rt_ = w.shape[0] // 128
                              st[bkey_] = (torch.zeros(rt_ * 4 * (ch[3] // 2 - 1) * 8192, dtype=torch.float32, device=dev),
                                           torch.zeros(rt_ * (ch[3] + 16), dtype=torch.int32, device=dev))
                          st["plans"][key] = (st[skey_], plan_wqx(S, KB, starts_, r_, c_, h_).to(dev),
                                              torch.tensor(starts_, dtype=torch.int64)) + st[bkey_]
                      continue
                  if ch[0] == "wqx64":
                      assert not sliced and ch[3] in (1, 2) and w.shape[0] % 64 == 0
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu1" not in st:
                              st[f"{name}_wqu1"] = wg_units(st[name + "_nunits"], 1)
                          gw_ = 2 if ch[4] & 262144 else 1
                          starts_ = wqg_starts(KB, ch[3], 2, 0)
                          skey_ = f"{name}_wqx64_" + "_".join(map(str, starts_)) + f"_g{gw_}"
                          if skey_ not in st:
                              st[skey_] = wqg_stream(st[f"{name}_wqu1"], starts_, gw_)
                          st["plans"][key] = (st[skey_], plan_wqx(S, KB, starts_, r_, c_, h_, NCW=4).to(dev),
                                              torch.tensor(starts_, dtype=torch.int64))
                          if "wqx_dumf" not in st:
                              st["wqx_dumf"] = torch.zeros(1, dtype=torch.float32, device=dev)
                              st["wqx_dumi"] = torch.zeros(1, dtype=torch.int32, device=dev)
                      continue
                  if ch[0] == "wqx":
                      assert not sliced
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu2" not in st:
                              st[f"{name}_wqu2"] = wg_units(st[name + "_nunits"], 2)
                          gw_ = 2 if ch[4] & 262144 else 1
                          if ch[3] >= 3:   # GX: even k-block counts per rank (the last ranks take the remainder)
                              h2_ = KB // 2
                              cnt_ = [2 * (((r + 1) * h2_) // ch[3] - (r * h2_) // ch[3]) for r in range(ch[3])]
                              starts_ = [0]
                              for c_x in cnt_: starts_.append(starts_[-1] + c_x)
                              assert starts_[-1] == KB and min(cnt_) >= 4
                              if f"{name}_wqxg{ch[3]}" not in st:
                                  rt_ = w.shape[0] // 128
                                  st[f"{name}_wqxg{ch[3]}"] = (torch.zeros(rt_ * ch[3] * 16384, dtype=torch.float32, device=dev),
                                                               torch.zeros(3 * rt_ * ch[3], dtype=torch.int32, device=dev))
                          else:
                              starts_ = wqg_starts(KB, ch[3], 2, 0)
                          skey_ = f"{name}_wqx_" + "_".join(map(str, starts_)) + f"_g{gw_}"
                          if skey_ not in st:
                              st[skey_] = wqg_stream(st[f"{name}_wqu2"], starts_, gw_)
                          st["plans"][key] = (st[skey_], plan_wqx(S, KB, starts_, r_, c_, h_).to(dev),
                                              torch.tensor(starts_, dtype=torch.int64))
                          if "wqx_dumf" not in st:   # stg / sync are used only by S = 4
                              st["wqx_dumf"] = torch.zeros(1, dtype=torch.float32, device=dev)
                              st["wqx_dumi"] = torch.zeros(1, dtype=torch.int32, device=dev)
                      continue
                  if ch[0] == "wq":
                      assert not sliced
                      # known-unsafe shapes of the wq kernel: ring sizes not a multiple of KQ (a fast K phase can pass a
                      # stale mbarrier parity -> launch failure), UB=2 with KQ=4 (wrong results)
                      _gw = 1 << (ch[12] if len(ch) > 12 else 0)
                      assert not (ch[7] > 1 and ((ch[4] * _gw) % ch[7] or ch[5] % ch[7])), "wq: ring % KQ"
                      assert _gw == 1 or (len(ch) > 8 and ch[8] and not (len(ch) > 11 and ch[11])), "wq chunked W: SO, no RI"
                      assert not ((ch[6] % 20) >= 10 and (ch[6] % 20) // 10 == 1 and ch[7] > 1), "wq: UB2 + KQ > 1"
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu{ch[2]}" not in st:
                              st[f"{name}_wqu{ch[2]}"] = wg_units(st[name + "_nunits"], ch[2])
                          if len(ch) > 8 and ch[8] and f"{name}_wqu{ch[2]}_so{ch[3]}" not in st:
                              st[f"{name}_wqu{ch[2]}_so{ch[3]}"] = wq_stream(st[f"{name}_wqu{ch[2]}"], KB, ch[3])
                          if _gw > 1 and f"{name}_wqu{ch[2]}_so{ch[3]}_g{ch[12]}" not in st:
                              # chunked stream order [KBm / GW][G][GW][WB]: a CTA's GW consecutive k-blocks contiguous
                              so_ = st[f"{name}_wqu{ch[2]}_so{ch[3]}"]
                              assert all((((r_k + 1) * KB) // ch[3] - (r_k * KB) // ch[3]) % _gw == 0 for r_k in range(ch[3])), "wq chunked W: KBc % GW"
                              st[f"{name}_wqu{ch[2]}_so{ch[3]}_g{ch[12]}"] = so_.view(so_.shape[0] // _gw, _gw, so_.shape[1], so_.shape[2]).permute(0, 2, 1, 3).contiguous()
                          try:
                              st["plans"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7]).to(dev)
                              if len(ch) > 11 and ch[11]:   # RI: [G][tile 0 + records], then k-blocks 1.. [KB - 1][G][WB]
                                  assert len(ch) > 8 and ch[8], "wq RI needs SO"
                                  so_ = st[f"{name}_wqu{ch[2]}_so{ch[3]}"]
                                  G_ = so_.shape[1]
                                  rec_ = st["plans"][key].contiguous().view(torch.uint8).view(G_, -1).to(so_.device)
                                  st[f"{name}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] = torch.cat(
                                      [torch.cat([so_[0], rec_], dim=1).flatten(), so_[1:].flatten()]).contiguous()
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
                          if (ch[2] >> 3) & 1:   # VE records
                              st["plans"][key] = plan_r8_ve(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"], c8["lb"]).to(dev)
                              if (ch[2] >> 5) & 1 and name + f"_r8ri{ch[1]}" + sfx not in st:   # RI: [S8][NW][KU 1536 + 64]
                                  u8_ = st[name + "_r8u" + sfx].view(c8["S8"], ch[1], -1)
                                  r8r_ = st["plans"][key].contiguous().view(torch.uint8).view(c8["S8"], ch[1], 64).to(u8_.device)
                                  st[name + f"_r8ri{ch[1]}" + sfx] = torch.cat([u8_, r8r_], dim=2).contiguous()
                          else:
                              st["plans"][key] = plan_r8(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"]).to(dev)
                      except AssertionError as e:
                          print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                  elif ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 21) & 1:   # 11-bit units (F11)
                      assert not sliced
                      WK_, CS_ = ch[3], ch[4]
                      WR_ = 1 << ((ch[5] >> 11) & 3)
                      KU_ = KB // CS_ // WK_
                      sh_ = bool((ch[5] >> 30) & 1)   # F11S: shifted exponent pairing
                      ck_ = name + ("_c11s" if sh_ else "_c11")
                      if ck_ not in st:
                          st[ck_] = compress11(w, shift=sh_)
                          st[name + ("_base11s" if sh_ else "_base11")] = st[ck_]["base"]
                      c11_ = st[ck_]
                      uk = f"{name}_rdu11{'s' if sh_ else ''}_{WK_}_{CS_}_{WR_}"
                      if uk not in st:
                          st[uk] = c11_["units"].view(S // WR_, WR_, CS_, WK_, KU_, 1408).permute(4, 0, 2, 3, 1, 5).reshape(KU_, S * CS_ * WK_, 1408).contiguous()
                      blk_, rs_ = plan_rd11(S, KB, WK_, CS_, WR_, c11_)
                      st["plans"][key] = (blk_.to(dev), rs_)
                  elif ch[0] in ("rd", "rx"):
                      al_ = ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 55) & 1
                      comp_, sfa_, rv_ = comp, "", (r_, c_, h_, l_)
                      if al_:   # ALN: units and records of the aligned W 2^k encoding
                          if name + "_alc" not in st:
                              st[name + "_alc"] = compress_bf16_al(w)
                          comp_, sfa_ = st[name + "_alc"], "_al"
                          ka_ = comp_["rows"].cpu() < Sl * 16
                          rv_ = (comp_["rows"].cpu()[ka_], comp_["cols"].cpu()[ka_], comp_["hb"].cpu()[ka_], comp_["lb"].cpu()[ka_])
                      WK_, CS_ = ch[3], ch[4]
                      KU_ = KB // CS_ // WK_
                      assert KU_ * CS_ * WK_ == KB
                      WR_ = ch[5] if ch[0] == "rx" else 1 << (((ch[5] if len(ch) > 5 else 0) >> 11) & 3)
                      assert Sl % WR_ == 0
                      uk = f"{name}_rdu_{WK_}_{CS_}_{WR_}" + ("_s" if sliced else "") + sfa_
                      if uk not in st:   # global warp ((strip group CS + rank) WK + wk) WR + wr holds strip group WR + wr
                          st[uk] = comp_["units"][:Sl].view(Sl // WR_, WR_, CS_, WK_, KU_, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()
                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 24) & 1:   # BQ: 132 CTAs, extra-strip pieces
                          assert name == "qkv_gate" and not sliced and WK_ == 16 and CS_ == 1 and WR_ == 1 and S == 144
                          ka2_ = rv_[0] < 132 * 16
                          pm_ = plan_rd_ve(132, KB, WK_, CS_, rv_[0][ka2_], rv_[1][ka2_], rv_[2][ka2_], rv_[3][ka2_], 1, by_unit=bool((ch[5] >> 43) & 1))
                          bu_, bp_ = bq_build(comp_, rv_[0], rv_[1], rv_[2], rv_[3], WK_, KB, pm_)
                          st[uk + "_bq"] = bu_
                          st["plans"][key] = bp_
                      elif ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records
                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, *rv_, WR_, by_unit=bool((ch[5] >> 43) & 1)).to(dev)
                          vk_ = "_veis" if (ch[5] >> 43) & 1 else "_vei"
                          if (ch[5] >> 33) & 1 and uk + vk_ not in st:   # VEI stream: [G][unit 0 + 64 record bytes], units 1..
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + vk_] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()
                      else:
                          pr_ = plan_rd(Sl, KB, WK_, CS_, *rv_, WR_)[:, :, 0]
                          assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                          st["plans"][key] = pr_[:, :16].contiguous().to(dev)   # RD_ER4 + RD_ESR=16: word0, 16 slots per warp
                          if ch[0] == "rx" and len(ch) > 6 and ch[6] and uk + "_vei" not in st:   # rx inline records
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()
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
              except Exception as e_:   # this candidate cannot be prepared here: the tuner skips it
                  print(f"[tune] {name} {ch} skipped in preparation: {str(e_)[:80]}", flush=True)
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
            if ch[0] == "rqf" and f"router_rqf_{ch[1]}_{ch[2]}" not in st:
                st[f"router_rqf_{ch[1]}_{ch[2]}"] = pack_f32(r, ch[1], ch[2])
            if ch[0] in ("rqz1", "rqzc", "rqzs") and ("router", ch) not in st["plans"]:
                try:   # 13-bit window check fails -> the candidate is skipped (the tuner falls back to the others)
                    nz_ = (ch[0] == "rqz1" and ch[2] & 4) or (ch[0] == "rqzc" and not ch[5] & (64 | 128 | 8192))
                    if nz_ and "router_nz" not in st:   # zero-free split for the candidates without zero codes
                        st["router_nz"] = split_nz(r)
                    hn_, ln_ = st["router_nz"] if nz_ else (hi, lo)
                    if ch[0] == "rqz1":
                        st["plans"][("router", ch)] = pack_z1(hn_, ln_, ch[1], bool(ch[2] & 1), not nz_)
                    elif ch[0] == "rqzc":
                        st["plans"][("router", ch)] = pack_z13(hn_, ln_, ch[2], ch[3], ch[6], not nz_, bool(ch[5] & 8192))
                    else:
                        st["plans"][("router", ch)] = pack_zs(hi, lo, ch[3], ch[4], bool(ch[6] & 8192))
                except (ValueError, AssertionError) as e:
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
            if ch[0] == "rrz" and ("router", ch) not in st["plans"]:
                try:
                    st["plans"][("router", ch)] = pack_z13(hi, lo, ch[2], ch[3], 1, bool(ch[5] & 128))
                except (ValueError, AssertionError) as e:   # these weights do not fit the 13-bit window: skip
                    print(f"[tune] router {ch} skipped: {e}", flush=True)
            if ch[0] == "rtws" and f"router_pk{ch[2]}" not in st:
                NC_ = ch[2]
                st[f"router_pk{NC_}"] = torch.stack([hi.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
                st["router_empty"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
            if ch[0] in ("rtw", "rtwp", "rtws") and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtwp" and f"router_pk{ch[2]}" not in st:
                NC_ = ch[2]
                st[f"router_pk{NC_}"] = torch.stack([hi.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC_, NC_, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
                st["router_empty"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
            if ch[0] == "rtx" and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs (src/rtx.cu zeroing protocol)
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] == "rtx" and ch[2] and "router_pkx" not in st:
                # [8 expert tiles][128 k-blocks][4 groups][hi 8 rows | lo 8 rows][64 k]: rows 16 g + q / 16 g + 8 + q
                # are the hi / lo of expert 8 g + q (one thread holds both accumulators)
                st["router_pkx"] = torch.stack([hi.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4), lo.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4)], dim=3).contiguous().view(-1, 64).to(dev)
            if ch[0] in ("rtz", "rtzy") and ch not in st.setdefault("rtw_sync", {}):
                # per-configuration call counters (one per CTA) and tile epochs (src/rtz.cu zeroing protocol)
                st["rtw_sync"][ch] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
            if ch[0] in ("rtz", "rtzy") and "router_pkz" not in st:
                # [8 m64 tiles][128 k-blocks][64 rows][64 k]: tile row 16 w + 8 h + g = (h ? lo : hi) of expert 32 tile + 8 w + g
                st["router_pkz"] = torch.stack([hi.view(8, 4, 8, 128, 64), lo.view(8, 4, 8, 128, 64)], dim=2).permute(0, 4, 1, 2, 3, 5).contiguous().view(-1).to(dev)
            if ((ch[0] == "rtc2") or (ch[0] == "rtx" and not ch[2])) and "router_pk64" not in st:
                st["router_pk64"] = torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64).to(dev)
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
        if not ok:   # no candidate runs here: kernel_fn falls back to torch for this shape
            print(f"[tune] {layer} m={b}: no working candidate -> torch", flush=True)
            continue
        ts = _time(gs)
        top = sorted(range(len(ok)), key=lambda i: ts[i])[:5]   # 2nd round: the 5 fastest (many near-tied twins)
        if len(top) > 1:
            ts2 = _time([gs[i] for i in top], reps=301)
            best = ok[top[min(range(len(top)), key=lambda j: ts2[j])]]
            fin = " | 2nd: " + " ".join(f"{ts2[j] * 1e3:.2f}" for j in range(len(top)))
        else:
            best, fin = ok[top[0]], ""
        st["choice"][(layer, b)] = best
        print(f"[tune] {layer} m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + fin + f" -> {best}", flush=True)
        del gs, outs
    try:   # H200 cluster co-residency of a 1-CTA/SM footprint (diagnostic log line only)
        _oc = _get_ext().occ_info(384, 200 << 10)
        print("[occ] " + torch.cuda.get_device_name() + " clusters (384 thr, 200 KB): " + " ".join(f"{i + 1}:{n}" for i, n in enumerate(_oc)), flush=True)
    except Exception as _e:
        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    b = _bucket(m)
    ch = st["choice"].get((layer, b)) if b is not None else None
    if ch is not None and ch[0] == "lt" and m != b:   # pinned cuBLASLt configs only at the m they were tuned for
        ch = None
    if ch is not None and ch[0] == "dg" and layer == "qkv_gate" and m <= 76:   # dg's 128-token tiles lose to cuBLAS there
        ch = None
    if ch is None:
        if layer == "router":
            acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
            return acc
        return x @ st[layer][:n].T
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _run(st, layer, ch, x, out)
    return out
