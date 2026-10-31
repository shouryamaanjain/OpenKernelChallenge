// Half-strip toy (timing only, random 12-bit-sized units): CTA = 8 rows x the whole K (W as the mma A operand, rows
// 8..15 of the fragment zero, so no cross-CTA sum), NW warps split K, unit = 8 rows x 64 k = 768 B (lane: 16 low bytes +
// 8 code bytes). MODE 0 static, 1 stream, 7 static + VE-like post-loop pass (2 records, 2 x gathers, one mma),
// 10 = full-strip reference (16 rows, 1536 B units, rd-like) static, 11 = full-strip stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace tq4 {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV uint2 ldw2(const void* p) { uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DEV uint4 ldx(const void* p) { uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) { uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t)); if ((t & (uint32_t)m) == 0x7fffffffu) never(); }
template <bool FULL> struct U { uint4 w0; uint4 w1; uint4 w2; uint4 xa, xb; };
template <bool FULL>
DEV void load_unit(U<FULL>& u, const uint8_t* w, const __nv_bfloat16* xk, int unit, int sidx, int nstream, int lane) {
  constexpr int UB = FULL ? 1536 : 768;
  const uint8_t* p = w + ((size_t)unit * nstream + sidx) * UB;
  if constexpr (FULL) { u.w0 = ldw(p + lane * 16); u.w1 = ldw(p + 512 + lane * 16); u.w2 = ldw(p + 1024 + lane * 16); }
  else { u.w0 = ldw(p + lane * 16); const uint2 c = ldw2(p + 512 + lane * 8); u.w2 = make_uint4(c.x, c.y, 0u, 0u); u.w1 = make_uint4(0u, 0u, 0u, 0u); }
  const __nv_bfloat16* q = xk + unit * 64 + (lane & 3) * 16; u.xa = ldx(q); u.xb = ldx(q + 8);
}
template <bool FULL>
DEV void proc_unit(const U<FULL>& u, float* acc, int lane) {
  const uint32_t B = 0x38383838u;
  const bool tok0 = (lane >> 2) == 0;
  const uint32_t xw[8] = {u.xa.x, u.xa.y, u.xa.z, u.xa.w, u.xb.x, u.xb.y, u.xb.z, u.xb.w};
  const uint32_t L[4] = {u.w0.x, u.w0.y, u.w0.z, u.w0.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    uint32_t a[4];
    if constexpr (FULL) {
      const uint32_t L8[4] = {u.w1.x, u.w1.y, u.w1.z, u.w1.w};
      const uint32_t N[4] = {u.w2.x, u.w2.y, u.w2.z, u.w2.w};
      const uint32_t X = N[s];
      const uint32_t HG = (X & 0x87878787u) + B, HG8 = (__funnelshift_r(X, X, 4) & 0x87878787u) + B;
      a[0] = prmt(L[s], HG, 0x5140); a[1] = prmt(L8[s], HG8, 0x5140); a[2] = prmt(L[s], HG, 0x7362); a[3] = prmt(L8[s], HG8, 0x7362);
    } else {
      // 4 code nibbles per step: byte b of code word (s >> 1), nibble (s & 1)
      const uint32_t X = s < 2 ? u.w2.x : u.w2.y;
      const uint32_t HG = (((s & 1) ? (X >> 4) : X) & 0x07070707u) + B + (X & 0x80808080u);
      a[0] = prmt(L[s], HG, 0x5140); a[1] = 0u; a[2] = prmt(L[s], HG, 0x7362); a[3] = 0u;
    }
    const uint32_t b0 = tok0 ? xw[2 * s] : 0u, b1 = tok0 ? xw[2 * s + 1] : 0u;
    mma16816(acc, a, b0, b1);
  }
}
template <int NW, int MODE, bool FULL, int MINB = 1>
__global__ void __launch_bounds__(NW * 32, MINB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ out, int nstrip, int NU, int m, const uint32_t* __restrict__ esc) {
  __shared__ float red[NW][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, strip = blockIdx.x;
  const int nstream = nstrip * NW, sidx = blockIdx.x * NW + warp;
  const int KU = NU / NW, kb0 = warp * KU;
  const __nv_bfloat16* xk = x + (size_t)kb0 * 64;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  U<FULL> q;
  load_unit<FULL>(q, w, xk, 0, sidx, nstream, lane);
  uint32_t rw = 0xFFFFFFFFu;
  if constexpr (MODE == 7) rw = esc[(size_t)sidx * 32 + lane];
  order_point(m);
  for (int j = 0; j < KU; j++) {
    if constexpr (MODE == 1) acc[0] += __int_as_float((int)(q.w0.x ^ q.w1.y ^ q.w2.x ^ q.xa.x) & 0x0F0F0F0F);
    else proc_unit<FULL>(q, acc, lane);
    if (j + 1 < KU) load_unit<FULL>(q, w, xk, j + 1, sidx, nstream, lane);
    order_point(m);
  }
  if constexpr (MODE == 7) {
    const uint32_t r0 = __shfl_sync(0xffffffffu, rw, 0), r1 = __shfl_sync(0xffffffffu, rw, 1);
    if (r0 != 0xFFFFFFFFu) {
      unsigned short xa = 0, xb = 0;
      if ((lane >> 2) == 0) {
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk + (r0 & 511u)));
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk + (r1 & 511u)));
      }
      uint32_t A[4] = {(lane == (int)(r0 >> 27)) ? r0 : 0u, 0u, (lane == (int)(r1 >> 27)) ? r1 : 0u, 0u};
      mma16816(acc, A, (uint32_t)xa | ((uint32_t)xa << 16), (uint32_t)xb | ((uint32_t)xb << 16));
    }
  }
#pragma unroll
  for (int e = 0; e < 4; e++) red[warp][lane][e] = acc[e];
  __syncthreads();
  if (threadIdx.x < 32) {
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < NW; i++) for (int e = 0; e < 4; e++) v[e] += red[i][threadIdx.x][e];
    const int g = threadIdx.x >> 2, c = threadIdx.x & 3;
    constexpr int R = FULL ? 16 : 8;
    if (c == 0) { out[strip * R + g] = __float2bfloat16(v[0]); if (FULL) out[strip * R + g + 8] = __float2bfloat16(v[2]); }
  }
}
}  // namespace tq4

void tq4_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t NW, int64_t MODE, int64_t FULL, int64_t MINB) {
  const int NU = x.size(0) / 64, nstrip = out.size(0) / (FULL ? 16 : 8);
  auto st = at::cuda::getCurrentCUDAStream();
#define L(nw, md, fu, mb) if (NW == nw && MODE == md && FULL == fu && MINB == mb) { \
    tq4::kern<nw, md, fu, mb><<<nstrip, nw * 32, 0, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), nstrip, NU, 1, (const uint32_t*)esc.data_ptr()); return; }
  L(16, 0, 0, 3) L(16, 1, 0, 3) L(16, 7, 0, 3) L(8, 0, 0, 6) L(8, 7, 0, 6) L(16, 0, 1, 1) L(16, 1, 1, 1) L(16, 7, 1, 1) L(16, 0, 0, 1)
#undef L
  TORCH_CHECK(false, "tq4: no instantiation");
}
