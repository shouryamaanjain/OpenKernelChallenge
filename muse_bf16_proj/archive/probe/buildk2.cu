// Build-up kernels for locating the skinny-kernel overhead (MT=1, m=1, strip-aligned whole strips).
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
template <int STEP, int U, int BATCH, int PADKB = 0>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* out,
                                              int S, int KB, int kbs, uint32_t base4, unsigned* sink) {
  __shared__ float wsl[16][8][16];
  __shared__ float pad[PADKB > 0 ? PADKB * 256 : 1];
  if (PADKB > 0 && threadIdx.x == 0) pad[blockIdx.x % (PADKB > 0 ? PADKB * 256 : 1)] = 1.f;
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
      out[((beg >> kbs) + sg) * 16 + r] = __float2bfloat16(v + (PADKB > 0 ? pad[1] * 0.f : 0.f));
    }
  } else {
    if (STEP >= 2) xx = __float_as_uint(acc[0] + acc[1] + acc[2] + acc[3]);
    if (xx == 0x12345678u) sink[0] = xx + (PADKB > 0 ? (unsigned)pad[3] : 0u);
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
#define BKP(s, u, b, pk) if (step == s + 100 * pk && U == u && batch == b) { bk::kern<s, u, b, pk><<<132, 512, 0, st>>>(wp, xp, op, S, KB, kbs, b4, sk); return; }
  BK(0, 2, 0) BK(0, 4, 0) BK(0, 2, 1) BK(0, 4, 1)
  BK(2, 2, 0) BK(2, 4, 0) BK(2, 2, 1) BK(2, 4, 1)
  BK(4, 2, 0) BK(4, 3, 0) BK(4, 4, 0) BK(4, 2, 1) BK(4, 4, 1)
  BKP(4, 2, 1, 32) BKP(4, 4, 1, 32) BKP(4, 2, 1, 16) BKP(4, 4, 1, 16) BKP(0, 4, 1, 32)
  TORCH_CHECK(false, "bad build config");
}
