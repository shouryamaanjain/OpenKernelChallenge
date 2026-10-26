# Throughput (elements/clk/SM) of S -> e4m3 P softmax pipelines and their single instructions.
import torch, sys
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
#include <cuda_fp16.h>
__device__ __forceinline__ float ex2f(float x) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) { uint32_t r; asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ uint32_t ex2b2(uint32_t x) { uint32_t r; asm volatile("ex2.approx.ftz.bf16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ uint32_t f2h2(float a, float b) { uint32_t r; asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ uint32_t f2b2(float a, float b) { uint32_t r; asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ uint16_t f2e(float a, float b) { uint16_t r; asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ uint16_t h2e(uint32_t a) { uint16_t r; asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return r; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm volatile("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm volatile("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
// software 2^y for y <= 8.8 (f32 result, ~1e-4 rel): Cody-Waite floor + degree-3 poly + exponent add
__device__ __forceinline__ float ex2poly(float y) {
  y = fmaxf(y, -126.f);
  const float fl = floorf(y);
  const float f = y - fl;
  float p = fmaf(f, 0.0555041086648216f, 0.2402264923172690f);
  p = fmaf(p, f, 0.6931471805599453f);
  p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + ((int)fl << 23));
}
template <int MODE>
__global__ void k(const float* in, uint32_t* out, int iters) {
  float s[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) s[i] = in[(threadIdx.x + i) & 255] * (1.f + 1e-3f * blockIdx.x);
  uint32_t acc = 0;
  const float cs = 0.18f, nm = 1.5f;
  const uint32_t cs2 = 0x31C431C4u, nm2 = 0x3E003E00u;
  for (int it = 0; it < iters; it++) {
    if (MODE == 0) {        // current: FFMA, ex2 f32, cvt e4m3x2.f32 (16 elements)
      uint32_t w[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        float e0 = ex2f(fmaf(s[4*i], cs, nm)), e1 = ex2f(fmaf(s[4*i+1], cs, nm));
        float e2 = ex2f(fmaf(s[4*i+2], cs, nm)), e3 = ex2f(fmaf(s[4*i+3], cs, nm));
        w[i] = (uint32_t)f2e(e1, e0) | ((uint32_t)f2e(e3, e2) << 16);
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc ^= w[i]; s[4*i] = __int_as_float(__float_as_int(s[4*i]) ^ (w[i] & 1)); }
    } else if (MODE == 1) { // FFMA f32, cvt f16x2.f32, ex2 f16x2, cvt e4m3x2.f16x2
      uint32_t w[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t h0 = ex2h2(f2h2(fmaf(s[4*i+1], cs, nm), fmaf(s[4*i], cs, nm)));
        uint32_t h1 = ex2h2(f2h2(fmaf(s[4*i+3], cs, nm), fmaf(s[4*i+2], cs, nm)));
        w[i] = (uint32_t)h2e(h0) | ((uint32_t)h2e(h1) << 16);
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc ^= w[i]; s[4*i] = __int_as_float(__float_as_int(s[4*i]) ^ (w[i] & 1)); }
    } else if (MODE == 2) { // S already f16x2: HFMA2, ex2 f16x2, cvt e4m3x2.f16x2 (16 elements = 8 pairs)
      uint32_t* hs = reinterpret_cast<uint32_t*>(s);
      uint32_t w[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t h0 = ex2h2(hfma2(hs[2*i], cs2, nm2));
        uint32_t h1 = ex2h2(hfma2(hs[2*i+1], cs2, nm2));
        w[i] = (uint32_t)h2e(h0) | ((uint32_t)h2e(h1) << 16);
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc ^= w[i]; hs[2*i] ^= (w[i] & 1); }
    } else if (MODE == 3) { // single: ex2 f32 (16)
      #pragma unroll
      for (int i = 0; i < 16; i++) s[i] = ex2f(s[i]);
    } else if (MODE == 4) { // single: ex2 f16x2 (8 instr = 16 elements)
      uint32_t* hs = reinterpret_cast<uint32_t*>(s);
      #pragma unroll
      for (int i = 0; i < 8; i++) hs[i] = ex2h2(hs[i]);
    } else if (MODE == 5) { // single: ex2 bf16x2 (8 instr = 16 elements)
      uint32_t* hs = reinterpret_cast<uint32_t*>(s);
      #pragma unroll
      for (int i = 0; i < 8; i++) hs[i] = ex2b2(hs[i]);
    } else if (MODE == 6) { // single: cvt e4m3x2.f32 (8 instr = 16 elements)
      #pragma unroll
      for (int i = 0; i < 8; i++) { uint32_t r = f2e(s[2*i], s[2*i+1]); s[2*i] = __int_as_float(__float_as_int(s[2*i]) ^ r); }
    } else if (MODE == 7) { // single: cvt e4m3x2.f16x2 (8 instr = 16 elements)
      uint32_t* hs = reinterpret_cast<uint32_t*>(s);
      #pragma unroll
      for (int i = 0; i < 8; i++) { uint32_t r = h2e(hs[i]); hs[i] ^= r; }
    } else if (MODE == 8) { // single: cvt f16x2.f32 (8 instr = 16 elements)
      #pragma unroll
      for (int i = 0; i < 8; i++) { uint32_t r = f2h2(s[2*i], s[2*i+1]); s[2*i] = __int_as_float(__float_as_int(s[2*i]) ^ r); }
    } else if (MODE == 9) { // software exp f32 (16)
      #pragma unroll
      for (int i = 0; i < 16; i++) s[i] = ex2poly(s[i] * 1e-3f);
    } else if (MODE == 10) { // 75% MUFU + 25% poly, f32 path with e4m3x2.f32 pack (16 elements)
      uint32_t w[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        float e0 = ex2f(fmaf(s[4*i], cs, nm)), e1 = ex2f(fmaf(s[4*i+1], cs, nm));
        float e2 = ex2f(fmaf(s[4*i+2], cs, nm)), e3 = ex2poly(fmaf(s[4*i+3], cs, nm));
        w[i] = (uint32_t)f2e(e1, e0) | ((uint32_t)f2e(e3, e2) << 16);
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc ^= w[i]; s[4*i] = __int_as_float(__float_as_int(s[4*i]) ^ (w[i] & 1)); }
    } else if (MODE == 11) { // bf16x2 path: FFMA f32, cvt bf16x2.f32, ex2 bf16x2, then e4m3 via f32? (bf16->f32 is a shift) 
      uint32_t w[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t h0 = ex2b2(f2b2(fmaf(s[4*i+1], cs, nm), fmaf(s[4*i], cs, nm)));
        uint32_t h1 = ex2b2(f2b2(fmaf(s[4*i+3], cs, nm), fmaf(s[4*i+2], cs, nm)));
        float a0 = __uint_as_float(h0 << 16), a1 = __uint_as_float(h0 & 0xffff0000u);
        float a2 = __uint_as_float(h1 << 16), a3 = __uint_as_float(h1 & 0xffff0000u);
        w[i] = (uint32_t)f2e(a1, a0) | ((uint32_t)f2e(a3, a2) << 16);
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc ^= w[i]; s[4*i] = __int_as_float(__float_as_int(s[4*i]) ^ (w[i] & 1)); }
    } else if (MODE == 12) { // max over 16 f32 (FMNMX)
      float mx = s[0];
      #pragma unroll
      for (int i = 1; i < 16; i++) mx = fmaxf(mx, s[i]);
      s[it & 15] = mx * 0.999f;
    } else if (MODE == 13) { // f16x2 path with HMNMX2 max over 16 elements + HFMA2 + ex2 f16x2 + cvt (full softmax step)
      uint32_t* hs = reinterpret_cast<uint32_t*>(s);
      uint32_t mx = hmax2(hs[0], hs[1]);
      #pragma unroll
      for (int i = 2; i < 8; i++) mx = hmax2(mx, hs[i]);
      uint32_t w[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t h0 = ex2h2(hfma2(hs[2*i], cs2, mx));
        uint32_t h1 = ex2h2(hfma2(hs[2*i+1], cs2, mx));
        w[i] = (uint32_t)h2e(h0) | ((uint32_t)h2e(h1) << 16);
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc ^= w[i]; hs[2*i] ^= (w[i] & 1); }
    } else if (MODE == 14) { // current incl. f32 max: FMNMX over 16 + FFMA + ex2 f32 + cvt e4m3x2.f32
      float mx = s[0];
      #pragma unroll
      for (int i = 1; i < 16; i++) mx = fmaxf(mx, s[i]);
      const float nmx = nm - mx;
      uint32_t w[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        float e0 = ex2f(fmaf(s[4*i], cs, nmx)), e1 = ex2f(fmaf(s[4*i+1], cs, nmx));
        float e2 = ex2f(fmaf(s[4*i+2], cs, nmx)), e3 = ex2f(fmaf(s[4*i+3], cs, nmx));
        w[i] = (uint32_t)f2e(e1, e0) | ((uint32_t)f2e(e3, e2) << 16);
      }
      #pragma unroll
      for (int i = 0; i < 4; i++) { acc ^= w[i]; s[4*i] = __int_as_float(__float_as_int(s[4*i]) ^ (w[i] & 1)); }
    }
  }
  #pragma unroll
  for (int i = 0; i < 16; i++) acc ^= __float_as_uint(s[i]);
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
void run(torch::Tensor in, torch::Tensor out, int64_t mode, int64_t blocks, int64_t threads, int64_t iters) {
  const float* i = in.data_ptr<float>(); uint32_t* o = (uint32_t*)out.data_ptr<int>();
  switch (mode) {
#define C(M) case M: k<M><<<blocks, threads>>>(i, o, iters); break;
    C(0) C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14)
  }
}
"""
m = load_inline("sm_tp2", cpp_sources="void run(torch::Tensor in, torch::Tensor out, int64_t mode, int64_t blocks, int64_t threads, int64_t iters);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
inp = torch.randn(256, device="cuda")
out = torch.zeros(132 * 1024, dtype=torch.int32, device="cuda")
iters = 4096
names = {0: "pipe f32 (FFMA ex2 cvt)", 1: "pipe f32->f16x2 ex2h2", 2: "pipe f16x2 (HFMA2 ex2h2 cvt)", 3: "ex2.f32", 4: "ex2.f16x2",
         5: "ex2.bf16x2", 6: "cvt e4m3x2.f32", 7: "cvt e4m3x2.f16x2", 8: "cvt f16x2.f32", 9: "ex2 poly f32", 10: "pipe f32 75/25 poly",
         11: "pipe bf16x2", 12: "fmax f32", 13: "pipe f16x2 + hmax2", 14: "pipe f32 + fmax"}
for mode in range(15):
    res = []
    for threads in (256, 512, 1024):
        m.run(inp, out, mode, 132, threads, 64); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(inp, out, mode, 132, threads, iters); e1.record(); torch.cuda.synchronize()
        ms = e0.elapsed_time(e1)
        el = 132 * threads * iters * 16
        res.append(el / (ms * 1e-3) / 132 / 1.755e9)
    print(f"{names[mode]:30s} elements/clk/SM: " + "  ".join(f"{r:6.1f}" for r in res))
