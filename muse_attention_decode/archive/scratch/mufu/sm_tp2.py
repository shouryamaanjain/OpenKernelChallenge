# Throughput (elements/clk/SM) of S -> e4m3 P pipelines; all work depends on a loop-carried offset (no hoisting).
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
__device__ __forceinline__ float ex2f(float x) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) { uint32_t r; asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ uint32_t ex2b2(uint32_t x) { uint32_t r; asm volatile("ex2.approx.ftz.bf16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ uint32_t f2h2(float a, float b) { uint32_t r; asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ uint32_t f2e(float a, float b) { uint16_t r; asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ uint32_t h2e(uint32_t a) { uint16_t r; asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return r; }
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm volatile("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm volatile("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float ex2poly(float y) {   // 2^y, y in [-126, 9): floor + degree-3 poly + exponent add
  y = fmaxf(y, -126.f);
  const float fl = floorf(y), f = y - fl;
  float p = fmaf(f, 0.0555041086648216f, 0.2402264923172690f);
  p = fmaf(p, f, 0.6931471805599453f);
  p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + ((int)fl << 23));
}
constexpr int N = 32;   // elements per thread per iteration (like one head's S of a 64x64 tile per thread)
template <int MODE>
__global__ void __launch_bounds__(512, 1) k(const float* in, uint32_t* out, int iters) {
  float s[N];
  #pragma unroll
  for (int i = 0; i < N; i++) s[i] = in[(threadIdx.x * 3 + i) & 255] * 4.f;
  uint32_t acc = 0;
  float nm = 1.5f;
  const float cs = 0.18f;
  for (int it = 0; it < iters; it++) {
    const float nmi = nm + __int_as_float(acc & 1u);   // loop-carried: nothing can be hoisted
    uint32_t w[N / 4];
    if (MODE == 0) {   // current: FFMA + ex2.f32 + cvt e4m3x2.f32 + pack
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const float e0 = ex2f(fmaf(s[4*i], cs, nmi)), e1 = ex2f(fmaf(s[4*i+1], cs, nmi));
        const float e2 = ex2f(fmaf(s[4*i+2], cs, nmi)), e3 = ex2f(fmaf(s[4*i+3], cs, nmi));
        w[i] = f2e(e1, e0) | (f2e(e3, e2) << 16);
      }
    } else if (MODE == 1) {   // FFMA f32 + cvt f16x2.f32 + ex2.f16x2 + cvt e4m3x2.f16x2
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const uint32_t h0 = ex2h2(f2h2(fmaf(s[4*i+1], cs, nmi), fmaf(s[4*i], cs, nmi)));
        const uint32_t h1 = ex2h2(f2h2(fmaf(s[4*i+3], cs, nmi), fmaf(s[4*i+2], cs, nmi)));
        w[i] = h2e(h0) | (h2e(h1) << 16);
      }
    } else if (MODE == 2) {   // S as f16x2 (f16 accumulators): HFMA2 + ex2.f16x2 + cvt e4m3x2.f16x2
      const uint32_t nm2 = f2h2(nmi, nmi), cs2 = 0x31C531C5u;
      const uint32_t* hs = reinterpret_cast<const uint32_t*>(s);
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const uint32_t h0 = ex2h2(hfma2(hs[2*i], cs2, nm2)), h1 = ex2h2(hfma2(hs[2*i+1], cs2, nm2));
        w[i] = h2e(h0) | (h2e(h1) << 16);
      }
    } else if (MODE == 3) {   // 3/4 MUFU, 1/4 poly (f32)
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const float e0 = ex2f(fmaf(s[4*i], cs, nmi)), e1 = ex2f(fmaf(s[4*i+1], cs, nmi));
        const float e2 = ex2f(fmaf(s[4*i+2], cs, nmi)), e3 = ex2poly(fmaf(s[4*i+3], cs, nmi));
        w[i] = f2e(e1, e0) | (f2e(e3, e2) << 16);
      }
    } else if (MODE == 4) {   // 1/2 MUFU, 1/2 poly (f32)
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const float e0 = ex2f(fmaf(s[4*i], cs, nmi)), e1 = ex2poly(fmaf(s[4*i+1], cs, nmi));
        const float e2 = ex2f(fmaf(s[4*i+2], cs, nmi)), e3 = ex2poly(fmaf(s[4*i+3], cs, nmi));
        w[i] = f2e(e1, e0) | (f2e(e3, e2) << 16);
      }
    } else if (MODE == 5) {   // all poly (f32)
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const float e0 = ex2poly(fmaf(s[4*i], cs, nmi)), e1 = ex2poly(fmaf(s[4*i+1], cs, nmi));
        const float e2 = ex2poly(fmaf(s[4*i+2], cs, nmi)), e3 = ex2poly(fmaf(s[4*i+3], cs, nmi));
        w[i] = f2e(e1, e0) | (f2e(e3, e2) << 16);
      }
    } else if (MODE == 6) {   // ex2.f32 alone
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const float e0 = ex2f(s[4*i] + nmi), e1 = ex2f(s[4*i+1] + nmi), e2 = ex2f(s[4*i+2] + nmi), e3 = ex2f(s[4*i+3] + nmi);
        w[i] = __float_as_uint(e0) ^ __float_as_uint(e1) ^ __float_as_uint(e2) ^ __float_as_uint(e3);
      }
    } else if (MODE == 7) {   // ex2.f16x2 alone
      const uint32_t nm2 = f2h2(nmi, nmi);
      const uint32_t* hs = reinterpret_cast<const uint32_t*>(s);
      #pragma unroll
      for (int i = 0; i < N / 4; i++) w[i] = ex2h2(hs[2*i] ^ nm2) ^ ex2h2(hs[2*i+1] ^ nm2);
    } else if (MODE == 8) {   // ex2.bf16x2 alone
      const uint32_t nm2 = f2h2(nmi, nmi);
      const uint32_t* hs = reinterpret_cast<const uint32_t*>(s);
      #pragma unroll
      for (int i = 0; i < N / 4; i++) w[i] = ex2b2(hs[2*i] ^ nm2) ^ ex2b2(hs[2*i+1] ^ nm2);
    } else if (MODE == 9) {   // cvt e4m3x2.f32 alone
      #pragma unroll
      for (int i = 0; i < N / 4; i++) w[i] = f2e(s[4*i] + nmi, s[4*i+1]) | (f2e(s[4*i+2] + nmi, s[4*i+3]) << 16);
    } else if (MODE == 10) {  // MUFU + fmax tile max (current incl. max) 
      float mx = s[0];
      #pragma unroll
      for (int i = 1; i < N; i++) mx = fmaxf(mx, s[i]);
      const float nmx = nmi - mx * cs;
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const float e0 = ex2f(fmaf(s[4*i], cs, nmx)), e1 = ex2f(fmaf(s[4*i+1], cs, nmx));
        const float e2 = ex2f(fmaf(s[4*i+2], cs, nmx)), e3 = ex2f(fmaf(s[4*i+3], cs, nmx));
        w[i] = f2e(e1, e0) | (f2e(e3, e2) << 16);
      }
    } else if (MODE == 11) {  // f16x2 pipe incl. hmax2 tile max
      const uint32_t* hs = reinterpret_cast<const uint32_t*>(s);
      uint32_t mx = hmax2(hs[0], hs[1]);
      #pragma unroll
      for (int i = 2; i < N / 2; i++) mx = hmax2(mx, hs[i]);
      const uint32_t nm2 = f2h2(nmi, nmi) ^ mx, cs2 = 0x31C531C5u;
      #pragma unroll
      for (int i = 0; i < N / 4; i++) {
        const uint32_t h0 = ex2h2(hfma2(hs[2*i], cs2, nm2)), h1 = ex2h2(hfma2(hs[2*i+1], cs2, nm2));
        w[i] = h2e(h0) | (h2e(h1) << 16);
      }
    }
    uint32_t x = 0;
    #pragma unroll
    for (int i = 0; i < N / 4; i++) x ^= w[i];
    acc ^= x;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
void run(torch::Tensor in, torch::Tensor out, int64_t mode, int64_t blocks, int64_t threads, int64_t iters) {
  const float* i = in.data_ptr<float>(); uint32_t* o = (uint32_t*)out.data_ptr<int>();
  switch (mode) {
#define C(M) case M: k<M><<<blocks, threads>>>(i, o, iters); break;
    C(0) C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11)
  }
}
"""
m = load_inline("sm_tp3", cpp_sources="void run(torch::Tensor in, torch::Tensor out, int64_t mode, int64_t blocks, int64_t threads, int64_t iters);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
inp = torch.randn(256, device="cuda")
out = torch.zeros(132 * 1024, dtype=torch.int32, device="cuda")
iters = 2048
names = ["cur f32: FFMA ex2 cvt", "f32->f16x2 ex2h2 cvt", "f16 acc: HFMA2 ex2h2 cvt", "f32 3/4 MUFU 1/4 poly", "f32 1/2 MUFU 1/2 poly",
         "f32 all poly", "ex2.f32 alone", "ex2.f16x2 alone", "ex2.bf16x2 alone", "cvt e4m3x2.f32 alone", "cur f32 + fmax", "f16 acc + hmax2"]
for mode in range(12):
    res = []
    for threads in (128, 256, 512):
        m.run(inp, out, mode, 132, threads, 64); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(inp, out, mode, 132, threads, iters); e1.record(); torch.cuda.synchronize()
        ms = e0.elapsed_time(e1)
        res.append(132 * threads * iters * 32 / (ms * 1e-3) / 132 / 1.755e9)
    print(f"{names[mode]:28s} elements/clk/SM (128/256/512 thr): " + "  ".join(f"{r:6.1f}" for r in res))
