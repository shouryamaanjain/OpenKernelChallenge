// Throughput of the softmax element sequence: e = ex2(fma(s, cs, nm)) (+ e4m3 pack per 4), per SM per clock.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#define DEVI __device__ __forceinline__
DEVI float ex2(float x) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
DEVI uint32_t pack4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi; uint32_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  asm volatile("mov.b32 %0, {%1, %2};\n" : "=r"(r) : "h"(lo), "h"(hi));
  return r;
}
template <int MODE>
__global__ void k(int iters, float cs, float nm, uint32_t* out, long long* cyc) {
  float s[32];
  for (int i = 0; i < 32; i++) s[i] = (threadIdx.x + i) * 0.001f;
  uint32_t acc = 0;
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    float e[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) e[i] = ex2(fmaf(s[i], cs, nm));
    if (MODE >= 1) {
      #pragma unroll
      for (int i = 0; i < 32; i += 4) acc ^= pack4(e[i], e[i + 1], e[i + 2], e[i + 3]);
    } else {
      #pragma unroll
      for (int i = 0; i < 32; i++) acc ^= __float_as_uint(e[i]);
    }
    if (MODE == 2) {   // plus the max over the 32 values (FMNMX) and 2 shuffles per row half
      float mx = s[0];
      #pragma unroll
      for (int i = 1; i < 32; i++) mx = fmaxf(mx, s[i]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      acc ^= __float_as_uint(mx);
    }
    #pragma unroll
    for (int i = 0; i < 32; i++) s[i] += 1e-7f;
  }
  long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
int main() {
  uint32_t* out; long long* cyc; cudaMalloc(&out, 132 * 1024 * 4); cudaMalloc(&cyc, 132 * 8);
  const int iters = 2000;
  const char* names[3] = {"ffma+ex2", "ffma+ex2+pack", "ffma+ex2+pack+max"};
  for (int mode = 0; mode < 3; mode++)
    for (int warps = 4; warps <= 32; warps *= 2) {
      auto fn = mode == 0 ? k<0> : mode == 1 ? k<1> : k<2>;
      fn<<<132, 32 * warps>>>(iters, 0.18f, -3.f, out, cyc);
      cudaDeviceSynchronize();
      long long h[132]; cudaMemcpy(h, cyc, sizeof(h), cudaMemcpyDeviceToHost);
      double elems = (double)iters * 32 * 32 * warps;
      printf("%-20s %2d warps/SM: %6.2f elements/clk/SM\n", names[mode], warps, elems / h[0]);
    }
  return 0;
}
