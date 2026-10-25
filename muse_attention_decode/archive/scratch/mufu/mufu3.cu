// Throughput of MUFU.EX2 F32 vs f16x2 (ex2.approx.f16x2) per SM per clock, 2 warps per SMSP.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define DEVI __device__ __forceinline__
template <int MODE>
__global__ void k(int iters, float* out, long long* cyc) {
  float s[32]; uint32_t h[32];
  for (int i = 0; i < 32; i++) { s[i] = -(threadIdx.x + i) * 0.001f; __half2 v = __floats2half2_rn(s[i], s[i] * 0.5f); h[i] = *reinterpret_cast<uint32_t*>(&v); }
  float acc = 0.f; uint32_t hacc = 0;
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    if (MODE == 0) {
      #pragma unroll
      for (int i = 0; i < 32; i++) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s[i])); acc += r; }
    } else {
      #pragma unroll
      for (int i = 0; i < 32; i++) { uint32_t r; asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(h[i])); hacc ^= r; }
    }
  }
  long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc + (float)hacc;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
int main() {
  float* out; long long* cyc; cudaMalloc(&out, 132 * 1024 * 4); cudaMalloc(&cyc, 132 * 8);
  const int iters = 4000;
  for (int mode = 0; mode < 2; mode++)
    for (int warps = 4; warps <= 16; warps *= 2) {
      auto fn = mode == 0 ? k<0> : k<1>;
      fn<<<132, 32 * warps>>>(iters, out, cyc); cudaDeviceSynchronize();
      long long hc[132]; cudaMemcpy(hc, cyc, sizeof(hc), cudaMemcpyDeviceToHost);
      double elems = (double)iters * 32 * 32 * warps * (mode == 1 ? 2 : 1);
      printf("%s %2d warps/SM: %6.2f exp elements/clk/SM\n", mode == 0 ? "f32  " : "f16x2", warps, elems / hc[0]);
    }
  return 0;
}
