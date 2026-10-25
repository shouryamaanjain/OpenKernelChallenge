// MUFU exp throughput, f32 vs f16x2, inputs updated every iteration (no constant folding / reuse).
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
template <int MODE>
__global__ void k(int iters, float* out, long long* cyc) {
  float s[32]; __half2 h[32];
  for (int i = 0; i < 32; i++) { s[i] = -(threadIdx.x % 97 + i) * 0.01f; h[i] = __floats2half2_rn(s[i], s[i] - 0.5f); }
  const __half2 step = __floats2half2_rn(1e-3f, 1e-3f);
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    if (MODE == 0) {
      #pragma unroll
      for (int i = 0; i < 32; i++) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s[i])); s[i] = fmaf(r, -1e-6f, s[i]); }
    } else {
      #pragma unroll
      for (int i = 0; i < 32; i++) { uint32_t r, x = *reinterpret_cast<uint32_t*>(&h[i]); asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
        h[i] = __hfma2(*reinterpret_cast<__half2*>(&r), step, h[i]); }
    }
  }
  long long t1 = clock64();
  float acc = 0.f;
  for (int i = 0; i < 32; i++) acc += s[i] + __low2float(h[i]);
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
int main() {
  float* out; long long* cyc; cudaMalloc(&out, 132 * 1024 * 4); cudaMalloc(&cyc, 132 * 8);
  const int iters = 2000;
  for (int mode = 0; mode < 2; mode++)
    for (int warps = 4; warps <= 16; warps *= 2) {
      auto fn = mode == 0 ? k<0> : k<1>;
      fn<<<132, 32 * warps>>>(iters, out, cyc); cudaDeviceSynchronize();
      fn<<<132, 32 * warps>>>(iters, out, cyc); cudaDeviceSynchronize();
      long long hc[132]; cudaMemcpy(hc, cyc, sizeof(hc), cudaMemcpyDeviceToHost);
      long long mx = 0; for (int b = 0; b < 132; b++) mx = hc[b] > mx ? hc[b] : mx;
      double elems = (double)iters * 32 * 32 * warps * (mode == 1 ? 2 : 1);
      printf("%s %2d warps/SM: %6.2f exp elements/clk/SM\n", mode == 0 ? "f32  " : "f16x2", warps, elems / mx);
    }
  return 0;
}
