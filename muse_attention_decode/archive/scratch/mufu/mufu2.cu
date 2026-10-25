// Single-warp (per SMSP) MUFU.EX2 throughput for different code shapes. 132 CTAs x (32 * warps) threads.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#define DEVI __device__ __forceinline__
DEVI float ex2(float x) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
DEVI float ex2nv(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
template <int MODE>
__global__ void k(int iters, float cs, float nm, float* out, long long* cyc) {
  float s[32];
  for (int i = 0; i < 32; i++) s[i] = (threadIdx.x + i) * 0.001f;
  float acc = 0.f;
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    float e[32];
    if (MODE == 0) {          // pure MUFU on independent registers (volatile asm keeps order)
      #pragma unroll
      for (int i = 0; i < 32; i++) e[i] = ex2(s[i]);
    } else if (MODE == 1) {   // FFMA + MUFU, non-volatile (compiler schedules freely)
      #pragma unroll
      for (int i = 0; i < 32; i++) e[i] = ex2nv(fmaf(s[i], cs, nm));
    } else if (MODE == 2) {   // FFMA all first, then MUFU all (non-volatile)
      float x[32];
      #pragma unroll
      for (int i = 0; i < 32; i++) x[i] = fmaf(s[i], cs, nm);
      #pragma unroll
      for (int i = 0; i < 32; i++) e[i] = ex2nv(x[i]);
    } else {                  // 64 elements per iteration (two tiles' worth), non-volatile
      float f[32];
      #pragma unroll
      for (int i = 0; i < 32; i++) { e[i] = ex2nv(fmaf(s[i], cs, nm)); f[i] = ex2nv(fmaf(s[i], cs, nm + 1.f)); }
      #pragma unroll
      for (int i = 0; i < 32; i++) e[i] += f[i];
    }
    #pragma unroll
    for (int i = 0; i < 32; i++) acc += e[i];
    #pragma unroll
    for (int i = 0; i < 32; i++) s[i] += 1e-7f;
  }
  long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
int main() {
  float* out; long long* cyc; cudaMalloc(&out, 132 * 1024 * 4); cudaMalloc(&cyc, 132 * 8);
  const int iters = 2000;
  const char* names[4] = {"pure mufu (volatile)", "ffma+mufu", "ffma all, then mufu", "64 el/iter"};
  for (int mode = 0; mode < 4; mode++)
    for (int warps = 4; warps <= 16; warps *= 2) {
      auto fn = mode == 0 ? k<0> : mode == 1 ? k<1> : mode == 2 ? k<2> : k<3>;
      fn<<<132, 32 * warps>>>(iters, 0.18f, -3.f, out, cyc);
      cudaDeviceSynchronize();
      long long h[132]; cudaMemcpy(h, cyc, sizeof(h), cudaMemcpyDeviceToHost);
      double elems = (double)iters * 32 * 32 * warps * (mode == 3 ? 2 : 1);
      printf("%-24s %2d warps/SM: %6.2f MUFU el/clk/SM\n", names[mode], warps, elems / h[0]);
    }
  return 0;
}
