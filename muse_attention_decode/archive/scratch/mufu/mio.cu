// Does concurrent shared-memory traffic (ldmatrix/stmatrix from other warps) slow MUFU.EX2 issue?
// Warps 0..A-1 per SMSP run an exp stream; warps A.. run an ldmatrix.trans + stmatrix loop (like a V transposer).
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
template <int NEXP, int NSM>
__global__ void k(int iters, float* out, long long* cyc) {
  __shared__ __align__(128) uint8_t sm[2][8192];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = i;
  __syncthreads();
  long long t0 = clock64();
  float acc = 0.f;
  if (warp < NEXP * 4) {
    float s[32];
    for (int i = 0; i < 32; i++) s[i] = -(threadIdx.x % 97 + i) * 0.01f;
    for (int it = 0; it < iters; it++) {
      #pragma unroll
      for (int i = 0; i < 32; i++) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s[i])); s[i] = fmaf(r, -1e-6f, s[i]); }
    }
    for (int i = 0; i < 32; i++) acc += s[i];
  } else if (warp < (NEXP + NSM) * 4) {
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm[warp & 1]);
    const uint32_t a = base + (lane & 15) * 64 + (lane >> 4) * 16;
    uint32_t x = 0;
    for (int it = 0; it < iters * 4; it++) {
      uint32_t r0, r1, r2, r3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a + (it & 3) * 1024));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a + 4096 + (it & 3) * 1024), "r"(r0 ^ x), "r"(r1), "r"(r2), "r"(r3) : "memory");
      x += r0;
    }
    acc = (float)x;
  }
  long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
int main() {
  float* out; long long* cyc; cudaMalloc(&out, 132 * 1024 * 4); cudaMalloc(&cyc, 132 * 8);
  const int iters = 2000;
  auto run = [&](auto fn, int nexp, int nsm, const char* name) {
    const int threads = 128 * (nexp + nsm);
    fn<<<132, threads>>>(iters, out, cyc); cudaDeviceSynchronize();
    fn<<<132, threads>>>(iters, out, cyc); cudaDeviceSynchronize();
    long long hc[132]; cudaMemcpy(hc, cyc, sizeof(hc), cudaMemcpyDeviceToHost);
    double elems = (double)iters * 32 * 32 * 4 * nexp;
    printf("%-34s %6.2f exp/clk/SM\n", name, elems / hc[0]);
  };
  run(k<1, 0>, 1, 0, "1 exp warp/SMSP, no smem traffic");
  run(k<1, 1>, 1, 1, "1 exp warp/SMSP + 1 ldsm/stsm warp");
  run(k<2, 0>, 2, 0, "2 exp warps/SMSP, no smem traffic");
  run(k<2, 1>, 2, 1, "2 exp warps/SMSP + 1 ldsm/stsm warp");
  run(k<2, 2>, 2, 2, "2 exp warps/SMSP + 2 ldsm/stsm warps");
  return 0;
}
