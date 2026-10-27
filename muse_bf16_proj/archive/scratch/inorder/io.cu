// Does an L1-hit / L2-hit load wait behind an earlier DRAM-miss load of the same warp (in-order return)?
// mode 0: hot load only; 1: cold (DRAM) load first, then hot load, consume hot first; 2: same with .cg cold load;
// 3: cold load via cp.async into smem; 4: cold via ld.global (no .nc)
#include <cstdio>
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void k(const uint32_t* __restrict__ cold, const uint32_t* __restrict__ hot, long long* out, int mode, int stride) {
  __shared__ uint32_t sm[1024];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  // warm the hot line into L1 (and L2)
  uint32_t h0; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(h0) : "l"(hot + lane));
  if (h0 == 0xdeadbeef) out[0] = 1;
  __syncwarp();
  long long t0 = clock64();
  uint32_t c = 0, h = 0;
  const uint32_t* cp = cold + ((size_t)(blockIdx.x * 32 + w) * stride) + lane;
  if (mode == 1) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(c) : "l"(cp));
  if (mode == 2) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(c) : "l"(cp));
  if (mode == 3) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t)__cvta_generic_to_shared(sm + threadIdx.x)), "l"(cp) : "memory");
  if (mode == 4) asm volatile("ld.global.u32 %0, [%1];" : "=r"(c) : "l"(cp));
  if (mode == 5) asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(c) : "l"(cp));
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(h) : "l"(hot + lane));
  asm volatile("" :: "r"(h));                 // consume the hot load
  if (h == 0xdeadbeef) out[1] = 1;
  long long t1 = clock64();
  asm volatile("" :: "r"(c));                 // consume the cold load
  if (mode == 3) asm volatile("cp.async.wait_all;" ::: "memory");
  if (c == 0xdeadbeef) out[2] = 1;
  long long t2 = clock64();
  if (lane == 0) { out[(blockIdx.x * 32 + w) * 2 + 8] = t1 - t0; out[(blockIdx.x * 32 + w) * 2 + 9] = t2 - t0; }
}
int main() {
  const int nb = 132, stride = 4096;
  uint32_t *cold, *hot; long long* out;
  cudaMalloc(&cold, (size_t)nb * 32 * stride * 4 + 4096); cudaMalloc(&hot, 4096); cudaMalloc(&out, (nb * 32 * 2 + 8) * 8);
  cudaMemset(cold, 0, (size_t)nb * 32 * stride * 4); cudaMemset(hot, 0, 4096);
  uint32_t* flush; size_t fb = 256ull << 20; cudaMalloc(&flush, fb);
  long long* h = new long long[nb * 32 * 2 + 8];
  const char* names[] = {"hot only", "cold .nc then hot", "cold .cg then hot", "cold cp.async then hot", "cold ld.global then hot", "cold .nc no_allocate then hot"};
  for (int mode = 0; mode < 6; mode++) {
    double s1 = 0, s2 = 0; int n = 0;
    for (int rep = 0; rep < 5; rep++) {
      cudaMemset(flush, rep, fb);   // evict L2
      cudaDeviceSynchronize();
      k<<<nb, 1024>>>(cold, hot, out, mode, stride);
      cudaDeviceSynchronize();
      cudaMemcpy(h, out, (nb * 32 * 2 + 8) * 8, cudaMemcpyDeviceToHost);
      for (int i = 0; i < nb * 32; i++) { s1 += h[i * 2 + 8]; s2 += h[i * 2 + 9]; n++; }
    }
    printf("%-32s hot ready %7.0f clk   cold ready %7.0f clk\n", names[mode], s1 / n, s2 / n);
  }
  printf("%s\n", cudaGetErrorString(cudaGetLastError()));
}
