// L2->SM bandwidth with hot (L2-resident) data: (A) every SM reads its own distinct slice REP times, (B) every SM reads
// the same slice REP times. 1024 threads x 8 independent 16 B loads in flight per SM. Reports the steady-state rate
// from the difference of REP=R and REP=1 runs (removes launch / first-touch effects).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <stdint.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
__global__ void __launch_bounds__(1024) rd(const uint4* __restrict__ buf, size_t slice_vec, int same, int rep, unsigned long long* sink) {
  const uint4* b = buf + (same ? 0 : (size_t)blockIdx.x * slice_vec);
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (int r = 0; r < rep; r++)
    for (size_t base = threadIdx.x; base < slice_vec; base += 1024 * 8) {
      uint4 v[8];
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const size_t i = base + u * 1024;
        if (i < slice_vec) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(b + i));
        else v[u] = make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int u = 0; u < 8; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; acc.z ^= v[u].z; acc.w ^= v[u].w; }
    }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) atomicAdd(sink, 1ull);
}
int main(int argc, char** argv) {
  const int KB = argc > 1 ? atoi(argv[1]) : 128;   // slice per SM
  int nsm; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
  const size_t slice_vec = (size_t)KB * 1024 / 16;
  uint4* buf; CK(cudaMalloc(&buf, slice_vec * 16 * nsm)); CK(cudaMemset(buf, 1, slice_vec * 16 * nsm));
  unsigned long long* sink; CK(cudaMalloc(&sink, 8));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  for (int same = 0; same < 2; same++) {
    float t[2];
    const int reps[2] = {2, 22};
    for (int it = 0; it < 3; it++)
      for (int k = 0; k < 2; k++) {
        rd<<<nsm, 1024>>>(buf, slice_vec, same, 2, sink);   // warm
        cudaEventRecord(a); rd<<<nsm, 1024>>>(buf, slice_vec, same, reps[k], sink); cudaEventRecord(b);
        CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&t[k], a, b);
        if (k == 1) {
          const double per = (t[1] - t[0]) * 1e-3 / (reps[1] - reps[0]);   // s per rep
          printf("%-8s slice %d KB/SM: %.2f us per rep -> %.2f TB/s total, %.1f GB/s per SM\n", same ? "same" : "distinct", KB,
                 per * 1e6, (double)nsm * slice_vec * 16 / per / 1e12, (double)slice_vec * 16 / per / 1e9);
        }
      }
  }
  return 0;
}
