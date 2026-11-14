#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <stdint.h>
__global__ void k(long long* out, long long iters) {
  unsigned long long g0, g1; long long c0, c1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0)); c0 = clock64();
  unsigned a = threadIdx.x, b = blockIdx.x + 1;
  for (long long i = 0; i < iters; i++) { a = __funnelshift_l(a, b, 10) ^ 0x81C081C0u; b = (a & 0x001B001Bu) * 0x1084u + b; }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1)); c1 = clock64();
  if (threadIdx.x == 0) { out[blockIdx.x * 3] = c1 - c0; out[blockIdx.x * 3 + 1] = (long long)(g1 - g0); out[blockIdx.x * 3 + 2] = a ^ b; }
}
void run(torch::Tensor out, int64_t iters) { k<<<132, 128>>>((long long*)out.data_ptr(), iters); }
