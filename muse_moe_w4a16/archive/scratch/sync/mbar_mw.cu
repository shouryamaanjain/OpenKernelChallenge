// synccheck "Missing wait" on a legal producer/consumer mbarrier pattern? warp 1 (producer) only arrives on the full
// barrier (count 32), warp 0 (consumer) only waits on it; no thread both arrives and waits.
#include <cstdio>
#include <cstdint>
__device__ int sink;
__global__ void k(int variant) {
  __shared__ __align__(8) unsigned long long bar;
  __shared__ int data;
  const int w = threadIdx.x >> 5;
  const unsigned b = (unsigned)__cvta_generic_to_shared(&bar);
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(32) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  if (w == 1) {  // producer
    if (threadIdx.x == 32) data = 42;
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
    if (variant == 1) {  // producer also waits for the phase it arrived on
      uint32_t done = 0;
      while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(b), "r"(0) : "memory");
    }
  } else {  // consumer
    uint32_t done = 0;
    while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(b), "r"(0) : "memory");
    sink = data;
  }
}
int main() {
  for (int v = 0; v < 2; v++) {
    k<<<1, 64>>>(v);
    cudaError_t e = cudaDeviceSynchronize();
    printf("variant %d: %s\n", v, cudaGetErrorString(e));
  }
  return 0;
}
