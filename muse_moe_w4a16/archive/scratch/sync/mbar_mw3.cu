// synccheck "Missing wait": every thread arrives on phase 0 (never waits on it; a block barrier proves it complete),
// then arrives on phase 1 and waits on phase 1 (attn8g3's idx-barrier ring: tiles < G3PD are never waited on).
#include <cstdio>
#include <cstdint>
__global__ void k() {
  __shared__ __align__(8) unsigned long long bar;
  const unsigned b = (unsigned)__cvta_generic_to_shared(&bar);
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(64) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");   // phase 0
  __syncthreads();                                                                  // phase 0 complete for everyone
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");   // phase 1
  uint32_t done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(b), "r"(1) : "memory");
}
int main() {
  k<<<1, 64>>>();
  printf("%s\n", cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
