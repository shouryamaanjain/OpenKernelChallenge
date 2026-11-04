// synccheck "Missing wait": a 1-slot ring over 3 rounds. Producer warp: wait empty (from round 1), arrive full.
// Consumer warp: wait full, arrive empty. Nobody waits on a barrier phase it arrived on (legal pipeline).
// variant 0: plain arrive (count 32 = whole warp arrives); 1: one elected lane arrives (count 1)
#include <cstdio>
#include <cstdint>
__device__ int sink;
__device__ __forceinline__ void wait_par(unsigned b, uint32_t par) {
  uint32_t done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(b), "r"(par) : "memory");
}
__global__ void k(int variant) {
  __shared__ __align__(8) unsigned long long bars[2];
  __shared__ int data;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned full = (unsigned)__cvta_generic_to_shared(&bars[0]), empty = full + 8;
  const int cnt = variant == 0 ? 32 : 1;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(full), "r"(cnt) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty), "r"(cnt) : "memory");
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  for (int r = 0; r < 3; r++) {
    if (w == 1) {  // producer
      if (r > 0) wait_par(empty, (r - 1) & 1);
      if (lane == 0) data = r;
      __syncwarp();
      if (variant == 0 || lane == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(full) : "memory");
    } else {  // consumer
      wait_par(full, r & 1);
      sink += data;
      __syncwarp();
      if (variant == 0 || lane == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(empty) : "memory");
    }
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
