// Is synccheck's "Divergent thread(s) in block" raised for a LEGAL pattern: every warp converged, the same named
// barrier (bar.sync 2, all threads) executed at DIFFERENT PCs by different warps (warp-specialized join)?
// variant 0: same PC for all warps; 1: two PCs (warp 0 vs the rest); 2: warp 1 first does lane-0-only work + __syncwarp
#include <cstdio>
__device__ int sink;
__global__ void k(int variant) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (variant == 0) {
    asm volatile("bar.sync 2, %0;" ::"n"(96) : "memory");
  } else if (variant == 1) {
    if (w == 0) {
      asm volatile("bar.sync 2, %0;" ::"n"(96) : "memory");
      sink = 1;
    } else {
      asm volatile("bar.sync 2, %0;" ::"n"(96) : "memory");
      sink = 2;
    }
  } else {
    if (w == 2) {
      asm volatile("bar.sync 7, %0;" ::"n"(64) : "memory");   // like bar.sync 7, NT + 32 with one other warp
      if (lane == 0) { for (int i = 0; i < 100; i++) atomicAdd(&sink, i); }
      __syncwarp();
      asm volatile("bar.sync 2, %0;" ::"n"(96) : "memory");
      if (lane != 0) return;
      sink = 3;
    } else {
      if (w == 0) asm volatile("bar.arrive 7, %0;" ::"n"(64) : "memory");
      asm volatile("bar.sync 2, %0;" ::"n"(96) : "memory");
      sink = 4;
    }
  }
}
int main() {
  for (int v = 0; v < 3; v++) {
    k<<<2, 96>>>(v);
    cudaError_t e = cudaDeviceSynchronize();
    printf("variant %d: %s\n", v, cudaGetErrorString(e));
  }
  return 0;
}
