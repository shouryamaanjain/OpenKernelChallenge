// does ptxas allocate beyond the launch-bound register count after setmaxnreg.inc? (384 threads -> 168 at launch)
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void __launch_bounds__(384, 1) k(float* out, const float* in, int n) {
  const int warp = threadIdx.x >> 5;
  if (warp >= 8) { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory"); return; }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;" ::: "memory");
  float v[200];
#pragma unroll
  for (int i = 0; i < 200; i++) v[i] = in[threadIdx.x + i * 384];
  for (int it = 0; it < n; it++) {
#pragma unroll
    for (int i = 0; i < 200; i++) v[i] = v[i] * v[(i + 7) % 200] + 1.f;
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 200; i++) s += v[i];
  out[threadIdx.x] = s;
}
