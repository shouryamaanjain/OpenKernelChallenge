// Does ptxas allocate beyond the launch-bound limit after setmaxnreg.inc? 384 threads -> 168 cap.
#include <cstdio>
#include <cstdint>
__global__ void __launch_bounds__(384, 1) k(const float* in, float* out, int n) {
  const int wg = threadIdx.x >> 7;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    out[threadIdx.x] = in[threadIdx.x];
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    float a[200];
    #pragma unroll
    for (int i = 0; i < 200; i++) a[i] = in[threadIdx.x * 200 + i];
    for (int r = 0; r < n; r++) {
      #pragma unroll
      for (int i = 0; i < 200; i++) a[i] = a[i] * a[(i + 1) % 200] + 1.0f;
    }
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 200; i++) s += a[i];
    out[threadIdx.x] = s;
  }
}
int main() { return 0; }
