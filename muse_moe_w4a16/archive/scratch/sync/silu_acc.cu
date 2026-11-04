// silu accuracy: EPIRCP form (ex2.approx + 3 Newton) vs EPITANH (tanh.approx) vs double, over x in [-20, 20]
#include <cstdio>
#include <cmath>
#include <cuda_bf16.h>
__global__ void k(const float* xs, float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gt = xs[i];
  {  // EPIRCP
    const float dd = 1.f + fminf(__expf(-gt), 1.2676506e30f);
    float r = __int_as_float(0x7EF311C3 - __float_as_int(dd));
    r = r * fmaf(-dd, r, 2.f); r = r * fmaf(-dd, r, 2.f); r = r * fmaf(-dd, r, 2.f);
    a[i] = gt * r;
  }
  {  // EPITANH
    const float hg = 0.5f * gt; float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hg));
    b[i] = fmaf(hg, th, hg);
  }
}
int main() {
  const int n = 1 << 22;
  float *xs, *a, *b;
  cudaMallocManaged(&xs, n * 4); cudaMallocManaged(&a, n * 4); cudaMallocManaged(&b, n * 4);
  for (int i = 0; i < n; i++) xs[i] = -20.f + 40.f * (float)i / n;
  k<<<(n + 255) / 256, 256>>>(xs, a, b, n);
  cudaDeviceSynchronize();
  double bins[8] = {-20, -8, -4, -2, 0, 2, 4, 20};
  for (int t = 0; t < 7; t++) {
    double ma = 0, mb = 0, ra = 0, rb = 0; long da = 0, db = 0, cnt = 0;
    for (int i = 0; i < n; i++) {
      double x = xs[i];
      if (x < bins[t] || x >= bins[t + 1]) continue;
      double ex = x / (1.0 + exp(-x));
      double ea = fabs(a[i] - ex), eb = fabs(b[i] - ex);
      ma = fmax(ma, ea); mb = fmax(mb, eb);
      if (fabs(ex) > 1e-30) { ra = fmax(ra, ea / fabs(ex)); rb = fmax(rb, eb / fabs(ex)); }
      float bex = __bfloat162float(__float2bfloat16((float)ex));
      da += __bfloat162float(__float2bfloat16(a[i])) != bex;
      db += __bfloat162float(__float2bfloat16(b[i])) != bex;
      cnt++;
    }
    printf("x in [%5.0f,%5.0f): EPIRCP abs %.2e rel %.2e bf16-diff %5.2f%% | EPITANH abs %.2e rel %.2e bf16-diff %5.2f%%\n",
           bins[t], bins[t + 1], ma, ra, 100.0 * da / cnt, mb, rb, 100.0 * db / cnt);
  }
  return 0;
}
