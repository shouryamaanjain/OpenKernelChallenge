
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __noinline__ float post(float x, float y) {
  #pragma unroll
  for (int i = 0; i < 1500; i++) { x = fmaf(x, 1.0000001f, y); y = fmaf(y, 0.9999999f, x * 1e-7f); }
  return x + y;
}
__global__ void __launch_bounds__(288, 1) testk(const int* chain, float* out, unsigned long long* st, int warmer) {
  const int tid = threadIdx.x, warp = tid >> 5;
  const unsigned long long t0 = gt();
  if (warp == 8) {   // the warmer (only launched when warmer != 0)
    const float r = post(1.0f + tid * 1e-3f, 0.5f);
    if (r == 12345.f) out[0] = r;
    return;
  }
  const int a = __ldg(chain + blockIdx.x * 64);         // cold load 1
  const int b = __ldg(chain + 1024 + (a & 1023));       // dependent 2
  const int c = __ldg(chain + 2048 + (b & 1023));       // dependent 3
  const unsigned long long t1 = gt();
  const float r = post((float)c + tid, (float)a);
  const unsigned long long t2 = gt();
  if (tid == 0) { st[3 * blockIdx.x] = t0; st[3 * blockIdx.x + 1] = t1; st[3 * blockIdx.x + 2] = t2; }
  if (r == 12345.f) out[1] = r;
}
__global__ void evictor(float* o) {
  float x = threadIdx.x * 1e-3f, y = 0.5f;
  #pragma unroll
  for (int i = 0; i < 8192; i++) { x = fmaf(x, 1.0000001f, y); y = fmaf(y, 0.9999999f, x * 1e-7f); }
  if (x == 1234.f) o[0] = x + y;
}
void run(torch::Tensor chain, torch::Tensor out, torch::Tensor st, int64_t warmer) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  testk<<<32, warmer ? 288 : 256, 0, s>>>((const int*)chain.data_ptr(), (float*)out.data_ptr(), (unsigned long long*)st.data_ptr(), (int)warmer);
}
void evict(torch::Tensor out) { evictor<<<264, 128, 0, at::cuda::getCurrentCUDAStream()>>>((float*)out.data_ptr()); }
