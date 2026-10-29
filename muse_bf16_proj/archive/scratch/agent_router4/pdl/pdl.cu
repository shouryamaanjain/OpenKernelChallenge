// agent_router4: cost of a second graph node (zeroing kernel before the main kernel), with / without programmatic
// dependent launch (PDL): the main kernel waits (griddepcontrol.wait) only before its final writes.
#include <cuda_runtime.h>
#include <stdint.h>
namespace pdl {
__global__ void zero(float* __restrict__ out, int n, int trig) {
  if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = 0.f;
}
// main: every CTA streams `per` floats of src (4 loads in flight per thread), then (dep) waits for the predecessor
// grid and red.adds one value per thread into out
__global__ void __launch_bounds__(256) mainloop(const float4* __restrict__ src, int per4, float* __restrict__ out, int dep) {
  float a = 0.f;
  const float4* p = src + (size_t)blockIdx.x * per4;
  for (int i = threadIdx.x; i < per4; i += 256 * 4) {
    float4 v[4];
#pragma unroll
    for (int u = 0; u < 4; u++) { int j = i + u * 256; v[u] = j < per4 ? p[j] : make_float4(0, 0, 0, 0); }
#pragma unroll
    for (int u = 0; u < 4; u++) a += v[u].x + v[u].y + v[u].z + v[u].w;
  }
  if (dep) asm volatile("griddepcontrol.wait;" ::: "memory");
  atomicAdd(out + (blockIdx.x * 256 + threadIdx.x) % 8192, a);
}
}
void pdl_run(torch::Tensor src, torch::Tensor out, int64_t G, int64_t per4, int64_t mode) {
  // mode 0: main only; 1: zero + main (plain stream order); 2: zero + main with PDL
  auto st = at::cuda::getCurrentCUDAStream();
  if (mode >= 1) pdl::zero<<<8, 256, 0, st>>>(out.data_ptr<float>(), 8192, mode == 2);
  if (mode < 2) {
    pdl::mainloop<<<(int)G, 256, 0, st>>>((const float4*)src.data_ptr(), (int)per4, out.data_ptr<float>(), 0);
  } else {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(256); lc.dynamicSmemBytes = 0; lc.stream = st;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at; lc.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&lc, pdl::mainloop, (const float4*)src.data_ptr(), (int)per4, out.data_ptr<float>(), 1);
    TORCH_CHECK(e == cudaSuccess, "pdl launch: ", cudaGetErrorString(e));
  }
}
