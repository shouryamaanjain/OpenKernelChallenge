#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
// simple LDG stream: each thread reads 4 x 16 B per iteration (MLP), XOR-reduces, writes nothing unless magic
__global__ void __launch_bounds__(512) stream_k(const uint4* __restrict__ p, long long n16, uint4* out, int touch) {
  extern __shared__ uint4 sm[];
  uint4 a = {0, 0, 0, 0};
  const long long stride = (long long)gridDim.x * blockDim.x;
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n16; i += 4 * stride) {
    uint4 v0 = __ldg(p + i), v1 = __ldg(p + i + stride), v2 = __ldg(p + i + 2 * stride), v3 = __ldg(p + i + 3 * stride);
    a.x ^= v0.x ^ v1.x ^ v2.x ^ v3.x; a.y ^= v0.y ^ v1.y ^ v2.y ^ v3.y; a.z ^= v0.z ^ v1.z ^ v2.z ^ v3.z; a.w ^= v0.w ^ v1.w ^ v2.w ^ v3.w;
  }
  for (; i < n16; i += stride) { uint4 v = __ldg(p + i); a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w; }
  if (touch) { sm[threadIdx.x] = a; __syncthreads(); a = sm[(threadIdx.x + 1) % blockDim.x]; }
  if (a.x == 0x9e3779b9u && a.y == 0x7f4a7c15u) out[0] = a;
}
void launch(torch::Tensor p, torch::Tensor out, int64_t blocks, int64_t threads, int64_t smem, int64_t cluster, int64_t carve, int64_t touch) {
  auto st = at::cuda::getCurrentCUDAStream();
  auto kf = stream_k;
  cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (carve >= 0) cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)blocks); cfg.blockDim = dim3((unsigned)threads); cfg.dynamicSmemBytes = (size_t)smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  int na = 0;
  if (cluster > 1) { at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (unsigned)cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; na = 1; }
  cfg.attrs = at; cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, kf, (const uint4*)p.data_ptr(), (long long)(p.numel() / 16), (uint4*)out.data_ptr(), (int)touch);
}
