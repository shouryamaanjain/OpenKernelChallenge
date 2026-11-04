# Which smem configuration does each PreferredSharedMemoryCarveout percent select (for a tiny 256-thread kernel)?
import os, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void cmap_dummy(int* o) { __shared__ int s[256]; s[threadIdx.x] = threadIdx.x; __syncthreads(); if (o && threadIdx.x == 0) o[blockIdx.x] = s[5]; }
void run(int64_t carve) {
  cudaLaunchConfig_t c = {}; c.gridDim = dim3(4); c.blockDim = dim3(256); c.dynamicSmemBytes = 0; c.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a[0].val.sharedMemCarveout = (unsigned)carve;
  c.attrs = a; c.numAttrs = carve >= 0 ? 1 : 0;
  cudaLaunchKernelEx(&c, cmap_dummy, (int*)nullptr);
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_cmap_probe_v1", cpp_sources="void run(int64_t carve);", cuda_sources=CUDA, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
for c in [-1, 0, 10, 20, 30, 40, 45, 50, 55, 58, 60, 62, 64, 66, 68, 70, 72, 75, 80, 85, 86, 88, 90, 95, 100]:
    print("CARVE", c, flush=True)
    m.run(c); torch.cuda.synchronize()
