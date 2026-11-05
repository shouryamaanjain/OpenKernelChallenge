"""Query max active clusters (1 CTA/SM, big smem) for cluster sizes 1..16."""
import torch
from torch.utils.cpp_extension import load_inline
SRC = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
__global__ void __launch_bounds__(384, 1) k(int* o) { if (o) o[blockIdx.x] = 1; }
std::vector<int64_t> q(int64_t smem) {
  std::vector<int64_t> r;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  for (int cs : {1, 2, 4, 8, 12, 16}) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cs * 64, 1, 1); cfg.blockDim = dim3(384, 1, 1); cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    int n = -1; cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)k, &cfg);
    r.push_back(cs); r.push_back(e == cudaSuccess ? n : -100 - (int)e);
  }
  return r;
}
'''
m = load_inline("clq", cpp_sources="std::vector<int64_t> q(int64_t smem);", cuda_sources=SRC, functions=["q"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count)
for smem in (100 * 1024, 200 * 1024, 227 * 1024):
    r = m.q(smem)
    print(f"smem {smem // 1024} KB: " + ", ".join(f"cs{r[i]}: {r[i+1]} clusters ({r[i]*r[i+1]} SMs)" for i in range(0, len(r), 2)))
