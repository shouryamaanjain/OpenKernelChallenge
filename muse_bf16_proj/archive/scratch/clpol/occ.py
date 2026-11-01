# cluster co-residency (cudaOccupancyMaxActiveClusters) per cluster size and scheduling policy preference, for a
# 1-CTA/SM kernel shape (384 threads, 200 KB dynamic smem) and a 3-CTA/SM shape (256 threads, 40 KB)
import torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
__global__ void dummy(int* p) { if (p && threadIdx.x == 0) p[blockIdx.x] = 1; }
std::vector<int64_t> occ(int64_t threads, int64_t smem, int64_t policy) {
  cudaFuncSetAttribute(dummy, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(dummy, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  std::vector<int64_t> r;
  for (int cs = 1; cs <= 16; cs++) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cs * 64); cfg.blockDim = dim3((unsigned)threads); cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)policy;
    cfg.attrs = at; cfg.numAttrs = policy >= 0 ? 2 : 1;
    int n = -1;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)dummy, &cfg);
    if (e != cudaSuccess) { cudaGetLastError(); n = -1; }
    r.push_back(n);
  }
  return r;
}
"""
ext = load_inline("clpol_occ", cpp_sources="std::vector<int64_t> occ(int64_t threads, int64_t smem, int64_t policy);",
                  cuda_sources=SRC, functions=["occ"], verbose=False)
for (th, sm, nm) in ((384, 200 << 10, "1 CTA/SM (384 thr, 200 KB)"), (256, 40 << 10, "3 CTA/SM (256 thr, 40 KB)")):
    for pol, pn in ((-1, "no attr"), (0, "Default"), (1, "Spread"), (2, "LoadBalancing")):
        r = ext.occ(th, sm, pol)
        print(f"{nm:28s} {pn:14s} " + " ".join(f"{cs}:{v}" for cs, v in zip(range(1, 17), r)), flush=True)
