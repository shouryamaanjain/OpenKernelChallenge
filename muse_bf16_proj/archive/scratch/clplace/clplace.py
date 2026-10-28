# Cluster placement map: launch G CTAs in clusters of C (empty-ish kernels that hold their SM for ~20 us so the whole grid
# is co-resident), record each CTA's SM id and start time; report SMs used, CTAs per SM, and whether a second wave ran.
# usage (container): python scratch/clplace/clplace.py
import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void k(long long* out, int spin_ns) {
  long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 0) { out[blockIdx.x * 2] = sm; out[blockIdx.x * 2 + 1] = t0; }
  long long t = t0; while (t - t0 < spin_ns) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
}
void launch(torch::Tensor out, int64_t G, int64_t C, int64_t threads, int64_t smem, int64_t spin) {
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
               cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); init = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((unsigned)threads); lc.dynamicSmemBytes = smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = C > 1 ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&lc, k, (long long*)out.data_ptr(), (int)spin);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
'''
ext = load_inline("clplace1", cpp_sources="void launch(torch::Tensor out, int64_t G, int64_t C, int64_t threads, int64_t smem, int64_t spin);",
                  cuda_sources=src, functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count, "SMs")
# (G, C, threads, smem bytes): the kernels' shapes (CTAs per SM set by smem / threads)
import os
if os.environ.get("CL2SM"):
    cases = [(128, 4, 256, 100000, "CL4 128 (2/SM cap)"), (256, 4, 256, 100000, "CL4 256 (2/SM cap)"), (256, 8, 256, 100000, "CL8 256 (2/SM cap)"),
             (128, 8, 256, 100000, "CL8 128 (2/SM cap)"), (264, 2, 256, 100000, "CL2 264 (2/SM)"), (256, 4, 128, 50000, "CL4 256 (4/SM cap)")]
else:
  cases = [(432, 12, 160, 50000, "wq qkv m=32 CL12"), (396, 11, 160, 50000, "wq CL11"), (216, 6, 160, 100000, "wq CL6"),
         (256, 16, 256, 60000, "router CS16 (3/SM)"), (256, 16, 256, 100000, "router CS16 (2/SM)"), (128, 16, 256, 150000, "router CS16 (1/SM)"),
         (576, 4, 128, 40000, "rd qkv m=16 S=4"), (132, 1, 128, 150000, "plain 132"), (144, 1, 512, 100000, "rd qkv m=1 (2/SM)"),
         (126, 7, 256, 150000, "CL7 1/SM"), (128, 8, 256, 150000, "CL8 1/SM"), (128, 4, 256, 150000, "CL4 1/SM"), (132, 2, 256, 150000, "CL2 1/SM"),
         (128, 2, 256, 150000, "CL2 128")]
for G, C, th, sm_, name in cases:
    out = torch.zeros(G * 2, dtype=torch.int64, device="cuda")
    ext.launch(out, G, C, th, sm_, 20000); torch.cuda.synchronize()
    d = out.view(G, 2).cpu()
    sms, t = d[:, 0], d[:, 1] - d[:, 1].min()
    late = int((t > 10000).sum())
    cnt = torch.bincount(sms, minlength=132)
    hist = torch.bincount(cnt, minlength=6).tolist()
    print(f"{name:22s} G={G:4d} C={C:2d}: SMs used {int((cnt > 0).sum()):3d}, CTAs-per-SM histogram {hist[:7]}, second-wave CTAs {late}")
