# Cluster placement probe: do clusters' CTAs double up on SMs when 2 CTAs/SM fit?
import torch, sys, collections
from torch.utils.cpp_extension import load_inline
src = r"""
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
__global__ void probe(int* out, int spin) {
  extern __shared__ char sm[];
  unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  long long t0 = clock64();
  if (threadIdx.x == 0) { out[blockIdx.x + gridDim.x * blockIdx.y] = smid; sm[0] = 1; }
  while (clock64() - t0 < spin) {}
}
void run(torch::Tensor out, int gx, int gy, int cx, int threads, int smem, int spin) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(gx, gy, 1); cfg.blockDim = dim3(threads, 1, 1); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cx; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaFuncSetAttribute(probe, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
  cudaFuncSetAttribute(probe, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaError_t e = cudaLaunchKernelEx(&cfg, probe, out.data_ptr<int>(), spin);
  if (e != cudaSuccess) printf("launch error %s\n", cudaGetErrorString(e));
}
"""
m = load_inline(name="placeprobe3", cpp_sources="void run(torch::Tensor out, int gx, int gy, int cx, int threads, int smem, int spin);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a"])
configs = [  # (label, gx, gy, cluster, threads, smem)
    ("d16f/d32f C2 x128, 256 thr, 100KB", 2, 128, 2, 256, 100 * 1024),
    ("d16f/d32f C2 x128, 256 thr, 60KB", 2, 128, 2, 256, 60 * 1024),
    ("v16f/v32f C2 x64, 640 thr, 200KB", 2, 64, 2, 640, 200 * 1024),
    ("v1f C4 x30, 512 thr, 200KB", 4, 30, 4, 512, 200 * 1024),
    ("v16s C3 x32, 512 thr, 200KB", 3, 32, 3, 512, 200 * 1024),
    ("v32s C2 x64, 512 thr, 200KB", 2, 64, 2, 512, 200 * 1024),
    ("d16s-like C8 x16, 128 thr, 60KB", 8, 16, 8, 128, 60 * 1024),
    ("C8 x16, 128 thr, 120KB (1/SM)", 8, 16, 8, 128, 120 * 1024),
    ("d32s-like C7? x32 -> C8 x32, 128 thr, 60KB", 8, 32, 8, 128, 60 * 1024),
    ("d1f-like C16 x14, 128 thr, 60KB", 16, 14, 16, 128, 60 * 1024),
    ("C16 x14, 256 thr, 60KB", 16, 14, 16, 256, 60 * 1024),
    ("C4 x32, 128 thr, 60KB", 4, 32, 4, 128, 60 * 1024),
    ("C2 x64, 128 thr, 60KB", 2, 64, 2, 128, 60 * 1024),
    ("C16 x2 (d1s-like), 256 thr, 100KB", 16, 2, 16, 256, 100 * 1024),
]
for label, gx, gy, cx, th, sm in configs:
    out = torch.full((gx * gy,), -1, dtype=torch.int32, device="cuda")
    m.run(out, gx, gy, cx, th, sm, 200000); torch.cuda.synchronize()
    o = out.cpu().tolist()
    cnt = collections.Counter(o)
    per = collections.Counter(cnt.values())
    # how many clusters have 2 CTAs on the same SM
    dbl = 0
    for c in range(gx * gy // cx):
        ids = o[c * cx:(c + 1) * cx]
        if len(set(ids)) < len(ids): dbl += 1
    print(f"{label:45s}: CTAs {gx*gy:4d} on {len(cnt):3d} SMs, CTAs/SM histogram {dict(per)}, clusters with a shared SM {dbl}")
