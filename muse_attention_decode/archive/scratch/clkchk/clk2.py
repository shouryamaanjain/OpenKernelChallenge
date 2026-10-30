# effective SM clock (clock64 / globaltimer) of a spin kernel under different launch configs, after an L2-flush read, graph replays
import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void spin(long long* out, int iters) {
  extern __shared__ float sm[];
  long long g0, g1; long long c0 = clock64();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  float x = threadIdx.x;
  for (int i = 0; i < iters; i++) x = x * 1.0001f + 0.5f;
  long long c1 = clock64();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  if (threadIdx.x == 0) { int bi = blockIdx.y * gridDim.x + blockIdx.x; out[bi * 4 + 0] = c1 - c0; out[bi * 4 + 1] = g1 - g0; out[bi * 4 + 2] = (long long)x; }
}
void run(torch::Tensor out, int64_t iters, int64_t gx, int64_t gy, int64_t cl, int64_t smem, int64_t thr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(gx, gy, 1); cfg.blockDim = dim3(thr, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cl > 1 ? 1 : 0;
  cudaFuncSetAttribute(spin, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(spin, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, spin, reinterpret_cast<long long*>(out.data_ptr()), (int)iters);
}
'''
m = load_inline("clkchk3", cpp_sources="void run(torch::Tensor out, int64_t iters, int64_t gx, int64_t gy, int64_t cl, int64_t smem, int64_t thr);", cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3"])
out = torch.zeros(1024 * 4, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for name, (gx, gy, cl, smem, thr) in {"plain 64x128": (64, 1, 1, 0, 128), "cluster16 16x4": (16, 4, 16, 0, 128), "smem77K": (64, 1, 1, 77 * 1024, 128),
                                       "thr256": (64, 1, 1, 0, 256), "lean cfg": (16, 4, 16, 77 * 1024, 256), "cluster2": (16, 4, 2, 0, 128)}.items():
    for iters in (2000,):
        g = torch.cuda.CUDAGraph()
        m.run(out, iters, gx, gy, cl, smem, thr); torch.cuda.synchronize()
        with torch.cuda.graph(g): m.run(out, iters, gx, gy, cl, smem, thr)
        res = []
        for rep in range(10):
            flush.sum(); g.replay(); torch.cuda.synchronize()
            o = out.view(-1, 4)[:gx * gy].cpu()
            res.append((o[:, 0].float() / o[:, 1].float()).median().item())
        res.sort()
        print(f"{name:16s} effective SM GHz median {res[5]:.3f} (min {res[0]:.3f}, max {res[-1]:.3f})")
