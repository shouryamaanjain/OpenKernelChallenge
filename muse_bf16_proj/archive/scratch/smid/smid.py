import torch, os
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
__global__ void k(int* o) { if (threadIdx.x == 0) { unsigned s, n; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); asm volatile("mov.u32 %0, %%nsmid;" : "=r"(n)); o[blockIdx.x * 2] = s; o[blockIdx.x * 2 + 1] = n; } }
torch::Tensor run(int64_t g) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); auto o = torch::zeros({g * 2}, torch::dtype(torch::kInt32).device(torch::kCUDA)); k<<<g, 32, 200 * 1024>>>(o.data_ptr<int>()); return o; }
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("smid_probe2", cpp_sources="torch::Tensor run(int64_t g);", cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3"], verbose=False)
import ctypes
torch.cuda.synchronize()
o = m.run(132).view(132, 2).cpu()
s = sorted(o[:, 0].tolist())
print("nsmid", set(o[:, 1].tolist()), "count", len(set(s)), "min", s[0], "max", s[-1], "contiguous", s == list(range(132)))
