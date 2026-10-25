import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __noinline__ int fa(int x) { return x * 3 + 1; }
__device__ __noinline__ int fb(int x) { return x * 5 + 7; }
__global__ void probe(unsigned long long* out, int x) {
    int (*pa)(int) = fa;
    int (*pb)(int) = fb;
    out[0] = (unsigned long long)(void*)pa;
    out[1] = (unsigned long long)(void*)pb;
    out[2] = (unsigned long long)(void*)&probe;
    unsigned long long a = (unsigned long long)(void*)pa;
    asm volatile("" : "+l"(a));
    unsigned v0, v1;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v0) : "l"(a));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v1) : "l"(a + 4));
    out[3] = v0;
    out[4] = v1;
    out[5] = pa(x) + pb(x);
}
torch::Tensor run() {
    auto o = torch::zeros({8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    probe<<<1, 1>>>((unsigned long long*)o.data_ptr(), 3);
    return o;
}
"""
ext = load_inline("code_probe2", cpp_sources="torch::Tensor run();", cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
o = ext.run()
torch.cuda.synchronize()
print([hex(v & 0xFFFFFFFFFFFFFFFF) for v in o.tolist()])
