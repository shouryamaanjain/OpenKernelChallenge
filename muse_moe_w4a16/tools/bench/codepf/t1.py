# Is a device function's code address readable / prefetchable from device code? (L2 code warm-up probe)
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
#include <stdint.h>
__device__ __noinline__ int fA(int x) { return x * 3 + 1; }
__device__ __noinline__ int fB(int x) { return (x ^ 0x55) * 7; }
__global__ void k(unsigned long long* out, int mode) {
  unsigned long long a = (unsigned long long)(void*)&fA, b = (unsigned long long)(void*)&fB;
  if (threadIdx.x == 0) {
    out[0] = a; out[1] = b;
    unsigned long long g = 0;
    asm volatile("cvta.to.global.u64 %0, %1;" : "=l"(g) : "l"(a));
    out[2] = g;
    if (mode >= 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    if (mode >= 2) { unsigned v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(a)); out[3] = v; }
    out[4] = fA(mode) + fB(mode);
  }
}
torch::Tensor run(int mode) {
  auto o = torch::zeros({8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  k<<<1, 32>>>((unsigned long long*)o.data_ptr(), mode);
  return o;
}
"""
m = load_inline("codepf_t1", cpp_sources="torch::Tensor run(int mode);", cuda_sources=src, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
for mode in (0, 1, 2):
    try:
        o = m.run(mode); torch.cuda.synchronize()
        print(mode, [hex(int(v) & 0xFFFFFFFFFFFFFFFF) for v in o.tolist()[:5]])
    except Exception as e:
        print(mode, "ERR", str(e)[:200]); break
