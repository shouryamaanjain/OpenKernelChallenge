"""Can device code read its own instructions? Function pointer value vs cuobjdump bytes; ld.global from it (separate
process: a fault kills only this process)."""
import torch, sys, subprocess
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
__device__ __noinline__ int dummy_fn(int a) { return a * 3 + 1; }
__global__ void k(unsigned long long* out, int mode) {
  int (*fp)(int) = dummy_fn;
  unsigned long long a;
  asm volatile("mov.u64 %0, %1;" : "=l"(a) : "l"((unsigned long long)fp));
  out[0] = a;
  out[1] = 0;
  if (mode == 1) {
    unsigned long long v0, v1;
    asm volatile("ld.global.u64 %0, [%2];\n ld.global.u64 %1, [%2+8];" : "=l"(v0), "=l"(v1) : "l"(a));
    out[2] = v0; out[3] = v1;
  }
  if (mode == 2) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    out[2] = 7;
  }
  out[4] = fp(out[5]);
}
torch::Tensor run(int mode) {
  auto t = torch::zeros({8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  k<<<1, 1>>>((unsigned long long*)t.data_ptr(), mode);
  return t.cpu();
}
'''
m = load_inline('codeaddr3', 'torch::Tensor run(int mode);', cuda_sources=[src], functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
mode = int(sys.argv[1]) if len(sys.argv) > 1 else 0
r = m.run(mode)
torch.cuda.synchronize()
print('mode', mode, [hex(int(v) & 0xFFFFFFFFFFFFFFFF) for v in r.tolist()])
