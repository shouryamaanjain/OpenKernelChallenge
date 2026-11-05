import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
__global__ void k(long long* o, int n) {
  long long c0 = clock64(); unsigned long long acc = 0;
  for (int i = 0; i < n; i++) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); acc += t; }
  long long c1 = clock64();
  long long c2 = clock64(); long long acc2 = 0;
  for (int i = 0; i < n; i++) { acc2 += (long long)clock64(); }
  long long c3 = clock64();
  if (threadIdx.x == 0) { o[0] = c1 - c0; o[1] = c3 - c2; o[2] = (long long)acc + acc2; }
}
void run(torch::Tensor o, int64_t n) { k<<<1, 32>>>((long long*)o.data_ptr<int64_t>(), (int)n); }
'''
m = load_inline("gtcost2", cpp_sources="void run(torch::Tensor o, int64_t n);", cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
o = torch.zeros(3, dtype=torch.int64, device="cuda")
for n in (1, 16, 256):
    m.run(o, n); torch.cuda.synchronize(); v = o.cpu().tolist()
    print(f"n={n}: globaltimer {v[0]/n:.1f} clk/read, clock64 {v[1]/n:.1f} clk/read")
