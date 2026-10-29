import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
__global__ void k(long long* out, int n) {
  long long prev, t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(prev));
  int i = 0; long long mind = 1LL << 60, c0, c1;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
  for (int it = 0; it < 200000 && i < n; it++) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t != prev) { if (t - prev < mind) mind = t - prev; out[2 + i++] = t - prev; prev = t; }
  }
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
  out[0] = mind; out[1] = c1 - c0;
}
void run(torch::Tensor o, int64_t n) { k<<<1, 1>>>(reinterpret_cast<long long*>(o.data_ptr<int64_t>()), (int)n); }
'''
m = load_inline("gt_res2", cpp_sources="void run(torch::Tensor o, int64_t n);", cuda_sources=src, functions=["run"], verbose=False)
o = torch.zeros(2 + 64, dtype=torch.int64, device="cuda")
m.run(o, 64); torch.cuda.synchronize()
print("min delta ns", o[0].item(), "deltas", o[2:20].tolist())
