# Latency of first loads after an L2 flush: dependent chain through several separate tensors
# (like seq_lens -> page_table -> k_cache), vs repeated loads within one tensor.
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void k(const int* a, const int* b, const int* c, const int* d, unsigned long long* out) {
  if (threadIdx.x != 0) return;
  unsigned long long t0 = gt();
  int x = __ldcg(a);                       // tensor A (small)
  unsigned long long t1 = gt() + (x == 12345);
  int y = __ldcg(b + (x & 1023));          // tensor B (small), dependent
  unsigned long long t2 = gt() + (y == 12345);
  int z = __ldcg(c + ((y & 0xfffff) << 4)); // tensor C (big), dependent, random-ish
  unsigned long long t3 = gt() + (z == 12345);
  int w = __ldcg(c + (((z + 7777) & 0xfffff) << 4)); // tensor C again (other page)
  unsigned long long t4 = gt() + (w == 12345);
  int v = __ldcg(a + 64 + (w & 1));        // tensor A again, other line
  unsigned long long t5 = gt() + (v == 12345);
  int u = __ldcg(d + (v & 1023));          // tensor D (small, separate allocation)
  unsigned long long t6 = gt() + (u == 12345);
  out[0] = t1 - t0; out[1] = t2 - t1; out[2] = t3 - t2; out[3] = t4 - t3; out[4] = t5 - t4; out[5] = t6 - t5;
}
void run(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor d, torch::Tensor out) {
  k<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(a.data_ptr<int>(), b.data_ptr<int>(), c.data_ptr<int>(), d.data_ptr<int>(), (unsigned long long*)out.data_ptr<int64_t>());
}
'''
mod = load_inline("tlb_bench", cpp_sources="void run(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor d, torch::Tensor out);", cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
a = torch.randint(0, 1000, (4096,), dtype=torch.int32, device="cuda")
big = torch.zeros(1 << 28, dtype=torch.int32, device="cuda")   # 1 GB spacer allocations
b = torch.randint(0, 1 << 20, (4096,), dtype=torch.int32, device="cuda")
c = torch.randint(0, 1 << 20, (1 << 25,), dtype=torch.int32, device="cuda")   # 128 MB
d = torch.randint(0, 1000, (4096,), dtype=torch.int32, device="cuda")
out = torch.zeros(8, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for mode in ("flushed", "warm"):
    res = []
    for _ in range(30):
        if mode == "flushed": flush.sum()
        torch.cuda.synchronize(); mod.run(a, b, c, d, out); torch.cuda.synchronize()
        res.append(out[:6].cpu().double())
    r = torch.stack(res).median(0).values
    print(mode, "ns: A", r[0].item(), " B(dep)", r[1].item(), " C(dep)", r[2].item(), " C again", r[3].item(), " A again", r[4].item(), " D(sep alloc)", r[5].item())
