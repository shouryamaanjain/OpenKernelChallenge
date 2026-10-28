# TLB first-touch cost after an L2 flush: dependent load chains (one thread), cycles per load.
#  mode 0: 4 dependent loads in one 2 MB page; mode 1: 4 dependent loads in 4 different allocations (64 MB apart);
#  mode 2: as 1, but other threads first touch one line in each of the 4 regions (TLB warm-up, data still cold
#  for the chain's lines); mode 3: as 1 but the chain's regions were touched by a previous kernel (warm TLB, cold L2
#  is not guaranteed -> reports L2 vs DRAM separately via mode 4: same lines re-read).
import torch, statistics
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long clk() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__global__ void chain(const int* __restrict__ base, long long stride_ints, int warm, long long* out) {
  // base region r at base + r * stride_ints; the chain reads region r line (r * 977 % 4096) * 32 ints
  if (threadIdx.x == 0) {
    if (warm) {   // warm-up: touch a different line in every region, wait for all (independent loads)
      int acc = 0;
      #pragma unroll
      for (int r = 0; r < 4; r++) acc += __ldcg(base + r * stride_ints + 8192 * 32);
      if (acc == 123456789) out[9] = acc;
    }
    long long t[5];
    int v = 0;
    t[0] = clk();
    #pragma unroll
    for (int r = 0; r < 4; r++) {
      const int* a = base + r * stride_ints + ((r * 977) % 4096) * 32 + (v & 1);
      v = __ldcg(a);
      t[r + 1] = clk();
    }
    for (int r = 0; r < 4; r++) out[r] = t[r + 1] - t[r];
    out[8] = v;
  }
}
void run(torch::Tensor buf, int64_t stride_ints, int64_t warm, torch::Tensor out) {
  chain<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<int>(), stride_ints, (int)warm, reinterpret_cast<long long*>(out.data_ptr<int64_t>()));
}
"""
m = load_inline("tlb_t1", cpp_sources="void run(torch::Tensor buf, int64_t stride_ints, int64_t warm, torch::Tensor out);",
                cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
dev = "cuda"
big = torch.zeros(4 * (64 << 20) // 4 + 1024, dtype=torch.int32, device=dev)   # 256 MB + pad: 4 regions 64 MB apart
out = torch.zeros(16, dtype=torch.int64, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
res = {}
for name, stride, warm in (("same page   ", 1024 * 8, 0), ("4 allocs    ", (64 << 20) // 4, 0), ("4 allocs+wu ", (64 << 20) // 4, 1)):
    vals = [[] for _ in range(4)]
    for rep in range(30):
        flush.sum(); torch.cuda.synchronize()
        m.run(big, stride, warm, out); torch.cuda.synchronize()
        o = out.tolist()
        for r in range(4): vals[r].append(o[r])
    print(name, "cycles per dependent load:", [int(statistics.median(v)) for v in vals], flush=True)
# repeat without flush (L2 + TLB warm) for reference
vals = [[] for _ in range(4)]
for rep in range(30):
    m.run(big, (64 << 20) // 4, 0, out); torch.cuda.synchronize()
    o = out.tolist()
    for r in range(4): vals[r].append(o[r])
print("warm (no flush)", [int(statistics.median(v)) for v in vals], flush=True)
print("DONE")
