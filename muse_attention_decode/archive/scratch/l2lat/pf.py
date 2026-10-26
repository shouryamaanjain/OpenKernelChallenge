import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// mode 0: none, 1: prefetch.global.L2 per 128B line, 2: TMA bulk prefetch, 3: real ld.cg per 32B sector, 4: prefetch.global.L2::evict_last
__global__ void k(const int* nxt, long long* out, int n_lines, int mode, int steps) {
  if (threadIdx.x < 32) {
    if (mode == 1) for (int i = threadIdx.x; i < n_lines; i += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(nxt + i * 32));
    if (mode == 4) for (int i = threadIdx.x; i < n_lines; i += 32) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(nxt + i * 32));
    if (mode == 2 && threadIdx.x == 0) {
      for (int i = 0; i < n_lines * 128; i += 32768) {
        int bytes = min(32768, n_lines * 128 - i);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)nxt + i), "r"(bytes) : "memory");
      }
    }
    if (mode == 3) { int acc = 0; for (int i = threadIdx.x; i < n_lines * 4; i += 32) acc += __ldcg(nxt + i * 8); if (acc == 0x7f00ff00) out[3] = acc; }
  }
  __syncthreads();
  long long t0 = gtime();
  while (gtime() - t0 < 20000) { }   // 20 us for the prefetches to land
  if (threadIdx.x == 0) {
    int i = 0;
    long long c0 = clock64();
    for (int s = 0; s < steps; s++) i = __ldcg(nxt + i);
    long long c1 = clock64();
    out[0] = c1 - c0; out[1] = i;
  }
}
void run(torch::Tensor nxt, torch::Tensor out, int64_t n_lines, int64_t mode, int64_t steps) {
  k<<<1, 128, 0, at::cuda::getCurrentCUDAStream()>>>(nxt.data_ptr<int>(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()), n_lines, mode, steps);
}
"""
m = load_inline("pf1", cpp_sources="void run(torch::Tensor nxt, torch::Tensor out, int64_t n_lines, int64_t mode, int64_t steps);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
n = 2048   # lines (256 KB)
perm = torch.randperm(n).tolist()
nxt = torch.zeros(n * 32, dtype=torch.int32)
for a, b in zip(perm, perm[1:] + perm[:1]):
    nxt[a * 32] = b * 32
nxt = nxt.cuda()
out = torch.zeros(4, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, device="cuda")
for mode, name in [(0, "none"), (1, "prefetch.global.L2"), (4, "prefetch.L2::evict_last"), (2, "TMA bulk prefetch"), (3, "real ld.cg per sector")]:
    res = []
    for r in range(5):
        flush.sum(); torch.cuda.synchronize()
        m.run(nxt, out, n, mode, 1500); torch.cuda.synchronize()
        res.append(out[0].item() / 1500)
    print(f"{name:26s} chase clk/step: {sorted(res)[2]:.0f}")
