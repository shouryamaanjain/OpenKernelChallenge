# Does prefetch.global.L2 on a __device__ function's address warm its instruction fetches after an L2 flush?
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <stdint.h>
// ~6 KB of straight-line code with a data dependence chain (cannot be hoisted)
__device__ __noinline__ uint32_t coldf(uint32_t x, uint32_t y, uint32_t z) {
#pragma unroll
  for (int i = 0; i < 400; i++) { x = (x * y + z) ^ (x >> ((i % 7) + 3)); y += x >> 13; }
  return x ^ y;
}
__global__ void k(uint32_t* out, long long* cyc, int pf) {
  if (pf && threadIdx.x < 64) {
    const char* base = reinterpret_cast<const char*>(&coldf);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(base + threadIdx.x * 128));
  }
  // spin ~6 us so the prefetches complete
  long long t = clock64();
  while (clock64() - t < 12000) {}
  __syncthreads();
  long long t0 = clock64();
  uint32_t v = coldf(threadIdx.x + blockIdx.x, out[0] | 3u, out[1] + 7u);
  long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = v;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
void run(torch::Tensor out, torch::Tensor cyc, int64_t pf) {
  k<<<132, 128>>>(reinterpret_cast<uint32_t*>(out.data_ptr<int>()), reinterpret_cast<long long*>(cyc.data_ptr<int64_t>()), (int)pf);
}
"""
m = load_inline("codepf2", cpp_sources="void run(torch::Tensor out, torch::Tensor cyc, int64_t pf);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
out = torch.zeros(132 * 128, dtype=torch.int32, device="cuda")
cyc = torch.zeros(132, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for rep in range(3):
    for pf in (0, 1):
        flush.sum(); torch.cuda.synchronize()
        m.run(out, cyc, pf); torch.cuda.synchronize()
        c = cyc.double()
        print(f"pf={pf}: coldf cycles min {c.min().item():.0f} median {c.median().item():.0f} max {c.max().item():.0f}", flush=True)
    m.run(out, cyc, 0); torch.cuda.synchronize()
    c = cyc.double()
    print(f"warm (no flush): median {c.median().item():.0f}", flush=True)
