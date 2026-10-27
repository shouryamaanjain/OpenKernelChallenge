# Instruction-fetch cost of straight-line code executed once: one warp per SM runs a block of N independent FFMAs
# twice (clock64 around each pass), after an L2-flushing read (judge-like) or with L2 warm.
import torch, statistics
from torch.utils.cpp_extension import load_inline
N = 1024
body = "\n".join(f"    a{i % 32} = fmaf(a{i % 32}, x, y);" for i in range(N))
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void __launch_bounds__(32) k(float* out, long long* clk, float x, float y) {
  float """ + ", ".join(f"a{i} = {i}.f" for i in range(32)) + r""";
  long long t[3];
  #pragma unroll 1
  for (int rep = 0; rep < 2; rep++) {
    t[rep] = clock64();
    asm volatile("" ::: "memory");
""" + body + r"""
    asm volatile("" ::: "memory");
  }
  t[2] = clock64();
  float s = """ + " + ".join(f"a{i}" for i in range(32)) + r""";
  if (threadIdx.x == 0) { clk[blockIdx.x * 2] = t[1] - t[0]; clk[blockIdx.x * 2 + 1] = t[2] - t[1]; }
  if (s == 123.f) out[0] = s;
}
void run(torch::Tensor out, torch::Tensor clk, int64_t nb) {
  k<<<(int)nb, 32, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>(), reinterpret_cast<long long*>(clk.data_ptr<int64_t>()), 0.999f, 0.001f);
}
"""
m = load_inline("ifetch2", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t nb);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
out = torch.zeros(4, device="cuda"); clk = torch.zeros(264, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for mode in ("flushed", "warm"):
    p0, p1 = [], []
    for r in range(20):
        if mode == "flushed": flush.sum()
        else: m.run(out, clk, 132)
        torch.cuda.synchronize()
        m.run(out, clk, 132); torch.cuda.synchronize()
        c = clk.view(-1, 2)[:132].double()
        p0.append(c[:, 0].median().item()); p1.append(c[:, 1].median().item())
    print(f"{mode:8s}: N={N} FFMA lines; pass 1 {statistics.median(p0):7.0f} clk ({statistics.median(p0)/N:.2f}/instr), pass 2 {statistics.median(p1):7.0f} clk ({statistics.median(p1)/N:.2f}/instr)")
