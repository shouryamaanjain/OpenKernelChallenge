# mma.sync throughput on sm_90: FP8 e4m3 m16n8k32 vs F16 m16n8k16 (f32 accumulate).
import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
template<int KIND>
__global__ void __launch_bounds__(256) mma_kernel(int iters, float* out) {
  uint32_t a0 = threadIdx.x, a1 = threadIdx.x * 3, a2 = threadIdx.x * 5, a3 = threadIdx.x * 7, b0 = threadIdx.x ^ 0x3c3c3c3c, b1 = threadIdx.x ^ 0x1c1c1c1c;
  float c[8][4];
  #pragma unroll
  for (int j = 0; j < 8; j++) for (int i = 0; i < 4; i++) c[j][i] = 0.f;
  for (int it = 0; it < iters; it++) {
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      if (KIND == 0)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }
  float s = 0;
  #pragma unroll
  for (int j = 0; j < 8; j++) for (int i = 0; i < 4; i++) s += c[j][i];
  if (s == 1.2345f) out[0] = s;
}
void run(int kind, int blocks, int threads, int iters, torch::Tensor out) {
  if (kind == 0) mma_kernel<0><<<blocks, threads>>>(iters, out.data_ptr<float>());
  else mma_kernel<1><<<blocks, threads>>>(iters, out.data_ptr<float>());
}
'''
mod = load_inline("mma_bench", cpp_sources="void run(int kind, int blocks, int threads, int iters, torch::Tensor out);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
out = torch.zeros(4, device="cuda")
for kind, name, flops_per in ((0, "fp8 m16n8k32", 16*8*32*2), (1, "f16 m16n8k16", 16*8*16*2)):
    for threads in (128, 256):
        for blocks in (132, 264, 528):
            iters = 2000
            mod.run(kind, blocks, threads, iters, out); torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); mod.run(kind, blocks, threads, iters, out); b.record(); torch.cuda.synchronize()
            t = a.elapsed_time(b) * 1e-3
            n_mma = blocks * threads / 32 * iters * 8
            print(f"{name} blocks {blocks} threads {threads}: {n_mma * flops_per / t / 1e12:.0f} TFLOPS, {t*1e6:.0f} us")
