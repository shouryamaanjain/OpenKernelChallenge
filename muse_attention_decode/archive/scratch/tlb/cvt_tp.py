# Throughput of cvt.rn.f16x2.e4m3x2 (FP8 -> f16x2) vs ex2.approx vs integer bit-trick conversion, per SM.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
__device__ __forceinline__ uint32_t cvt(uint16_t x) { uint32_t r; asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(x)); return r; }
template <int MODE>
__global__ void k(const uint32_t* in, uint32_t* out, int iters) {
  uint32_t a[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) a[i] = in[(threadIdx.x + i) & 255] ^ (blockIdx.x * 7 + i);
  uint32_t acc = 0;
  for (int it = 0; it < iters; it++) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      if (MODE == 0) {        // 2 FP8 -> f16x2 (hardware)
        a[i] = cvt((uint16_t)(a[i] >> (i & 1 ? 16 : 0)));
      } else if (MODE == 1) { // ex2 (MUFU)
        float f = __uint_as_float((a[i] & 0x007fffff) | 0x3f800000);
        float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(f));
        a[i] = __float_as_uint(r) ^ (a[i] >> 3);
      } else {                // 2 FP8 -> f16x2 by prmt + shift + lop3 + hmul2
        uint32_t t = __byte_perm(a[i], 0, 0x2404);
        uint32_t f = (t & 0x80008000u) | ((t >> 1) & 0x3F803F80u);
        uint32_t r;
        asm volatile("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(f), "r"(0x5C005C00u));
        a[i] = r ^ (a[i] >> 3);
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) acc ^= a[i];
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
void run(torch::Tensor in, torch::Tensor out, int64_t mode, int64_t blocks, int64_t threads, int64_t iters) {
  if (mode == 0) k<0><<<blocks, threads>>>((const uint32_t*)in.data_ptr<int>(), (uint32_t*)out.data_ptr<int>(), iters);
  else if (mode == 1) k<1><<<blocks, threads>>>((const uint32_t*)in.data_ptr<int>(), (uint32_t*)out.data_ptr<int>(), iters);
  else k<2><<<blocks, threads>>>((const uint32_t*)in.data_ptr<int>(), (uint32_t*)out.data_ptr<int>(), iters);
}
"""
m = load_inline("cvt_tp3", cpp_sources="void run(torch::Tensor in, torch::Tensor out, int64_t mode, int64_t blocks, int64_t threads, int64_t iters);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
inp = torch.randint(0, 1 << 30, (256,), dtype=torch.int32, device="cuda")
out = torch.zeros(132 * 1024, dtype=torch.int32, device="cuda")
iters = 4096
for mode, name in ((0, "cvt e4m3x2->f16x2"), (1, "ex2.approx f32"), (2, "bit trick (prmt/lop3/hmul2)")):
    for threads in (128, 512, 1024):
        m.run(inp, out, mode, 132, threads, 64); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(inp, out, mode, 132, threads, iters); e1.record(); torch.cuda.synchronize()
        ms = e0.elapsed_time(e1)
        ops = 132 * threads * iters * 8   # instructions (per lane) of the measured kind
        clk = 1.755e9
        print(f"{name:28s} threads/SM {threads:5d}: {ops / (ms * 1e-3) / 132 / clk:6.1f} conversions(or ex2)/clk/SM")
