# Throughput of fp8x2 -> f16x2 conversion paths on one SM (cycles per warp-instruction-equivalent).
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
template <int MODE>
__global__ void k(const unsigned* in, unsigned* out, long long* cyc, int iters) {
  unsigned x[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) x[i] = in[threadIdx.x * 8 + i];
  unsigned acc = 0;
  __syncthreads();
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      unsigned lo, hi;
      if (MODE == 0) {   // cvt.rn.f16x2.e4m3x2 twice (4 fp8 -> 4 f16)
        unsigned short a = x[i] & 0xffff, b = x[i] >> 16;
        asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(a));
        asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hi) : "h"(b));
      } else if (MODE == 1) {   // bit trick (values x 2^-8): odd bytes, then even bytes
        lo = (x[i] & 0x80008000u) | ((x[i] & 0x7f007f00u) >> 1);
        const unsigned y = x[i] << 8;
        hi = (y & 0x80008000u) | ((y & 0x7f007f00u) >> 1);
      } else if (MODE == 2) {   // half via cvt, half via the bit trick
        unsigned short a = x[i] & 0xffff;
        asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(lo) : "h"(a));
        const unsigned y = x[i];
        hi = (y & 0x80008000u) | ((y & 0x7f007f00u) >> 1);
      } else {   // prmt-based: bytes to high halves, then mask/shift
        const unsigned y0 = __byte_perm(x[i], 0, 0x1404);   // [b1 0 b0 0]
        const unsigned y1 = __byte_perm(x[i], 0, 0x3424);   // [b3 0 b2 0]
        lo = (y0 & 0x80008000u) | ((y0 >> 1) & 0x3f803f80u);
        hi = (y1 & 0x80008000u) | ((y1 >> 1) & 0x3f803f80u);
      }
      acc ^= lo + hi;
      x[i] = x[i] * 1664525u + 1013904223u;   // keep inputs changing (1 IMAD)
    }
  }
  long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
void run(torch::Tensor in, torch::Tensor out, torch::Tensor cyc, int64_t mode, int64_t nthr, int64_t iters) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  auto* i = (const unsigned*)in.data_ptr(); auto* o = (unsigned*)out.data_ptr(); auto* c = (long long*)cyc.data_ptr();
  if (mode == 0) k<0><<<132, nthr, 0, st>>>(i, o, c, iters);
  else if (mode == 1) k<1><<<132, nthr, 0, st>>>(i, o, c, iters);
  else if (mode == 2) k<2><<<132, nthr, 0, st>>>(i, o, c, iters);
  else k<3><<<132, nthr, 0, st>>>(i, o, c, iters);
}
"""
cpp = "void run(torch::Tensor in, torch::Tensor out, torch::Tensor cyc, int64_t mode, int64_t nthr, int64_t iters);"
mod = load_inline("cvt_rate_v1", cpp_sources=cpp, cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
inp = torch.randint(0, 2**31, (1024 * 8,), dtype=torch.int64, device="cuda").to(torch.int32)
out = torch.zeros(132 * 1024, dtype=torch.int32, device="cuda")
cyc = torch.zeros(132, dtype=torch.int64, device="cuda")
iters = 2000
for mode, name in ((0, "cvt x2"), (1, "bit trick"), (2, "half/half"), (3, "prmt trick")):
    for nthr in (128, 512, 1024):
        mod.run(inp, out, cyc, mode, nthr, iters); torch.cuda.synchronize()
        mod.run(inp, out, cyc, mode, nthr, iters); torch.cuda.synchronize()
        c = cyc.double().median().item()
        # per SM: nthr threads x iters x 8 words x 4 fp8 elements
        elems = nthr * iters * 8 * 4
        print(f"{name:10s} thr {nthr:4d}: {elems / c:6.1f} fp8 elements / clk / SM  ({c / (iters * 8):.1f} clk per inner step)")
