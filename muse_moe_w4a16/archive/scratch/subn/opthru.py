# per-op issue throughput on sm_90: cycles per warp instruction per SMSP (8 independent chains, 8 warps / SMSP)
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <stdint.h>
#include <cuda_bf16.h>
template <int OP>
__global__ void __launch_bounds__(1024, 1) k(uint32_t* out, int iters, long long* cyc) {
  uint32_t v[8];
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = threadIdx.x * 7919u + i * 104729u;
  const uint32_t m = 0x81C081C0u + (uint32_t)(iters >> 30);
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      uint32_t x = v[i];
      if (OP == 0) asm volatile("lop3.b32 %0, %0, %1, %2, 0x6a;" : "+r"(x) : "r"(m), "r"(v[(i + 1) & 7]));
      if (OP == 1) asm volatile("shf.l.wrap.b32 %0, %0, %0, 10;" : "+r"(x));
      if (OP == 2) asm volatile("prmt.b32 %0, %0, %1, 0x3021;" : "+r"(x) : "r"(m));
      if (OP == 3) asm volatile("mad.lo.u32 %0, %0, 1024, %1;" : "+r"(x) : "r"(m));
      if (OP == 4) asm volatile("shl.b32 %0, %0, 3;" : "+r"(x));
      if (OP == 5) asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(x) : "r"(m));
      if (OP == 6) asm volatile("shf.l.clamp.b32 %0, %0, %1, 10;" : "+r"(x) : "r"(m));
      if (OP == 7) asm volatile("shr.u32 %0, %0, 3;" : "+r"(x));
      v[i] = x;
    }
  }
  long long t1 = clock64();
  if ((threadIdx.x & 31) == 0) cyc[blockIdx.x * 32 + (threadIdx.x >> 5)] = t1 - t0;
  uint32_t s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s ^= v[i];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
void run(torch::Tensor out, torch::Tensor cyc, int64_t op, int64_t iters) {
  long long* c = reinterpret_cast<long long*>(cyc.data_ptr<int64_t>());
  uint32_t* o = reinterpret_cast<uint32_t*>(out.data_ptr<int>());
  switch (op) {
    case 0: k<0><<<132, 1024>>>(o, (int)iters, c); break;
    case 1: k<1><<<132, 1024>>>(o, (int)iters, c); break;
    case 2: k<2><<<132, 1024>>>(o, (int)iters, c); break;
    case 3: k<3><<<132, 1024>>>(o, (int)iters, c); break;
    case 4: k<4><<<132, 1024>>>(o, (int)iters, c); break;
    case 5: k<5><<<132, 1024>>>(o, (int)iters, c); break;
    case 6: k<6><<<132, 1024>>>(o, (int)iters, c); break;
    case 7: k<7><<<132, 1024>>>(o, (int)iters, c); break;
  }
}
"""
m = load_inline("opthru1", cpp_sources="void run(torch::Tensor out, torch::Tensor cyc, int64_t op, int64_t iters);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
out = torch.zeros(132 * 1024, dtype=torch.int32, device="cuda")
cyc = torch.zeros(132 * 32, dtype=torch.int64, device="cuda")
iters = 2000
names = ["lop3", "shf.l.wrap", "prmt", "imad(mad.lo)", "shl", "hmul2.bf16", "shf.l.clamp", "shr"]
for op in range(8):
    m.run(out, cyc, op, iters); torch.cuda.synchronize()
    c = cyc.view(132, 32).double().max().item()
    # per SMSP: 8 warps x iters x 8 instructions
    print(f"{names[op]:>14s}: {c / (8 * iters * 8):5.2f} cycles per warp instruction per SMSP", flush=True)
