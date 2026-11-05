"""Per-SMSP issue throughput of decode building blocks on sm_90 (H100): LOP3, SHF, IMAD.SHL, HMUL2 (bf16x2), PRMT,
alone and mixed, with W warps per SMSP (all SMs busy). Prints cycles per warp-instruction per SMSP.
usage: python bench/pipes.py"""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
#define N_IT 4096
// 8 independent chains per thread (ILP 8); each op kind in inline asm so ptxas cannot fold it
template <int KIND>
__device__ __forceinline__ void op(uint32_t& x, uint32_t m) {
  if (KIND == 0) asm volatile("lop3.b32 %0, %0, %1, 0x0f0f0f0f, 0xc8;" : "+r"(x) : "r"(m));     // (a & b) | c-ish
  if (KIND == 1) asm volatile("shf.l.wrap.b32 %0, %0, %0, 3;" : "+r"(x));                       // funnel shift
  if (KIND == 2) asm volatile("mul.lo.u32 %0, %0, 8;" : "+r"(x));                                // IMAD.SHL
  if (KIND == 3) asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(x) : "r"(m));                  // HMUL2.BF16
  if (KIND == 4) asm volatile("prmt.b32 %0, %0, %1, 0x5140;" : "+r"(x) : "r"(m));               // PRMT
  if (KIND == 5) asm volatile("and.b32 %0, %0, %1;" : "+r"(x) : "r"(m));                         // LOP3 (and)
  if (KIND == 6) asm volatile("shl.b32 %0, %0, 3;" : "+r"(x));                                   // SHL
  if (KIND == 7) asm volatile("fma.rn.f32 %0, %0, 0f3f800001, 0f00000001;" : "+r"(x));           // FFMA
}
template <int K1, int K2>
__global__ void k(uint32_t* out, uint32_t m, long long* cyc) {
  uint32_t x[8];
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] = threadIdx.x * 7 + i;
  __syncthreads();
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < N_IT; it++) {
#pragma unroll
    for (int i = 0; i < 8; i++) { op<K1>(x[i], m); if (K2 >= 0) op<K2 < 0 ? 0 : K2>(x[i], m); }
  }
  const long long t1 = clock64();
  uint32_t s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s ^= x[i];
  if (s == 0x12345678u) out[0] = s;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
torch::Tensor run(int k1, int k2, int warps) {
  auto o = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  auto c = torch::zeros({132}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  dim3 g(132), b(32 * warps);
  uint32_t* op_ = (uint32_t*)o.data_ptr(); long long* cp = (long long*)c.data_ptr();
#define L(A, B) if (k1 == A && k2 == B) k<A, B><<<g, b>>>(op_, 0x3f803f80u, cp);
  L(0,-1) L(1,-1) L(2,-1) L(3,-1) L(4,-1) L(5,-1) L(6,-1) L(7,-1)
  L(0,3) L(1,3) L(2,3) L(0,2) L(1,2) L(0,1) L(5,2) L(5,3) L(6,2) L(4,3) L(0,7)
  return c;
}
'''
m = load_inline('pipes1', 'torch::Tensor run(int k1, int k2, int warps);', cuda_sources=[CU], functions=['run'],
                extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
names = {0: 'LOP3', 1: 'SHF', 2: 'IMAD.SHL', 3: 'HMUL2', 4: 'PRMT', 5: 'AND', 6: 'SHL', 7: 'FFMA'}
for warps in (8, 16):
    print(f'== {warps} warps per SM ({warps // 4} per SMSP)', flush=True)
    for k1, k2 in ((0,-1),(1,-1),(2,-1),(3,-1),(4,-1),(5,-1),(6,-1),(7,-1),(0,3),(1,3),(2,3),(0,2),(1,2),(0,1),(5,2),(5,3),(6,2),(4,3),(0,7)):
        m.run(k1, k2, warps); torch.cuda.synchronize()
        c = m.run(k1, k2, warps); torch.cuda.synchronize()
        cyc = c.double().median().item()
        ninstr = 4096 * 8 * (2 if k2 >= 0 else 1) * (warps // 4)   # warp-instructions per SMSP
        nm = names[k1] + ('+' + names[k2] if k2 >= 0 else '')
        print(f'{nm:16s}: {cyc / ninstr:5.2f} cycles per warp-instruction per SMSP', flush=True)
