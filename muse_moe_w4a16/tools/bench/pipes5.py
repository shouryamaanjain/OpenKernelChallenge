"""Decode (v30 dequant of a fresh word) + NH mma.sync m16n8k16 per word (B fragments loop-invariant registers,
NH independent accumulators): SMSP cycles per word, 2 and 4 warps per SMSP."""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int NH>
__global__ void __launch_bounds__(512, 1) k(uint32_t seed, int iters, uint32_t* out, long long* cyc) {
  const uint32_t S = seed | 0x3f803f80u, T = seed ^ 0x40004000u;
  uint32_t bb[8];
#pragma unroll
  for (int h = 0; h < 8; h++) bb[h] = seed * (h + 3) + threadIdx.x;
  float acc[4][4];
#pragma unroll
  for (int c = 0; c < 4; c++) for (int i = 0; i < 4; i++) acc[c][i] = 0.f;
  uint32_t q = seed ^ (threadIdx.x * 0x9E3779B1u), sink = 0;
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
      q = q * 0x9E3779B1u + 0x7F4A7C15u;
      constexpr uint32_t P = 0x81C081C0u;
      const uint32_t a0 = hmul2(q & P, S), a1 = hmul2(__funnelshift_l(q, q, 10) & P, T);
      const uint32_t a2 = hmul2(__funnelshift_l(q, q, 13) & P, S), a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & P, T);
      if (NH == 0) sink ^= a0 ^ a1 ^ a2 ^ a3;
#pragma unroll
      for (int h = 0; h < NH; h++) mma(acc[h], a0, a1, a2, a3, bb[2 * h], bb[2 * h + 1]);
    }
  }
  const long long t1 = clock64();
  uint32_t s = sink ^ q;
#pragma unroll
  for (int c = 0; c < 4; c++) for (int i = 0; i < 4; i++) s ^= __float_as_uint(acc[c][i]);
  out[blockIdx.x * 512 + threadIdx.x] = s;
  if ((threadIdx.x & 31) == 0) cyc[blockIdx.x * 16 + (threadIdx.x >> 5)] = t1 - t0;
}
template <int NH> void L(int it, int th, uint32_t* o, long long* c) { k<NH><<<132, th>>>(7, it, o, c); }
void run(int64_t nh, int64_t it, int64_t th, torch::Tensor out, torch::Tensor cyc) {
  uint32_t* o = (uint32_t*)out.data_ptr(); long long* c = (long long*)cyc.data_ptr();
  switch (nh) { case 0: L<0>(it, th, o, c); break; case 1: L<1>(it, th, o, c); break; case 2: L<2>(it, th, o, c); break;
    case 3: L<3>(it, th, o, c); break; case 4: L<4>(it, th, o, c); break; }
}
'''
m = load_inline('pipes_bench5', cpp_sources='void run(int64_t nh, int64_t it, int64_t th, torch::Tensor out, torch::Tensor cyc);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
out = torch.zeros(132 * 512, dtype=torch.int32, device='cuda'); cyc = torch.zeros(132 * 16, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for th in (256, 512):
    wps = th // 128
    for nh in range(5):
        m.run(nh, 10, th, out, cyc); torch.cuda.synchronize()
        m.run(nh, 400, th, out, cyc); torch.cuda.synchronize()
        per = cyc.view(132, 16)[:, :th // 32].double().mean().item() / (400 * 16) / wps
        print(f'{wps} warps/SMSP: decode + {nh} HMMA per word: {per:6.2f} SMSP cycles per word', flush=True)
