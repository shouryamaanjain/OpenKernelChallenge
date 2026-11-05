"""Can legacy HMMA (mma.sync m16n8k16) overlap with ALU (LOP3/SHF) and FMA-pipe (HMUL2/IMAD) work on one SM sub-partition?
Warps w and w+4 share SMSP w%4. Roles per warp: 0 idle, 1 ALU stream, 2 HMMA stream, 3 HMUL2 stream, 4 mixed (decode-like).
Prints cycles per iteration for each role combination (1 or 2 warps per SMSP, all 4 SMSPs busy)."""
import os, sys, fcntl, torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
template <int ROLE0, int ROLE1>
__global__ void __launch_bounds__(256, 1) k(int iters, long long* cyc, uint32_t* out, uint32_t seed) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int role = warp < 4 ? ROLE0 : ROLE1;
  uint32_t r[8]; for (int i = 0; i < 8; i++) r[i] = seed * (lane + 1) * (i + 3);
  float acc[4][4] = {};
  __syncthreads();
  const long long t0 = clock64();
  if (role == 1) {
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int i = 0; i < 8; i++) {   // 16 ALU ops per iteration, 8 independent chains
        r[i] = (r[i] & 0x81C081C0u) ^ __funnelshift_l(r[i], r[i], 10);
      }
    }
  } else if (role == 2) {
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int c = 0; c < 4; c++) mma(acc[c], r[0], r[1], r[2], r[3], r[4], r[5]);   // 4 HMMAs, 4 chains
    }
  } else if (role == 3) {
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int i = 0; i < 8; i++) r[i] = hmul2(r[i], 0x3F803F80u);   // 8 HMUL2
    }
  } else if (role == 4) {
    // decode-like: per word 7 ALU + 1 IMAD + 4 HMUL2, then 1 HMMA (2 words per iteration, 2 chains)
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int w = 0; w < 2; w++) {
        const uint32_t q = r[w] + it;
        const uint32_t a0 = hmul2(q & 0x81C081C0u, r[6]);
        const uint32_t a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, r[7]);
        const uint32_t a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, r[6]);
        const uint32_t a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, r[7]);
        mma(acc[w], a0, a1, a2, a3, r[4], r[5]);
      }
    }
  } else if (role == 5) {
    // decode-like without the HMMA (results folded into r so they stay live)
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int w = 0; w < 2; w++) {
        const uint32_t q = r[w] + it;
        const uint32_t a0 = hmul2(q & 0x81C081C0u, r[6]);
        const uint32_t a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, r[7]);
        const uint32_t a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, r[6]);
        const uint32_t a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, r[7]);
        r[2 + w] ^= a0 ^ a1 ^ a2 ^ a3;
      }
    }
  }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  uint32_t s = 0; for (int i = 0; i < 8; i++) s ^= r[i];
  for (int c = 0; c < 4; c++) for (int j = 0; j < 4; j++) s ^= __float_as_uint(acc[c][j]);
  out[blockIdx.x * 256 + threadIdx.x] = s;
}
void run(int64_t r0, int64_t r1, int64_t iters, torch::Tensor cyc, torch::Tensor out) {
#define L(A, B) if (r0 == A && r1 == B) k<A, B><<<132, 256>>>((int)iters, (long long*)cyc.data_ptr(), (uint32_t*)out.data_ptr(), 12345u);
  L(1,0) L(2,0) L(3,0) L(4,0) L(5,0) L(1,1) L(2,2) L(1,2) L(1,3) L(2,3) L(4,4) L(5,5) L(5,2) L(4,0)
}
'''
m = load_inline('overlap_b1', cpp_sources='void run(int64_t r0, int64_t r1, int64_t iters, torch::Tensor cyc, torch::Tensor out);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda'); out = torch.zeros(132 * 256, dtype=torch.int32, device='cuda')
names = {0: 'idle', 1: 'ALU(16 op)', 2: 'HMMA(4)', 3: 'HMUL2(8)', 4: 'decode2+HMMA2', 5: 'decode2 only'}
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for r0, r1 in [(1,0),(2,0),(3,0),(5,0),(4,0),(1,1),(2,2),(5,5),(4,4),(1,2),(1,3),(2,3),(5,2)]:
    m.run(r0, r1, 1000, cyc, out); torch.cuda.synchronize()
    m.run(r0, r1, 20000, cyc, out); torch.cuda.synchronize()
    c = cyc.view(132, 8).double()
    w0 = c[:, :4].median().item() / 20000; w1 = c[:, 4:].median().item() / 20000
    print(f'warp A {names[r0]:14s} warp B {names[r1]:14s}: A {w0:6.1f} cyc/iter   B {w1:6.1f} cyc/iter', flush=True)
