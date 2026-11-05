"""Does HMMA (mma.sync m16n8k16) operand freshness change its cost and its interference with ALU work?
Roles per warp (2 warps per SMSP, all SMSPs): 1 ALU stream; 2 HMMA same A/B regs; 3 HMMA fresh A per instr (A rotated
through 32 regs, B fixed); 4 HMMA fresh A and B; 5 decode-like ALU+HMUL2 (no HMMA); 6 decode + HMMA fresh (A path)."""
import fcntl, torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
template <int RA, int RB>
__global__ void __launch_bounds__(256, 1) k(int iters, long long* cyc, uint32_t* out, uint32_t seed) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int role = warp < 4 ? RA : RB;
  uint32_t A[32], B[16];
#pragma unroll
  for (int i = 0; i < 32; i++) A[i] = (seed * (lane + 1) * (i + 3)) & 0x3F7F3F7Fu;
#pragma unroll
  for (int i = 0; i < 16; i++) B[i] = (seed * (lane + 7) * (i + 5)) & 0x3F7F3F7Fu;
  float acc[4][4] = {};
  uint32_t r[8];
#pragma unroll
  for (int i = 0; i < 8; i++) r[i] = A[i] ^ B[i];
  __syncthreads();
  const long long t0 = clock64();
  if (role == 1) {
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int i = 0; i < 8; i++) r[i] = (r[i] & 0x81C081C0u) ^ __funnelshift_l(r[i], r[i], 10);
    }
  } else if (role == 2) {
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int c = 0; c < 8; c++) mma(acc[c & 3], A[0], A[1], A[2], A[3], B[0], B[1]);
    }
  } else if (role == 3) {
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int c = 0; c < 8; c++) mma(acc[c & 3], A[4 * c], A[4 * c + 1], A[4 * c + 2], A[4 * c + 3], B[0], B[1]);
    }
  } else if (role == 4) {
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int c = 0; c < 8; c++) mma(acc[c & 3], A[4 * c], A[4 * c + 1], A[4 * c + 2], A[4 * c + 3], B[2 * c], B[2 * c + 1]);
    }
  } else if (role >= 5) {
    for (int it = 0; it < iters; it++) {
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const uint32_t q = A[4 * w] + it;
        const uint32_t a0 = hmul2(q & 0x81C081C0u, B[14]);
        const uint32_t a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, B[15]);
        const uint32_t a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, B[14]);
        const uint32_t a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, B[15]);
        if (role == 6) mma(acc[w & 1], a0, a1, a2, a3, B[2 * w], B[2 * w + 1]);
        else if (role == 7) {   // 32 tokens: 4 n8 tiles per decoded word
#pragma unroll
          for (int t = 0; t < 4; t++) mma(acc[t], a0, a1, a2, a3, B[(2 * w + 2 * t) & 15], B[(2 * w + 2 * t + 1) & 15]);
        } else if (role == 8) {   // 16 tokens: 2 n8 tiles
#pragma unroll
          for (int t = 0; t < 2; t++) mma(acc[2 * (w & 1) + t], a0, a1, a2, a3, B[(2 * w + 2 * t) & 15], B[(2 * w + 2 * t + 1) & 15]);
        } else r[w] ^= a0 ^ a1 ^ a2 ^ a3;
      }
    }
  }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  uint32_t s = 0; for (int i = 0; i < 8; i++) s ^= r[i];
  for (int c = 0; c < 4; c++) for (int j = 0; j < 4; j++) s ^= __float_as_uint(acc[c][j]);
  out[blockIdx.x * 256 + threadIdx.x] = s;
}
void run(int64_t a, int64_t b, int64_t iters, torch::Tensor cyc, torch::Tensor out) {
#define L(X, Y) if (a == X && b == Y) k<X, Y><<<132, 256>>>((int)iters, (long long*)cyc.data_ptr(), (uint32_t*)out.data_ptr(), 12345u);
  L(2,2) L(3,3) L(4,4) L(5,5) L(6,6) L(1,2) L(1,3) L(1,4) L(5,4) L(5,2) L(7,7) L(8,8)
}
'''
m = load_inline('hmma_ops_b2', cpp_sources='void run(int64_t a, int64_t b, int64_t iters, torch::Tensor cyc, torch::Tensor out);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda'); out = torch.zeros(132 * 256, dtype=torch.int32, device='cuda')
names = {1: 'ALU 16 op', 2: '8 HMMA same A/B', 3: '8 HMMA fresh A', 4: '8 HMMA fresh A+B', 5: '8 decodes (no HMMA)', 6: '8 decode+HMMA', 7: '8 decode+4 HMMA (N32)', 8: '8 decode+2 HMMA (N16)'}
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for a, b in [(5,5),(6,6),(8,8),(7,7)]:
    m.run(a, b, 500, cyc, out); torch.cuda.synchronize()
    m.run(a, b, 10000, cyc, out); torch.cuda.synchronize()
    c = cyc.view(132, 8).double()
    print(f'warp A {names[a]:20s} | warp B {names[b]:20s}: A {c[:, :4].median().item() / 10000:6.1f}  B {c[:, 4:].median().item() / 10000:6.1f} cycles/iter', flush=True)
