"""Throughput of the integer-multiply forms a decode could use to move bit placement off the ALU pipe (IMAD.SHL,
IMAD.HI, IMAD.WIDE) alone and against LOP3, and of whole decode variants with an HMMA per word (2 warps/SMSP)."""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lop(uint32_t a, uint32_t b) { uint32_t d; asm volatile("lop3.b32 %0, %1, %2, 0x81C081C0, 0x6a;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t imad_shl(uint32_t a) { uint32_t d; asm volatile("mul.lo.u32 %0, %1, 8;" : "=r"(d) : "r"(a)); return d; }
__device__ __forceinline__ uint32_t imad_hi(uint32_t a, uint32_t b) { uint32_t d; asm volatile("mul.hi.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint64_t imad_wide(uint32_t a, uint32_t b) { uint64_t d; asm volatile("mul.wide.u32 %0, %1, %2;" : "=l"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t imad(uint32_t a, uint32_t b) { uint32_t d; asm volatile("mul.lo.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
// decode variants (constants arbitrary but instruction mixes exact)
template <int V>
__device__ __forceinline__ void dq(uint32_t q, uint32_t S, uint32_t T, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  constexpr uint32_t P = 0x81C081C0u;
  if (V == 0) {  // v30: 5 LOP3 + 2 SHF + 1 IMAD
    a0 = q & P;
    a1 = __funnelshift_l(q, q, 10) & P;
    a2 = __funnelshift_l(q, q, 13) & P;
    a3 = ((q & 0x001B001Bu) * 0x1084u) & P;
  } else if (V == 1) {  // 5 LOP3 + 2 IMAD.SHL + IMAD.WIDE
    a0 = q & P;
    a1 = (q << 3) & P;
    a2 = (q << 6) & P;
    const uint64_t w = (uint64_t)(q & 0x6C006C00u) * 0x42100u;
    a3 = ((uint32_t)w | (uint32_t)(w >> 32)) & P;
  } else if (V == 2) {  // 5 LOP3 + 2 IMAD.SHL + IMAD + IMAD.HI
    a0 = q & P;
    a1 = (q << 3) & P;
    a2 = (q << 6) & P;
    const uint32_t m = q & 0x6C006C00u;
    a3 = (m * 0x42100u | __umulhi(m, 0x42100u)) & P;
  }
  a0 = hmul2(a0, S); a1 = hmul2(a1, T); a2 = hmul2(a2, S); a3 = hmul2(a3, T);
}
template <int OP>
__global__ void __launch_bounds__(256, 1) k(uint32_t seed, int iters, uint32_t* out, long long* cyc) {
  uint32_t r[8];
#pragma unroll
  for (int i = 0; i < 8; i++) r[i] = seed * (threadIdx.x + 1) * (i + 3);
  float acc[4][4];
#pragma unroll
  for (int c = 0; c < 4; c++) for (int i = 0; i < 4; i++) acc[c][i] = 0.f;
  const uint32_t m = seed | 0x3f803f80u, b0 = seed * 3, b1 = seed * 5;
  uint32_t q = seed ^ threadIdx.x;
  __shared__ __align__(128) uint32_t sbuf[16 * 128];
  for (int i = threadIdx.x; i < 16 * 128; i += 256) sbuf[i] = i * 0x00010001u;
  __syncthreads();
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sbuf);
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
      if (OP < 10) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          uint32_t& x = r[i];
          if (OP == 0) x = imad_shl(x);
          if (OP == 1) x = imad_hi(x, m);
          if (OP == 2) { const uint64_t w = imad_wide(x, m); x = (uint32_t)w ^ (uint32_t)(w >> 32); }
          if (OP == 3) x = imad(x, m);
          if (OP == 4) x = (i & 1) ? lop(x, m) : imad_hi(x, m);
          if (OP == 5) x = (i & 1) ? lop(x, m) : imad_shl(x);
          if (OP == 6) x = (i & 1) ? lop(x, m) : hmul2(x, m);
        }
      } else {
        // decode of one word + HMMA (OP 10..12: variants 0..2; OP 20..22: no HMMA)
        q = q * 0x9E3779B1u + 0x7F4A7C15u;  // a fresh word (1 IMAD), same in every variant
        uint32_t a0, a1, a2, a3;
        dq<(OP % 10)>(q, m, b0, a0, a1, a2, a3);
        if (OP < 20) mma(acc[j & 3], a0, a1, a2, a3, b0, b1);
        else if (OP < 30) { r[0] ^= a0; r[1] ^= a1; r[2] ^= a2; r[3] ^= a3; }
        else {
          constexpr int NH = OP == 30 ? 1 : OP == 31 ? 2 : OP == 32 ? 4 : OP == 33 ? 2 : 4;
          uint32_t bb[8];
#pragma unroll
          for (int h = 0; h < 8; h++) bb[h] = b0 + h;
          if (OP >= 33) {  // B fragments from shared memory: one ldmatrix.x4 per 2 HMMAs
#pragma unroll
            for (int h = 0; h < NH / 2; h++)
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(bb[4 * h]), "=r"(bb[4 * h + 1]), "=r"(bb[4 * h + 2]), "=r"(bb[4 * h + 3]) : "r"(sb + (uint32_t)((j * 2 + h) & 15) * 512 + (threadIdx.x & 31) * 16));
          }
#pragma unroll
          for (int h = 0; h < NH; h++) mma(acc[h & 3], a0, a1, a2, a3, bb[2 * h], bb[2 * h + 1]);
        }
      }
    }
  }
  const long long t1 = clock64();
  uint32_t s = q;
#pragma unroll
  for (int i = 0; i < 8; i++) s ^= r[i];
#pragma unroll
  for (int c = 0; c < 4; c++) for (int i = 0; i < 4; i++) s ^= __float_as_uint(acc[c][i]);
  out[blockIdx.x * 256 + threadIdx.x] = s;
  if ((threadIdx.x & 31) == 0) cyc[blockIdx.x * 8 + (threadIdx.x >> 5)] = t1 - t0;
}
template <int OP> void L(int iters, uint32_t* o, long long* c) { k<OP><<<132, 256>>>(7, iters, o, c); }
void run(int64_t op, int64_t iters, torch::Tensor out, torch::Tensor cyc) {
  uint32_t* o = (uint32_t*)out.data_ptr(); long long* c = (long long*)cyc.data_ptr();
  switch (op) {
    case 0: L<0>(iters, o, c); break; case 1: L<1>(iters, o, c); break; case 2: L<2>(iters, o, c); break;
    case 3: L<3>(iters, o, c); break; case 4: L<4>(iters, o, c); break; case 5: L<5>(iters, o, c); break;
    case 6: L<6>(iters, o, c); break;
    case 10: L<10>(iters, o, c); break; case 11: L<11>(iters, o, c); break; case 12: L<12>(iters, o, c); break;
    case 20: L<20>(iters, o, c); break; case 21: L<21>(iters, o, c); break; case 22: L<22>(iters, o, c); break;
    case 30: L<30>(iters, o, c); break; case 31: L<31>(iters, o, c); break; case 32: L<32>(iters, o, c); break;
    case 33: L<33>(iters, o, c); break; case 34: L<34>(iters, o, c); break;
  }
}
'''
m = load_inline('pipes_bench4b', cpp_sources='void run(int64_t op, int64_t iters, torch::Tensor out, torch::Tensor cyc);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
out = torch.zeros(132 * 256, dtype=torch.int32, device='cuda'); cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
names = {30: 'v30 + 1 HMMA (regs)', 31: 'v30 + 2 HMMA (regs)', 32: 'v30 + 4 HMMA (regs)', 33: 'v30 + 2 HMMA + ldsm', 34: 'v30 + 4 HMMA + 2 ldsm', 20: 'v30 decode'}
_unused = {0: 'IMAD.SHL', 1: 'IMAD.HI', 2: 'IMAD.WIDE (+LOP)', 3: 'IMAD', 4: 'LOP3+IMAD.HI', 5: 'LOP3+IMAD.SHL', 6: 'LOP3+HMUL2',
         10: 'v30 decode + HMMA', 11: '5ALU wide + HMMA', 12: '5ALU hi + HMMA', 20: 'v30 decode', 21: '5ALU wide', 22: '5ALU hi'}
for op, nm in names.items():
    m.run(op, 10, out, cyc); torch.cuda.synchronize()
    m.run(op, 400, out, cyc); torch.cuda.synchronize()
    per = cyc.float().mean().item() / (400 * 16) / 2   # per SMSP per j-iteration (2 warps/SMSP)
    unit = 'per 8 instrs' if op < 10 else 'per word'
    print(f'{nm:22s}: {per:6.2f} SMSP cycles {unit}', flush=True)
