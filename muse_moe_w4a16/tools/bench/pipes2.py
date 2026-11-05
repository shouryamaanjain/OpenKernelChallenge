"""Per-SMSP throughput of single instruction types (8 warps/CTA = 2 per SMSP, 1 CTA/SM), cycles per warp-instruction."""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <stdint.h>
#include <torch/extension.h>
template <int OP>
__global__ void __launch_bounds__(256, 1) k(uint32_t seed, int iters, uint32_t* out, long long* cyc) {
  uint32_t r[16];
#pragma unroll
  for (int i = 0; i < 16; i++) r[i] = seed * (threadIdx.x + 1) * (i + 3);
  const uint32_t m = seed | 0x81C081C0u;
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int i = 0; i < 16; i++) {
        uint32_t& x = r[i];
        if (OP == 0) asm volatile("lop3.b32 %0, %0, 0x81C081C0, 0, 0xc0;" : "+r"(x));                      // LOP3 r, imm
        if (OP == 1) asm volatile("mul.lo.u32 %0, %0, 8;" : "+r"(x));                                       // IMAD.SHL
        if (OP == 2) asm volatile("shr.b32 %0, %0, 3;" : "+r"(x));                                          // SHF.R
        if (OP == 3) asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(x) : "r"(m));                         // HMUL2
        if (OP == 4) { if (i & 1) asm volatile("lop3.b32 %0, %0, 0x81C081C0, 0, 0xc0;" : "+r"(x)); else asm volatile("mul.lo.u32 %0, %0, 8;" : "+r"(x)); }
        if (OP == 5) { if (i & 1) asm volatile("lop3.b32 %0, %0, 0x81C081C0, 0, 0xc0;" : "+r"(x)); else asm volatile("shr.b32 %0, %0, 3;" : "+r"(x)); }
        if (OP == 6) { if (i & 1) asm volatile("mul.lo.u32 %0, %0, 8;" : "+r"(x)); else asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(x) : "r"(m)); }
        if (OP == 7) { if (i & 1) asm volatile("lop3.b32 %0, %0, 0x81C081C0, 0, 0xc0;" : "+r"(x)); else asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(x) : "r"(m)); }
        if (OP == 8) { // decode-like mix per 16: 6 lop3, 3 imad.shl, 2 shf, 4 hmul2, 1 other(lop3)
          const int k = i;
          if (k < 7) asm volatile("lop3.b32 %0, %0, 0x81C081C0, 0, 0xc0;" : "+r"(x));
          else if (k < 10) asm volatile("mul.lo.u32 %0, %0, 8;" : "+r"(x));
          else if (k < 12) asm volatile("shr.b32 %0, %0, 3;" : "+r"(x));
          else asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(x) : "r"(m));
        }
        if (OP == 9) { // same mix but shifts all as IMAD (no SHF)
          const int k = i;
          if (k < 7) asm volatile("lop3.b32 %0, %0, 0x81C081C0, 0, 0xc0;" : "+r"(x));
          else if (k < 12) asm volatile("mul.lo.u32 %0, %0, 8;" : "+r"(x));
          else asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(x) : "r"(m));
        }
        if (OP == 10) { // lop3 with 3 regs
          asm volatile("lop3.b32 %0, %0, %1, %2, 0xe8;" : "+r"(x) : "r"(m), "r"(r[(i + 1) & 15]));
        }
        if (OP == 11) { // prmt
          asm volatile("prmt.b32 %0, %0, 0, 0x4440;" : "+r"(x));
        }
      }
    }
  }
  const long long t1 = clock64();
  uint32_t s = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) s ^= r[i];
  out[blockIdx.x * 256 + threadIdx.x] = s;
  if ((threadIdx.x & 31) == 0) cyc[blockIdx.x * 8 + (threadIdx.x >> 5)] = t1 - t0;
}
template <int OP> void L(int iters, uint32_t* o, long long* c) { k<OP><<<132, 256>>>(7, iters, o, c); }
void run(int64_t op, int64_t iters, torch::Tensor out, torch::Tensor cyc) {
  uint32_t* o = (uint32_t*)out.data_ptr(); long long* c = (long long*)cyc.data_ptr();
  switch (op) { case 0: L<0>(iters, o, c); break; case 1: L<1>(iters, o, c); break; case 2: L<2>(iters, o, c); break;
    case 3: L<3>(iters, o, c); break; case 4: L<4>(iters, o, c); break; case 5: L<5>(iters, o, c); break;
    case 6: L<6>(iters, o, c); break; case 7: L<7>(iters, o, c); break; case 8: L<8>(iters, o, c); break;
    case 9: L<9>(iters, o, c); break; case 10: L<10>(iters, o, c); break; case 11: L<11>(iters, o, c); break; }
}
'''
m = load_inline('pipes_bench2', cpp_sources='void run(int64_t op, int64_t iters, torch::Tensor out, torch::Tensor cyc);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
out = torch.zeros(132 * 256, dtype=torch.int32, device='cuda'); cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
names = ['LOP3 imm', 'IMAD.SHL', 'SHF.R', 'HMUL2', 'LOP3+IMAD.SHL', 'LOP3+SHF', 'IMAD.SHL+HMUL2', 'LOP3+HMUL2', 'decode mix (7L 3I 2S 4H)', 'mix shifts as IMAD (7L 5I 4H)', 'LOP3 3reg', 'PRMT imm']
for op, nm in enumerate(names):
    m.run(op, 10, out, cyc); torch.cuda.synchronize()
    m.run(op, 1000, out, cyc); torch.cuda.synchronize()
    cy = cyc.float().mean().item() / (1000 * 128)   # per warp-instruction, per warp
    print(f'{nm:18s}: {cy:5.2f} cycles per instr per warp  -> {cy / 2:5.2f} per SMSP-instr (2 warps/SMSP)', flush=True)
