"""Per-SMSP throughput (2 warps/SMSP) of independent SHF.L.W (funnel rotate), SHF.L (plain shift), LOP3, PRMT, IMAD.SHL,
IADD3, LEA with runtime operands so ptxas cannot fold chains (8 independent chains, 16 ops each per iteration)."""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
template <int OP>
__global__ void __launch_bounds__(256, 1) k(uint32_t seed, int iters, uint32_t* out, long long* cyc) {
  uint32_t r[8];
#pragma unroll
  for (int i = 0; i < 8; i++) r[i] = seed * (threadIdx.x + 1) * (i + 3);
  const uint32_t m = seed | 0x81C081C0u, sh = (seed & 7) + 3;  // runtime shift amount
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint32_t& x = r[i];
        if (OP == 0) asm volatile("shf.l.wrap.b32 %0, %0, %0, %1;" : "+r"(x) : "r"(sh));      // rotate (runtime)
        if (OP == 1) asm volatile("shf.l.wrap.b32 %0, %0, %0, 10;" : "+r"(x));                // rotate (immediate)
        if (OP == 2) asm volatile("shl.b32 %0, %0, %1;" : "+r"(x) : "r"(sh));                  // plain shift (runtime)
        if (OP == 3) asm volatile("lop3.b32 %0, %0, %1, 0x81C081C0, 0x6a;" : "+r"(x) : "r"(m));
        if (OP == 4) asm volatile("prmt.b32 %0, %0, %1, 0x3210;" : "+r"(x) : "r"(m));
        if (OP == 5) asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x) : "r"(sh), "r"(m));  // IMAD (runtime mult)
        if (OP == 6) asm volatile("add.u32 %0, %0, %1;" : "+r"(x) : "r"(m));                  // IADD
        if (OP == 7) { if (i & 1) asm volatile("shf.l.wrap.b32 %0, %0, %0, 10;" : "+r"(x)); else asm volatile("lop3.b32 %0, %0, %1, 0x81C081C0, 0x6a;" : "+r"(x) : "r"(m)); }
      }
    }
  }
  const long long t1 = clock64();
  uint32_t s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s ^= r[i];
  out[blockIdx.x * 256 + threadIdx.x] = s;
  if ((threadIdx.x & 31) == 0) cyc[blockIdx.x * 8 + (threadIdx.x >> 5)] = t1 - t0;
}
template <int OP> void L(int it, uint32_t* o, long long* c) { k<OP><<<132, 256>>>(7, it, o, c); }
void run(int64_t op, int64_t it, torch::Tensor out, torch::Tensor cyc) {
  uint32_t* o = (uint32_t*)out.data_ptr(); long long* c = (long long*)cyc.data_ptr();
  switch (op) { case 0: L<0>(it, o, c); break; case 1: L<1>(it, o, c); break; case 2: L<2>(it, o, c); break;
    case 3: L<3>(it, o, c); break; case 4: L<4>(it, o, c); break; case 5: L<5>(it, o, c); break;
    case 6: L<6>(it, o, c); break; case 7: L<7>(it, o, c); break; }
}
'''
m = load_inline('pipes_bench6', cpp_sources='void run(int64_t op, int64_t it, torch::Tensor out, torch::Tensor cyc);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
out = torch.zeros(132 * 256, dtype=torch.int32, device='cuda'); cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
names = ['SHF.L.W rotate (reg amount)', 'SHF.L.W rotate (imm 10)', 'SHL (reg amount)', 'LOP3', 'PRMT', 'IMAD (reg mult)', 'IADD', 'LOP3 + rotate (1:1)']
for op, nm in enumerate(names):
    m.run(op, 10, out, cyc); torch.cuda.synchronize()
    m.run(op, 500, out, cyc); torch.cuda.synchronize()
    per = cyc.double().mean().item() / (500 * 16 * 8) / 2
    print(f'{nm:30s}: {per:5.2f} SMSP cycles per instruction', flush=True)
