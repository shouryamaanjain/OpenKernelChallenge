"""HMMA (mma.sync m16n8k16 bf16) against the decode's ALU / FMA-pipe work: cycles per k-step per SMSP, for the A path's
instruction mix, with 2 or 4 warps per SMSP. Which resource binds the A loop on Hopper?"""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// NL lop3 + NH hmul2 + NI imad per k-step, NM mmas per k-step (0 or 1), NC accumulator chains
template <int NL, int NH, int NI, int NM, int NC>
__global__ void __launch_bounds__(512, 1) k(uint32_t seed, int iters, uint32_t* out, long long* cyc) {
  uint32_t r[8];
#pragma unroll
  for (int i = 0; i < 8; i++) r[i] = seed * (threadIdx.x + 1) * (i + 3);
  float acc[NC][4];
#pragma unroll
  for (int c = 0; c < NC; c++) for (int i = 0; i < 4; i++) acc[c][i] = 0.f;
  const uint32_t m = seed | 0x81C081C0u, b0 = seed * 3, b1 = seed * 5;
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 16; j++) {
#pragma unroll
      for (int l = 0; l < NL; l++) asm volatile("lop3.b32 %0, %0, %1, 0x81C081C0, 0x6a;" : "+r"(r[l & 7]) : "r"(r[(l + 3) & 7]));
#pragma unroll
      for (int h = 0; h < NH; h++) asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r[(h + 4) & 7]) : "r"(m));
#pragma unroll
      for (int i = 0; i < NI; i++) asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(r[(i + 2) & 7]) : "r"(m), "r"(b0));
      if (NM) mma(acc[j % NC], r[0], r[1], r[2], r[3], b0, b1);
    }
  }
  const long long t1 = clock64();
  uint32_t s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s ^= r[i];
#pragma unroll
  for (int c = 0; c < NC; c++) for (int i = 0; i < 4; i++) s ^= __float_as_uint(acc[c][i]);
  out[blockIdx.x * 512 + threadIdx.x] = s;
  if ((threadIdx.x & 31) == 0) cyc[blockIdx.x * 16 + (threadIdx.x >> 5)] = t1 - t0;
}
template <int NL, int NH, int NI, int NM, int NC> void L(int iters, int threads, uint32_t* o, long long* c) {
  k<NL, NH, NI, NM, NC><<<132, threads>>>(7, iters, o, c);
}
void run(int64_t op, int64_t iters, int64_t threads, torch::Tensor out, torch::Tensor cyc) {
  uint32_t* o = (uint32_t*)out.data_ptr(); long long* c = (long long*)cyc.data_ptr();
  switch (op) {
    case 0: L<0, 0, 0, 1, 4>(iters, threads, o, c); break;   // HMMA only, 4 chains
    case 1: L<0, 0, 0, 1, 8>(iters, threads, o, c); break;   // HMMA only, 8 chains
    case 2: L<8, 0, 0, 0, 1>(iters, threads, o, c); break;   // 8 LOP3
    case 3: L<8, 0, 0, 1, 4>(iters, threads, o, c); break;   // 8 LOP3 + HMMA
    case 4: L<0, 4, 2, 1, 4>(iters, threads, o, c); break;   // 4 HMUL2 + 2 IMAD + HMMA
    case 5: L<8, 4, 2, 0, 1>(iters, threads, o, c); break;   // decode mix, no HMMA
    case 6: L<8, 4, 2, 1, 4>(iters, threads, o, c); break;   // decode mix + HMMA (the A loop)
    case 7: L<8, 4, 2, 1, 8>(iters, threads, o, c); break;   // same, 8 chains
    case 8: L<4, 4, 2, 1, 4>(iters, threads, o, c); break;   // half the ALU + HMMA
    case 9: L<6, 4, 2, 1, 4>(iters, threads, o, c); break;   // 6 LOP3 mix + HMMA
  }
}
'''
m = load_inline('pipes_bench3', cpp_sources='void run(int64_t op, int64_t iters, int64_t threads, torch::Tensor out, torch::Tensor cyc);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
out = torch.zeros(132 * 512, dtype=torch.int32, device='cuda'); cyc = torch.zeros(132 * 16, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
names = ['HMMA (4 chains)', 'HMMA (8 chains)', '8 LOP3', '8 LOP3 + HMMA', '4 HMUL2 + 2 IMAD + HMMA', '8L 4H 2I (no HMMA)',
         '8L 4H 2I + HMMA', '8L 4H 2I + HMMA (8 ch)', '4L 4H 2I + HMMA', '6L 4H 2I + HMMA']
for threads in (256, 512):
    wps = threads // 32 // 4
    for op, nm in enumerate(names):
        cyc.zero_()
        m.run(op, 10, threads, out, cyc); torch.cuda.synchronize()
        m.run(op, 400, threads, out, cyc); torch.cuda.synchronize()
        nw = threads // 32
        cy = cyc.view(132, 16)[:, :nw].float().mean().item() / (400 * 16)   # per k-step per warp
        print(f'{wps} warps/SMSP {nm:26s}: {cy:6.2f} cycles per k-step per warp -> {cy / wps:6.2f} per SMSP k-step', flush=True)
