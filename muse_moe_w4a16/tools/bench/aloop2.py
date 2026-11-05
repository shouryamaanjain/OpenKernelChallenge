"""The kernel's own A-unit loop (stage_mma from sub_v128, copied verbatim) on a shared-memory stage, all SMs:
NW consumer warps per SM (2 or 4 per SMSP); warp w runs stage_mma on granules 4 (w % 8) .. +3 of a 36 KB stage,
repeatedly (the next 'unit' alternates between two stages). Prints cycles per warp-word per SMSP and per 36 KB unit.
usage: python bench/aloop.py"""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
parts = open('/work/muse_moe_w4a16/bench/aloop_parts2.cu').read()
CU = r'''
#include <stdint.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
constexpr int GRAN = 1152;
constexpr int STAGE = 32 * GRAN;
''' + parts + r'''
__global__ void __launch_bounds__(512, 1) k(const uint4* src, float* out, long long* cyc, int iters) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 2 * STAGE / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = src[i];
  uint4 bq[8][2];
#pragma unroll
  for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(0x3f803f80u + lane, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u); bq[j][1] = bq[j][0]; }
  __syncthreads();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; it++) {
    stage_mma(sm + (it & 1) * STAGE, warp & 7, lane, bq, acc);
  }
  const long long t1 = clock64();
  out[blockIdx.x * blockDim.x + tid] = acc[0] + acc[1] + acc[2] + acc[3];
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
}
torch::Tensor run(torch::Tensor src, int iters, int nt) {
  auto o = torch::zeros({132 * 512}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto c = torch::zeros({132}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * STAGE);
  k<<<132, nt, 2 * STAGE>>>((const uint4*)src.data_ptr(), (float*)o.data_ptr(), (long long*)c.data_ptr(), iters);
  return c;
}
'''
import sys
DQV = int(sys.argv[1]) if len(sys.argv) > 1 else 0
m = load_inline(f'aloop2_v{DQV}', 'torch::Tensor run(torch::Tensor src, int iters, int nt);', cuda_sources=[CU], functions=['run'],
                extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math', f'-DDQV={DQV}'])
src = torch.randint(0, 2**31 - 1, (2 * 32 * 1152 // 4,), dtype=torch.int64, device='cuda').to(torch.int32)
# scales: plausible E4M3-ish bytes so the products stay finite (not needed for timing)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
IT = 4000
print('DQV', DQV)
for nt in (256, 512):
    m.run(src, IT, nt); torch.cuda.synchronize()
    c = m.run(src, IT, nt); torch.cuda.synchronize()
    cyc = c.double().median().item()
    wps = nt // 128
    per_ww = cyc / (wps * IT * 32)            # each warp: 32 words per call
    print(f'{wps} warps/SMSP: {per_ww:5.2f} cycles per warp-word per SMSP -> {per_ww * 64:6.0f} cycles per 36 KB unit '
          f'({per_ww * 64 / 1.77:5.0f} ns at 1.77 GHz)', flush=True)
