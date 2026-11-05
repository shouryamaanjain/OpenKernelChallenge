"""Does prefetch.global.L1 make later ld.global.nc / ld.global.ca hits in L1? Latency of 16 x LDG.128 per lane (8 KB per
warp, as load_b) after: no prefetch (L2-resident), prefetch.L1, prefetch.L2, a prior ld.ca of the lines."""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
template <int MODE, int LD>
__global__ void __launch_bounds__(32, 1) k(const uint4* src, long long* cyc, uint32_t* out) {
  const int lane = threadIdx.x;
  const uint4* row = src + (size_t)blockIdx.x * 512;   // 8 KB per CTA
  // MODE 0 none, 1 prefetch.L1 (16 lines per lane), 2 prefetch.L2, 3 ld.ca warm-up (then L1 hit)
  if (MODE == 1) for (int q = 0; q < 2; q++) asm volatile("prefetch.global.L1 [%0];" ::"l"(row + (lane * 2 + q) * 8));
  if (MODE == 2) for (int q = 0; q < 2; q++) asm volatile("prefetch.global.L2 [%0];" ::"l"(row + (lane * 2 + q) * 8));
  uint32_t acc = 0;
  if (MODE == 3) for (int j = 0; j < 16; j++) { uint4 v; asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(row + j * 32 + lane)); acc ^= v.x; }
  // wait ~20 us for the prefetches to land
  const long long t0 = clock64();
  while (clock64() - t0 < 36000) {}
  uint4 b[16];
  const long long t1 = clock64();
#pragma unroll
  for (int j = 0; j < 16; j++) {
    if (LD == 0) b[j] = __ldg(row + j * 32 + lane);
    else asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[j].x), "=r"(b[j].y), "=r"(b[j].z), "=r"(b[j].w) : "l"(row + j * 32 + lane));
  }
#pragma unroll
  for (int j = 0; j < 16; j++) acc ^= b[j].x ^ b[j].w;
  asm volatile("" :: "r"(acc));
  const long long t2 = clock64();
  if (lane == 0) cyc[blockIdx.x] = t2 - t1;
  out[blockIdx.x * 32 + lane] = acc;
}
template <int M, int L> void run_(const uint4* s, long long* c, uint32_t* o) { k<M, L><<<132, 32>>>(s, c, o); }
void run(torch::Tensor src, int64_t mode, int64_t ld, torch::Tensor cyc, torch::Tensor out) {
  const uint4* s = (const uint4*)src.data_ptr(); long long* c = (long long*)cyc.data_ptr(); uint32_t* o = (uint32_t*)out.data_ptr();
  if (ld == 0) { if (mode == 0) run_<0, 0>(s, c, o); if (mode == 1) run_<1, 0>(s, c, o); if (mode == 2) run_<2, 0>(s, c, o); if (mode == 3) run_<3, 0>(s, c, o); }
  else { if (mode == 0) run_<0, 1>(s, c, o); if (mode == 1) run_<1, 1>(s, c, o); if (mode == 2) run_<2, 1>(s, c, o); if (mode == 3) run_<3, 1>(s, c, o); }
}
'''
m = load_inline('l1pf_bench', cpp_sources='void run(torch::Tensor src, int64_t mode, int64_t ld, torch::Tensor cyc, torch::Tensor out);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
src = torch.randint(0, 1 << 30, (132 * 512 * 4,), dtype=torch.int32, device='cuda')
cyc = torch.zeros(132, dtype=torch.int64, device='cuda'); out = torch.zeros(132 * 32, dtype=torch.int32, device='cuda')
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for ld, ldn in ((0, 'ld.global.nc (__ldg)'), (1, 'ld.global.ca')):
    for mode, nm in ((0, 'no prefetch (L2 hit)'), (1, 'prefetch.global.L1'), (2, 'prefetch.global.L2'), (3, 'prior ld.ca')):
        vals = []
        for rep in range(5):
            src.add_(0)  # keep src in L2 (written just now)
            torch.cuda.synchronize()
            m.run(src, mode, ld, cyc, out); torch.cuda.synchronize()
            vals.append(cyc.double().median().item())
        print(f'{ldn:22s} after {nm:22s}: {sorted(vals)[2]:6.0f} cycles for 16 x 16 B per lane', flush=True)
