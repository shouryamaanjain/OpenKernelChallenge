"""Does clock64 advance while every warp of an SM sleeps (nanosleep / mbarrier try_wait suspend)?"""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <torch/extension.h>
#include <stdint.h>
__global__ void k(long long* out, int mode, int iters) {
  __shared__ __align__(8) unsigned long long bar;
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared(&bar)), "r"(1024));
  __syncthreads();
  unsigned long long g0, g1; long long c0, c1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0)); c0 = clock64();
  unsigned a = threadIdx.x;
  for (int i = 0; i < iters; i++) {
    if (mode == 0) { for (int j = 0; j < 200; j++) a = a * 1664525u + 1013904223u; }       // busy
    else if (mode == 1) { __nanosleep(1000); }                                               // sleep
    else if (mode == 2) {                                                                    // mbarrier try_wait (never completes) with a suspend hint
      unsigned ok;
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\nselp.u32 %0, 1, 0, p;\n}\n"
                   : "=r"(ok) : "r"((unsigned)__cvta_generic_to_shared(&bar)), "r"(0), "r"(1000));
      a += ok;
    }
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1)); c1 = clock64();
  if (threadIdx.x == 0) { out[blockIdx.x * 2] = c1 - c0; out[blockIdx.x * 2 + 1] = (long long)(g1 - g0) + (a == 7 ? 1 : 0); }
}
void run(torch::Tensor out, int64_t mode, int64_t iters) { k<<<132, 384>>>((long long*)out.data_ptr(), (int)mode, (int)iters); }
'''
m = load_inline('clksleep', cpp_sources='void run(torch::Tensor out, int64_t mode, int64_t iters);', cuda_sources=CU, functions=['run'],
                extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
out = torch.zeros(132 * 2, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for mode, name, it in ((0, 'busy ALU', 20000), (1, 'nanosleep 1us', 20000), (2, 'try_wait suspend', 20000)):
    m.run(out, mode, 100); torch.cuda.synchronize()
    m.run(out, mode, it); torch.cuda.synchronize()
    o = out.view(132, 2).double()
    print(f"{name:18s}: {o[:, 1].median().item() / 1e6:7.2f} ms  clock64/globaltimer {(o[:, 0] / o[:, 1]).median().item():.4f} GHz")
