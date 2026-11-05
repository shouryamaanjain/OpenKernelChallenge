"""Cost of mbarrier.try_wait on an already-completed phase, of mbarrier.arrive (relaxed / release), and of a warpgroup
named barrier, per warp (8 warps per CTA, all SMs)."""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
template <int OP>
__global__ void __launch_bounds__(256, 1) k(int iters, long long* cyc, int* out) {
  __shared__ __align__(8) unsigned long long bars[16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(bars);
  if (threadIdx.x == 0) {
    for (int i = 0; i < 16; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b0 + i * 8), "r"(1));
    // complete phase 0 of barriers 0..7
    for (int i = 0; i < 8; i++) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b0 + i * 8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  int acc = 0;
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    const uint32_t bar = b0 + (it & 7) * 8;
    if (OP == 0) {  // try_wait on a completed phase (parity 0)
      uint32_t ok;
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar) : "memory");
      acc += ok;
    } else if (OP == 1) {  // test_wait (non-blocking) on a completed phase
      uint32_t ok;
      asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar) : "memory");
      acc += ok;
    } else if (OP == 2) {  // relaxed arrive by lane 0 on a barrier of 16 (count 1: completes a phase each time)
      if (lane == 0) asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(b0 + (8 + (it & 7)) * 8) : "memory");
      __syncwarp();
    } else if (OP == 3) {  // release arrive by lane 0
      if (lane == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(b0 + (8 + (it & 7)) * 8) : "memory");
      __syncwarp();
    } else if (OP == 4) {  // warpgroup named barrier (128 threads)
      asm volatile("bar.sync %0, 128;" ::"r"(1 + (warp >> 2)) : "memory");
    } else if (OP == 5) {  // nothing (loop overhead)
      acc += it;
    }
  }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  out[blockIdx.x * 256 + threadIdx.x] = acc;
}
template <int OP> void L(int it, long long* c, int* o) { k<OP><<<132, 256>>>(it, c, o); }
void run(int64_t op, int64_t it, torch::Tensor cyc, torch::Tensor out) {
  long long* c = (long long*)cyc.data_ptr(); int* o = out.data_ptr<int>();
  switch (op) { case 0: L<0>(it, c, o); break; case 1: L<1>(it, c, o); break; case 2: L<2>(it, c, o); break;
    case 3: L<3>(it, c, o); break; case 4: L<4>(it, c, o); break; case 5: L<5>(it, c, o); break; }
}
'''
m = load_inline('mbar_lat', cpp_sources='void run(int64_t op, int64_t it, torch::Tensor cyc, torch::Tensor out);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda'); out = torch.zeros(132 * 256, dtype=torch.int32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for op, nm in [(0, 'try_wait (complete)'), (1, 'test_wait (complete)'), (2, 'arrive.relaxed lane0'), (3, 'arrive.release lane0'), (4, 'bar.sync 128'), (5, 'empty loop')]:
    m.run(op, 100, cyc, out); torch.cuda.synchronize()
    m.run(op, 10000, cyc, out); torch.cuda.synchronize()
    print(f'{nm:24s}: {cyc.double().median().item() / 10000:6.1f} cycles per op per warp (8 warps/SM)', flush=True)
