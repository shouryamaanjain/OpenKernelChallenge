"""Start-up burst shape (all SMs, cold L2): when does each SM's FIRST 36 KB stage land, depending on when its second
stage is requested?  mode 0: stage 0 only;  1: stages 0 and 1 together;  2: stage 1 DELAY ns after stage 0;
3: stage 1 right after stage 0 has landed.  Reports median / p90 landing times after t0 (globaltimer).
usage: python bench/startburst.py"""
import os, fcntl, statistics
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

STG = 36864
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void tma(uint32_t dst, const char* src, uint32_t bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(''' + str(STG) + r''') : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(''' + str(STG) + r'''), "r"(bar) : "memory");
}
__device__ __forceinline__ void waitb(uint32_t b) {
  uint32_t ok = 0;
  while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
}
__global__ void __launch_bounds__(128, 1) k(int mode, int delay, const char* src, unsigned long long* out, long long stride, int pretouch) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) unsigned long long bar[2];
  __shared__ unsigned long long t0s;
  const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(&bar[0]), b1 = (uint32_t)__cvta_generic_to_shared(&bar[1]);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(b0));
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(b1));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    t0s = gt();
  }
  __syncthreads();
  const unsigned long long t0 = t0s;
  const char* base = src + (size_t)blockIdx.x * (size_t)stride;
  if (pretouch && threadIdx.x < 32) {  // touch this SM's page (and its neighbours') first: TLB warm-up, 4 B loads
    const char* pg = base + (long long)(threadIdx.x - 16) * (2 << 20);
    if (pg >= src) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(pg)); if (v == 0x12345u) out[0] = v; }
    __syncwarp();
  }
  const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(smem), d1 = d0 + ''' + str(STG) + r''';
  if (threadIdx.x == 0) {
    tma(d0, base, b0);
    if (mode == 1) tma(d1, base + ''' + str(STG) + r''', b1);
    if (mode == 2) { while (gt() - t0 < (unsigned long long)delay) { } tma(d1, base + ''' + str(STG) + r''', b1); }
    waitb(b0);
    out[blockIdx.x * 2] = gt() - t0;
    if (mode == 3) tma(d1, base + ''' + str(STG) + r''', b1);
    if (mode != 0) { waitb(b1); out[blockIdx.x * 2 + 1] = gt() - t0; }
  }
}
torch::Tensor run(int mode, int delay, int grid, torch::Tensor src, int64_t stride, int pretouch) {
  auto out = torch::zeros({grid * 2}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * ''' + str(STG) + r''');
  k<<<grid, 128, 2 * ''' + str(STG) + r'''>>>(mode, delay, (const char*)src.data_ptr(), (unsigned long long*)out.data_ptr(), stride, pretouch);
  return out;
}
'''
m = load_inline('startburst2', 'torch::Tensor run(int mode, int delay, int grid, torch::Tensor src, int64_t stride, int pretouch);', cuda_sources=[CU],
                functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(128 << 20, dtype=torch.float32, device='cuda')
G = torch.cuda.get_device_properties(0).multi_processor_count
STRIDE_BIG = (2 << 20) * 3 + 4096 * 7  # every SM in its own 2 MB pages (~800 MB span), like the weights
src = torch.ones(G * STRIDE_BIG // 4 + 1024, dtype=torch.float32, device='cuda')
CUR = [2 * STG, 0]
def go(mode, delay):
    flush.mul_(1.0000001); torch.cuda.synchronize()
    o = m.run(mode, delay, G, src, CUR[0], CUR[1]); torch.cuda.synchronize()
    return o.view(G, 2).double() / 1000.0
for stride, pt, lab in ((2 * STG, 0, 'contiguous'), (STRIDE_BIG, 0, 'strided 6 MB'), (STRIDE_BIG, 1, 'strided + pretouch')):
  CUR[0], CUR[1] = stride, pt
  print('==', lab, flush=True)
  for mode, delay, nm in ((0, 0, 'stage 0 only'), (1, 0, 'both at t0'), (2, 500, 'stage 1 +0.5us'), (2, 1000, 'stage 1 +1us'),
                        (2, 2000, 'stage 1 +2us'), (3, 0, 'stage 1 after 0 lands')):
    rs = [go(mode, delay) for _ in range(9)]
    q = lambda c, f: statistics.median(f(r[:, c]) for r in rs)
    s0 = f'{q(0, lambda v: v.median().item()):5.2f} / p90 {q(0, lambda v: v.quantile(0.9).item()):5.2f}'
    s1 = f'{q(1, lambda v: v.median().item()):5.2f} / p90 {q(1, lambda v: v.quantile(0.9).item()):5.2f}' if mode else '-'
    print(f'{nm:24s}: stage 0 lands {s0} us | stage 1 lands {s1} us', flush=True)
