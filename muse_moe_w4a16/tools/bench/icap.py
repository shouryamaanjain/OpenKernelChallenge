"""Instruction-cache capacity per SM (sm_90): warp 0 runs chunks 0..K-1 once (warming), then thread 352 starts TMA
bulk loads of TB KB per SM (fills the response FIFO), then warp 0 runs the same chunks again (timed). If the code
still sits in the SM's instruction caches the second pass is as fast as a warm pass; if not, its misses queue
behind the in-flight TMA bytes. All SMs run it. usage: python bench/icap.py"""
import os, fcntl, statistics
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

NI = 256      # instructions per chunk (4 KB)
KMAX = 48     # chunks (192 KB)
body = []
for c in range(KMAX):
    lines = []
    for i in range(NI):
        a, b = i % 16, (i * 7 + 3 + c) % 16
        if b == a: b = (b + 1) % 16
        lines.append(f'"add.u32 %{a}, %{a}, %{b};\\n"')
    regs = ", ".join(f'"+r"(v[{j}])' for j in range(16))
    body.append(f'''__device__ __noinline__ void chunk{c}(uint32_t* v) {{
  asm volatile({" ".join(lines)} : {regs});
}}''')
calls = "\n".join(f"    case {c}: chunk{c}(v); break;" for c in range(KMAX))
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
''' + "\n".join(body) + r'''
__device__ __noinline__ void run_chunk(int c, uint32_t* v) {
  switch (c) {
''' + calls + r'''
  }
}
__global__ void __launch_bounds__(384, 1) k(int nk, int tma_kb, int warm, const char* src, unsigned long long* out, uint32_t* sink) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) unsigned long long bar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t v[16];
  for (int i = 0; i < 16; i++) v[i] = threadIdx.x * (i + 1);
  const uint32_t bar_s = (uint32_t)__cvta_generic_to_shared(&bar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(bar_s));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  unsigned long long w0 = gt();
  if (warm && warp == 0) for (int c = 0; c < nk; c++) run_chunk(c, v);
  unsigned long long w1 = gt();
  __syncthreads();
  if (tma_kb > 0 && threadIdx.x == 352) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar_s), "r"(tma_kb * 1024) : "memory");
    for (int c = 0; c < tma_kb / 4; c++)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 4096, [%2];"
                   :: "r"(dst + c * 4096), "l"(src + ((size_t)blockIdx.x * tma_kb + c * 4) * 1024), "r"(bar_s) : "memory");
  }
  __syncthreads();
  const unsigned long long t0 = gt();
  if (warp == 0) for (int c = 0; c < nk; c++) run_chunk(c, v);
  const unsigned long long t1 = gt();
  if (threadIdx.x == 0) { out[blockIdx.x * 4] = t0; out[blockIdx.x * 4 + 1] = t1; out[blockIdx.x * 4 + 2] = w1 - w0; }
  if (tma_kb > 0 && threadIdx.x == 352) {
    uint32_t ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar_s) : "memory");
    out[blockIdx.x * 4 + 3] = gt() - t0;
  }
  uint32_t s = 0;
  for (int i = 0; i < 16; i++) s += v[i];
  if (s == 0x12345678u) sink[threadIdx.x] = s;
}
torch::Tensor run(int nk, int grid, int tma_kb, int warm, torch::Tensor src) {
  auto out = torch::zeros({grid * 4}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  auto sink = torch::zeros({384}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  const int smem = 160 * 1024;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<grid, 384, smem>>>(nk, tma_kb, warm, (const char*)src.data_ptr(), (unsigned long long*)out.data_ptr(), (uint32_t*)sink.data_ptr());
  return out;
}
'''
m = load_inline('icap1', 'torch::Tensor run(int nk, int grid, int tma_kb, int warm, torch::Tensor src);', cuda_sources=[CU],
                functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(128 << 20, dtype=torch.float32, device='cuda')
G = torch.cuda.get_device_properties(0).multi_processor_count
src = torch.ones(G * 160 * 1024 // 4 + 1024, dtype=torch.float32, device='cuda')
def go(nk, tma_kb, warm):
    flush.mul_(1.0000001); torch.cuda.synchronize()
    o = m.run(nk, G, tma_kb, warm, src); torch.cuda.synchronize()
    o = o.view(G, 4).double()
    return ((o[:, 1] - o[:, 0]) / 1000.0).median().item(), (o[:, 2] / 1000.0).median().item()
for nk in (4, 8, 16, 24, 32, 40, 48):
    r = {}
    for tma_kb, warm in ((0, 1), (144, 1), (144, 0)):
        xs = [go(nk, tma_kb, warm) for _ in range(5)]
        r[(tma_kb, warm)] = (statistics.median(x[0] for x in xs), statistics.median(x[1] for x in xs))
    print(f'{nk * 4:4d} KB code: second pass no-tma {r[(0, 1)][0]:6.2f} us | warmed + 144 KB tma {r[(144, 1)][0]:6.2f} us'
          f' | cold + 144 KB tma {r[(144, 0)][0]:6.2f} us | (warming pass {r[(0, 1)][1]:5.2f} us)', flush=True)
