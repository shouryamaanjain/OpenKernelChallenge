"""Startup with L2 bulk prefetch instead of TMA (all SMs, cold L2): does cp.async.bulk.prefetch.L2 of the first
stages leave the SM's response FIFO free for cold code / small loads while DRAM already works, and do TMAs issued
DELAY ns later still land as early as direct TMAs at t0?
  mode 0: thread 352 TMAs NS stages of 36 KB at t0 (today's start-up burst)
  mode 1: thread 352 bulk-prefetches the NS stages to L2 at t0, waits DELAY ns, then TMAs them
  mode 2: no weights at all (cold code alone)
Meanwhile warp 0 runs 32 KB of cold straight-line code from t0 (time to finish = 'code'), and warp 1 does one
dependent 16 B load of a cold line per 128 B (8 loads) after t0 ('ld8': B-row-like latency).
Per stage: landing time after t0 (median over SMs). usage: python bench/l2pf_start.py"""
import os, fcntl, statistics
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

NI = 256      # instructions per chunk (4 KB)
K = 8         # chunks: 32 KB of code
NS = 4        # stages
STG = 36864
body = []
for c in range(K):
    lines = []
    for i in range(NI):
        a, b = i % 16, (i * 7 + 3) % 16
        if b == a: b = (b + 1) % 16
        lines.append(f'"add.u32 %{a}, %{a}, %{b};\\n"')
    regs = ", ".join(f'"+r"(v[{j}])' for j in range(16))
    body.append(f'''__device__ __noinline__ void chunk{c}(uint32_t* v) {{
  asm volatile({" ".join(lines)} : {regs});
}}''')
calls = "\n".join(f"    case {c}: chunk{c}(v); break;" for c in range(K))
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
__global__ void __launch_bounds__(384, 1) k(int mode, int delay, const char* src, const char* cold, unsigned long long* out, uint32_t* sink) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) unsigned long long bar[''' + str(NS) + r'''];
  __shared__ unsigned long long t0s;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t v[16];
  for (int i = 0; i < 16; i++) v[i] = threadIdx.x * (i + 1);
  if (threadIdx.x == 0) {
    for (int s = 0; s < ''' + str(NS) + r'''; s++)
      asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"((uint32_t)__cvta_generic_to_shared(&bar[s])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    t0s = gt();
  }
  __syncthreads();
  const unsigned long long t0 = t0s;
  unsigned long long* o = out + blockIdx.x * 16;
  const char* base = src + (size_t)blockIdx.x * ''' + str(NS * STG) + r''';
  if (threadIdx.x == 352 && mode != 2) {
    if (mode == 1) {
      for (int s = 0; s < ''' + str(NS) + r'''; s++)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + s * ''' + str(STG) + r'''), "r"(''' + str(STG) + r''') : "memory");
      while (gt() - t0 < (unsigned long long)delay) { }
    }
    for (int s = 0; s < ''' + str(NS) + r'''; s++) {
      const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar[s]);
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(''' + str(STG) + r''') : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"((uint32_t)__cvta_generic_to_shared(smem + s * ''' + str(STG) + r''')), "l"(base + s * ''' + str(STG) + r'''), "r"(''' + str(STG) + r'''), "r"(b) : "memory");
    }
    for (int s = 0; s < ''' + str(NS) + r'''; s++) {
      const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar[s]);
      uint32_t ok = 0;
      while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
      o[s] = gt() - t0;
    }
  }
  if (warp == 0) {
    for (int c = 0; c < ''' + str(K) + r'''; c++) run_chunk(c, v);
    if (lane == 0) o[8] = gt() - t0;
  }
  if (warp == 1) {
    // 8 dependent loads of cold lines (B-row-like): this SM's own 1 KB of 'cold'
    const char* c = cold + (size_t)blockIdx.x * 1024;
    uint32_t acc = 0;
    for (int i = 0; i < 8; i++) {
      uint32_t x;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(x) : "l"(c + i * 128 + (acc & 4)));
      acc += x;
    }
    if (lane == 0) { o[9] = gt() - t0; if (acc == 0x12345678u) sink[0] = acc; }
  }
  uint32_t s = 0;
  for (int i = 0; i < 16; i++) s += v[i];
  if (s == 0x12345678u) sink[threadIdx.x] = s;
}
torch::Tensor run(int mode, int delay, int grid, torch::Tensor src, torch::Tensor cold) {
  auto out = torch::zeros({grid * 16}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  auto sink = torch::zeros({384}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  const int smem = ''' + str(NS * STG) + r''';
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<grid, 384, smem>>>(mode, delay, (const char*)src.data_ptr(), (const char*)cold.data_ptr(), (unsigned long long*)out.data_ptr(), (uint32_t*)sink.data_ptr());
  return out;
}
'''
m = load_inline('l2pfst1', 'torch::Tensor run(int mode, int delay, int grid, torch::Tensor src, torch::Tensor cold);', cuda_sources=[CU],
                functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(128 << 20, dtype=torch.float32, device='cuda')
G = torch.cuda.get_device_properties(0).multi_processor_count
src = torch.ones(G * NS * STG // 4 + 1024, dtype=torch.float32, device='cuda')
cold = torch.ones(G * 1024 // 4 + 1024, dtype=torch.float32, device='cuda')
def go(mode, delay):
    flush.mul_(1.0000001); torch.cuda.synchronize()
    o = m.run(mode, delay, G, src, cold); torch.cuda.synchronize()
    return o.view(G, 16).double() / 1000.0
for mode, delay in ((2, 0), (0, 0), (1, 0), (1, 300), (1, 600), (1, 1000), (1, 1500), (1, 2500)):
    rs = [go(mode, delay) for _ in range(7)]
    med = lambda col: statistics.median(r[:, col].median().item() for r in rs)
    mx = lambda col: statistics.median(r[:, col].max().item() for r in rs)
    st = ' '.join(f'{med(s):5.2f}' for s in range(NS)) if mode != 2 else ' (none)'
    print(f'mode {mode} delay {delay:4d} ns: stages land (med) {st} | last max {mx(NS - 1) if mode != 2 else 0:5.2f}'
          f' | code32K {med(8):5.2f} | ld8 {med(9):5.2f} us', flush=True)
