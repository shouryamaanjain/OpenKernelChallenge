"""Cold instruction fetch on sm_90: is it per-warp-stream latency bound or per-SM bandwidth bound, and how much do
in-flight TMA bytes slow it? Each chunk = straight-line code of NI independent add.u32 over 16 registers (IADD3, 1 per
cycle per SMSP: execution is not the limit). After an L2 flush, time:
  mode 0: warp 0 runs chunks 0..K-1 back to back
  mode 2: warps 0, 1 each run half the chunks
  mode 1: warp w runs chunk w (K warps at once, 2 per SMSP)
  +tma  : thread 0 of warp 11 first issues TMA bulk loads of TB KB (fresh DRAM data) into shared memory, then the
          code runs while they are in flight (the response FIFO the kernel's startup sees)
All SMs run the same code (like the kernel). usage: python bench/ifetch.py"""
import os, fcntl, statistics
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

NI = 256      # instructions per chunk (4 KB)
K = 8         # chunks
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
__global__ void __launch_bounds__(384, 1) k(int mode, int tma_kb, const char* src, unsigned long long* out, uint32_t* sink) {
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
  if (tma_kb > 0 && threadIdx.x == 352) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar_s), "r"(tma_kb * 1024) : "memory");
    for (int c = 0; c < tma_kb / 4; c++)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 4096, [%2];"
                   :: "r"(dst + c * 4096), "l"(src + ((size_t)blockIdx.x * tma_kb + c * 4) * 1024), "r"(bar_s) : "memory");
  }
  __syncwarp();
  const unsigned long long t0 = gt();
  if (mode == 0) { if (warp == 0) for (int c = 0; c < ''' + str(K) + r'''; c++) run_chunk(c, v); }
  else if (mode == 1) { if (warp < ''' + str(K) + r''') run_chunk(warp, v); }
  else if (mode == 2) { if (warp < 2) for (int c = warp * ''' + str(K // 2) + r'''; c < (warp + 1) * ''' + str(K // 2) + r'''; c++) run_chunk(c, v); }
  const unsigned long long t1 = gt();
  if (lane == 0) { out[(blockIdx.x * 12 + warp) * 2] = t0; out[(blockIdx.x * 12 + warp) * 2 + 1] = t1; }
  if (tma_kb > 0 && threadIdx.x == 352) {
    uint32_t ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar_s) : "memory");
    out[(blockIdx.x * 12 + 11) * 2 + 1] = gt();
  }
  uint32_t s = 0;
  for (int i = 0; i < 16; i++) s += v[i];
  if (s == 0x12345678u) sink[threadIdx.x] = s;
}
torch::Tensor run(int mode, int grid, int tma_kb, torch::Tensor src) {
  auto out = torch::zeros({grid * 12 * 2}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  auto sink = torch::zeros({384}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  const int smem = 160 * 1024;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<<<grid, 384, smem>>>(mode, tma_kb, (const char*)src.data_ptr(), (unsigned long long*)out.data_ptr(), (uint32_t*)sink.data_ptr());
  return out;
}
'''
m = load_inline('ifetch3', 'torch::Tensor run(int mode, int grid, int tma_kb, torch::Tensor src);', cuda_sources=[CU],
                functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(128 << 20, dtype=torch.float32, device='cuda')
G = torch.cuda.get_device_properties(0).multi_processor_count
src = torch.ones(G * 160 * 1024 // 4 + 1024, dtype=torch.float32, device='cuda')
def go(mode, grid, tma_kb, cold=True):
    if cold:
        flush.mul_(1.0000001); torch.cuda.synchronize()
    o = m.run(mode, grid, tma_kb, src); torch.cuda.synchronize()
    o = o.view(grid, 12, 2).double()
    act = o[:, :11, 1] > 0
    t0 = o[:, :11, 0][act].min()
    dur = (o[:, :11, 1][act].max() - t0) / 1000.0
    tm = (o[:, 11, 1].max() - t0).item() / 1000.0 if tma_kb else 0.0
    return dur, tm
for grid in (1, G):
    for tma_kb in (0, 72, 144):
        for mode, nm in ((0, '1 warp x 8 chunks'), (2, '2 warps x 4 chunks'), (1, '8 warps x 1 chunk')):
            rs = [go(mode, grid, tma_kb) for _ in range(5)]
            ws = [go(mode, grid, 0, cold=False) for _ in range(3)]
            print(f'grid {grid:3d} tma {tma_kb:3d} KB {nm:20s}: cold {statistics.median(r[0] for r in rs):6.2f} us'
                  f' (tma done {statistics.median(r[1] for r in rs):5.2f}) | warm no-tma {statistics.median(r[0] for r in ws):6.2f} us', flush=True)
print(f'code: {K} chunks x {NI} instr = {K * NI * 16 / 1024:.0f} KB')
