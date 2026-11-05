"""L1 hits under an in-flight TMA stream (the kernel's situation): each reader CTA keeps KB of TMA bulk loads in flight
into its shared memory, then loads a 1 KB-per-warp row slice that is already in L1 (loaded once before), with
ld.global.ca (SASS LDG.STRONG.SM) or ld.global.nc (LDG.CONSTANT); and after a cp.async.ca touch instead of a load.
usage: python bench/l1fifo.py"""
import os, fcntl, statistics
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
constexpr int HD = 4096;
template <int NC> __device__ __forceinline__ uint4 ldx(const uint4* p) { return NC ? __ldg(p) : __ldca(p); }
template <int NC> __device__ __forceinline__ unsigned long long timed_slice(const uint16_t* src) {
  const unsigned long long t0 = gt();
  uint4 q[16];
  for (;;) {
    bool bad = false;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      q[2 * j] = ldx<NC>(reinterpret_cast<const uint4*>(src + j * 64));
      q[2 * j + 1] = ldx<NC>(reinterpret_cast<const uint4*>(src + j * 64 + 8));
    }
#pragma unroll
    for (int j = 0; j < 16; j++) bad |= q[j].x == 0xdeadbeefu;
    if (!__any_sync(0xffffffffu, bad)) break;
  }
  return gt() - t0;
}
// mode: 0 = prime with a load of the same instruction, 1 = prime with cp.async.ca touches; tma_kb: bytes in flight
__global__ void __launch_bounds__(288, 1) k(int mode, int nc, int tma_kb, const uint16_t* rows, const char* wsrc, unsigned long long* out) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) unsigned long long bar;
  __shared__ __align__(16) uint4 scratch[32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x;
  const uint32_t bar_s = (uint32_t)__cvta_generic_to_shared(&bar);
  if (threadIdx.x == 0) { asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(bar_s)); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  const int g = lane >> 2, c = lane & 3;
  const uint16_t* src = rows + (size_t)((b * 3 + (g % 3)) % 384) * HD + (warp & 7) * 512 + 16 * c;
  // prime L1 with this warp's slice (warps 0-7)
  if (warp < 8) {
    if (mode == 0) { if (nc) timed_slice<1>(src); else timed_slice<0>(src); }
    else {
      for (int j = 0; j < 8; j++) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(&scratch[lane])), "l"(src + j * 64) : "memory");
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(&scratch[lane])), "l"(src + j * 64 + 8) : "memory");
      }
      asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    }
  }
  __syncthreads();
  // the TMA stream: warp 8 issues tma_kb KB of bulk loads into shared memory (fresh DRAM data), then everyone times
  if (warp == 8 && lane == 0 && tma_kb > 0) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar_s), "r"(tma_kb * 1024) : "memory");
    for (int q = 0; q < tma_kb / 4; q++)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 4096, [%2];"
                   :: "r"(dst + q * 4096), "l"(wsrc + ((size_t)b * 160 + q * 4) * 1024), "r"(bar_s) : "memory");
  }
  __syncthreads();
  if (warp < 8) {
    const unsigned long long d = nc ? timed_slice<1>(src) : timed_slice<0>(src);
    if (lane == 0) out[b * 8 + warp] = d;
  }
  if (warp == 8 && lane == 0 && tma_kb > 0) {
    uint32_t ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bar_s) : "memory");
  }
}
torch::Tensor run(int mode, int nc, int tma_kb, torch::Tensor rows, torch::Tensor wsrc) {
  auto out = torch::zeros({132 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);
  k<<<132, 288, 160 * 1024>>>(mode, nc, tma_kb, (const uint16_t*)rows.data_ptr(), (const char*)wsrc.data_ptr(), (unsigned long long*)out.data_ptr());
  return out;
}
'''
m = load_inline('l1fifo1', 'torch::Tensor run(int mode, int nc, int tma_kb, torch::Tensor rows, torch::Tensor wsrc);', cuda_sources=[CU],
                functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda'); sink = torch.zeros(1, device='cuda')
rows = torch.ones(384 * 4096, dtype=torch.int16, device='cuda')
wsrc = torch.ones(132 * 160 * 1024 // 4 + 4096, dtype=torch.float32, device='cuda')
def go(mode, nc, kb):
    sink.add_(flush.sum()); torch.cuda.synchronize()
    o = m.run(mode, nc, kb, rows, wsrc); torch.cuda.synchronize()
    return (o.view(132, 8).double() / 1000.0).median().item()
for kb in (0, 72, 144):
    for mode, mn in ((0, 'primed by a load'), (1, 'primed by cp.async.ca')):
        for nc, nn in ((0, 'ld.ca '), (1, 'ldg.nc')):
            r = statistics.median(go(mode, nc, kb) for _ in range(7))
            print(f'TMA in flight {kb:3d} KB | {mn:22s} | {nn}: slice load {r:5.2f} us', flush=True)
