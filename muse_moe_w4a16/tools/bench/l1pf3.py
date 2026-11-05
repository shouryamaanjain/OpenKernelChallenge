"""Cross-warp L1 reuse: warp 1 touches 8 KB of lines with ld.global.ca; later warp 0 loads them (16 x LDG.128 per lane).
Variants: no touch, same-warp touch, other-warp touch; and with warps 2-3 streaming TMA bulk copies into shared
memory meanwhile (smem carveout as in the kernel: 228 KB dynamic smem requested)."""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
template <int MODE, int TMA>
__global__ void __launch_bounds__(128, 1) k(const uint4* src, const uint8_t* big, long long* cyc, uint32_t* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint4* row = src + (size_t)blockIdx.x * 512;   // 8 KB per CTA
  __shared__ volatile int flag;
  __shared__ __align__(8) unsigned long long bar[2];
  const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(bar);
  if (threadIdx.x == 0) { flag = 0; mbar_init(b0, 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  uint32_t acc = 0;
  if (warp == 2 && TMA && lane == 0) {  // stream 36 KB stages into smem for ~40 us
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(sm);
    for (int i = 0; i < 40; i++) {
      mbar_expect_tx(b0, 36864);
      tma_load(dst + (i & 3) * 36864, big + ((size_t)blockIdx.x * 40 + i) * 36864, 36864, b0);
      mbar_wait(b0, i & 1);
    }
  }
  if (warp == 1 && (MODE == 3 || MODE == 4)) {  // other-warp cp.async touch (.ca / .cg), 16 B per chunk, scratch dst
    __shared__ __align__(16) uint4 scratch[32];
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(scratch + lane);
    for (int i = 0; i < 16; i++) {
      if (MODE == 3) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(row + i * 32 + lane) : "memory");
      else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(row + i * 32 + lane) : "memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
  }
  if (warp == 1 && MODE == 2) {  // other-warp touch
    uint32_t tv[16];
    for (int i = 0; i < 16; i++) asm volatile("ld.global.ca.b32 %0, [%1];" : "=r"(tv[i]) : "l"(reinterpret_cast<const char*>(row) + (i * 32 + lane) * 16) : "memory");
    for (int i = 0; i < 16; i++) acc ^= tv[i];
  }
  if (warp == 0) {
    if (MODE == 1) {  // same-warp touch
      uint32_t tv[16];
      for (int i = 0; i < 16; i++) asm volatile("ld.global.ca.b32 %0, [%1];" : "=r"(tv[i]) : "l"(reinterpret_cast<const char*>(row) + (i * 32 + lane) * 16) : "memory");
      for (int i = 0; i < 16; i++) acc ^= tv[i];
    }
    const long long t0 = clock64();
    while (clock64() - t0 < 36000) {}
    uint4 b[16];
    const long long t1 = clock64();
#pragma unroll
    for (int j = 0; j < 16; j++) b[j] = __ldg(row + j * 32 + lane);
#pragma unroll
    for (int j = 0; j < 16; j++) acc ^= b[j].x ^ b[j].w;
    asm volatile("" :: "r"(acc));
    const long long t2 = clock64();
    if (lane == 0) cyc[blockIdx.x] = t2 - t1;
  }
  out[blockIdx.x * 128 + threadIdx.x] = acc;
}
template <int M, int T> void run_(const uint4* s, const uint8_t* bg, long long* c, uint32_t* o) {
  const int smem = TMA_SMEM;
  cudaFuncSetAttribute(k<M, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k<M, T><<<132, 128, smem>>>(s, bg, c, o);
}
void run(torch::Tensor src, torch::Tensor big, int64_t mode, int64_t tma, torch::Tensor cyc, torch::Tensor out) {
  const uint4* s = (const uint4*)src.data_ptr(); const uint8_t* bg = big.data_ptr<uint8_t>(); long long* c = (long long*)cyc.data_ptr(); uint32_t* o = (uint32_t*)out.data_ptr();
  if (tma == 0) { if (mode == 0) run_<0, 0>(s, bg, c, o); if (mode == 1) run_<1, 0>(s, bg, c, o); if (mode == 2) run_<2, 0>(s, bg, c, o); if (mode == 3) run_<3, 0>(s, bg, c, o); if (mode == 4) run_<4, 0>(s, bg, c, o); }
  else { if (mode == 0) run_<0, 1>(s, bg, c, o); if (mode == 1) run_<1, 1>(s, bg, c, o); if (mode == 2) run_<2, 1>(s, bg, c, o); if (mode == 3) run_<3, 1>(s, bg, c, o); if (mode == 4) run_<4, 1>(s, bg, c, o); }
}
'''
for smem in (4 * 36864, 220 * 1024):
    m = load_inline(f'l1pf3_bench_{smem}', cpp_sources='void run(torch::Tensor src, torch::Tensor big, int64_t mode, int64_t tma, torch::Tensor cyc, torch::Tensor out);',
                    cuda_sources=CU.replace('TMA_SMEM', str(smem)), functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
    src = torch.randint(0, 1 << 30, (132 * 512 * 4,), dtype=torch.int32, device='cuda')
    big = torch.randint(0, 255, (132 * 40 * 36864,), dtype=torch.uint8, device='cuda')
    cyc = torch.zeros(132, dtype=torch.int64, device='cuda'); out = torch.zeros(132 * 128, dtype=torch.int32, device='cuda')
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    for tma in (0, 1):
        for mode, nm in ((0, 'no touch'), (2, 'other-warp ld.ca touch'), (3, 'other-warp cp.async.ca'), (4, 'other-warp cp.async.cg')):
            vals = []
            for rep in range(5):
                src.add_(0); torch.cuda.synchronize()
                m.run(src, big, mode, tma, cyc, out); torch.cuda.synchronize()
                vals.append(cyc.double().median().item())
            print(f'smem {smem // 1024:3d} KB, TMA stream {tma}: {nm:16s}: {sorted(vals)[2]:6.0f} cycles', flush=True)
    lk.close()
