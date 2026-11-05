"""Aggregate DRAM read bandwidth vs access pattern (all SMs, TMA ring, cold L2): does the kernel's pattern (every SM
streaming its own contiguous region) lose bandwidth against SMs reading interleaved chunks of one region?"""
import os, sys, fcntl, statistics
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
// mode 0: SM b reads its own contiguous region; mode 1: the k-th chunk of SM b is chunk (k * G + b) of one region
__global__ void __launch_bounds__(64, 1) stream(const uint8_t* buf, int nchunk, int chunk, int slots, int mode, long long* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm), bars = base + slots * chunk;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, G = gridDim.x, b = blockIdx.x;
  if (threadIdx.x == 0) {
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 1 && lane == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < nchunk; i++) {
      if (i >= slots) mbar_wait(bars + (slots + s) * 8, ph ^ 1);
      mbar_expect_tx(bars + s * 8, chunk);
      const long long idx = mode == 0 ? (long long)b * nchunk + i : (long long)i * G + b;
      tma_load(base + s * chunk, buf + idx * chunk, chunk, bars + s * 8);
      if (++s == slots) { s = 0; ph ^= 1; }
    }
  } else if (warp == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < nchunk; i++) {
      mbar_wait(bars + s * 8, ph);
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + (slots + s) * 8);
      if (++s == slots) { s = 0; ph ^= 1; }
    }
  }
}
void run(torch::Tensor buf, int64_t nchunk, int64_t chunk, int64_t slots, int64_t mode, int64_t grid) {
  const int smem = slots * chunk + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<grid, 64, smem>>>(buf.data_ptr<uint8_t>(), nchunk, chunk, slots, mode, nullptr);
}
'''

if __name__ == '__main__':
    m = load_inline('dram_pattern1', cpp_sources='void run(torch::Tensor buf, int64_t nchunk, int64_t chunk, int64_t slots, int64_t mode, int64_t grid);',
                    cuda_sources=CU, functions=['run'], verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
    grid = torch.cuda.get_device_properties(0).multi_processor_count
    total_mb = int(os.environ.get('TOTAL_MB', '640'))
    buf = torch.randint(0, 256, (total_mb << 20,), dtype=torch.uint8, device='cuda')
    flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    for chunk, slots in ((36864, 4), (36864, 5), (73728, 3), (18432, 8)):
        nchunk = (total_mb << 20) // (chunk * grid)
        for mode in (0, 1):
            ts = []
            for rep in range(7):
                flush.fill_(1.0); torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); m.run(buf, nchunk, chunk, slots, mode, grid); b.record(); torch.cuda.synchronize()
                ts.append(a.elapsed_time(b) * 1e-3)
            t = statistics.median(ts)
            print(f'chunk {chunk // 1024:3d} KB x {slots} slots, {"contiguous per SM" if mode == 0 else "interleaved     "}: '
                  f'{nchunk * chunk * grid / t / 1e12:5.2f} TB/s ({t * 1e6:.0f} us)', flush=True)
