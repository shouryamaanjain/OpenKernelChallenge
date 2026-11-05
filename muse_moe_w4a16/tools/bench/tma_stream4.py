"""TMA bulk-copy streaming microbenchmark: per SM, a producer thread streams `per_sm` bytes in stages of `stage`
bytes through a ring of `slots`; a consumer warp waits and releases. Cold L2 each rep."""
import torch, statistics, sys, fcntl
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void stream(const uint8_t* buf, long long per_sm, int stage, int slots, int chunk, unsigned long long* tr, int pd, int pc) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bars = base + slots * stage;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long n = per_sm / stage;
  const uint8_t* my = buf + (long long)blockIdx.x * per_sm;
  if (warp == 0 && lane == 0) {
    tr[blockIdx.x * 16 + 0] = gtime();
    for (long long i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = ((i / slots) & 1) ^ 1;
      mbar_wait(bars + (slots + s) * 8, par);
      mbar_expect_tx(bars + s * 8, stage);
      for (int off = 0; off < stage; off += chunk) tma_load(base + s * stage + off, my + i * stage + off, chunk, bars + s * 8);
      if (pd > 0) {
        long long j0 = (i == 0) ? slots : i + pd, j1 = i + pd;
        for (long long j = j0; j <= j1 && j < n; j++)
          for (int off = 0; off < stage; off += pc)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(my + j * stage + off), "r"(pc) : "memory");
      }
    }
  } else if (warp == 1 && lane == 0) {
    for (long long i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = (i / slots) & 1;
      mbar_wait(bars + s * 8, par);
      if (i < 12) tr[blockIdx.x * 16 + 1 + i] = gtime();
      mbar_arrive(bars + (slots + s) * 8);
    }
    tr[blockIdx.x * 16 + 15] = gtime();
  }
}
void run(torch::Tensor buf, int64_t per_sm, int64_t stage, int64_t slots, int64_t chunk, torch::Tensor tr, int64_t grid, int64_t pd, int64_t pc) {
  int smem = slots * stage + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<grid, 64, smem, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<uint8_t>(), per_sm, stage, slots, chunk, (unsigned long long*)tr.data_ptr(), pd, pc);
}
'''
m = load_inline('tma_stream_bench_pf', cpp_sources='void run(torch::Tensor buf, int64_t per_sm, int64_t stage, int64_t slots, int64_t chunk, torch::Tensor tr, int64_t grid, int64_t pd, int64_t pc);',
                cuda_sources=src, functions=['run'], extra_cuda_cflags=['-O3', '-arch=sm_90a'])
G = 132
buf = torch.empty(G * (8 << 20), dtype=torch.uint8, device='cuda')
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
tr = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for per_sm in [640 << 10]:
    for stage, slots, chunk, pd, pc in [(36864, 4, 36864, 0, 0), (36864, 4, 36864, 2, 36864), (36864, 4, 36864, 4, 36864), (18432, 4, 18432, 0, 0), (18432, 4, 18432, 4, 18432), (18432, 4, 18432, 8, 18432), (18432, 4, 2304, 4, 2304), (18432, 4, 2304, 6, 18432), (9216, 4, 1152, 0, 0), (9216, 4, 1152, 8, 9216), (9216, 4, 9216, 8, 9216)]:
        ts, firsts = [], []
        for rep in range(7):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); m.run(buf, per_sm, stage, slots, chunk, tr, G, pd, pc); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
            t = tr.view(G, 16).cpu()
            t0 = int(t[:, 0].min())
            firsts.append(float((t[:, 1] - t0).float().median()) / 1e3)
            last = float((t[:, 15] - t0).max()) / 1e3
            arr = [(float((t[:, 1 + i] - t0).float().median()) / 1e3) for i in range(12)]
        med = statistics.median(ts)
        pass  # print('  slot arrivals (median over SMs):', ' '.join(f'{a:.2f}' for a in arr))
        print(f'per_sm {per_sm>>10:5d} KB stage {stage:6d} slots {slots:2d} chunk {chunk:6d} pd {pd} pc {pc:6d}: event {med:7.1f} us  first-data {statistics.median(firsts):5.2f} us  in-kernel {last:7.1f} us  -> {G*per_sm/last/1e6:5.2f} TB/s (in-kernel)')
fcntl.flock(lk, fcntl.LOCK_UN)
