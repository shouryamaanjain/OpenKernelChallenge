"""Per-SM ingest bandwidth from L2 (source L2-resident): bytes per SM cycle for TMA bulk copies (various stage
sizes / slot counts), cp.async 16 B, and LDG.128, with 1..132 CTAs. Answers: is a W stage bound by what one SM can
pull in per cycle (weights + the per-stage token tile)?"""
import os, sys, fcntl, statistics
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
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

// MODE 0: TMA ring (producer thread + one consumer warp that waits/releases). MODE 1: cp.async 16 B by all threads,
// double-buffered. MODE 2: LDG.128 into registers by all threads.
template <int MODE>
__global__ void __launch_bounds__(384, 1) ingest(const uint8_t* src, long long src_bytes, long long per_cta, int stage, int slots,
                                                 long long* cyc, uint32_t* sink) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long long off0 = ((long long)blockIdx.x * 1048576) % src_bytes;
  if constexpr (MODE == 0) {
    const uint32_t bars = base + slots * stage;
    if (threadIdx.x == 0) {
      for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int n = (int)(per_cta / stage);
    if (warp == 1 && lane == 0) {
      int s = 0, ph = 0; long long o = off0;
      for (int i = 0; i < n; i++) {
        if (i >= slots) mbar_wait(bars + (slots + s) * 8, ph ^ 1);
        mbar_expect_tx(bars + s * 8, stage);
        tma_load(base + s * stage, src + o, stage, bars + s * 8);
        o += stage; if (o + stage > src_bytes) o = 0;
        if (++s == slots) { s = 0; ph ^= 1; }
      }
    } else if (warp == 0) {
      long long t0 = 0;
      int s = 0, ph = 0;
      for (int i = 0; i < n; i++) {
        mbar_wait(bars + s * 8, ph);
        if (i == 8) t0 = clock64();
        __syncwarp();
        if (lane == 0) mbar_arrive(bars + (slots + s) * 8);
        if (++s == slots) { s = 0; ph ^= 1; }
      }
      if (lane == 0) cyc[blockIdx.x * 2] = clock64() - t0, cyc[blockIdx.x * 2 + 1] = (n - 9) * (long long)stage;
    }
  } else if constexpr (MODE == 1) {
    // cp.async 16 B per thread: each round copies 384*16*UNR bytes into a ring of 'slots' buffers of 'stage' bytes
    const int n = (int)(per_cta / stage);
    long long t0 = 0;
    int s = 0; long long o = off0;
    for (int i = 0; i < n; i++) {
      for (int b = threadIdx.x * 16; b < stage; b += 384 * 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + s * stage + b), "l"(src + o + b) : "memory");
      asm volatile("cp.async.commit_group;" ::: "memory");
      if (i >= slots - 1) asm volatile("cp.async.wait_group %0;" ::"n"(2) : "memory");
      if (i == 8) t0 = clock64();
      o += stage; if (o + stage > src_bytes) o = 0;
      if (++s == slots) s = 0;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) cyc[blockIdx.x * 2] = clock64() - t0, cyc[blockIdx.x * 2 + 1] = (n - 9) * (long long)stage;
  } else {
    const int n = (int)(per_cta / stage);
    uint32_t x = 0;
    long long t0 = 0;
    long long o = off0;
    for (int i = 0; i < n; i++) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int b = (threadIdx.x + u * 384) * 16;
        if (b < stage) v[u] = __ldcg(reinterpret_cast<const uint4*>(src + o + b)); else v[u] = make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int u = 0; u < 4; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
      if (i == 8) t0 = clock64();
      o += stage; if (o + stage > src_bytes) o = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) cyc[blockIdx.x * 2] = clock64() - t0, cyc[blockIdx.x * 2 + 1] = (n - 9) * (long long)stage;
    if (x == 0x12345678u) sink[blockIdx.x] = x;
  }
}
void run(torch::Tensor src, int64_t per_cta, int64_t stage, int64_t slots, int64_t mode, int64_t grid, torch::Tensor cyc, torch::Tensor sink) {
  const int smem = mode == 0 ? slots * stage + 2 * slots * 8 + 64 : mode == 1 ? slots * stage : 0;
  if (mode == 0) { cudaFuncSetAttribute(ingest<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    ingest<0><<<grid, 384, smem>>>(src.data_ptr<uint8_t>(), src.numel(), per_cta, stage, slots, (long long*)cyc.data_ptr(), (uint32_t*)sink.data_ptr()); }
  if (mode == 1) { cudaFuncSetAttribute(ingest<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    ingest<1><<<grid, 384, smem>>>(src.data_ptr<uint8_t>(), src.numel(), per_cta, stage, slots, (long long*)cyc.data_ptr(), (uint32_t*)sink.data_ptr()); }
  if (mode == 2) ingest<2><<<grid, 384, 0>>>(src.data_ptr<uint8_t>(), src.numel(), per_cta, stage, slots, (long long*)cyc.data_ptr(), (uint32_t*)sink.data_ptr());
}
'''

if __name__ == '__main__':
    m = load_inline('ingest_bench2', cpp_sources='void run(torch::Tensor src, int64_t per_cta, int64_t stage, int64_t slots, int64_t mode, int64_t grid, torch::Tensor cyc, torch::Tensor sink);',
                    cuda_sources=CU, functions=['run'], verbose=False,
                    extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
    src_mb = int(os.environ.get('SRC_MB', '8'))
    src = torch.randint(0, 256, (src_mb << 20,), dtype=torch.uint8, device='cuda')
    cyc = torch.zeros(2 * 132, dtype=torch.int64, device='cuda'); sink = torch.zeros(132, dtype=torch.int32, device='cuda')
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    per_cta = 4 << 20
    cfgs = [(0, 18432, 4), (0, 36864, 4), (0, 36864, 6), (0, 4096, 16), (0, 73728, 3), (1, 18432, 4), (1, 36864, 4), (2, 6144, 1), (2, 24576, 1)]
    for grid in [int(g) for g in os.environ.get('GRIDS', '1,33,132').split(',')]:
        for mode, stage, slots in cfgs:
            r = []
            for rep in range(3):
                cyc.zero_()
                m.run(src, per_cta, stage, slots, mode, grid, cyc, sink); torch.cuda.synchronize()
                c = cyc.view(132, 2)[:grid].double()
                r.append((c[:, 1] / c[:, 0]).median().item())
            nm = ['TMA', 'cp.async', 'LDG.128'][mode]
            print(f'grid {grid:3d} {nm:8s} stage {stage:6d} x{slots:2d}: {statistics.median(r):6.2f} B/cycle/SM  (x132 x1.755GHz = {statistics.median(r)*132*1.755/1000:5.2f} TB/s)', flush=True)
