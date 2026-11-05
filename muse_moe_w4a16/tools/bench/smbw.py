"""Per-SM DRAM streaming bandwidth with all SMs streaming at once (TMA ring, 4 x 36 KB slots, cold source): is the
unfairness between SMs systematic (same %smid slow every run)?"""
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
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(64, 1) stream(const uint8_t* buf, long long per_cta, long long* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  constexpr int STG = 36864, NS = 4;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm), bars = base + NS * STG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NS; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (NS + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int n = (int)(per_cta / STG);
  const uint8_t* my = buf + (long long)blockIdx.x * per_cta;
  unsigned long long t0 = gtime();
  if (warp == 1 && lane == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < n; i++) {
      if (i >= NS) mbar_wait(bars + (NS + s) * 8, ph ^ 1);
      mbar_expect_tx(bars + s * 8, STG);
      tma_load(base + s * STG, my + (long long)i * STG, STG, bars + s * 8);
      if (++s == NS) { s = 0; ph ^= 1; }
    }
  } else if (warp == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < n; i++) {
      mbar_wait(bars + s * 8, ph);
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + (NS + s) * 8);
      if (++s == NS) { s = 0; ph ^= 1; }
    }
    if (lane == 0) {
      unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      out[blockIdx.x * 4] = smid; out[blockIdx.x * 4 + 1] = (long long)(gtime() - t0); out[blockIdx.x * 4 + 2] = (long long)t0;
    }
  }
}
void run(torch::Tensor buf, int64_t per_cta, torch::Tensor out, int64_t grid) {
  const int smem = 4 * 36864 + 64;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<grid, 64, smem>>>(buf.data_ptr<uint8_t>(), per_cta, (long long*)out.data_ptr());
}
'''

if __name__ == '__main__':
    m = load_inline('smbw2', cpp_sources='void run(torch::Tensor buf, int64_t per_cta, torch::Tensor out, int64_t grid);',
                    cuda_sources=CU, functions=['run'], verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
    grid = torch.cuda.get_device_properties(0).multi_processor_count
    per = int(os.environ.get('PER_KB', '1152')) * 1024
    buf = torch.randint(0, 256, (grid * per,), dtype=torch.uint8, device='cuda')
    flush = torch.empty(96 << 20, dtype=torch.float32, device='cuda')
    out = torch.zeros(grid * 4, dtype=torch.int64, device='cuda')
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    runs = []
    for rep in range(int(os.environ.get('REPS', '8'))):
        flush.fill_(1.0); torch.cuda.synchronize()
        m.run(buf, per, out, grid); torch.cuda.synchronize()
        o = out.view(grid, 4).cpu()
        bw = {int(o[i, 0]): per / (o[i, 1].item() / 1e9) / 1e9 for i in range(grid)}  # GB/s per smid
        runs.append(bw)
    smids = sorted(runs[0])
    import math
    mean = {s: statistics.mean(r[s] for r in runs) for s in smids}
    sd = {s: statistics.pstdev([r[s] for r in runs]) for s in smids}
    tot = [sum(r.values()) for r in runs]
    print(f'aggregate {statistics.mean(tot):.0f} GB/s; per-SM mean {statistics.mean(mean.values()):.1f} GB/s, min {min(mean.values()):.1f} max {max(mean.values()):.1f}')
    print('mean run-to-run sd per SM %.2f GB/s' % statistics.mean(sd.values()))
    # correlation between run halves
    a = [statistics.mean(r[s] for r in runs[::2]) for s in smids]; b = [statistics.mean(r[s] for r in runs[1::2]) for s in smids]
    ma, mb = statistics.mean(a), statistics.mean(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b)); va = sum((x - ma) ** 2 for x in a); vb = sum((y - mb) ** 2 for y in b)
    print(f'split-half correlation of per-SM bandwidth: {cov / math.sqrt(va * vb):.3f}')
    line = ''
    for s in smids:
        line += f'{s}:{mean[s]:.1f} '
    print(line)
