"""Cold first-TMA latency after a judge-style flush (a read of a separate 1 GB buffer): does address translation
(TLB entries of the weight pages evicted by the flush) delay the first weight stage of every SM?
All 132 SMs, each SM's first 36 KB stage at expert1_base + b * 144 KB inside a 1 GB weight buffer (d1-like: ~10
distinct 2 MB pages). Times from the kernel's per-CTA t0 (globaltimer):
  mode 0: TMA at t0, landing time
  mode 1: 4-B load to the same page at t0 (timed), then the TMA (landing time from its issue and from t0)
  mode 2: 4-B load to the same page, TMA issued at t0 too (no wait): landing from t0
  mode 3: 4-B load to a DIFFERENT page first (timed), then a 4-B load to the stage's page (timed): walk vs hit
usage: python bench/tlbcold.py"""
import os, fcntl, statistics
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void tma(uint32_t dst, const char* src, uint32_t bytes, uint32_t bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void waitb(uint32_t b) {
  uint32_t ok = 0;
  while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
}
__device__ __forceinline__ int ldcg(const char* a) { int v; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
__global__ void __launch_bounds__(128, 1) k(int mode, const char* w, long long base, long long per, unsigned long long* out) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) unsigned long long bar[1];
  const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(&bar[0]);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(b0));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const char* st = w + base + (long long)blockIdx.x * per;
    const unsigned long long t0 = gt();
    unsigned long long ta = 0, tb = 0, tc = 0;
    if (mode == 0) { tma((uint32_t)__cvta_generic_to_shared(smem), st, 36864, b0); waitb(b0); tc = gt(); }
    if (mode == 1) {
      int v = ldcg(st + 4096); if (v == 12345) out[0] = 1;
      ta = gt();
      tma((uint32_t)__cvta_generic_to_shared(smem), st, 36864, b0); waitb(b0); tc = gt();
    }
    if (mode == 2) {
      int v = ldcg(st + 4096);
      tma((uint32_t)__cvta_generic_to_shared(smem), st, 36864, b0); waitb(b0); tc = gt();
      if (v == 12345) out[0] = 1;
    }
    if (mode == 3) {
      int v = ldcg(w + 512ll * 1024 * 1024 + (long long)blockIdx.x * (2ll << 20) + 64); if (v == 12345) out[0] = 1;
      ta = gt();
      int u = ldcg(st + 4096); if (u == 12345) out[0] = 1;
      tb = gt();
    }
    out[blockIdx.x * 4 + 0] = ta ? ta - t0 : 0;
    out[blockIdx.x * 4 + 1] = tb ? tb - (ta ? ta : t0) : 0;
    out[blockIdx.x * 4 + 2] = tc ? tc - t0 : 0;
    out[blockIdx.x * 4 + 3] = (tc && ta) ? tc - ta : 0;
  }
}
torch::Tensor run(int mode, torch::Tensor w, int64_t base, int64_t per) {
  auto out = torch::zeros({132 * 4}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 36864);
  k<<<132, 128, 36864>>>(mode, (const char*)w.data_ptr(), base, per, (unsigned long long*)out.data_ptr());
  return out;
}
'''
m = load_inline('tlbcold1', 'torch::Tensor run(int mode, torch::Tensor w, int64_t base, int64_t per);', cuda_sources=[CU],
                functions=['run'], verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
w = torch.randint(0, 255, (1 << 30,), dtype=torch.uint8, device='cuda')
flush = torch.ones(256 << 20, dtype=torch.float32, device='cuda')  # 1 GB, read-only flush like the judge
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
BASE = 3 * 28_311_552  # expert 3's W13 region (1 GB / 28.3 MB ~ 37 'experts')
PER = 4 * 36864
names = {0: 'TMA at t0', 1: 'load page, then TMA', 2: 'load + TMA together', 3: 'load other page, then stage page'}
for mode in (0, 1, 2, 3, 0):
    rs = []
    for rep in range(15):
        flush.sum(); torch.cuda.synchronize()
        o = m.run(mode, w, BASE + (rep % 5) * 300 * 28_311_552 // 300, PER).view(132, 4).double() / 1e3
        torch.cuda.synchronize()
        rs.append(o)
    o = torch.stack(rs)  # [15, 132, 4]
    med = lambda c: o[:, :, c].median().item()
    p90 = lambda c: o[:, :, c].flatten().quantile(0.9).item()
    if mode == 0:
        print(f"mode 0 {names[0]:34s}: stage lands {med(2):5.2f} us (p90 {p90(2):5.2f})", flush=True)
    elif mode == 1:
        print(f"mode 1 {names[1]:34s}: page load {med(0):5.2f} (p90 {p90(0):5.2f}) | TMA from its issue {med(3):5.2f} (p90 {p90(3):5.2f}) | from t0 {med(2):5.2f}", flush=True)
    elif mode == 2:
        print(f"mode 2 {names[2]:34s}: stage lands {med(2):5.2f} us (p90 {p90(2):5.2f})", flush=True)
    else:
        print(f"mode 3 {names[3]:34s}: other-page load {med(0):5.2f} (p90 {p90(0):5.2f}) | then stage-page load {med(1):5.2f} (p90 {p90(1):5.2f})", flush=True)
