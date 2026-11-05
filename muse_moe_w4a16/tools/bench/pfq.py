"""Does an L2-prefetch-driven stream shorten the SM's response queue? All SMs stream their own region of a 1 GB
buffer in 36 KB units; a consumer warp waits for each unit (plus a spin that emulates ~DRAM-rate compute) and every
8th unit a probe lane times one L2-hit load (ld.global.cg of a line it re-reads, kept in L2).
  mode 0: TMA ring, DEPTH units (36 KB each) in flight (the kernel's scheme; 2 = 72 KB)
  mode 1: cp.async.bulk.prefetch.L2 PF units ahead + TMA DEPTH units ahead (the TMAs hit L2)
Reports DRAM rate (bytes / kernel time) and probe latency (median / p90, ns at the measured clock).
usage: python bench/pfq.py"""
import os, fcntl, time
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <stdint.h>
constexpr int STAGE = 36864, NSLOT = 4;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok; }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ uint64_t pol_ef() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t pol_el() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ void pf_l2(const void* src, uint32_t bytes, uint64_t pol) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(src), "r"(bytes), "l"(pol) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

template <int MODE>
__global__ void __launch_bounds__(128, 1) pfq(const unsigned char* g, long long per_cta, const int* probe, int units, int depth,
                                              int pf, int spin, long long* lat, int* nlat, unsigned long long* tt) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t bars = smem_u32(sm + NSLOT * STAGE);  // full[s] = 8 s, empty[s] = 8 (NSLOT + s)
  const unsigned char* base = g + (long long)blockIdx.x * per_cta;
  const long long nunit = per_cta / STAGE;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (NSLOT + s), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) tt[blockIdx.x * 2] = gtime();
  if (warp == 0 && lane == 0) {  // producer
    const uint64_t ef = pol_ef(), el = pol_el();
    if (MODE == 1) for (int k = 0; k < pf && k < units; k++) pf_l2(base + (k % nunit) * STAGE, STAGE, el);
#pragma unroll 1
    for (int n = 0; n < units; n++) {
      const int slot = n % NSLOT;
      if (n >= depth) mbar_wait(bars + 8 * (NSLOT + (n - depth) % NSLOT), ((n - depth) / NSLOT) & 1);  // unit n-depth consumed
      if (n >= NSLOT) mbar_wait(bars + 8 * (NSLOT + slot), ((n / NSLOT) - 1) & 1);
      if (MODE == 1 && n + pf < units) pf_l2(base + ((n + pf) % nunit) * STAGE, STAGE, el);
      mbar_expect_tx(bars + 8 * slot, STAGE);
      tma_load(smem_u32(sm + slot * STAGE), base + (n % nunit) * STAGE, STAGE, bars + 8 * slot, ef);
    }
  } else if (warp == 1) {  // consumer
    int cnt = 0;
#pragma unroll 1
    for (int n = 0; n < units; n++) {
      const int slot = n % NSLOT;
      mbar_wait(bars + 8 * slot, (n / NSLOT) & 1);
      const long long c0 = clock64();
      while (clock64() - c0 < spin) {}
      if ((n & 7) == 4) {  // probe: one L2-hit load (all lanes, same line), timed
        __syncwarp();
        const long long a = clock64();
        int v;
        asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(probe + blockIdx.x * 32) : "memory");
        if (v == -7) lat[0] = 1;
        __syncwarp();
        const long long b = clock64();
        if (lane == 0 && cnt < 256) lat[blockIdx.x * 256 + cnt] = b - a;
        cnt++;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + 8 * (NSLOT + slot));
    }
    if (lane == 0) nlat[blockIdx.x] = cnt < 256 ? cnt : 256;
  }
  __syncthreads();
  if (tid == 0) tt[blockIdx.x * 2 + 1] = gtime();
}
std::vector<torch::Tensor> run(torch::Tensor g, torch::Tensor probe, int64_t mode, int64_t units, int64_t depth, int64_t pf, int64_t spin) {
  const int grid = 132;
  auto lat = torch::zeros({grid * 256}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  auto nl = torch::zeros({grid}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  auto tt = torch::zeros({grid * 2}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const int smem = NSLOT * STAGE + 256;
  const long long per = (g.numel() / grid) / STAGE * STAGE;
  if (mode == 0) { cudaFuncSetAttribute(pfq<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    pfq<0><<<grid, 128, smem>>>((const unsigned char*)g.data_ptr(), per, (const int*)probe.data_ptr(), units, depth, pf, spin,
                                (long long*)lat.data_ptr(), (int*)nl.data_ptr(), (unsigned long long*)tt.data_ptr()); }
  else { cudaFuncSetAttribute(pfq<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    pfq<1><<<grid, 128, smem>>>((const unsigned char*)g.data_ptr(), per, (const int*)probe.data_ptr(), units, depth, pf, spin,
                                (long long*)lat.data_ptr(), (int*)nl.data_ptr(), (unsigned long long*)tt.data_ptr()); }
  return {lat, nl, tt};
}
'''
m = load_inline('pfq1', 'std::vector<torch::Tensor> run(torch::Tensor g, torch::Tensor probe, int64_t mode, int64_t units, int64_t depth, int64_t pf, int64_t spin);',
                cuda_sources=[CU], functions=['run'], verbose=False,
                extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'])
g = torch.randint(0, 255, (2 << 30,), dtype=torch.uint8, device='cuda')
probe = torch.zeros(132 * 32, dtype=torch.int32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
U = 400
for spin in (1200,):
    for mode, depth, pf in ((0, 1, 0), (0, 2, 0), (0, 3, 0), (1, 1, 2), (1, 1, 3), (1, 1, 4), (1, 2, 4)):
        res = []
        for rep in range(3):
            lat, nl, tt = m.run(g, probe, mode, U, depth, pf, spin); torch.cuda.synchronize()
            tt = tt.view(132, 2).double()
            dt = (tt[:, 1].max() - tt[:, 0].min()).item()  # ns
            rate = 132 * U * 36864 / dt / 1e3  # TB/s
            l = lat.view(132, 256)
            vals = torch.cat([l[i, :int(nl[i])] for i in range(132)]).double()
            res.append((rate, vals.median().item(), vals.quantile(0.9).item(), dt / 1e3))
        r = sorted(res)[1]
        print(f"spin {spin:5d} mode {mode} depth {depth} pf {pf:2d}: {r[0]:5.2f} TB/s  probe L2-hit median {r[1]:6.0f} p90 {r[2]:6.0f} cycles  ({r[3]:6.1f} us)", flush=True)
