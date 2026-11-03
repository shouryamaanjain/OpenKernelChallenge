# TLB / page-spread probe (judge-style: 256 MB read flush, graph replay): does a kernel whose 132 CTAs start in 132
# different 2 MB pages get its first data later than one whose CTAs start in one contiguous block?
#   mode 0: CTA c reads B bytes at c * 2 MB (distinct pages, the CTA-major ring-kernel layout)
#   mode 1: CTA c reads B bytes at c * B (one contiguous block, the rd step-major layout)
#   mode 2: as 0 but with a cp.async.bulk (TMA) copy of B bytes into shared memory
#   mode 3: as 1 with the bulk copy
# Reports judge-style time and the in-kernel first-data / end stamps (globaltimer, median over CTAs, from the first start).
import os, statistics, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(256) pk(const uint4* __restrict__ w, long long stride16, long long n16, int mode, long long* ts, uint4* sink) {
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) unsigned long long bar;
  const long long t0 = gt();
  const uint4* p = w + (size_t)blockIdx.x * ((mode & 1) ? n16 : stride16);
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  long long t1 = 0;
  if (mode < 2) {
    uint4 v0 = threadIdx.x < n16 ? __ldg(p + threadIdx.x) : make_uint4(0u, 0u, 0u, 0u);
    acc.x ^= v0.x; acc.y += v0.y;
    __syncthreads();
    if (threadIdx.x == 0) t1 = gt();
    for (long long i = threadIdx.x + 256; i < n16; i += 256) { const uint4 v = __ldg(p + i); acc.x ^= v.x; acc.y += v.y; acc.z ^= v.z; acc.w += v.w; }
  } else {
    const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar), d = (uint32_t)__cvta_generic_to_shared(sm);
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"((uint32_t)(n16 * 16)) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(d), "l"(p), "r"((uint32_t)(n16 * 16)), "r"(b) : "memory");
    }
    __syncthreads();
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(b) : "memory");
    if (threadIdx.x == 0) t1 = gt();
    for (long long i = threadIdx.x; i < n16; i += 256) { const uint4 v = sm[i]; acc.x ^= v.x; acc.y += v.y; }
  }
  if (acc.x == 0x9E3779B9u) sink[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x == 0) { ts[blockIdx.x * 3] = t0; ts[blockIdx.x * 3 + 1] = t1; ts[blockIdx.x * 3 + 2] = gt(); }
}
void pk_run(torch::Tensor w, int64_t grid, int64_t stride16, int64_t n16, int64_t mode, torch::Tensor ts, torch::Tensor sink) {
  const int smem = mode >= 2 ? (int)(n16 * 16) : 0;
  if (smem > 48 * 1024) cudaFuncSetAttribute(pk, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  pk<<<(unsigned)grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), stride16, n16, (int)mode, (long long*)ts.data_ptr(), (uint4*)sink.data_ptr());
}
'''
ext = load_inline("pagetest1", cpp_sources="void pk_run(torch::Tensor w, int64_t grid, int64_t stride16, int64_t n16, int64_t mode, torch::Tensor ts, torch::Tensor sink);",
                  cuda_sources=src, functions=["pk_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
G = 132
buf = torch.empty((G + 2) * (2 << 20), dtype=torch.uint8, device='cuda')
ts = torch.zeros(G * 3, dtype=torch.int64, device='cuda'); sink = torch.zeros(4096, dtype=torch.int32, device='cuda')
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda'); z = torch.zeros(1, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
gz = graph(lambda: z.add_(1))
def run(g, reps=101):
    t, f, e = [], [], []
    for _ in range(reps):
        fl.sum(); ts.zero_()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        t.append(a.elapsed_time(b) * 1e3)
        v = ts.view(G, 3).double(); s0 = v[:, 0].min()
        f.append(float(((v[:, 1] - s0) / 1e3).median())); e.append(float(((v[:, 2] - s0) / 1e3).max()))
    return statistics.median(t), statistics.median(f), statistics.median(e)
fixed, _, _ = run(gz) if False else (0.0, 0, 0)
tz = []
for _ in range(101):
    fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); gz.replay(); b.record(); torch.cuda.synchronize(); tz.append(a.elapsed_time(b) * 1e3)
fixed = statistics.median(tz)
for nb in (4 << 10, 24 << 10, 96 << 10):
    for mode in (0, 1, 2, 3):
        if mode >= 2 and nb > (200 << 10): continue
        g = graph(lambda nb=nb, mode=mode: ext.pk_run(buf, G, (2 << 20) // 16, nb // 16, mode, ts, sink))
        t, f, e = run(g)
        print(f"{nb >> 10:3d} KB per CTA mode {mode} ({'pages' if mode % 2 == 0 else 'block'} {'LDG' if mode < 2 else 'TMA'}): judge-style {t - fixed:6.2f} | first data (median CTA) {f:5.2f} | last end {e:5.2f} us", flush=True)
