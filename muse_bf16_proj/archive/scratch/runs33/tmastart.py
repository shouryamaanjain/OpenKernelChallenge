# Where does a TMA ring's ~0.45 us start penalty (vs LDG) come from? Judge-style (256 MB read flush, graph replay minus
# a trivial graph) + in-kernel first-data stamps for 132 CTAs that each read B bytes from one contiguous block:
#   0 LDG (each thread 16 B loads)                        1 TMA bulk, mbarrier init + fence.mbarrier_init.release.cluster
#   2 TMA bulk, init + fence.proxy.async.shared::cta       3 TMA bulk, init by thread 0 + __syncthreads only (no fence)
#   4 cp.async 16 B per thread + wait_group                5 TMA bulk split into 8 copies issued by 8 lanes (one mbarrier)
#   6 mode 1 + an LDG of 16 B by thread 0 issued BEFORE the barrier init (first-touch warms the TLB path for the copy)
# The first-data stamp is taken by thread 0 when its data is usable (LDG: own load; TMA: mbarrier complete).
import os, statistics, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int MODE>
__global__ void __launch_bounds__(256) tk(const uint4* __restrict__ w, long long n16, long long* ts, uint4* sink) {
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) unsigned long long bar;
  const long long t0 = gt();
  const uint4* p = w + (size_t)blockIdx.x * n16;
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  long long t1 = 0;
  const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar), d = (uint32_t)__cvta_generic_to_shared(sm);
  if (MODE == 0) {
    for (long long i = threadIdx.x; i < n16; i += 256) { const uint4 v = __ldg(p + i); acc.x ^= v.x; acc.y += v.y; acc.z ^= v.z; acc.w += v.w; }
    __syncthreads();
    if (threadIdx.x == 0) t1 = gt();
  } else if (MODE == 4) {
    for (long long i = threadIdx.x; i < n16; i += 256)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + (uint32_t)i * 16), "l"(p + i) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) t1 = gt();
    for (long long i = threadIdx.x; i < n16; i += 256) { const uint4 v = sm[i]; acc.x ^= v.x; acc.y += v.y; }
  } else {
    uint4 pre = make_uint4(0u, 0u, 0u, 0u);
    if (MODE == 6 && threadIdx.x == 0) pre = __ldg(p + n16 - 1);
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b));
      if (MODE == 1 || MODE == 5 || MODE == 6) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (MODE == 2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (MODE == 5) {
      __syncwarp();
      if (threadIdx.x == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"((uint32_t)(n16 * 16)) : "memory");
      __syncwarp();
      if (threadIdx.x < 8) {
        const uint32_t part = (uint32_t)(n16 * 16 / 8);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(d + threadIdx.x * part), "l"((const char*)p + threadIdx.x * part), "r"(part), "r"(b) : "memory");
      }
    } else if (threadIdx.x == 0) {
      if (MODE == 3) {}
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"((uint32_t)(n16 * 16)) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d), "l"(p), "r"((uint32_t)(n16 * 16)), "r"(b) : "memory");
    }
    __syncthreads();
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(b) : "memory");
    if (threadIdx.x == 0) t1 = gt();
    for (long long i = threadIdx.x; i < n16; i += 256) { const uint4 v = sm[i]; acc.x ^= v.x; acc.y += v.y; }
    acc.z ^= pre.z;
  }
  if (acc.x == 0x9E3779B9u) sink[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x == 0) { ts[blockIdx.x * 3] = t0; ts[blockIdx.x * 3 + 1] = t1; ts[blockIdx.x * 3 + 2] = gt(); }
}
void tk_run(torch::Tensor w, int64_t grid, int64_t n16, int64_t mode, torch::Tensor ts, torch::Tensor sink) {
  const int smem = (int)(n16 * 16);
  auto st = at::cuda::getCurrentCUDAStream();
#define TKM(md) if (mode == md) { auto kf = tk<md>; if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    kf<<<(unsigned)grid, 256, smem, st>>>((const uint4*)w.data_ptr(), n16, (long long*)ts.data_ptr(), (uint4*)sink.data_ptr()); return; }
  TKM(0) TKM(1) TKM(2) TKM(3) TKM(4) TKM(5) TKM(6)
}
'''
ext = load_inline("tmastart1", cpp_sources="void tk_run(torch::Tensor w, int64_t grid, int64_t n16, int64_t mode, torch::Tensor ts, torch::Tensor sink);",
                  cuda_sources=src, functions=["tk_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
G = 132
buf = torch.empty(G * (192 << 10), dtype=torch.uint8, device='cuda')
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
NM = {0: "LDG", 1: "TMA+fence.cluster", 2: "TMA+fence.proxy", 3: "TMA no fence", 4: "cp.async", 5: "TMA 8 lanes", 6: "TMA+pre-LDG"}
gz = graph(lambda: z.add_(1))
for nb in (4 << 10, 24 << 10, 96 << 10):
    gs = {md: graph(lambda nb=nb, md=md: ext.tk_run(buf, G, nb // 16, md, ts, sink)) for md in NM}
    res = {md: ([], [], []) for md in NM}; tz = []
    for r in range(81):
        order = list(NM) if r % 2 == 0 else list(reversed(list(NM)))
        for md in order + ['z']:
            fl.sum(); ts.zero_()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); (gz if md == 'z' else gs[md]).replay(); b.record(); torch.cuda.synchronize()
            t = a.elapsed_time(b) * 1e3
            if md == 'z': tz.append(t); continue
            v = ts.view(G, 3).double(); s0 = v[:, 0].min()
            res[md][0].append(t); res[md][1].append(float(((v[:, 1] - s0) / 1e3).median())); res[md][2].append(float(((v[:, 2] - s0) / 1e3).max()))
    fz = statistics.median(tz)
    for md in NM:
        t, f, e = (statistics.median(x) for x in res[md])
        print(f"{nb >> 10:3d} KB/CTA {NM[md]:18s}: judge-style {t - fz:5.2f} | first data (median CTA) {f:5.2f} | last end {e:5.2f} us", flush=True)
