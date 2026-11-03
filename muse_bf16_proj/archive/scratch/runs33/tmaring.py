# Ring-prologue start latency: 132 CTAs (1 / SM) each request NCH chunks of CB bytes of their own contiguous W region at
# t = 0 (a ring kernel's prologue), judge-style (256 MB read flush, graph replay minus a trivial graph) + in-kernel
# globaltimer stamps: chunk 0 usable (t1), every chunk usable (t2), CTA end. Modes:
#   0 TMA bulk, one copy + mbarrier per chunk, issued in order by thread 0        (wq / mq / og / dg / wqx producers)
#   1 cp.async 16 B per thread, one commit group per chunk (chunk 0 = wait_group NCH - 1)
#   2 chunk 0 by LDG into registers (all threads), chunks 1.. by TMA issued right after the LDGs
#   3 TMA, chunk 0 split into 8 copies issued by 8 lanes (one mbarrier), rest by thread 0
#   4 chunk 0 by cp.async (all threads) + cp.async.mbarrier.arrive.noinc on chunk 0's mbarrier, rest by TMA
#     (the drop-in hybrid a ring producer could use: consumers keep waiting on the same full barrier)
# usage: python scratch/runs33/tmaring.py     (H100; the same kernels go into the H200 probe)
import statistics, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mwait(uint32_t b) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(b) : "memory");
}
__device__ __forceinline__ void tma1(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
template <int MODE>
__global__ void __launch_bounds__(256, 1) tr(const char* __restrict__ w, int nch, int cb, long long* ts, uint4* sink) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) unsigned long long bar[32];
  const long long t0 = gt();
  const char* p = w + (size_t)blockIdx.x * nch * cb;
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(&bar[0]);
  const int tid = threadIdx.x, n16 = cb / 16;
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  long long t1 = 0, t2 = 0;
  if (MODE == 1) {
    for (int c = 0; c < nch; c++) {
      for (int i = tid; i < n16; i += 256)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + (uint32_t)(c * cb + i * 16)), "l"(p + (size_t)c * cb + i * 16) : "memory");
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // chunk 0: wait until at most nch - 1 groups are pending (wait_group needs an immediate: cover the sizes used)
    if (nch == 1) asm volatile("cp.async.wait_group 0;" ::: "memory");
    else if (nch == 4) asm volatile("cp.async.wait_group 3;" ::: "memory");
    else if (nch == 8) asm volatile("cp.async.wait_group 7;" ::: "memory");
    else asm volatile("cp.async.wait_group 15;" ::: "memory");
    __syncthreads();
    if (tid == 0) t1 = gt();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (tid == 0) t2 = gt();
  } else {
    if (tid == 0) {
      for (int c = 0; c < nch; c++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b0 + 8 * c), "r"(MODE == 4 && c == 0 ? 256 : 1));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    uint4 r[8];
    if (MODE == 2) {   // chunk 0 straight into registers (<= 8 x 16 B per thread: cb <= 32 KB)
#pragma unroll
      for (int j = 0; j < 8; j++) { const int i = tid + j * 256; r[j] = i < n16 ? __ldg((const uint4*)p + i) : make_uint4(0u, 0u, 0u, 0u); }
    }
    if (MODE == 4) {
      for (int i = tid; i < n16; i += 256)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + (uint32_t)(i * 16)), "l"(p + i * 16) : "memory");
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b0) : "memory");
    }
    if (MODE == 3 && tid < 8) {
      if (tid == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b0), "r"((uint32_t)cb) : "memory");
      __syncwarp(0xffu);
      tma1(d + tid * (cb / 8), p + tid * (cb / 8), (uint32_t)(cb / 8), b0);
    }
    if (tid == 0) {
      for (int c = (MODE == 0 ? 0 : 1); c < nch; c++) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b0 + 8 * c), "r"((uint32_t)cb) : "memory");
        tma1(d + c * cb, p + (size_t)c * cb, (uint32_t)cb, b0 + 8 * c);
      }
    }
    if (MODE == 2) {
#pragma unroll
      for (int j = 0; j < 8; j++) { acc.x ^= r[j].x; acc.y += r[j].y; acc.z ^= r[j].z; acc.w += r[j].w; }
      __syncthreads();
    } else {
      mwait(b0);
    }
    if (tid == 0) t1 = gt();
    for (int c = 1; c < nch; c++) mwait(b0 + 8 * c);
    if (tid == 0) t2 = gt();
  }
  for (int i = tid; i < nch * n16; i += 256 * 16) { const uint4 v = ((const uint4*)sm)[i]; acc.x ^= v.x; acc.y += v.y; }
  if (acc.x == 0x9E3779B9u) sink[tid] = acc;
  __syncthreads();
  if (tid == 0) { ts[blockIdx.x * 4] = t0; ts[blockIdx.x * 4 + 1] = t1; ts[blockIdx.x * 4 + 2] = t2; ts[blockIdx.x * 4 + 3] = gt(); }
}
void tr_run(torch::Tensor w, int64_t grid, int64_t nch, int64_t cb, int64_t mode, torch::Tensor ts, torch::Tensor sink) {
  const int smem = (int)(nch * cb);
  auto st = at::cuda::getCurrentCUDAStream();
#define TRM(md) if (mode == md) { auto kf = tr<md>; cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); \
    kf<<<(unsigned)grid, 256, smem, st>>>((const char*)w.data_ptr(), (int)nch, (int)cb, (long long*)ts.data_ptr(), (uint4*)sink.data_ptr()); return; }
  TRM(0) TRM(1) TRM(2) TRM(3) TRM(4)
}
'''
ext = load_inline("tmaring1", cpp_sources="void tr_run(torch::Tensor w, int64_t grid, int64_t nch, int64_t cb, int64_t mode, torch::Tensor ts, torch::Tensor sink);",
                  cuda_sources=src, functions=["tr_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
G = 132
buf = torch.empty(G * (192 << 10), dtype=torch.uint8, device='cuda')
ts = torch.zeros(G * 4, dtype=torch.int64, device='cuda'); sink = torch.zeros(4096, dtype=torch.int32, device='cuda')
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda'); z = torch.zeros(1, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
NM = {0: "TMA", 1: "cp.async", 2: "LDG c0 + TMA", 3: "TMA c0 x8 lanes", 4: "cp.async c0 + TMA"}
gz = graph(lambda: z.add_(1))
for nch, cb in ((1, 12 << 10), (16, 12 << 10), (8, 24 << 10), (4, 32 << 10)):
    gs = {md: graph(lambda md=md: ext.tr_run(buf, G, nch, cb, md, ts, sink)) for md in NM}
    res = {md: ([], [], [], []) for md in NM}; tz = []
    for r in range(61):
        order = list(NM) if r % 2 == 0 else list(reversed(list(NM)))
        for md in order + ['z']:
            fl.sum(); ts.zero_()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); (gz if md == 'z' else gs[md]).replay(); b.record(); torch.cuda.synchronize()
            t = a.elapsed_time(b) * 1e3
            if md == 'z': tz.append(t); continue
            v = ts.view(G, 4).double(); s0 = v[:, 0].min()
            res[md][0].append(t); res[md][1].append(float(((v[:, 1] - s0) / 1e3).median()))
            res[md][2].append(float(((v[:, 1] - s0) / 1e3).max())); res[md][3].append(float(((v[:, 2] - s0) / 1e3).max()))
    fz = statistics.median(tz)
    for md in NM:
        t, f, fm, e = (statistics.median(x) for x in res[md])
        print(f"{nch:2d} x {cb >> 10:2d} KB/CTA {NM[md]:18s}: judge-style {t - fz:5.2f} | chunk 0 median {f:5.2f} max {fm:5.2f} | all chunks max {e:5.2f} us", flush=True)
