"""Mechanism test for the TMA-ring vs LDG stream gap (61.3 MB, cold L2):
 tma<S,NSPLIT,G>: one producer lane, S-stage ring of 13,312-B stages, each stage filled by NSPLIT bulk copies; grid G
 ldg<T>: T threads x 8 x 16 B in flight per CTA (grid-stride)
 lsts<S>: cp.async.cg 16-B (LDGSTS) ring, 256 threads, 16-KB stages, wait_group S-1"""
import torch, statistics, fcntl, sys
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbi(uint32_t b, int c) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mbx(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mba(uint32_t b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbw(uint32_t b, uint32_t ph) { asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(ph) : "memory"); }
__device__ __forceinline__ void bulkef(uint32_t dst, const void* src, uint32_t n, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" :: "r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory"); }
template <int S, int NS> __global__ void __launch_bounds__(64, 1) tma_k(const unsigned char* w, int units, int* out) {
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* full = (uint64_t*)(sm + S * 13312); uint64_t* empty = full + S;
  const int u0 = (int)((long)units * blockIdx.x / gridDim.x), u1 = (int)((long)units * (blockIdx.x + 1) / gridDim.x), nu = u1 - u0;
  if (threadIdx.x == 0) { for (int i = 0; i < S; i++) { mbi(su(&full[i]), 1); mbi(su(&empty[i]), 1); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 0; i < nu; i++) { const int s = i % S; if (i >= S) mbw(su(&empty[s]), ((i / S) - 1) & 1);
      mbx(su(&full[s]), 13312);
#pragma unroll
      for (int k = 0; k < NS; k++)
        if (NS == 2) { uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
          bulkef(su(sm + s * 13312), w + (size_t)(u0 + i) * 13312, 13312, su(&full[s]), pol); break; } else
        bulk(su(sm + s * 13312 + k * (13312 / NS)), w + (size_t)(u0 + i) * 13312 + k * (13312 / NS), 13312 / NS, su(&full[s])); }
  } else if (threadIdx.x == 32) {
    int acc = 0;
    for (int i = 0; i < nu; i++) { const int s = i % S; mbw(su(&full[s]), (i / S) & 1); acc += sm[s * 13312 + (i & 1023)]; mba(su(&empty[s])); }
    if (acc == 0x7fffffff) out[0] = acc;
  }
}
__global__ void __launch_bounds__(512, 1) ldg_k(const uint4* w, long n16, int* out) {
  uint32_t acc = 0;
  const long stride = (long)gridDim.x * blockDim.x;
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 7 * stride < n16; i += 8 * stride) {
    uint4 v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = __ldcs(w + i + k * stride);
#pragma unroll
    for (int k = 0; k < 8; k++) acc ^= v[k].x ^ v[k].w;
  }
  for (; i < n16; i += stride) { uint4 v = __ldcs(w + i); acc ^= v.x; }
  if (acc == 0x7fffffffu) out[0] = (int)acc;
}
template <int S> __global__ void __launch_bounds__(256, 1) lsts_k(const uint4* w, int units, int* out) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int u0 = (int)((long)units * blockIdx.x / gridDim.x), u1 = (int)((long)units * (blockIdx.x + 1) / gridDim.x), nu = u1 - u0;
  const int t = threadIdx.x;
  int acc = 0;
  auto issue = [&](int i) {
    if (i < nu) {
      const uint4* g = w + (size_t)(u0 + i) * 1024;
      const uint32_t d = su(sm + (i % S) * 16384);
#pragma unroll
      for (int k = 0; k < 4; k++) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + (k * 256 + t) * 16), "l"(g + k * 256 + t) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  for (int i = 0; i < S - 1; i++) issue(i);
  for (int i = 0; i < nu; i++) {
    issue(i + S - 1);
    asm volatile("cp.async.wait_group %0;" :: "n"(S - 1) : "memory");
    __syncthreads();
    acc += sm[(i % S) * 16384 + t];
    __syncthreads();
  }
  if (acc == 0x7fffffff) out[0] = acc;
}
void tma_run(torch::Tensor w, int64_t S, int64_t ns, int64_t g, torch::Tensor out) {
  const int units = (int)(w.numel() / 13312);
  auto st = at::cuda::getCurrentCUDAStream();
#define L(SS, NN) if (S == SS && ns == NN) { auto k = tma_k<SS, NN>; size_t sm = SS * 13312 + 2 * SS * 8 + 1024; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); k<<<(int)g, 64, sm, st>>>((const unsigned char*)w.data_ptr(), units, out.data_ptr<int>()); return; }
  L(8, 1) L(8, 2) L(8, 4) L(8, 8) L(16, 1) L(4, 1)
}
void ldg_run(torch::Tensor w, int64_t thr, torch::Tensor out) {
  ldg_k<<<132, (int)thr, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), (long)(w.numel() / 16), out.data_ptr<int>());
}
void lsts_run(torch::Tensor w, int64_t S, torch::Tensor out) {
  const int units = (int)(w.numel() / 16384);
  auto st = at::cuda::getCurrentCUDAStream();
#define LS(SS) if (S == SS) { auto k = lsts_k<SS>; size_t sm = SS * 16384; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); k<<<132, 256, sm, st>>>((const uint4*)w.data_ptr(), units, out.data_ptr<int>()); return; }
  LS(4) LS(8) LS(12)
}
'''
cpp = "void tma_run(torch::Tensor w, int64_t S, int64_t ns, int64_t g, torch::Tensor out);\nvoid ldg_run(torch::Tensor w, int64_t thr, torch::Tensor out);\nvoid lsts_run(torch::Tensor w, int64_t S, torch::Tensor out);"
m = load_inline("stream_mb_v4", cpp_sources=cpp, cuda_sources=src, functions=["tma_run", "ldg_run", "lsts_run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
w = torch.randint(0, 255, (4608 * 13312,), dtype=torch.uint8, device=dev)
out = torch.zeros(4, dtype=torch.int32, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
fsum = torch.zeros((), dtype=torch.float32, device=dev)
from torch.profiler import profile, ProfilerActivity
tests = [("tma S8 g132", lambda: m.tma_run(w, 8, 1, 132, out)), ("tmaEF S8 g132", lambda: m.tma_run(w, 8, 2, 132, out)), ("tma S8 g66", lambda: m.tma_run(w, 8, 1, 66, out)),
         ("tma S8 g33", lambda: m.tma_run(w, 8, 1, 33, out)), ("tma S8x4 g132", lambda: m.tma_run(w, 8, 4, 132, out)),
         ("tma S8x8 g132", lambda: m.tma_run(w, 8, 8, 132, out)), ("tma S4 g264", lambda: m.tma_run(w, 4, 1, 264, out)),
         ("ldg 512", lambda: m.ldg_run(w, 512, out)), ("ldg 256", lambda: m.ldg_run(w, 256, out)),
         ("ldg 128", lambda: m.ldg_run(w, 128, out)), ("ldg 64", lambda: m.ldg_run(w, 64, out)),
         ("lsts S4", lambda: m.lsts_run(w, 4, out)), ("lsts S8", lambda: m.lsts_run(w, 8, out)), ("lsts S12", lambda: m.lsts_run(w, 12, out))]
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for name, fn in tests:
        for _ in range(3): fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for r in range(40):
                fsum.copy_(flush.sum()); fn()
            torch.cuda.synchronize()
        d = sorted(e.device_time for e in prof.events() if e.device_type.name == "CUDA" and any(k in e.name for k in ("tma_k", "ldg_k", "lsts_k")) and "reduce" not in e.name)[3:]
        md = statistics.median(d)
        print(f"{name:14s}: {md:7.2f} us  {w.numel() / md / 1e6:5.2f} TB/s", flush=True)
