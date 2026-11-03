"""Pure streaming microbenchmark (no compute): bytes = 56.6 MB (the pooler's 12-bit tiles), 132 CTAs, cold L2.
 tma: one producer lane issues cp.async.bulk 13,312-B chunks into an S-stage smem ring (mbarriers), one consumer warp waits
      and releases each stage (like wgemmc minus decode / wgmma); S in {4, 8, 10, 12, 16}
 ldg: 512 threads, 8 x 16-B ld.global.v4 in flight per thread, summed (anti-DCE)."""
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
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory"); }
template <int S, int IL> __global__ void __launch_bounds__(64, 1) tma_k(const unsigned char* w, int units, int* out) {
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* full = (uint64_t*)(sm + S * 13312); uint64_t* empty = full + S;
  const int u0 = (int)((long)units * blockIdx.x / gridDim.x), u1 = (int)((long)units * (blockIdx.x + 1) / gridDim.x), nu = u1 - u0;
  if (threadIdx.x == 0) { for (int i = 0; i < S; i++) { mbi(su(&full[i]), 1); mbi(su(&empty[i]), 1); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 0; i < nu; i++) { const int s = i % S; if (i >= S) mbw(su(&empty[s]), ((i / S) - 1) & 1);
      const size_t u = IL ? (size_t)blockIdx.x + (size_t)i * gridDim.x : (size_t)(u0 + i);
      mbx(su(&full[s]), 13312); bulk(su(sm + s * 13312), w + u * 13312, 13312, su(&full[s])); }
  } else if (threadIdx.x == 32) {
    int acc = 0;
    for (int i = 0; i < nu; i++) { const int s = i % S; mbw(su(&full[s]), (i / S) & 1); acc += sm[s * 13312 + (i & 1023)]; mba(su(&empty[s])); }
    if (acc == 0x7fffffff) out[0] = acc;
  }
}
__global__ void __launch_bounds__(512, 1) ldgc_k(const uint4* w, long n16, int* out) {
  uint32_t acc = 0;
  const long a = n16 * blockIdx.x / gridDim.x, b = n16 * (blockIdx.x + 1) / gridDim.x;
  long i = a + threadIdx.x;
  for (; i + 7 * 512 < b; i += 8 * 512) {
    uint4 v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = __ldcs(w + i + k * 512);
#pragma unroll
    for (int k = 0; k < 8; k++) acc ^= v[k].x ^ v[k].w;
  }
  for (; i < b; i += 512) { uint4 v = __ldcs(w + i); acc ^= v.x; }
  if (acc == 0x7fffffffu) out[0] = (int)acc;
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
void tma_run(torch::Tensor w, int64_t S, torch::Tensor out) {
  const int il = S >= 100; S %= 100;
  const int units = (int)(w.numel() / 13312);
  auto st = at::cuda::getCurrentCUDAStream();
#define L(SS) if (S == SS) { auto k = il ? tma_k<SS, 1> : tma_k<SS, 0>; size_t sm = SS * 13312 + 2 * SS * 8 + 1024; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); k<<<132, 64, sm, st>>>((const unsigned char*)w.data_ptr(), units, out.data_ptr<int>()); return; }
  L(4) L(8) L(10) L(12) L(16)
}
void ldg_run(torch::Tensor w, torch::Tensor out, int64_t c) {
  if (c) { ldgc_k<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), (long)(w.numel() / 16), out.data_ptr<int>()); return; }
  ldg_k<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), (long)(w.numel() / 16), out.data_ptr<int>());
}
'''
cpp = "void tma_run(torch::Tensor w, int64_t S, torch::Tensor out);\nvoid ldg_run(torch::Tensor w, torch::Tensor out, int64_t c);"
m = load_inline("stream_mb_v2", cpp_sources=cpp, cuda_sources=src, functions=["tma_run", "ldg_run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
w = torch.randint(0, 255, (4608 // 128 * 8192 // 64 * 13312,), dtype=torch.uint8, device=dev)   # 4608 units x 13,312 B
out = torch.zeros(4, dtype=torch.int32, device=dev)
flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
from torch.profiler import profile, ProfilerActivity
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    tests = [("tma S%d" % S, (lambda S=S: m.tma_run(w, S, out))) for S in (4, 8, 16)] + [("tmaIL S%d" % S, (lambda S=S: m.tma_run(w, 100 + S, out))) for S in (4, 8, 16)] + [("ldg", lambda: m.ldg_run(w, out, 0)), ("ldgC", lambda: m.ldg_run(w, out, 1))]
    for name, fn in tests:
        for _ in range(3): fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for r in range(40):
                flush.fill_(float(r)); fn()
            torch.cuda.synchronize()
        d = sorted(e.device_time for e in prof.events() if e.device_type.name == "CUDA" and ("tma_k" in e.name or "ldg_k" in e.name or "ldgc_k" in e.name))[3:]
        md = statistics.median(d)
        print(f"{name:8s}: {md:7.2f} us  {w.numel() / md / 1e6:5.2f} TB/s", flush=True)
