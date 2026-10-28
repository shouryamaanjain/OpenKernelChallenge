"""Microbenchmark: split-K epilogue via the TMA unit: cp.reduce.async.bulk.global.shared::cta.add.f32 (and plain
cp.async.bulk stores) of a per-CTA fp32 block from shared memory into an L2-resident accumulator; `share` CTAs target the
same block (split-K degree). In-kernel span (first CTA start -> last CTA done, globaltimer), H100.
usage: python g128_bred.py"""
import fcntl, statistics
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ unsigned long long g_t[2 * 264];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(256) bredk(float* out, int share, int mode, int kb, int chunk) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (tid == 0) g_t[2 * cta] = gt();
  float* s = reinterpret_cast<float*>(sm);
  const int n = kb * 1024;   // floats per CTA (kb * 4 KB)
  for (int i = tid; i < n; i += 256) s[i] = 1.f;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  float* blk = out + (size_t)(cta / share) * n;
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(s);
  // warp w issues chunks w, w + 8, ...: chunk bytes = chunk
  const int nch = n * 4 / chunk;
  if ((tid & 31) == 0) {
    for (int c = tid >> 5; c < nch; c += 8) {
      if (mode == 0)
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                     :: "l"(blk + (size_t)c * chunk / 4), "r"(sbase + c * chunk), "r"(chunk) : "memory");
      else
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                     :: "l"(blk + (size_t)c * chunk / 4), "r"(sbase + c * chunk), "r"(chunk) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) { __threadfence(); g_t[2 * cta + 1] = gt(); }
}
void bred_run(torch::Tensor out, int64_t share, int64_t mode, int64_t kb, int64_t chunk, int64_t grid) {
  const int smb = (int)kb * 4096;
  cudaFuncSetAttribute(bredk, cudaFuncAttributeMaxDynamicSharedMemorySize, smb);
  bredk<<<(int)grid, 256, smb, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>(), (int)share, (int)mode, (int)kb, (int)chunk);
}
void bred_span(torch::Tensor o) { cudaMemcpyFromSymbol(o.data_ptr(), g_t, sizeof(unsigned long long) * 2 * 264); }
"""
m = load_inline("g128_bred", cpp_sources="void bred_run(torch::Tensor out, int64_t share, int64_t mode, int64_t kb, int64_t chunk, int64_t grid); void bred_span(torch::Tensor o);",
                cuda_sources=SRC, functions=["bred_run", "bred_span"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
dev = "cuda"
out = torch.zeros(64 << 20, dtype=torch.float32, device=dev)
tt = torch.zeros(2 * 264, dtype=torch.int64)
for kb in (16, 32, 48):         # per-CTA bytes: 64 / 128 / 192 KB
    for share in (1, 4, 8):
        for mode, nm in ((0, "bulk-red"), (1, "bulk-st")):
            for chunk in (4096, 16384):
                g = torch.cuda.CUDAGraph()
                m.bred_run(out, share, mode, kb, chunk, 132); torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    m.bred_run(out, share, mode, kb, chunk, 132)
                sp = []
                for r in range(12):
                    out[: (132 // share + 1) * kb * 1024].zero_()
                    torch.cuda.synchronize()
                    g.replay(); torch.cuda.synchronize()
                    m.bred_span(tt); v = tt[:264].view(132, 2).double()
                    sp.append(((v[:, 1].max() - v[:, 0].min()) / 1000.0).item())
                t = statistics.median(sp)
                tot = 132 * kb * 4096
                print(f"{nm:8s} per-CTA {kb * 4:4d} KB chunk {chunk // 1024:2d} KB share {share}: {t:6.2f} us ({tot / t / 1e6:5.2f} TB/s)", flush=True)
