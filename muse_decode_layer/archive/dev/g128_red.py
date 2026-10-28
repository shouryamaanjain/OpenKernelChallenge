"""Microbenchmark: fp32 red.add.v4 throughput into an L2-resident accumulator (the split-K epilogue of a 256-row x 128-token
partial per CTA), vs plain v4 stores of the same bytes. 132 CTAs x 256 threads; each CTA adds a [256 x 128] fp32 block into
row-block (cta / share) of the output, so `share` CTAs hit the same addresses (split-K degree). Cold-L2 graph replays.
usage: python g128_red.py"""
import fcntl, statistics, sys
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ unsigned long long g_t[2 * 264];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(256) redk(float* out, int share, int mode, int kb) {
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (tid == 0) g_t[2 * cta] = gt();
  float* blk = out + (size_t)(cta / share) * (kb * 1024);   // kb KB-blocks of 1024 floats? (kb * 4 KB per CTA)
  const float4 v = make_float4(1.f, 2.f, 3.f, 4.f);
  for (int i = tid; i < kb * 256; i += 256) {
    float* a = blk + 4 * i;
    if (mode == 0) asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    else if (mode == 1) *reinterpret_cast<float4*>(a) = v;
    else asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(v.x) : "memory");
  }
  __syncthreads();
  if (tid == 0) { __threadfence(); g_t[2 * cta + 1] = gt(); }
}
void red_span(torch::Tensor o) { cudaMemcpyFromSymbol(o.data_ptr(), g_t, sizeof(unsigned long long) * 2 * 264); }
void red_run(torch::Tensor out, int64_t share, int64_t mode, int64_t kb, int64_t grid) {
  redk<<<(int)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>(), (int)share, (int)mode, (int)kb);
}
"""
m = load_inline("g128_red", cpp_sources="void red_run(torch::Tensor out, int64_t share, int64_t mode, int64_t kb, int64_t grid); void red_span(torch::Tensor o);",
                cuda_sources=SRC, functions=["red_run", "red_span"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
dev = "cuda"
out = torch.zeros(64 << 20, dtype=torch.float32, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
for kb in (32, 128):            # per-CTA bytes: kb * 4 KB  -> 128 KB / 512 KB
    for share in (1, 4, 8):
        for mode, nm in ((0, "red.v4"), (1, "st.v4"), (2, "red.f32")):
            g = torch.cuda.CUDAGraph()
            m.red_run(out, share, mode, kb, 132); torch.cuda.synchronize()
            with torch.cuda.graph(g):
                m.red_run(out, share, mode, kb, 132)
            ts = []; sp = []
            tt = torch.zeros(2 * 264, dtype=torch.int64)
            for r in range(15):
                out[: (132 // share + 1) * kb * 1024].zero_()   # the target block is L2-resident after this
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b.record(); torch.cuda.synchronize()
                ts.append(a.elapsed_time(b) * 1e3)
                m.red_span(tt); v = tt[:264].view(132, 2).double()
                sp.append(((v[:, 1].max() - v[:, 0].min()) / 1000.0).item())
            t = statistics.median(sp)
            tot = 132 * kb * 4096
            print(f"event {statistics.median(ts):6.2f} | {nm:8s} per-CTA {kb * 4:4d} KB share {share}: {t:7.2f} us  ({tot / t / 1e6:6.2f} TB/s of updates)", flush=True)
