import os, sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ldg(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// units of 1536 B (3 x 512 B warp loads). mode 0: CTA c owns units [beg_c, end_c) contiguous in memory.
// mode 1: interleaved: CTA c's i-th unit at index i*G + c. mode 2: scattered: logical (strip s, kb b) of a
// strip-major stream-K split, stored kb-major: addr = b*S + s.
template <int U>
__global__ void __launch_bounds__(1024) unit_stream(const uint8_t* __restrict__ src, int nunits, int mode, int S, int KB, uint32_t* out) {
  int G = gridDim.x, c = blockIdx.x;
  int NW = blockDim.x / 32, w = threadIdx.x / 32, lane = threadIdx.x % 32;
  int base = nunits / G, rem = nunits % G;
  int cnt = base + (c < rem ? 1 : 0);
  long d_ns = 0, d_split0 = 0, d_dp0 = 0;
  if (mode == 3) {
    int q = S / G, R = S % G; long T = (long)R * KB;
    long u0 = (c * T) / G, u1 = ((c + 1) * T) / G;
    d_ns = u1 - u0; d_split0 = (long)q * G * KB + u0; d_dp0 = (long)(c * q) * KB;
    cnt = (int)d_ns + q * KB;
  }
  int beg = c * base + min(c, rem);
  uint32_t acc = 0;
  for (int i0 = w; i0 < cnt; i0 += NW * U) {
    uint4 v[U][3];
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = i0 + u * NW;
      if (i < cnt) {
        long idx;
        if (mode == 0) idx = beg + i;
        else if (mode == 1) idx = (long)i * G + c;
        else if (mode == 2) { int lu = beg + i; int s = lu / KB, b = lu % KB; idx = (long)b * S + s; }
        else {
          if (i < d_ns) idx = d_split0 + i;
          else idx = d_dp0 + (i - d_ns);
        }
        const uint8_t* p = src + idx * 1536 + lane * 16;
        v[u][0] = ldg(p); v[u][1] = ldg(p + 512); v[u][2] = ldg(p + 1024);
      } else { v[u][0] = v[u][1] = v[u][2] = make_uint4(0,0,0,0); }
    }
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int j = 0; j < 3; j++) acc ^= v[u][j].x ^ v[u][j].y ^ v[u][j].z ^ v[u][j].w;
  }
  if (acc == 0x12345678u) out[0] = acc;
}

void run(torch::Tensor src, int64_t nunits, int64_t mode, int64_t S, int64_t KB, int64_t grid, int64_t block, int64_t unroll, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* p = (const uint8_t*)src.data_ptr();
  uint32_t* o = (uint32_t*)out.data_ptr();
  if (unroll == 1) unit_stream<1><<<grid, block, 0, st>>>(p, nunits, mode, S, KB, o);
  else if (unroll == 2) unit_stream<2><<<grid, block, 0, st>>>(p, nunits, mode, S, KB, o);
  else if (unroll == 3) unit_stream<3><<<grid, block, 0, st>>>(p, nunits, mode, S, KB, o);
  else unit_stream<4><<<grid, block, 0, st>>>(p, nunits, mode, S, KB, o);
}
"""
CPP = "void run(torch::Tensor src, int64_t nunits, int64_t mode, int64_t S, int64_t KB, int64_t grid, int64_t block, int64_t unroll, torch::Tensor out);"
ext = load_inline("bw_bench3b", cpp_sources=CPP, cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])

FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def time_graph(fn, reps=40):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    ev = []
    for _ in range(reps):
        FL.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ev.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)

buf = torch.randint(0, 255, (80 << 20,), dtype=torch.uint8, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
x = torch.zeros(1, device="cuda")
# shapes: (name, strips, kblocks) for 12-bit compressed bf16 weights (16x64 units of 1536 B)
shapes = [("unpool_slice", 64, 64), ("o", 512, 16), ("qkv", 144, 128), ("pooler", 256, 128)]
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    fixed = time_graph(lambda: x.add_(1), reps=200)
    print(f"fixed {fixed:.2f}")
    for name, S, KB in shapes:
        nunits = S * KB
        mb = nunits * 1536 / 1e6
        res = []
        for mode in [0, 1, 3]:
            for block, unroll in [(512, 2), (512, 4)]:
                t = time_graph(lambda: ext.run(buf, nunits, mode, S, KB, 132, block, unroll, out)) - fixed
                res.append((f"m{mode} b{block} u{unroll}", t))
        line = " | ".join(f"{n}: {t:.2f}" for n, t in res)
        best = min(res, key=lambda r: r[1])
        print(f"{name:13s} {mb:6.2f} MB  best {best[0]} {best[1]:.2f} us = {mb/best[1]:.2f} TB/s\n    {line}")
