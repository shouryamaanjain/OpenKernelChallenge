# Does first execution of a code block stall under heavy memory load (instruction fetch queued behind data)?
# Kernel: stream `per` units per CTA (like bwtl), then run a 'cold' block of ~NB unrolled ALU ops; stamp before/after.
# WARM=1: execute the cold block once at kernel start (before loads) so it is in the instruction cache.
import sys, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldg(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long gtd(uint32_t dep) { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "r"(dep)); return t; }
__device__ __noinline__ uint32_t cold_block(uint32_t v, int n) {
  // ~600 instructions of dependent-free ALU work, not unrolled away
#pragma unroll
  for (int i = 0; i < 200; i++) { v = v * 0x9E3779B1u + (uint32_t)i; v ^= v >> 13; }
  return v + n;
}
template <bool WARM>
__global__ void __launch_bounds__(512, 1) ks(const uint8_t* __restrict__ src, int per, uint32_t* out, long long* dbg) {
  const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  long long ts[4];
  ts[0] = gt();
  uint32_t acc = 0;
  if (WARM) { acc = cold_block(threadIdx.x, 0) & 1; ts[0] = gtd(acc); }
  const uint8_t* base = src + (size_t)c * per * 1536 + lane * 16;
  for (int i0 = w; i0 < per; i0 += 64) {
    uint4 v[4][3];
#pragma unroll
    for (int u = 0; u < 4; u++) { int i = i0 + u * 16; if (i < per) { const uint8_t* p = base + (size_t)i * 1536; v[u][0] = ldg(p); v[u][1] = ldg(p + 512); v[u][2] = ldg(p + 1024); } }
#pragma unroll
    for (int u = 0; u < 4; u++) { int i = i0 + u * 16; if (i < per) acc ^= v[u][0].x ^ v[u][0].y ^ v[u][0].z ^ v[u][0].w ^ v[u][1].x ^ v[u][1].y ^ v[u][1].z ^ v[u][1].w ^ v[u][2].x ^ v[u][2].y ^ v[u][2].z ^ v[u][2].w; }
  }
  ts[1] = gtd(acc);
  acc = cold_block(acc, 1);
  ts[2] = gtd(acc);
  if (acc == 0x12345678u) out[0] = acc;
  if (lane == 0) { long long* d = dbg + ((size_t)c * 16 + w) * 4; d[0] = ts[0]; d[1] = ts[1]; d[2] = ts[2]; }
}
void run(torch::Tensor src, int64_t n, int64_t per, int64_t warm, torch::Tensor out, torch::Tensor dbg) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (warm) ks<true><<<(int)n, 512, 0, st>>>((const uint8_t*)src.data_ptr(), (int)per, (uint32_t*)out.data_ptr(), (long long*)dbg.data_ptr());
  else ks<false><<<(int)n, 512, 0, st>>>((const uint8_t*)src.data_ptr(), (int)per, (uint32_t*)out.data_ptr(), (long long*)dbg.data_ptr());
}
"""
ext = load_inline("ifetch", cpp_sources="void run(torch::Tensor src, int64_t n, int64_t per, int64_t warm, torch::Tensor out, torch::Tensor dbg);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
src = torch.randint(0, 255, (132 * 512 * 1536,), dtype=torch.uint8, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for n, per in ((128, 64), (128, 256)):
    for warm in (0, 1):
        dbg = torch.zeros(n * 16 * 4, dtype=torch.int64, device="cuda")
        fn = lambda: ext.run(src, n, per, warm, out, dbg)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): fn()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        for rep in range(5):
            dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
        d = dbg.view(n * 16, 4).cpu()
        t0 = d[:, 0].min()
        stream_end = (d[:, 1] - t0).float() / 1000
        cold = (d[:, 2] - d[:, 1]).float() / 1000
        q = lambda x: ' '.join(f'{v:5.2f}' for v in torch.quantile(x, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])).tolist())
        print(f"n={n} per={per} warm={warm}: stream end [{q(stream_end)}] | cold block dur [{q(cold)}]")
