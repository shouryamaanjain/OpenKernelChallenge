# Timeline of the minimal streaming kernel: per-warp stamps (start, issued, first data, end).
import sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldg(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int U>
__global__ void __launch_bounds__(512, 1) ks(const uint8_t* __restrict__ src, int per, uint32_t* out, long long* dbg) {
  const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  long long* d = dbg + ((size_t)c * 16 + w) * 8;
  if (lane == 0) d[0] = gt();
  const uint8_t* base = src + (size_t)c * per * 1536 + lane * 16;
  uint32_t acc = 0;
  for (int i0 = w; i0 < per; i0 += 16 * U) {
    uint4 v[U][3];
#pragma unroll
    for (int u = 0; u < U; u++) { int i = i0 + u * 16; if (i < per) { const uint8_t* p = base + (size_t)i * 1536; v[u][0] = ldg(p); v[u][1] = ldg(p + 512); v[u][2] = ldg(p + 1024); } }
    if (i0 == w && lane == 0) d[1] = gt();
#pragma unroll
    for (int u = 0; u < U; u++) { int i = i0 + u * 16; if (i < per) acc ^= v[u][0].x ^ v[u][0].y ^ v[u][0].z ^ v[u][0].w ^ v[u][1].x ^ v[u][1].y ^ v[u][1].z ^ v[u][1].w ^ v[u][2].x ^ v[u][2].y ^ v[u][2].z ^ v[u][2].w;
      if (i0 == w && u == 0 && lane == 0) d[2] = gt() + (acc == 0x9999 ? 1 : 0); }
  }
  if (lane == 0) d[3] = gt();
  if (acc == 0x12345678u) out[0] = acc;
}
void run(torch::Tensor src, int64_t n, int64_t per, torch::Tensor out, torch::Tensor dbg) {
  auto st = at::cuda::getCurrentCUDAStream();
  ks<4><<<(int)n, 512, 0, st>>>((const uint8_t*)src.data_ptr(), (int)per, (uint32_t*)out.data_ptr(), (long long*)dbg.data_ptr());
}
"""
ext = load_inline("bwtl", cpp_sources="void run(torch::Tensor src, int64_t n, int64_t per, torch::Tensor out, torch::Tensor dbg);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
src = torch.randint(0, 255, (132 * 512 * 1536,), dtype=torch.uint8, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for n, per in ((64, 64), (132, 32), (128, 256)):
    dbg = torch.zeros(n * 16 * 8, dtype=torch.int64, device="cuda")
    fn = lambda: ext.run(src, n, per, out, dbg)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    for rep in range(5):
        dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
    d = dbg.view(n * 16, 8).cpu()
    t0 = d[:, 0].min()
    print(f"n={n} per={per}")
    for i, nm in enumerate(['start', 'issued', 'first data', 'end']):
        r = (d[:, i] - t0).float() / 1000.0
        q = torch.quantile(r, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0]))
        print(f'  {nm:12s} ' + ' '.join(f'{v:6.2f}' for v in q.tolist()))
