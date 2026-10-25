# Per-SM streaming bandwidth: n CTAs (1/SM, 16 warps), each streams `per` 1536-B units, U units/warp in flight.
import sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldg(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
template <int U, int NWW>
__global__ void __launch_bounds__(NWW * 32, 1) ks(const uint8_t* __restrict__ src, int per, uint32_t* out) {
  const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint8_t* base = src + (size_t)c * per * 1536 + lane * 16;
  uint32_t acc = 0;
  for (int i0 = w; i0 < per; i0 += NWW * U) {
    uint4 v[U][3];
#pragma unroll
    for (int u = 0; u < U; u++) { int i = i0 + u * NWW; if (i < per) { const uint8_t* p = base + (size_t)i * 1536; v[u][0] = ldg(p); v[u][1] = ldg(p + 512); v[u][2] = ldg(p + 1024); } }
#pragma unroll
    for (int u = 0; u < U; u++) { int i = i0 + u * NWW; if (i < per) acc ^= v[u][0].x ^ v[u][0].y ^ v[u][0].z ^ v[u][0].w ^ v[u][1].x ^ v[u][1].y ^ v[u][1].z ^ v[u][1].w ^ v[u][2].x ^ v[u][2].y ^ v[u][2].z ^ v[u][2].w; }
  }
  if (acc == 0x12345678u) out[0] = acc;
}
void run(torch::Tensor src, int64_t n, int64_t per, int64_t U, int64_t nw, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* s = (const uint8_t*)src.data_ptr(); uint32_t* o = (uint32_t*)out.data_ptr();
  if (U == 4 && nw == 16) ks<4, 16><<<(int)n, 512, 0, st>>>(s, (int)per, o);
  else if (U == 8 && nw == 16) ks<8, 16><<<(int)n, 512, 0, st>>>(s, (int)per, o);
  else if (U == 4 && nw == 32) ks<4, 32><<<(int)n, 1024, 0, st>>>(s, (int)per, o);
  else if (U == 2 && nw == 16) ks<2, 16><<<(int)n, 512, 0, st>>>(s, (int)per, o);
}
"""
ext = load_inline("bwsm", cpp_sources="void run(torch::Tensor src, int64_t n, int64_t per, int64_t U, int64_t nw, torch::Tensor out);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
src = torch.randint(0, 255, (132 * 512 * 1536,), dtype=torch.uint8, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def gt(fn, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda')
fixed = gt(lambda: z.add_(1), 100)
print(f"fixed {fixed:.2f}")
for per in (32, 64, 128, 256, 512):
    line = []
    for n in (16, 32, 64, 72, 96, 132):
        for U, nw in ((4, 16), (8, 16)):
            t = gt(lambda: ext.run(src, n, per, U, nw, out)) - fixed
            mb = n * per * 1536 / 1e6
            line.append(f"n{n} U{U}: {t:5.2f}us {mb / t:4.2f}TB/s")
    print(f"per={per:4d} ({per*1.5:.0f} KB/CTA) | " + " | ".join(line))
