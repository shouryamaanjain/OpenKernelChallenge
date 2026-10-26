# fixed overhead of a streaming kernel: t(bytes) under the judge's method (graph replay, cold L2, minus a trivial graph)
import os, sys, statistics, torch, fcntl
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
// every warp issues all of its 16 B loads at t=0 (U per lane), xors them, one store per warp
template <int U>
__global__ void __launch_bounds__(256) stream_k(const uint4* __restrict__ w, uint32_t* __restrict__ out, int nwarps_total) {
  const int gw = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  uint4 v[U];
#pragma unroll
  for (int u = 0; u < U; u++) {
    const uint4* p = w + ((size_t)u * nwarps_total + gw) * 32 + lane;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p));
  }
  uint32_t x = 0;
#pragma unroll
  for (int u = 0; u < U; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  for (int o = 16; o; o >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, o);
  if (lane == 0) out[gw] = x;
}
void stream_run(torch::Tensor w, torch::Tensor out, int64_t U, int64_t ctas) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int nw = ctas * 8;
  switch (U) {
#define C(u) case u: stream_k<u><<<ctas, 256, 0, st>>>((const uint4*)w.data_ptr(), (uint32_t*)out.data_ptr(), nw); break;
    C(1) C(2) C(4) C(6) C(8) C(12) C(16) C(24) C(32)
  }
}
'''
ext = load_inline("ovhstream", cpp_sources="void stream_run(torch::Tensor w, torch::Tensor out, int64_t U, int64_t ctas);",
                  cuda_sources=src, functions=["stream_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=41):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda')
gfix = graph(lambda: z.add_(1))
W = torch.zeros(80 << 20, dtype=torch.uint8, device='cuda')
out = torch.zeros(1 << 20, dtype=torch.int32, device='cuda')
gs, labels = [], []
for ctas in (132, 264, 528):
    for U in (1, 2, 4, 8, 16, 32):
        nbytes = U * ctas * 8 * 512
        if nbytes > W.numel(): continue
        gs.append(graph(lambda U=U, ctas=ctas: ext.stream_run(W, out, U, ctas))); labels.append((ctas, U, nbytes))
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    ts = tg(gs + [gfix])
for (ctas, U, nb), t in zip(labels, ts[:-1]):
    tt = t - ts[-1]
    print(f"ctas={ctas:4d} U={U:3d} bytes={nb/1e6:7.2f}MB t={tt:6.2f}us  eff={nb/tt/1e6:6.2f}TB/s")
print("fixed graph", ts[-1])
