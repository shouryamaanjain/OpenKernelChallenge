# Cold-epilogue test v2 (H100): one copy of the epilogue code inside a 2-pass loop (#pragma unroll 1). Pass 0 (dry, enabled
# by a runtime flag) runs the epilogue right after the loads are issued, with every store predicated off, so this SM's
# instruction cache holds the epilogue code when pass 1 runs it for real after the loads are consumed. Same code for
# both variants (flag 0 = no dry pass = cold epilogue). Stamps (thread 0 of each CTA, clock64): final barrier -> epilogue end.
import torch, statistics, os, fcntl
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
template <int EPI>
__global__ void __launch_bounds__(256) kern(const uint4* __restrict__ w, const float* __restrict__ in, float* __restrict__ out,
                                             long long* __restrict__ tl, int dry) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned m1 = __float_as_uint(in[1]) | 1u, m2 = __float_as_uint(in[2]) | 3u;
  uint4 v[16];
  const uint4* p = w + (size_t)blockIdx.x * 8192 + warp * 1024 + lane;
#pragma unroll
  for (int u = 0; u < 16; u++) v[u] = p[u * 64];
  __shared__ unsigned red[8];
  unsigned x = 0;
  long long t0 = 0;
#pragma unroll 1
  for (int pass = dry ? 0 : 1; pass < 2; pass++) {
    if (pass == 1) {
#pragma unroll
      for (int u = 0; u < 16; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
      if (lane == 0) red[warp] = x;
      __syncthreads();
      t0 = clock64();
    }
    if (warp == 0) {
      unsigned a = (pass == 1 ? red[lane & 7] : (unsigned)lane), b = a ^ 0x9e3779b9u, c = a + 7u, d = a * 3u;
#pragma unroll
      for (int i = 0; i < EPI / 4; i++) {
        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(a) : "r"(m1), "r"(m2));
        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(b) : "r"(m2), "r"(m1));
        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(c) : "r"(m1), "r"(a));
        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(d) : "r"(m2), "r"(b));
      }
      if (pass == 1) {
        out[blockIdx.x * 32 + lane] = (float)((a ^ b ^ c ^ d) & 1023u);
        if (lane == 0) { long long t1 = clock64(); tl[blockIdx.x * 2] = t0; tl[blockIdx.x * 2 + 1] = t1 - t0; }
      }
    }
  }
}
void run(torch::Tensor w, torch::Tensor in, torch::Tensor out, torch::Tensor tl, int64_t epi_n, int64_t dry) {
  auto st = at::cuda::getCurrentCUDAStream();
#define K(E) if (epi_n == E) { kern<E><<<132, 256, 0, st>>>((const uint4*)w.data_ptr(), in.data_ptr<float>(), out.data_ptr<float>(), (long long*)tl.data_ptr(), (int)dry); return; }
  K(64) K(256) K(1024)
}
'''
ext = load_inline("epi2", cpp_sources="void run(torch::Tensor w, torch::Tensor in, torch::Tensor out, torch::Tensor tl, int64_t epi_n, int64_t dry);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
W = torch.ones(132 * 8192 * 4, dtype=torch.int32, device='cuda')
inp = torch.ones(16, device='cuda'); out = torch.zeros(132 * 32, device='cuda'); tl = torch.zeros(132 * 2, dtype=torch.int64, device='cuda')
CF = [(64, 0), (64, 1), (256, 0), (256, 1), (1024, 0), (1024, 1)]
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
gs = [graph(lambda c=c: ext.run(W, inp, out, tl, c[0], c[1])) for c in CF]
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    ev = [[] for _ in gs + [gfix]]
    for r in range(301):
        for i, g in enumerate(gs + [gfix]):
            FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    tt = [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    epi = []
    for g in gs:
        ds = []
        for r in range(21):
            FL.sum(); g.replay(); torch.cuda.synchronize()
            d = tl.view(132, 2)[:, 1].double(); ds.append((float(d.median()), float(d.max())))
        epi.append((statistics.median(x[0] for x in ds), statistics.median(x[1] for x in ds)))
for c, t, e in zip(CF, tt[:-1], epi):
    print(f"EPI={c[0]:5d} dry={c[1]}: t {t - tt[-1]:6.2f} us | epilogue clk med {e[0]:7.0f} max {e[1]:7.0f}")
