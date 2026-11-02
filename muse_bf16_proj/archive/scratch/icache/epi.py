# Cold-epilogue test (H100): does a kernel's epilogue code, executed once at the end after the judge's read flush, pay a
# cold instruction fetch on the critical path, and does an early dry run of the same code (a __noinline__ function, one
# copy, called first with stores disabled while the CTA's loads are in flight) remove it?
# 132 CTAs x 8 warps; each CTA streams 128 KB (LDG, all in flight), bar.sync, then warp 0 runs EPI unfoldable IMAD
# steps and stores. Stamps (thread 0, clock64): after the barrier, after the epilogue. t = graph replay - trivial, cold.
import torch, statistics, os, fcntl
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
template <int EPI>
__device__ __noinline__ unsigned epi(unsigned a, unsigned m1, unsigned m2, float* out, int idx, int live) {
  unsigned b = a ^ 0x9e3779b9u, c = a + 7u, d = a * 3u;
#pragma unroll
  for (int i = 0; i < EPI / 4; i++) {
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(a) : "r"(m1), "r"(m2));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(b) : "r"(m2), "r"(m1));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(c) : "r"(m1), "r"(a));
    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(d) : "r"(m2), "r"(b));
  }
  if (live) out[idx] = (float)((a ^ b ^ c ^ d) & 1023u);
  return a ^ d;
}
template <int EPI, int DRY>
__global__ void __launch_bounds__(256) kern(const uint4* __restrict__ w, const float* __restrict__ in, float* __restrict__ out,
                                             long long* __restrict__ tl) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned m1 = __float_as_uint(in[1]) | 1u, m2 = __float_as_uint(in[2]) | 3u;
  // 128 KB per CTA: 8 warps x 32 lanes x 32 loads of 16 B (all in flight)
  uint4 v[32];
  const uint4* p = w + (size_t)blockIdx.x * 8192 + warp * 1024 + lane;
#pragma unroll
  for (int u = 0; u < 32; u++) v[u] = p[u * 32];
  unsigned dryv = 0;
  if constexpr (DRY) { if (warp == 0) dryv = epi<EPI>(lane, m1, m2, out, 0, 0); }   // warm this SM's i-cache with the epilogue
  unsigned x = dryv & 0u;
#pragma unroll
  for (int u = 0; u < 32; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  __shared__ unsigned red[8];
  if (lane == 0) red[warp] = x;
  __syncthreads();
  long long t0 = clock64();
  if (warp == 0) {
    unsigned s = red[lane & 7];
    s = epi<EPI>(s, m1, m2, out, blockIdx.x * 32 + lane, 1);
    if (lane == 0) { long long t1 = clock64(); tl[blockIdx.x * 2] = t0; tl[blockIdx.x * 2 + 1] = t1 - t0; }
  }
}
void run(torch::Tensor w, torch::Tensor in, torch::Tensor out, torch::Tensor tl, int64_t epi_n, int64_t dry) {
  auto st = at::cuda::getCurrentCUDAStream();
#define K(E, D) if (epi_n == E && dry == D) { kern<E, D><<<132, 256, 0, st>>>((const uint4*)w.data_ptr(), in.data_ptr<float>(), out.data_ptr<float>(), (long long*)tl.data_ptr()); return; }
  K(0, 0) K(0, 1) K(256, 0) K(256, 1) K(1024, 0) K(1024, 1)
}
'''
ext = load_inline("epi1", cpp_sources="void run(torch::Tensor w, torch::Tensor in, torch::Tensor out, torch::Tensor tl, int64_t epi_n, int64_t dry);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
W = torch.ones(132 * 8192 * 4, dtype=torch.int32, device='cuda')   # 132 x 128 KB
inp = torch.ones(16, device='cuda'); out = torch.zeros(132 * 32, device='cuda'); tl = torch.zeros(132 * 2, dtype=torch.int64, device='cuda')
CF = [(0, 0), (0, 1), (256, 0), (256, 1), (1024, 0), (1024, 1)]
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
    # epilogue durations (clk) per config: one more cold replay each, read the stamps
    epi = []
    for g in gs:
        FL.sum(); g.replay(); torch.cuda.synchronize()
        d = tl.view(132, 2)[:, 1].double()
        epi.append((float(d.median()), float(d.max())))
for c, t, e in zip(CF, tt[:-1], epi):
    print(f"EPI={c[0]:5d} dry={c[1]}: t {t - tt[-1]:6.2f} us | epilogue clk med {e[0]:7.0f} max {e[1]:7.0f}")
