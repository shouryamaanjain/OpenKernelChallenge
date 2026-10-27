# Latency of a kernel's first parameter read and first global load after an L2 flush (graph replay, judge-like).
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
struct P { const int* a; long long* out; int pad[60]; int k; };
__global__ void k(P p) {
  long long t0 = clock64();
  int kk;
  asm volatile("mov.b32 %0, %1;" : "=r"(kk) : "r"(p.k));   // param read (constant bank)
  long long t1 = clock64();
  int v = __ldg(p.a + kk);                                   // first global load (depends on the param)
  asm volatile("" :: "r"(v));
  int w = v + 1;
  long long t2 = clock64();
  if (threadIdx.x == 0) { p.out[blockIdx.x * 4] = t1 - t0; p.out[blockIdx.x * 4 + 1] = t2 - t1; p.out[blockIdx.x * 4 + 2] = w; }
}
void run(torch::Tensor a, torch::Tensor out, int64_t k_) {
  P p; p.a = a.data_ptr<int>(); p.out = reinterpret_cast<long long*>(out.data_ptr<int64_t>()); p.k = (int)k_;
  for (int i = 0; i < 60; i++) p.pad[i] = i;
  k<<<16, 32, 0, at::cuda::getCurrentCUDAStream()>>>(p);
}
"""
m = load_inline("plat1", cpp_sources="void run(torch::Tensor a, torch::Tensor out, int64_t k_);", cuda_sources=src, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
a = torch.arange(1 << 20, dtype=torch.int32, device="cuda"); out = torch.zeros(16 * 4, dtype=torch.int64, device="cuda")
flush = torch.ones(96 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
g = graph(lambda: m.run(a, out, 12345))
for mode in ("flushed", "warm"):
    r1, r2 = [], []
    for rep in range(20):
        if mode == "flushed": flush.sum()
        else: g.replay()
        torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        o = out.view(16, 4).double()
        r1.append(o[:, 0].median().item()); r2.append(o[:, 1].median().item())
    print(f"{mode:8s}: param read {statistics.median(r1):6.0f} clk, first dependent global load {statistics.median(r2):6.0f} clk")
