# v2: random dependent chain (distinct cold lines), params vs immediates, interleaved trials.
import torch, statistics, os
from torch.utils.cpp_extension import load_inline
N = 16 << 20  # 64 MB of int32
g = torch.Generator(device="cuda").manual_seed(1)
perm = torch.randperm(N, generator=g, device="cuda").to(torch.int32)
src = (perm * 32 % N).to(torch.int32)  # next index: random, line-spread
dst = torch.zeros(256, dtype=torch.int32, device="cuda")
sa, da = src.data_ptr(), dst.data_ptr()
depth = int(os.environ.get("DEPTH", "2"))
cuda_src = r"""
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
__global__ void k0(const int* a, int* b) {}
__global__ void kp(const int* __restrict__ s, int* __restrict__ d) {
  if (threadIdx.x == 0) { int i = blockIdx.x * 977 * 32; for (int k = 0; k < DEPTH; k++) i = __ldcg(s + i); d[blockIdx.x & 255] = i; }
}
__global__ void ki(const int* __restrict__ s_unused, int* __restrict__ d_unused) {
  const int* s = (const int*)SRC_ADDR; int* d = (int*)DST_ADDR;
  if (threadIdx.x == 0) { int i = blockIdx.x * 977 * 32; for (int k = 0; k < DEPTH; k++) i = __ldcg(s + i); d[blockIdx.x & 255] = i; }
}
void run(int which, torch::Tensor s, torch::Tensor d, int grid) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (which == 0) k0<<<grid, 128, 0, st>>>(s.data_ptr<int>(), d.data_ptr<int>());
  else if (which == 1) kp<<<grid, 128, 0, st>>>(s.data_ptr<int>(), d.data_ptr<int>());
  else ki<<<grid, 128, 0, st>>>(s.data_ptr<int>(), d.data_ptr<int>());
}
"""
mod = load_inline(name=f"pf2_{depth}_{sa:x}", cpp_sources="void run(int which, torch::Tensor s, torch::Tensor d, int grid);",
                  cuda_sources=cuda_src, functions=["run"],
                  extra_cuda_cflags=[f"-DSRC_ADDR={sa}ULL", f"-DDST_ADDR={da}ULL", f"-DDEPTH={depth}",
                                     "-gencode=arch=compute_90a,code=sm_90a", "-O3"], verbose=False)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(which, grid):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.run(which, src, dst, grid); mod.run(which, src, dst, grid)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): mod.run(which, src, dst, grid)
    return gr
for grid in (1, 132):
    gs = [graph(w, grid) for w in (0, 1, 2)]
    for trial in range(3):
        ts = [[] for _ in gs]
        for rep in range(400):
            order = [0, 1, 2] if rep % 2 == 0 else [2, 1, 0]
            for w in order:
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); gs[w].replay(); b.record()
                ts[w].append((a, b))
            if rep % 50 == 49: torch.cuda.synchronize()
        torch.cuda.synchronize()
        m = [statistics.median(a.elapsed_time(b) * 1e3 for a, b in t) for t in ts]
        print(f"depth {depth} grid {grid:3d} trial {trial}: empty {m[0]:.3f}  params {m[1]:.3f} (+{m[1]-m[0]:.3f})  imm {m[2]:.3f} (+{m[2]-m[0]:.3f})  diff {m[1]-m[2]:+.3f}")
