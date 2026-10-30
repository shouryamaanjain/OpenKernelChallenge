# effective SM clock during short graph replays after an L2-flush read: clock64 delta / globaltimer delta of a spin loop
import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
__global__ void spin(long long* out, int iters) {
  long long g0, g1; long long c0 = clock64();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  float x = threadIdx.x;
  for (int i = 0; i < iters; i++) x = x * 1.0001f + 0.5f;
  long long c1 = clock64();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  if (threadIdx.x == 0) { out[blockIdx.x * 4 + 0] = c1 - c0; out[blockIdx.x * 4 + 1] = g1 - g0; out[blockIdx.x * 4 + 2] = (long long)x; }
}
void run(torch::Tensor out, int64_t iters, int64_t blocks) { spin<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<long long*>(out.data_ptr()), (int)iters); }
'''
m = load_inline("clkchk2", cpp_sources="void run(torch::Tensor out, int64_t iters, int64_t blocks);", cuda_sources=src.replace("#include <torch/extension.h>", "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>"), functions=["run"], extra_cuda_cflags=["-O3"])
out = torch.zeros(132 * 4, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for iters, blocks in ((200, 64), (2000, 64), (20000, 64), (200000, 64)):
    g = torch.cuda.CUDAGraph()
    m.run(out, iters, blocks); torch.cuda.synchronize()
    with torch.cuda.graph(g): m.run(out, iters, blocks)
    res = []
    for rep in range(10):
        flush.sum(); g.replay(); torch.cuda.synchronize()
        o = out.view(-1, 4)[:blocks].cpu()
        res.append((o[:, 0].float() / o[:, 1].float()).median().item())
    res.sort()
    print(f"iters {iters:6d}: effective SM GHz median {res[5]:.3f} (min {res[0]:.3f}, max {res[-1]:.3f}); duration ns ~{out.view(-1,4)[0,1].item()}")
