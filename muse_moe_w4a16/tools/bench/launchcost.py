"""Graph-replay time of EMPTY kernels with different launch shapes (grid, block, dynamic smem), after an L2 flush,
vs the judge-style fixed-cost graph (x.add_(1)). Tells whether a big launch config costs extra fixed time."""
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
__global__ void empty_k(int* p) { if (p && threadIdx.x == 9999) p[0] = 1; }
__global__ void touch_k(int* p) { extern __shared__ int sm[]; if (threadIdx.x == 0) sm[0] = blockIdx.x; __syncthreads(); if (sm[0] == -5) p[0] = 1; }
void setup() {
  cudaFuncSetAttribute(touch_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 << 10);
  cudaFuncSetAttribute(empty_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 << 10);
}
void run(int grid, int block, int smem, int touch, torch::Tensor t) {
  int* p = t.data_ptr<int>();
  if (touch) {
    touch_k<<<grid, block, smem < 16 ? 16 : smem, at::cuda::getCurrentCUDAStream()>>>(p);
  } else {
    empty_k<<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(p);
  }
}
'''
m = load_inline("launchcost3", cpp_sources="void run(int, int, int, int, torch::Tensor); void setup();", cuda_sources="#include <ATen/cuda/CUDAContext.h>\n" + src,
                functions=["run", "setup"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
t = torch.zeros(4, dtype=torch.int32, device="cuda")
m.setup()
fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def timeg(fn, reps=300):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        fl.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
x = torch.zeros(1, device="cuda")
print(f"judge-style fixed cost (x.add_): {timeg(lambda: x.add_(1)):.2f} us")
for grid, block, smem in [(1, 32, 0), (132, 32, 0), (132, 576, 0), (132, 576, 100 << 10), (132, 576, 220 << 10), (132, 576, 227 << 10), (132, 384, 220 << 10), (264, 320, 110 << 10)]:
    for touch in (0, 1):
        print(f"grid {grid:4d} block {block:4d} smem {smem >> 10:4d} KB {'touch' if touch else 'empty'}: {timeg(lambda: m.run(grid, block, smem, touch, t)):.2f} us", flush=True)
