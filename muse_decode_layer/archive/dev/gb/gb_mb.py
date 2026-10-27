"""Grid-barrier latency microbenchmark: G CTAs (1 per SM) each add T*4 floats into a moments buffer (red.add), then
arrive on a counter (red.release.gpu) and spin (ld.acquire.gpu) until it reaches G; time = graph replay of the kernel
minus an empty kernel. Modes: 0 = no barrier (just the red.adds), 1 = barrier, 2 = two barriers."""
import torch, fcntl, statistics
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void __launch_bounds__(256, 1) gb_kernel(float* mom, unsigned* ctr, int T, int mode, unsigned gen) {
  const int tid = threadIdx.x;
  // partial moments
  if (tid < T * 4) atomicAdd(mom + tid, 1.0f);
  for (int b = 0; b < mode; b++) {
    __syncthreads();
    if (tid == 0) {
      const unsigned target = (gen * (unsigned)mode + b + 1) * gridDim.x;
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ctr) : "memory");
      unsigned v;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory"); } while (v < target);
    }
    __syncthreads();
  }
  if (tid < T * 4 && mode > 0) { volatile float x = mom[tid]; (void)x; }
}
void gb(torch::Tensor mom, torch::Tensor ctr, int64_t G, int64_t T, int64_t mode, int64_t gen) {
  gb_kernel<<<G, 256, 0, at::cuda::getCurrentCUDAStream()>>>(mom.data_ptr<float>(), (unsigned*)ctr.data_ptr<int>(), T, mode, gen);
}
"""
m = load_inline("gb_mb", cpp_sources="void gb(torch::Tensor mom, torch::Tensor ctr, int64_t G, int64_t T, int64_t mode, int64_t gen);",
                cuda_sources=src, functions=["gb"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
mom = torch.zeros(1024, device="cuda"); ctr = torch.zeros(4, dtype=torch.int32, device="cuda")
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
G = 132
for T in (1, 8, 32):
    res = {}
    for mode in (0, 1, 2):
        # each replay must use a fresh generation: capture N launches with increasing gen in one graph
        N = 20
        ctr.zero_()
        g = torch.cuda.CUDAGraph()
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for i in range(N):
                m.gb(mom, ctr, G, T, mode, i)
        ts = []
        for r in range(15):
            ctr.zero_(); torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3 / N)
        res[mode] = statistics.median(ts)
    print(f"T={T}: per launch {res[0]:.2f} (no barrier) | {res[1]:.2f} (1 barrier) | {res[2]:.2f} (2 barriers) us")
