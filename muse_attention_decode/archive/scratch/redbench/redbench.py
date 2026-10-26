import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// G CTAs x 640 threads; CTA i adds its 128 rows x 64 floats (+ l) into request (i / per)'s accumulator: per-way contention
__global__ void k(float* acc, int per, int mode) {
  const int req = blockIdx.x / per;
  float* a = acc + (size_t)req * 128 * 68;
  // 128 rows x 17 vectors = 2176 reds per CTA
  for (int v = threadIdx.x; v < 128 * 17; v += blockDim.x) {
    const int row = v / 17, c = v % 17;
    float* p = a + row * 68 + 4 * c;
    const float x = 1.f + threadIdx.x * 1e-3f;
    if (mode == 0) asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(x), "f"(x), "f"(x), "f"(x) : "memory");
    else if (mode == 1) { p[0] = x; p[1] = x; p[2] = x; p[3] = x; }
    else { atomicAdd(p, x); atomicAdd(p + 1, x); atomicAdd(p + 2, x); atomicAdd(p + 3, x); }
  }
  __threadfence();
}
void run(torch::Tensor acc, int64_t grid, int64_t per, int64_t mode) {
  k<<<grid, 640, 0, at::cuda::getCurrentCUDAStream()>>>(acc.data_ptr<float>(), per, mode);
}
"""
m = load_inline("redbench1", cpp_sources="void run(torch::Tensor acc, int64_t grid, int64_t per, int64_t mode);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
acc = torch.zeros(132 * 128 * 68, device="cuda")
flush = torch.ones(64 << 20, device="cuda")
for mode, name in [(0, "red.v4"), (1, "plain st"), (2, "atomicAdd x4")]:
    for per in (1, 4, 8, 16):
        ts = []
        for r in range(7):
            flush.sum(); torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); m.run(acc, 128, per, mode); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        print(f"{name:14s} 128 CTAs, {per:2d} CTAs per accumulator: {sorted(ts)[3]:7.2f} us")
