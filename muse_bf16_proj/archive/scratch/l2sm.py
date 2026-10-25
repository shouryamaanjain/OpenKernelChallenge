# L2 -> SM bandwidth: n CTAs (1 per SM, 512 threads) each read an L2-resident 4 MB buffer `reps` times (LDG.128, 4 in flight).
import torch, statistics, fcntl
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__global__ void __launch_bounds__(512, 1) rd(const uint4* __restrict__ src, int nvec, int reps, uint32_t* out) {
  uint32_t acc = 0;
  const int stride = 512;
  for (int r = 0; r < reps; r++) {
    const int off = (blockIdx.x * 7919 + r * 104729) % nvec;
    for (int i = threadIdx.x; i < 16384; i += stride * 4) {   // 256 KB per rep per CTA
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) { int j = (off + i + u * stride) % nvec; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(src + j)); }
#pragma unroll
      for (int u = 0; u < 4; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
  }
  if (acc == 0x1234567) out[0] = acc;
}
void run(torch::Tensor src, int64_t n, int64_t reps, torch::Tensor out) {
  rd<<<(int)n, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (int)(src.numel() / 16), (int)reps, (uint32_t*)out.data_ptr());
}
"""
ext = load_inline("l2sm", cpp_sources="void run(torch::Tensor src, int64_t n, int64_t reps, torch::Tensor out);", cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
src = torch.randint(0, 255, (4 << 20,), dtype=torch.uint8, device='cuda')
out = torch.zeros(4, dtype=torch.int32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for n in (8, 16, 32, 66, 132):
    reps = 40
    ext.run(src, n, 2, out); torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); ext.run(src, n, reps, out); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    t = statistics.median(ts)
    byt = n * reps * 256 * 1024
    print(f"n={n:3d} SMs: {byt / t / 1e6:.2f} TB/s aggregate, {byt / t / 1e3 / n:.1f} GB/s per SM", flush=True)
