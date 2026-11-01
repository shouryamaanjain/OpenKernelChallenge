# Does bar.sync 14, 256 (warps 0-3) wait for bar.arrive 14, 256 (warps 4-7, delayed)? Records clock64 stamps.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
__device__ __forceinline__ void bsync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void barrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__global__ void k(long long* out, int delay, int variant) {
  __shared__ int flag;
  const int tid = threadIdx.x;
  if (tid == 0) flag = 0;
  __syncthreads();
  if (tid >= 128) {
    if (variant == 1) {   // like the sorter: a bar.red on barrier 13 among the 128 late threads first
      int r;
      asm volatile("{\n.reg .pred q, r;\nsetp.ne.s32 q, %1, 0;\nbar.red.or.pred r, 13, 128, q;\nselp.s32 %0, 1, 0, r;\n}\n" : "=r"(r) : "r"(0) : "memory");
    }
    const long long t0 = clock64();
    while (clock64() - t0 < delay) {}
    if (tid == 128) { flag = 1; out[blockIdx.x * 4 + 0] = clock64(); }
    barrive(14, 256);
    return;
  }
  const long long a = clock64();
  bsync(14, 256);
  const long long b = clock64();
  if (tid == 0) { out[blockIdx.x * 4 + 1] = a; out[blockIdx.x * 4 + 2] = b; out[blockIdx.x * 4 + 3] = flag; }
}
void run(torch::Tensor out, int64_t delay, int64_t variant) { k<<<4, 256>>>(reinterpret_cast<long long*>(out.data_ptr<int64_t>()), (int)delay, (int)variant); }
"""
m = load_inline("bartest2", cpp_sources="void run(torch::Tensor out, int64_t delay, int64_t variant);", cuda_sources=src, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
for variant in (0, 1):
    out = torch.zeros(16, dtype=torch.int64, device="cuda")
    m.run(out, 200000, variant); torch.cuda.synchronize()
    o = out.view(4, 4).cpu().tolist()
    for row in o:
        late, a, b, flag = row
        print(f"variant {variant}: sync start {0:8d} sync done {b - a:8d} late arrive at {late - a:8d} flag seen {flag}")
