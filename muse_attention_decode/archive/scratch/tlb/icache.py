# Instruction-fetch cost: one warp runs an unrolled straight-line body twice (cold then warm instruction cache);
# globaltimer stamps per pass. Run after an L2 flush and without one.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int N>
__global__ void ic(float* io, unsigned long long* out) {
  float a[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) a[i] = io[threadIdx.x + i];
  unsigned long long t[4];
  t[0] = gt();
  #pragma unroll 1
  for (int pass = 0; pass < 3; pass++) {
    #pragma unroll
    for (int k = 0; k < N; k++) a[k & 7] = fmaf(a[k & 7], 1.0001f, 0.5f * (k + 1));
    asm volatile("" :: "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]), "f"(a[4]), "f"(a[5]), "f"(a[6]), "f"(a[7]));
    t[pass + 1] = gt();
  }
  float s = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; i++) s += a[i];
  io[threadIdx.x] = s;
  if (threadIdx.x == 0) for (int i = 0; i < 4; i++) out[i] = t[i];
}
void run(torch::Tensor io, torch::Tensor out, int64_t which) {
  float* f = io.data_ptr<float>();
  unsigned long long* o = reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>());
  if (which == 0) ic<256><<<1, 32>>>(f, o);
  else if (which == 1) ic<1024><<<1, 32>>>(f, o);
  else ic<4096><<<1, 32>>>(f, o);
}
"""
m = load_inline("icache_t", cpp_sources="void run(torch::Tensor io, torch::Tensor out, int64_t which);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
io = torch.ones(64, device="cuda")
out = torch.zeros(4, dtype=torch.int64, device="cuda")
B = torch.ones(384 << 20 >> 2, dtype=torch.float32, device="cuda")
for which, n in ((0, 256), (1, 1024), (2, 4096)):
    for flush in (True, False):
        r = []
        for rep in range(6):
            if flush: B.sum()
            else: m.run(io, out, which)
            torch.cuda.synchronize()
            m.run(io, out, which); torch.cuda.synchronize()
            t = out.cpu().tolist()
            r.append([(t[i + 1] - t[i]) / 1000 for i in range(3)])
        r = r[1:]
        med = [sorted(x[i] for x in r)[len(r) // 2] for i in range(3)]
        print(f"N={n:5d} ({n * 16 // 1024:3d} KB code) flush={flush!s:5s} pass1 {med[0]:6.2f} us  pass2 {med[1]:6.2f}  pass3 {med[2]:6.2f}")
