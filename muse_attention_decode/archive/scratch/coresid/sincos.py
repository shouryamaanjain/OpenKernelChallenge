# sincosf latency at RoPE arguments: x = P * inv_freq[lane] with P ~ 80000 (positions of the scored shapes) vs small x, and a
# double-precision range reduction of the same fp32 angle before sincosf (fast path), timed by clock64 around a dependent chain.
import os, math, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void k(const float* fr, float* out, long long* cyc, int P, int mode) {
  const int lane = threadIdx.x & 31;
  const float f = fr[lane];
  float acc = 0.f;
  long long t0 = clock64();
  #pragma unroll 1
  for (int r = 0; r < 8; r++) {
    float sn, cn;
    const float ang = (float)(P + r + (acc == 12345.f ? 1 : 0)) * f;   // dependent on acc: a chain
    if (mode == 0) sincosf(ang, &sn, &cn);
    else if (mode == 1) { const double a = (double)ang; const float red = (float)fma(-6.283185307179586, rint(a * 0.15915494309189535), a); sincosf(red, &sn, &cn); }
    else __sincosf(ang, &sn, &cn);
    acc += sn * 1e-3f + cn * 1e-3f;
  }
  long long t1 = clock64();
  out[threadIdx.x] = acc;
  if (threadIdx.x == 0) cyc[0] = (t1 - t0) / 8;
}
void run(torch::Tensor fr, torch::Tensor out, torch::Tensor cyc, int64_t P, int64_t mode) {
  k<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((const float*)fr.data_ptr(), (float*)out.data_ptr(), (long long*)cyc.data_ptr(), (int)P, (int)mode);
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_sincos_probe_v1", cpp_sources="void run(torch::Tensor fr, torch::Tensor out, torch::Tensor cyc, int64_t P, int64_t mode);",
                cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
theta = 500000.0
fr = (1.0 / (theta ** (torch.arange(0, 64, 2).float() / 64))).cuda()
out = torch.zeros(32, device="cuda"); cyc = torch.zeros(1, dtype=torch.int64, device="cuda")
for P in (5, 2000, 80000, 120000, 1048576):
    row = []
    for mode, name in ((0, "sincosf"), (1, "dbl-reduce+sincosf"), (2, "__sincosf")):
        v = []
        for rep in range(5):
            m.run(fr, out, cyc, P, mode); torch.cuda.synchronize(); v.append(int(cyc.item()))
        v.sort()
        row.append(f"{name} {v[2]:5d}")
    print(f"P {P:8d}: cycles per sincos (warp, lanes = 32 RoPE frequencies): " + " | ".join(row), flush=True)
# accuracy of the reduced path vs float64 math on the fp32 angle (what the reference effectively computes)
import numpy as np
P = 80000
ang = (np.float32(P) * fr.cpu().numpy().astype(np.float32)).astype(np.float32)
red = np.float32(np.fmod(ang.astype(np.float64), 2 * math.pi))
print("max |cos(reduced fp32) - cos(fp32 angle in f64)|:", float(np.max(np.abs(np.cos(red.astype(np.float64)) - np.cos(ang.astype(np.float64))))))
