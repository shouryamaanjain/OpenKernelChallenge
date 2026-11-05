"""clock64 / globaltimer calibration vs NVML's SM clock (busy ALU kernel, ~0.3 s)."""
import os, time, threading, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch, pynvml as nv
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <torch/extension.h>
#include <stdint.h>
__global__ void k(long long* out, long long iters) {
  unsigned long long g0, g1; long long c0, c1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0)); c0 = clock64();
  unsigned a = threadIdx.x, b = blockIdx.x + 1;
  for (long long i = 0; i < iters; i++) { a = __funnelshift_l(a, b, 10) ^ 0x81C081C0u; b = (a & 0x001B001Bu) * 0x1084u + b; }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1)); c1 = clock64();
  if (threadIdx.x == 0) { out[blockIdx.x * 3] = c1 - c0; out[blockIdx.x * 3 + 1] = (long long)(g1 - g0); out[blockIdx.x * 3 + 2] = a ^ b; }
}
void run(torch::Tensor out, int64_t iters) { k<<<132, 128>>>((long long*)out.data_ptr(), iters); }
'''
m = load_inline('clkcal', cpp_sources='void run(torch::Tensor out, int64_t iters);', cuda_sources=CU, functions=['run'],
                extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
nv.nvmlInit(); h = nv.nvmlDeviceGetHandleByIndex(0)
out = torch.zeros(132 * 3, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for iters in (2000000, 20000000):
    m.run(out, 1000); torch.cuda.synchronize()
    smp = []
    t0 = time.time(); m.run(out, iters)
    while time.time() - t0 < 0.25:
        smp.append(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)); time.sleep(0.002)
    torch.cuda.synchronize()
    o = out.view(132, 3).double()
    ghz = (o[:, 0] / o[:, 1]).median().item()
    print(f"iters {iters}: kernel {o[:, 1].median().item() / 1e6:.2f} ms, clock64/globaltimer {ghz:.4f} GHz, NVML SM clock samples {sorted(set(smp))[:6]}")
