# Can a kernel read its own instruction bytes (and so L2-prefetch its code)? Take device-side addresses of a __global__ and a
# __device__ function, try ld.global and prefetch.global.L2 on them, and compare the loaded words with cuobjdump's encoding.
import os, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __noinline__ int helper_fn(int x) { return x * 3 + 1; }
__global__ void probe_k(unsigned long long* out, int mode) {
  if (threadIdx.x != 0) return;
  unsigned long long a_dev = (unsigned long long)(&helper_fn);
  unsigned long long a_glb = (unsigned long long)(&probe_k);
  out[0] = a_dev; out[1] = a_glb;
  if (mode >= 1) {   // generic loads of the first 16 bytes of each
    unsigned long long w0, w1;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(w0) : "l"(a_dev));
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(w1) : "l"(a_glb));
    out[2] = w0; out[3] = w1;
  }
  if (mode >= 2) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a_glb));
    out[4] = 1;
  }
  out[5] = helper_fn(mode);
}
void run(torch::Tensor out, int64_t mode) { probe_k<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)out.data_ptr(), (int)mode); }
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_codeaddr_probe_v1", cpp_sources="void run(torch::Tensor out, int64_t mode);", cuda_sources=CUDA, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
import sys
mode = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = torch.zeros(8, dtype=torch.int64, device="cuda")
m.run(out, mode)
torch.cuda.synchronize()
o = out.cpu().tolist()
print("mode", mode, "addr helper", hex(o[0] & (2**64 - 1)), "addr kernel", hex(o[1] & (2**64 - 1)), "words", hex(o[2] & (2**64 - 1)), hex(o[3] & (2**64 - 1)), "prefetch ok", o[4], "helper", o[5])
