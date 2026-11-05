"""Can device code read (and so prefetch) its own instructions? Take a __device__ function's address, read 32 bytes."""
import os
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <torch/extension.h>
#include <stdint.h>
__device__ __noinline__ int dummy_fn(int x) { return x * 3 + 1; }
__global__ void probe(unsigned long long* out, int x) {
  int (*fp)(int) = dummy_fn;
  out[0] = (unsigned long long)fp;
  const unsigned long long* p = reinterpret_cast<const unsigned long long*>(fp);
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p));   // does a prefetch of it fault?
  out[1] = 0; out[2] = 0;
  out[3] = fp(x);
}
void run(torch::Tensor out) { probe<<<1, 1>>>((unsigned long long*)out.data_ptr(), 5); }
'''
m = load_inline('codeaddr_v2', cpp_sources='void run(torch::Tensor out);', cuda_sources=CU, functions=['run'],
                extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
out = torch.zeros(4, dtype=torch.int64, device='cuda')
m.run(out); torch.cuda.synchronize()
v = [int(x) & 0xFFFFFFFFFFFFFFFF for x in out.tolist()]
print('fn addr %#x  first 16 bytes %#018x %#018x  fp(5)=%d' % (v[0], v[1], v[2], v[3]))
import subprocess, glob
so = glob.glob('/root/.cache/torch_extensions/py312_cu130/codeaddr_v2/*.so')[0]
sass = subprocess.run(['cuobjdump', '-sass', so], capture_output=True, text=True).stdout
i = sass.find('dummy_fn')
print(sass[i:i + 600] if i >= 0 else sass[:1500])
