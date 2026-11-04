# Does PDL overlap happen in a captured CUDA graph here? K1 spins SPIN us (triggers at entry); K2 is launched with
# programmaticStreamSerialization, stamps globaltimer at entry and after griddepcontrol.wait.
import os, fcntl, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <ATen/cuda/CUDAContext.h>
__global__ void k1(long long* ts, long long ns, int trig) {
  long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < ns);
  if (threadIdx.x == 0 && blockIdx.x == 0) { ts[0] = t0; ts[1] = t1; }
}
__global__ void k2(long long* ts) {
  long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (threadIdx.x == 0 && blockIdx.x == 0) { ts[2] = t0; ts[3] = t1; }
}
void run(torch::Tensor ts, int64_t ns, int64_t trig, int64_t pdl) {
  auto st = at::cuda::getCurrentCUDAStream();
  k1<<<132, 128, 0, st>>>((long long*)ts.data_ptr(), ns, (int)trig);
  cudaLaunchConfig_t c = {}; c.gridDim = dim3(132); c.blockDim = dim3(128); c.stream = st;
  cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a; c.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&c, k2, (long long*)ts.data_ptr());
}
'''
M = load_inline("bf16proj_pdl_sanity", cpp_sources="void run(torch::Tensor ts, int64_t ns, int64_t trig, int64_t pdl);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
print("torch", torch.__version__, "cuda", torch.version.cuda)
ts = torch.zeros(8, dtype=torch.int64, device='cuda')
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    for pdl in (0, 1):
        for mode in ('eager', 'graph'):
            if mode == 'eager':
                M.run(ts, 10000, 1, pdl); torch.cuda.synchronize()
            else:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g): M.run(ts, 10000, 1, pdl)
                g.replay(); torch.cuda.synchronize()
            t = ts.cpu().tolist()
            print(f"pdl={pdl} {mode}: K2 entry - K1 start {(t[2]-t[0])/1e3:7.2f} us | K2 after wait - K1 end {(t[3]-t[1])/1e3:6.2f} us")
