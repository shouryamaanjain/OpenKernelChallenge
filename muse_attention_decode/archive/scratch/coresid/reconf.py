# Does switching the SM shared-memory configuration between back-to-back kernels cost time? Kernel A (132 CTAs, dyn smem SA)
# then kernel B (132 CTAs, dyn smem SB), stream-ordered (and PDL variant); B's CTAs stamp globaltimer at entry, A's at exit.
# gap = B's first-CTA start - A's last-CTA end; compare matched vs mismatched carveout configurations.
import os, torch
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(256, 1) ka(unsigned long long* st, int spin) {
  extern __shared__ __align__(16) unsigned char sm[];
  const unsigned long long t0 = gt();
  if (threadIdx.x == 0) sm[0] = 1;
  while (gt() - t0 < (unsigned long long)spin) { }
  __syncthreads();
  if (threadIdx.x == 0) st[blockIdx.x] = gt();
}
__global__ void __launch_bounds__(256, 1) kb(unsigned long long* st) {
  extern __shared__ __align__(16) unsigned char sm[];
  const unsigned long long t0 = gt();
  if (threadIdx.x == 0) { sm[0] = 1; st[200 + blockIdx.x] = t0; }
}
void run(torch::Tensor st, int64_t sa, int64_t sb, int64_t ca, int64_t cb, int64_t pdl) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(ka, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
  cudaFuncSetAttribute(kb, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
  cudaLaunchConfig_t a = {}; a.gridDim = dim3(132); a.blockDim = dim3(256); a.dynamicSmemBytes = (size_t)sa; a.stream = s;
  cudaLaunchAttribute aa[1]; int na = 0;
  if (ca >= 0) { aa[na].id = cudaLaunchAttributePreferredSharedMemoryCarveout; aa[na].val.sharedMemCarveout = (unsigned)ca; na++; }
  a.attrs = aa; a.numAttrs = na;
  cudaLaunchKernelEx(&a, ka, (unsigned long long*)st.data_ptr(), 3000);
  cudaLaunchConfig_t b = {}; b.gridDim = dim3(132); b.blockDim = dim3(256); b.dynamicSmemBytes = (size_t)sb; b.stream = s;
  cudaLaunchAttribute ba[2]; int nb = 0;
  if (cb >= 0) { ba[nb].id = cudaLaunchAttributePreferredSharedMemoryCarveout; ba[nb].val.sharedMemCarveout = (unsigned)cb; nb++; }
  if (pdl) { ba[nb].id = cudaLaunchAttributeProgrammaticStreamSerialization; ba[nb].val.programmaticStreamSerializationAllowed = 1; nb++; }
  b.attrs = ba; b.numAttrs = nb;
  cudaLaunchKernelEx(&b, kb, (unsigned long long*)st.data_ptr());
}
"""
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_reconf_probe_v1", cpp_sources="void run(torch::Tensor st, int64_t sa, int64_t sb, int64_t ca, int64_t cb, int64_t pdl);",
                cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
st = torch.zeros(400, dtype=torch.int64, device="cuda")
cases = [
    ("same 100KB/100KB, both carve 100", 100 << 10, 100 << 10, 100, 100),
    ("same 160KB/160KB, default", 160 << 10, 160 << 10, -1, -1),
    ("A 160KB (default) -> B 8KB (default)", 160 << 10, 8 << 10, -1, -1),
    ("A 160KB carve 100 -> B 8KB carve 100", 160 << 10, 8 << 10, 100, 100),
    ("A 8KB (default) -> B 160KB (default)", 8 << 10, 160 << 10, -1, -1),
    ("A 8KB carve 100 -> B 160KB carve 100", 8 << 10, 160 << 10, 100, 100),
    ("A 60KB carve 58 -> B 200KB default", 60 << 10, 200 << 10, 58, -1),
    ("A 60KB carve 100 -> B 200KB carve 100", 60 << 10, 200 << 10, 100, 100),
]
for pdl in (0, 1):
    for name, sa, sb, ca, cb in cases:
        gaps = []
        for rep in range(40):
            st.zero_(); torch.cuda.synchronize()
            m.run(st, sa, sb, ca, cb, pdl); torch.cuda.synchronize()
            s = st.cpu()
            a_end = int(s[:132].max()); b_start = int(s[200:332].min()); b_med = int(s[200:332].median())
            gaps.append(((b_start - a_end) / 1000.0, (b_med - a_end) / 1000.0))
        gaps.sort()
        g = gaps[len(gaps) // 2]
        print(f"pdl {pdl} | {name:40s}: B first start - A last end {g[0]:+.2f} us, B median start {g[1]:+.2f} us")
