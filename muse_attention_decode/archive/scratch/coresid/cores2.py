# Which dependent-kernel launch configs can co-reside with a running primary (PDL early launch)?
# Primary mimics the layer's d16 qkv GEMV (rd::kern<2,1,4,4,...>): 144 CTAs, clusters of 4, 128 threads, ~9 KB smem,
# carveout 58 %, triggers launch_dependents at entry, then spins SPIN_NS. Dependent: PDL launch, grid (C, NB) in clusters of C,
# 128 threads, S bytes of dynamic smem, optional carveout; every CTA stamps its globaltimer at entry.
import os, sys, torch
from torch.utils.cpp_extension import load_inline

CUDA = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void __launch_bounds__(128, 1) prim(unsigned long long* st, long long spin) {
  extern __shared__ __align__(16) unsigned char sm[];
  __shared__ int ss[512];
  const unsigned long long t0 = gt();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (threadIdx.x == 0) st[2 * blockIdx.x] = t0;
  unsigned long long t = t0; int acc = 0;
  while (t - t0 < (unsigned long long)spin) { acc += sm[threadIdx.x] + ss[threadIdx.x]; t = gt(); }
  if (threadIdx.x == 0) st[2 * blockIdx.x + 1] = t + (acc == 12345 ? 1 : 0);
}
__global__ void __launch_bounds__(128, 2) dep(unsigned long long* st) {
  extern __shared__ __align__(16) unsigned char sm[];
  const unsigned long long t0 = gt();
  if (threadIdx.x == 0) st[blockIdx.y * gridDim.x + blockIdx.x] = t0;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 999) sm[0] = 1;
}
void run(torch::Tensor pst, torch::Tensor dst, int64_t spin, int64_t pcarve, int64_t C, int64_t NB, int64_t S, int64_t dcarve, int64_t PG, int64_t PC, int64_t PS) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int psm = (int)PS;
  if (psm > 48 * 1024) cudaFuncSetAttribute(prim, cudaFuncAttributeMaxDynamicSharedMemorySize, psm);
  cudaLaunchConfig_t l = {}; l.gridDim = dim3((unsigned)PG); l.blockDim = dim3(128); l.dynamicSmemBytes = psm; l.stream = s;
  cudaLaunchAttribute a[2]; a[0].id = cudaLaunchAttributeClusterDimension; a[0].val.clusterDim.x = (unsigned)PC; a[0].val.clusterDim.y = 1; a[0].val.clusterDim.z = 1;
  l.attrs = a; l.numAttrs = 1;
  if (pcarve >= 0) { a[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a[1].val.sharedMemCarveout = (unsigned)pcarve; l.numAttrs = 2; }
  cudaLaunchKernelEx(&l, prim, (unsigned long long*)pst.data_ptr(), (long long)spin);
  if (S > 48 * 1024) cudaFuncSetAttribute(dep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)S);
  cudaFuncSetAttribute(dep, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t d = {}; d.gridDim = dim3((unsigned)C, (unsigned)NB); d.blockDim = dim3(128); d.dynamicSmemBytes = (size_t)S; d.stream = s;
  cudaLaunchAttribute b[3]; int n = 0;
  b[n].id = cudaLaunchAttributeProgrammaticStreamSerialization; b[n].val.programmaticStreamSerializationAllowed = 1; n++;
  if (C > 1) { b[n].id = cudaLaunchAttributeClusterDimension; b[n].val.clusterDim.x = (unsigned)C; b[n].val.clusterDim.y = 1; b[n].val.clusterDim.z = 1; n++; }
  if (dcarve >= 0) { b[n].id = cudaLaunchAttributePreferredSharedMemoryCarveout; b[n].val.sharedMemCarveout = (unsigned)dcarve; n++; }
  d.attrs = b; d.numAttrs = n;
  cudaError_t e = cudaLaunchKernelEx(&d, dep, (unsigned long long*)dst.data_ptr());
  if (e != cudaSuccess) printf("dep launch error %s\n", cudaGetErrorString(e));
}
"""
CPP = "void run(torch::Tensor pst, torch::Tensor dst, int64_t spin, int64_t pcarve, int64_t C, int64_t NB, int64_t S, int64_t dcarve, int64_t PG, int64_t PC, int64_t PS);"
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("attn_coresid_probe_v2", cpp_sources=CPP, cuda_sources=CUDA, functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)

dev = "cuda"
pst = torch.zeros(2 * 160, dtype=torch.int64, device=dev)
SPIN = 10000
def trial(label, PG, PC, PS, pc, C, NB, S, dc):
    res = []
    for rep in range(3):
        dst = torch.zeros(C * NB, dtype=torch.int64, device=dev)
        pst.zero_()
        m.run(pst, dst, SPIN, pc, C, NB, S, dc, PG, PC, PS)
        torch.cuda.synchronize()
        p = pst[:2 * PG].view(PG, 2).cpu(); d = dst.cpu()
        t0 = int(p[:, 0].min()); pend_first = int(p[:, 1].min())
        early = int(((d > 0) & (d < pend_first)).sum())
        res.append((early, float(((d - t0).float() / 1000.0).median())))
    print(f"{label:6s} prim carve {pc:4d} | dep C {C} x {NB} S {S:6d} dcarve {dc:4d}: early {[r[0] for r in res]} of {C * NB}, median start {[round(r[1], 2) for r in res]} us")
# d16: rd::kern-like primary: 144 CTAs, clusters of 4, 7168 B dynamic (+2 KB static here), carveout 58
for S in (63184, 50768, 38000):
    for dc in (-1, 58, 100):
        trial("d16", 144, 4, 7168, 58, 8, 16, S, dc)
# d32: wq::kern-like primary: 129 CTAs, clusters of 3, 174240 B dynamic, carveout default / 100
for pc in (-1, 100):
    for S in (67664, 50768, 40000, 24000):
        for dc in (-1, 100):
            trial("d32", 129, 3, 174240, pc, 7, 32, S, dc)
