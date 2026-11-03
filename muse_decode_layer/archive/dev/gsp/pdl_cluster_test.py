"""Does a PDL dependent start before a CLUSTER primary completes? primary: cluster kernel, triggers, spins on a flag
(bounded); dependent (PDL attr): sets the flag. Prints whether the primary saw the flag (overlap) or timed out."""
import torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void prim(int* flag, int* res, int trig) {
if (trig >= 2) asm volatile("griddepcontrol.wait;" ::: "memory");
if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (threadIdx.x == 0) {
int f = 0; long it = 0;
for (;;) { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flag) : "memory"); if (f) break; __nanosleep(100); if (++it > 20000000L) break; }
if (blockIdx.x == 0) res[0] = f ? 1 : 2;
}
}
__global__ void k0(int* x) { if (threadIdx.x == 0 && blockIdx.x == 0) x[1] = 7; }
__global__ void dep(int* flag) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (threadIdx.x == 0 && blockIdx.x == 0) { __threadfence(); atomicExch(flag, 1); }
}
void run(torch::Tensor flag, torch::Tensor res, int64_t cl, int64_t nblk, int64_t trig, int64_t pdl) {
auto st = at::cuda::getCurrentCUDAStream();
if (trig >= 2) k0<<<1, 32, 0, st>>>(res.data_ptr<int>());
cudaLaunchConfig_t c = {}; c.gridDim = dim3(nblk); c.blockDim = dim3(128); c.stream = st;
cudaLaunchAttribute a[3]; int na = 0;
if (trig >= 2) { a[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; a[na].val.programmaticStreamSerializationAllowed = 1; na++; }
if (cl > 1) { a[na].id = cudaLaunchAttributeClusterDimension; a[na].val.clusterDim.x = cl; a[na].val.clusterDim.y = 1; a[na].val.clusterDim.z = 1; na++; }
c.attrs = a; c.numAttrs = na;
if (cl > 1) cudaFuncSetAttribute(prim, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
TORCH_CHECK(cudaLaunchKernelEx(&c, prim, flag.data_ptr<int>(), res.data_ptr<int>(), (int)trig) == cudaSuccess, "prim");
cudaLaunchConfig_t d = {}; d.gridDim = dim3(8); d.blockDim = dim3(128); d.stream = st;
cudaLaunchAttribute b[2]; b[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; b[0].val.programmaticStreamSerializationAllowed = 1;
b[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; b[1].val.sharedMemCarveout = 58;
d.attrs = b; d.numAttrs = pdl == 2 ? 2 : (pdl ? 1 : 0);
TORCH_CHECK(cudaLaunchKernelEx(&d, dep, flag.data_ptr<int>()) == cudaSuccess, "dep");
}
"""
m = load_inline("pdlcl_test3", cpp_sources="void run(torch::Tensor flag, torch::Tensor res, int64_t cl, int64_t nblk, int64_t trig, int64_t pdl);", cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a"])
for cl, nblk, pdl in ((1, 32, 1), (16, 32, 1), (16, 32, 2)):
    for trig in (1, 2):
        flag = torch.zeros(1, dtype=torch.int32, device="cuda"); res = torch.zeros(1, dtype=torch.int32, device="cuda")
        m.run(flag, res, cl, nblk, trig, pdl); torch.cuda.synchronize()
        print(f"cluster {cl:2d} blocks {nblk} pdl {pdl} trig {trig}: primary saw flag (overlap) = {int(res.item()) == 1}  (res {int(res.item())})", flush=True)
