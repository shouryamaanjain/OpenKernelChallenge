# fixed launch cost of tiny kernels after an L2 flush: dynamic smem size, cluster launch, grid size, params size
import os, sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
struct Big { int v[256]; };
__global__ void tiny(float* o) { if (threadIdx.x == 0 && blockIdx.x == 0) o[0] += 1.f; }
__global__ void tiny_big(float* o, const __grid_constant__ Big b) { if (threadIdx.x == 0 && blockIdx.x == 0) o[0] += b.v[3]; }
__global__ void tiny_smem(float* o) { extern __shared__ float s[]; if (threadIdx.x == 0) s[0] = 1.f; __syncthreads(); if (threadIdx.x == 0 && blockIdx.x == 0) o[0] += s[0]; }
void run(torch::Tensor o, int64_t kind, int64_t G, int64_t smem, int64_t cl, int64_t thr) {
  auto st = at::cuda::getCurrentCUDAStream();
  float* p = (float*)o.data_ptr();
  if (kind == 0) { tiny<<<G, thr, 0, st>>>(p); return; }
  if (kind == 1) { Big b = {}; tiny_big<<<G, thr, 0, st>>>(p, b); return; }
  cudaFuncSetAttribute(tiny_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (cl <= 1) { tiny_smem<<<G, thr, smem, st>>>(p); return; }
  cudaFuncSetAttribute(tiny_smem, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(G); lc.blockDim = dim3(thr); lc.dynamicSmemBytes = smem; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; lc.attrs = at; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, tiny_smem, p);
}
"""
ext = load_inline("launchcost", cpp_sources="void run(torch::Tensor o, int64_t kind, int64_t G, int64_t smem, int64_t cl, int64_t thr);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
dev = torch.device("cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
o = torch.zeros(4, device=dev)
def graph(fn):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tg(gs, reps=41):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
cfgs = [("tiny 1x32", (0, 1, 0, 1, 32)), ("tiny 132x512", (0, 132, 0, 1, 512)), ("tiny 132x544", (0, 132, 0, 1, 544)),
        ("tiny big-params 132x512", (1, 132, 0, 1, 512)),
        ("smem 1KB 132x512", (2, 132, 1024, 1, 512)), ("smem 100KB 132x512", (2, 132, 100 << 10, 1, 512)),
        ("smem 200KB 132x512", (2, 132, 200 << 10, 1, 512)), ("smem 220KB 132x544", (2, 132, 220 << 10, 1, 544)),
        ("smem 200KB cl2 132x512", (2, 132, 200 << 10, 2, 512)), ("smem 200KB cl3 108x512", (2, 108, 200 << 10, 3, 512)),
        ("smem 200KB cl4 120x512", (2, 120, 200 << 10, 4, 512)), ("smem 1KB cl2 132x512", (2, 132, 1024, 2, 512))]
gs = [graph(lambda c=c: ext.run(o, *c)) for _, c in cfgs]
z = torch.zeros(1, device=dev)
gnone = graph(lambda: z.add_(1))
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    ts = tg(gs + [gnone])
for (n, _), t in zip(cfgs, ts):
    print(f"{n:28s} graph {t:6.2f} us  (vs torch add_ {t - ts[-1]:+.2f})")
print(f"torch add_ graph {ts[-1]:.2f}")
