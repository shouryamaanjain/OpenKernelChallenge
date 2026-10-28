# Launch / teardown cost of near-empty kernels by launch shape (grid, block, dynamic smem, cluster), judge-style:
# CUDA graph of one launch after an L2 flush, median, minus a 1-CTA trivial kernel graph. Each CTA writes one word.
import statistics, torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void k(float* out) { extern __shared__ float sm[]; if (threadIdx.x == 0) out[blockIdx.x] = 1.f; }
void run(torch::Tensor out, int64_t G, int64_t T, int64_t smem, int64_t C) {
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
               cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((unsigned)T); lc.dynamicSmemBytes = smem; lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = C > 1 ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&lc, k, (float*)out.data_ptr()) == cudaSuccess);
}
'''
ext = load_inline("lcost1", cpp_sources="void run(torch::Tensor out, int64_t G, int64_t T, int64_t smem, int64_t C);", cuda_sources=src,
                  functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(4096, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=201):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
cfg = [(1, 32, 0, 1, "trivial 1x32"), (132, 512, 0, 1, "132 x 512"), (144, 512, 0, 1, "144 x 512 (rd qkv m=1)"),
       (144, 512, 100000, 1, "144 x 512, 100 KB smem"), (256, 512, 0, 1, "256 x 512 (rd pooler m=1)"), (512, 256, 0, 1, "512 x 256 (rd o m=1)"),
       (128, 640, 200000, 1, "128 x 640, 200 KB (wq-like)"), (128, 384, 200000, 2, "128 x 384, 200 KB, cluster 2"),
       (432, 160, 50000, 12, "432 x 160, cluster 12 (wq qkv m=32)"), (576, 128, 40000, 4, "576 x 128, cluster 4 (rd qkv m=16)"),
       (256, 256, 60000, 16, "256 x 256, cluster 16 (router zc)"), (256, 256, 60000, 1, "256 x 256 no cluster"),
       (116, 384, 200000, 4, "116 x 384, 200 KB, cluster 4 (dg)"), (1024, 128, 0, 1, "1024 x 128")]
gs = [graph(lambda c=c: ext.run(out, c[0], c[1], c[2], c[3])) for c in cfg]
t = tg(gs)
for c, v in zip(cfg, t):
    print(f"{v - t[0]:6.2f} us over trivial   {c[4]}")
