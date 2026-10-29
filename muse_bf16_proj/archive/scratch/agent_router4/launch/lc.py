# agent_router4: launch + teardown cost of (nearly) empty kernels vs grid size, cluster size and smem (1 vs 3 CTAs/SM),
# and of the same with a 32 KB-per-CTA stream (does the cluster cost hide under a stream?), cold L2, graph replay t.
import sys
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_router4')
from common4 import *
SRC = r'''
#include <cuda_runtime.h>
namespace lc {
__global__ void k(const uint4* __restrict__ src, int per, int* sink) {
  uint32_t a = 0;
  const uint4* p = src + (size_t)blockIdx.x * per;
  for (int i = threadIdx.x; i < per; i += blockDim.x) { uint4 v = p[i]; a ^= v.x ^ v.w; }
  if (a == 0x12345u) sink[0] = 1;
}
}
void lc_run(torch::Tensor src, torch::Tensor sink, int64_t G, int64_t CL, int64_t smem, int64_t per) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(lc::k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
               cudaFuncSetAttribute(lc::k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3((unsigned)G); c.blockDim = dim3(256); c.dynamicSmemBytes = (int)smem; c.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  c.attrs = at; c.numAttrs = CL > 0 ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&c, lc::k, (const uint4*)src.data_ptr(), (int)per, (int*)sink.data_ptr());
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
'''
ext = build('ar4_lc', SRC, 'void lc_run(torch::Tensor src, torch::Tensor sink, int64_t G, int64_t CL, int64_t smem, int64_t per);', ['lc_run'])
src = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device='cuda')
sink = torch.zeros(4, dtype=torch.int32, device='cuda')
for per in (0, 27 * 1024 // 16 * 256 // 256):
    named = []
    for G, CL, smem in ((128, 0, 100000), (256, 0, 60000), (256, 0, 1024), (128, 2, 100000), (128, 8, 100000), (128, 8, 60000),
                        (256, 16, 60000), (256, 16, 1024), (256, 8, 60000), (112, 16, 100000), (112, 7, 100000)):
        p = per if per == 0 else (6800 * 1024 // 16) // G
        named.append((f'G{G} CL{CL} smem{smem // 1024}K per{p * 16 // 1024}KB', lambda G=G, CL=CL, smem=smem, p=p: ext.lc_run(src, sink, G, CL, smem, p)))
    rows, tf = time_fns(named, reps=31, rounds=5)
    report(f'{"empty" if per == 0 else "6.8 MB stream"} kernels', rows, tf)
