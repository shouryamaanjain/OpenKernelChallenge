# agent_router4: max co-resident clusters (cudaOccupancyMaxActiveClusters) per cluster size at 1 CTA / SM (big smem)
import sys
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_router4')
from common4 import *
SRC = r'''
#include <cuda_runtime.h>
namespace mcl { __global__ void k(int* p) { if (p) p[0] = 1; } }
int64_t maxcl(int64_t cs, int64_t smem, int64_t threads) {
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(mcl::k, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
               cudaFuncSetAttribute(mcl::k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3((unsigned)(cs * 64)); c.blockDim = dim3((unsigned)threads); c.dynamicSmemBytes = (int)smem;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  c.attrs = at; c.numAttrs = 1;
  int n = -1;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)mcl::k, &c);
  return e == cudaSuccess ? n : -(int)e;
}
'''
ext = build('ar4_maxcl', SRC, 'int64_t maxcl(int64_t cs, int64_t smem, int64_t threads);', ['maxcl'])
for smem, tag in ((150 * 1024, '1 CTA/SM'), (100 * 1024, '2 CTAs/SM'), (60 * 1024, '3 CTAs/SM')):
    print(tag, ' '.join(f'cs{cs}:{ext.maxcl(cs, smem, 256)}' for cs in (1, 2, 4, 6, 7, 8, 12, 13, 14, 15, 16)), flush=True)
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count)
