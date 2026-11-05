// ---- occ (scratch/occ): cluster co-residency of a 1-CTA/SM footprint (dummy kernel), logged in prepare ----
__global__ void __launch_bounds__(384, 1) occ_dummy_k(int* p) { extern __shared__ int occ_sm[]; if (p) p[threadIdx.x] = occ_sm[threadIdx.x]; }
std::vector<int64_t> occ_info(int64_t threads, int64_t smem) {
  std::vector<int64_t> r;
  cudaFuncSetAttribute(occ_dummy_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(occ_dummy_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  for (int cs = 1; cs <= 16; cs++) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cs * 64); cfg.blockDim = dim3((unsigned)threads); cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    int n = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)occ_dummy_k, &cfg);
    r.push_back(e == cudaSuccess ? n : -(int)e);
    cudaGetLastError();
  }
  return r;
}
