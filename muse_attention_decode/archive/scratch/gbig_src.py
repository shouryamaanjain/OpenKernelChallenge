# Pure random-row gather bandwidth (K and V rows by a page table), cold L2: the ceiling for full-attention decode.
GBIG_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ void cpa16(unsigned dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cpa4(unsigned dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory"); }
template <int D>   // tiles of 64 rows in flight
__global__ void __launch_bounds__(128) gbig(const int* pt, const unsigned char* kc, const unsigned char* vc, int max_pages, int chunk, int rowb, float* sink) {
  extern __shared__ __align__(16) unsigned char sm[];
  constexpr int ST = D + 1;
  unsigned char* tiles = sm;                       // [ST][64][256]
  int* idx = reinterpret_cast<int*>(sm + ST * 64 * 256);   // [2*ST][64]
  const int tid = threadIdx.x, b = blockIdx.y, q = blockIdx.x;
  const int* ptab = pt + (size_t)b * max_pages;
  const int p0 = q * chunk;
  const int ntiles = (min(chunk, max_pages - p0) + 63) / 64;
  const unsigned su = (unsigned)__cvta_generic_to_shared(sm);
  const unsigned iu = (unsigned)__cvta_generic_to_shared(idx);
  auto issue_idx = [&](int tl) { if (tl < ntiles && tid < 64) { int pos = p0 + tl * 64 + tid; cpa4(iu + ((tl % (2 * ST)) * 64 + tid) * 4, ptab + min(pos, max_pages - 1)); } };
  const int fc = tid & 7, rr = tid >> 3;
  auto issue_g = [&](int tl) {
    if (tl >= ntiles) return;
    const int* ir = idx + (tl % (2 * ST)) * 64;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const int r = rr + 16 * k;
      int pg = ir[r]; pg = pg < 0 ? 0 : pg;
      const size_t off = (size_t)pg * rowb + fc * 16;
      const unsigned d = su + ((tl % ST) * 64 + r) * 256 + fc * 16;
      cpa16(d, kc + off); cpa16(d + 128, vc + off);
    }
  };
  for (int tl = 0; tl < 2 * D; tl++) issue_idx(tl);
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  for (int tl = 0; tl < D; tl++) { issue_g(tl); asm volatile("cp.async.commit_group;" ::: "memory"); }
  float acc = 0.f;
  for (int it = 0; it < ntiles; it++) {
    asm volatile("cp.async.wait_group %0;" :: "n"(D - 1) : "memory");
    __syncthreads();
    issue_g(it + D);
    issue_idx(it + 2 * D);
    asm volatile("cp.async.commit_group;" ::: "memory");
    acc += reinterpret_cast<const float*>(tiles + (it % ST) * 64 * 256)[tid];
  }
  if (acc == 1.2345f) sink[0] = acc;
}
__global__ void empty_k(float* x) { if (threadIdx.x == 1023) x[0] = 1.f; }
__global__ void ld1_k(const int* a, float* x) { if (threadIdx.x == 0 && blockIdx.x == 0) { int v = a[0]; if (v == 12345) x[0] = 1.f; } }
// launch-overhead probes: an empty kernel with grid g, block t, cluster size c (c = 0: no cluster attribute); mode 1: one dependent load
void run_empty(torch::Tensor x, torch::Tensor a, int64_t g, int64_t t, int64_t c, int64_t mode) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(g, 1, 1); cfg.blockDim = dim3(t, 1, 1); cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = c > 0 ? c : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = c > 0 ? 1 : 0;
  if (mode == 0) { cudaFuncSetAttribute(empty_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaLaunchKernelEx(&cfg, empty_k, x.data_ptr<float>()); }
  else { cudaFuncSetAttribute(ld1_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaLaunchKernelEx(&cfg, ld1_k, (const int*)a.data_ptr<int>(), x.data_ptr<float>()); }
}
void run(torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, int64_t chunk, int64_t ctas_per_req, int64_t depth, int64_t occ, torch::Tensor sink) {
  const int B = pt.size(0), max_pages = pt.size(1);
  const int rowb = kc.numel() / (kc.size(0));
  dim3 grid(ctas_per_req, B);
  #define L(D) { size_t smem = (D + 1) * 64 * 256 + 2 * (D + 1) * 64 * 4; if (occ == 1 && smem < 120000) smem = 120000; \
    cudaFuncSetAttribute(gbig<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); \
    gbig<D><<<grid, 128, smem, at::cuda::getCurrentCUDAStream()>>>(pt.data_ptr<int>(), kc.data_ptr<unsigned char>(), vc.data_ptr<unsigned char>(), max_pages, chunk, rowb, sink.data_ptr<float>()); }
  if (depth == 2) L(2) else if (depth == 3) L(3) else if (depth == 4) L(4) else if (depth == 6) L(6) else L(8)
}
"""
