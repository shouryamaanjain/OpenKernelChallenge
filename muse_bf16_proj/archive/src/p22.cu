// probe 22: (A) DRAM / L2 streaming with fewer CTAs, (B) cluster co-residency, (C) TMA multicast vs separate loads
namespace p22 {
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// streaming: CTA c streams `per` units of 1536 B starting at unit c * stride_units (stride 0: every CTA reads the
// same region -> L2-resident after the first touch), R = 6 units in flight per warp
__global__ void __launch_bounds__(512, 1) stream(const uint8_t* __restrict__ w, int per, int stride_units, float* sink) {
  extern __shared__ __align__(128) unsigned char smem[];
  constexpr int R = 6;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint8_t* base = w + (size_t)blockIdx.x * stride_units * 1536;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * R * 1536;
  auto issue = [&](int n) {
    const uint8_t* p = base + (size_t)(warp + 16 * n) * 1536 + lane * 16;
    const uint32_t sb = ring + (n % R) * 1536;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
  };
  const int mine = (per - warp + 15) / 16;
  for (int n = 0; n < R; n++) { if (n < mine) issue(n); cp_commit(); }
  float acc = 0.f;
  for (int n = 0; n < mine; n++) {
    cp_wait<R - 1>(); __syncwarp();
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(ring + (n % R) * 1536 + lane * 4));
    acc += __int_as_float(v & 0x3f800001u);
    __syncwarp();
    if (n + R < mine) issue(n + R);
    cp_commit();
  }
  cp_wait<0>();
  if (acc == 12345.f) sink[0] = acc;
}

// co-residency: every CTA records its start time and its cluster's start; heavy smem forces 1 CTA / SM
__global__ void __launch_bounds__(128, 1) coresident(long long* tl, int spin_ns) {
  long long t0 = gt();
  while (gt() - t0 < spin_ns) { }
  if (threadIdx.x == 0) tl[blockIdx.x] = t0;
}

// multicast test: clusters of CL CTAs each need the same T-byte tiles (2D, 64 x rows bf16, 128B swizzle) from an
// L2-resident x; mode 0: every CTA loads every tile itself; mode 1: rank r loads 1 / CL of the tile rows... simplified:
// rank 0 loads each tile with .multicast::cluster to all CL CTAs.
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase) { asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory"); }
template <int CL>
__global__ void __launch_bounds__(128, 1) mcast(const __grid_constant__ CUtensorMap xmap, int ntiles, int rows, int mode, float* sink) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  constexpr int STG = 4;
  const int tile_bytes = rows * 128;
  uint64_t* full = (uint64_t*)(smem + STG * 32768);
  uint32_t rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int grp = blockIdx.x / CL;
  if (threadIdx.x == 0) {
    for (int i = 0; i < STG; i++) mbar_init((uint32_t)__cvta_generic_to_shared(&full[i]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  float acc = 0.f;
  for (int t = 0; t < ntiles; t++) {
    const int slot = t % STG;
    const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    if (threadIdx.x == 0) {
      mbar_expect_tx(bar, tile_bytes);
      const int c0 = ((grp * 7 + t) % 128) * 64;   // k coordinate: x has 8192 k, 128 tiles along k
      if (mode == 0) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sb + slot * 32768), "l"((uint64_t)&xmap), "r"(c0), "r"(0), "r"(bar) : "memory");
      } else if (rank == 0) {
        const uint16_t mask = (uint16_t)((1u << CL) - 1);
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                     :: "r"(sb + slot * 32768), "l"((uint64_t)&xmap), "r"(c0), "r"(0), "r"(bar), "h"(mask) : "memory");
      }
    }
    mbar_wait(bar, (t / STG) & 1);
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(sb + slot * 32768 + threadIdx.x * 4));
    acc += __int_as_float(v & 0x3f800001u);
    // every CTA of the cluster must be done with this slot before rank 0 refills it (multicast mode)
    if (mode == 1 && (t + 1) % STG == 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
    else __syncthreads();
  }
  if (acc == 12345.f) sink[0] = acc;
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
}
}  // namespace p22

static PFN_cuTensorMapEncodeTiled_v12000 p22_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
  }
  return fn;
}

void p22_stream(torch::Tensor w, torch::Tensor sink, int64_t G, int64_t per, int64_t stride_units) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(p22::stream, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000); init = true; }
  p22::stream<<<G, 512, 200000, st>>>((const uint8_t*)w.data_ptr(), (int)per, (int)stride_units, (float*)sink.data_ptr());
}

void p22_coresident(torch::Tensor tl, int64_t G, int64_t CL, int64_t spin_ns) {
  auto st = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(p22::coresident, cudaFuncAttributeMaxDynamicSharedMemorySize, 200000);
  cudaFuncSetAttribute(p22::coresident, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(128); lc.dynamicSmemBytes = 200000; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, p22::coresident, (long long*)tl.data_ptr(), (int)spin_ns);
}

void p22_mcast(torch::Tensor x, torch::Tensor sink, int64_t G, int64_t CL, int64_t ntiles, int64_t rows, int64_t mode) {
  auto st = at::cuda::getCurrentCUDAStream();
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)x.size(1) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)rows};
  cuuint32_t estr[2] = {1, 1};
  p22_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  const int smem = 4 * 32768 + 1024 + 64;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(128); lc.dynamicSmemBytes = smem; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (CL == 2) { cudaFuncSetAttribute(p22::mcast<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cudaLaunchKernelEx(&lc, p22::mcast<2>, map, (int)ntiles, (int)rows, (int)mode, (float*)sink.data_ptr()); }
  if (CL == 4) { cudaFuncSetAttribute(p22::mcast<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); cudaLaunchKernelEx(&lc, p22::mcast<4>, map, (int)ntiles, (int)rows, (int)mode, (float*)sink.data_ptr()); }
}
