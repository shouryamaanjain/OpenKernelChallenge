#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
DEV void st_async4(uint32_t dst, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "r"(a), "r"(b), "r"(c), "r"(d), "r"(bar) : "memory");
}
DEV void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
// every CTA sends CHUNK bytes to each of the other CL - 1 CTAs of its cluster (mode 0: st.async by 256 threads,
// mode 1: one bulk copy per peer from a local smem region); times (clock64, thread 0) from the cluster barrier to the
// completion of its own receive barrier
template <int CL>
__global__ void __launch_bounds__(384, 1) dsm_k(long long* out, int mode, int chunk) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t sb = s2u(sm);
  const uint32_t sendr = sb, recvr = sb + 3 * 32768, bar = sb + 6 * 32768;
  uint32_t rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int tid = threadIdx.x;
  for (int i = tid; i < 3 * 32768 / 4; i += blockDim.x) ((uint32_t*)sm)[i] = i * 2654435761u;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"((CL - 1) * chunk) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
  long long t0 = clock64();
  if (tid < 256) {
    for (int k = 1; k < CL; k++) {
      const uint32_t peer = (rank + k) % CL;
      const uint32_t slot = (rank + CL - peer) % CL - 1;   // my slot index at the peer: 0 .. CL - 2
      const uint32_t dst = mapa(recvr + slot * chunk, peer), rb = mapa(bar, peer);
      if (mode == 0) {
        for (int o = tid * 16; o < chunk; o += 256 * 16) {
          const uint4 v = *(const uint4*)(sm + (k - 1) * 32768 + o);
          st_async4(dst + o, v.x, v.y, v.z, v.w, rb);
        }
      } else if (tid == 0) {
        bulk_s2c(dst, sendr + (k - 1) * 32768, (uint32_t)chunk, rb);
      }
    }
  }
  if (tid == 0) {
    asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@!p bra W;\n}\n" :: "r"(bar) : "memory");
    out[blockIdx.x] = clock64() - t0;
  }
  asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
}
void dsm_run(torch::Tensor out, int64_t cl, int64_t mode, int64_t chunk, int64_t clusters) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = 6 * 32768 + 64;
#define DL(c) if (cl == c) { auto kf = dsm_k<c>; cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((unsigned)(clusters * c)); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem; cfg.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = c; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; \
    cfg.attrs = at; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, kf, (long long*)out.data_ptr(), (int)mode, (int)chunk); return; }
  DL(2) DL(3) DL(4)
  TORCH_CHECK(false, "cl");
}
