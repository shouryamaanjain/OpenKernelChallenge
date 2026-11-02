#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
// DSMEM exchange throughput, push vs pull. Every CTA exchanges CHUNK bytes with each of the other CL - 1 CTAs of its
// cluster. mode 0: push by st.async (256 threads), 1: push by one bulk copy per peer, 2 / 3 / 4: PULL by
// ld.shared::cluster.v4 (256 threads with 4 / 8 loads in flight, 384 threads with 8), every pulled word added into a
// per-thread FP32 sum (as a split-K reduce would). clock64 from the cluster barrier to the CTA's last received byte
// (push: own receive mbarrier; pull: __syncthreads after every thread's loads returned).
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
DEV float4 ld_cl4(uint32_t a) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
template <int CL, int MODE>
__global__ void __launch_bounds__(384, 1) dsm_k(long long* out, float* sink, int chunk) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t sb = s2u(sm);
  const uint32_t sendr = sb, recvr = sb + 3 * 32768, bar = sb + 6 * 32768;
  uint32_t rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int tid = threadIdx.x;
  for (int i = tid; i < 3 * 32768 / 4; i += blockDim.x) ((float*)sm)[i] = (float)(i & 1023) * 0.25f;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
    if (MODE <= 1) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"((CL - 1) * chunk) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
  long long t0 = clock64();
  float acc = 0.f;
  if constexpr (MODE <= 1) {
    if (tid < 256) {
      for (int k = 1; k < CL; k++) {
        const uint32_t peer = (rank + k) % CL;
        const uint32_t slot = (rank + CL - peer) % CL - 1;
        const uint32_t dst = mapa(recvr + slot * chunk, peer), rb = mapa(bar, peer);
        if (MODE == 0) {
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
    }
    __syncthreads();
  } else {
    // pull: from peer (rank + k), read the slice it holds for me (its send region k' - 1 with k' = CL - k)
    constexpr int NT = MODE == 4 ? 384 : 256, ILP = MODE == 2 ? 4 : 8;
    if (tid < NT) {
      for (int k = 1; k < CL; k++) {
        const uint32_t peer = (rank + k) % CL;
        const uint32_t src = mapa(sendr + (uint32_t)(CL - k - 1) * 32768, peer);
        for (int o = tid * 16; o < chunk; o += NT * 16 * ILP) {
          float4 v[ILP];
#pragma unroll
          for (int j = 0; j < ILP; j++) {
            const int oo = o + j * NT * 16;
            v[j] = oo < chunk ? ld_cl4(src + oo) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
#pragma unroll
          for (int j = 0; j < ILP; j++) acc += v[j].x + v[j].y + v[j].z + v[j].w;
        }
      }
    }
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = clock64() - t0;
  if (acc == 12345.f) sink[blockIdx.x] = acc;
  asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
}
void dsm_run(torch::Tensor out, torch::Tensor sink, int64_t cl, int64_t mode, int64_t chunk, int64_t clusters) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = 6 * 32768 + 64;
#define DL(c, md) if (cl == c && mode == md) { auto kf = dsm_k<c, md>; cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((unsigned)(clusters * c)); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem; cfg.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = c; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; \
    cfg.attrs = at; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, kf, (long long*)out.data_ptr(), sink.data_ptr<float>(), (int)chunk); return; }
#define DLM(c) DL(c, 0) DL(c, 1) DL(c, 2) DL(c, 3) DL(c, 4)
  DLM(2) DLM(4)
  TORCH_CHECK(false, "cl/mode");
}
