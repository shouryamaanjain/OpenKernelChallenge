// Stream probe kernels: what a small memory-bound kernel costs on this GPU, piece by piece.
// sp_k<U, MODE>: every warp issues U 16-byte loads per lane at t = 0 (512 B per warp-load, warp-loads of consecutive
// warps adjacent), xors them, and one lane writes one word. MODE bits add the pieces our kernels have:
//   1 records first: each warp loads a 4 B record word first and the data addresses depend on it
//   2 CTA reduction: every warp writes a float to shared memory, bar.sync, warp 0 sums and writes
//   4 cluster barrier at the end (barrier.cluster arrive + wait); launched as clusters of CL
//   8 DSMEM push: after the CTA reduction, rank != 0 st.async 16 B into rank 0's buffer (mbarrier complete_tx), rank 0
//     waits for CL - 1 pushes (launched as clusters of CL)
//   16 bulk: instead of LDG, thread 0 issues U * NW bulk copies of 512 B into shared memory (one mbarrier), all wait
//   32 big shared memory: the launch asks for 160 KB of dynamic shared memory (unused) and the max-shared carveout, so
//      the SM must reconfigure L1 / shared memory after a kernel with a small carve-out
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

namespace sp {
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

template <int U, int MODE, int NW>
__global__ void __launch_bounds__(NW * 32) kern(const uint4* __restrict__ w, const uint32_t* __restrict__ rec,
                                                 uint32_t* __restrict__ out, int nwarps_total, int CL) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gw = blockIdx.x * NW + warp;
  __shared__ float red[NW];
  __shared__ __align__(16) float recv[16 * 4];
  __shared__ __align__(8) uint64_t bar;
  extern __shared__ __align__(128) unsigned char dsm[];
  uint32_t x = 0;
  if constexpr (MODE & 8) {
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&bar)));
      if (blockIdx.x % CL == 0)
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&bar)), "r"((CL - 1) * 16) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if constexpr (MODE & 16) {
    // bulk copies: thread 0 issues every chunk of this CTA at t = 0 into dynamic shared memory
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&bar)));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      const uint32_t bytes = U * NW * 512;
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&bar)), "r"(bytes) : "memory");
      const unsigned char* src = (const unsigned char*)w + (size_t)blockIdx.x * bytes;
      for (int c = 0; c < U * NW; c++)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 512, [%2];"
                     :: "r"(s2u(dsm) + c * 512), "l"(src + c * 512), "r"(s2u(&bar)) : "memory");
    }
    __syncthreads();
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(s2u(&bar)) : "memory");
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint4 v = *(const uint4*)(dsm + (u * NW + warp) * 512 + lane * 16);
      x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  } else {
    size_t off = 0;
    if constexpr (MODE & 1) {
      uint32_t r;
      asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(rec + gw));
      off = r;   // 0 at run time; the data loads must wait for it
    }
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint4* p = w + off + ((size_t)u * nwarps_total + gw) * 32 + lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p));
    }
#pragma unroll
    for (int u = 0; u < U; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (int o = 16; o; o >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, o);
  if constexpr (MODE & 2) {
    if (lane == 0) red[warp] = __int_as_float(x & 0x3FFFFFFF);
    __syncthreads();
    if (warp == 0) {
      float s = lane < NW ? red[lane] : 0.f;
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      x = __float_as_int(s);
    }
  }
  if constexpr (MODE & 8) {
    if (blockIdx.x % CL != 0) {
      if (threadIdx.x == 0) {
        uint32_t dst, rb;
        const int rank = blockIdx.x % CL;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(dst) : "r"(s2u(&recv[4 * (rank - 1)])));
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(s2u(&bar)));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(__int_as_float(x)), "f"(1.f), "f"(2.f), "f"(3.f), "r"(rb) : "memory");
      }
    } else {
      if (threadIdx.x == 0) {
        asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(s2u(&bar)) : "memory");
        for (int r = 0; r < CL - 1; r++) x ^= __float_as_int(recv[4 * r]);
      }
    }
  }
  if constexpr (MODE & 4) {
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  if (lane == 0) out[gw] = x;
}
}  // namespace sp

#ifndef SP_LIST
#define SP_LIST(X) X(4, 0, 8)
#endif

void sp_run(torch::Tensor w, torch::Tensor rec, torch::Tensor out, int64_t U, int64_t MODE, int64_t NW, int64_t ctas, int64_t CL) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int nw = (int)(ctas * NW);
#define SPX(u, mode, nwp)                                                                                        \
  if (U == u && MODE == mode && NW == nwp) {                                                                    \
    auto kf = sp::kern<u, mode, nwp>;                                                                           \
    const int dyn = (mode & 16) ? u * nwp * 512 : ((mode & 32) ? 160 * 1024 : 0);                               \
    static bool init = false;                                                                                   \
    if (!init) {                                                                                                \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn > 48 * 1024 ? dyn : 48 * 1024); \
      if (mode & 32) cudaFuncSetAttribute(kf, cudaFuncAttributePreferredSharedMemoryCarveout, 100);             \
      init = true;                                                                                              \
    }                                                                                                           \
    cudaLaunchConfig_t cfg = {};                                                                                \
    cfg.gridDim = dim3(ctas); cfg.blockDim = dim3(nwp * 32); cfg.dynamicSmemBytes = dyn; cfg.stream = st;       \
    cudaLaunchAttribute at[1];                                                                                  \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CL;                                \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                     \
    cfg.attrs = at; cfg.numAttrs = CL > 1 ? 1 : 0;                                                              \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, (const uint4*)w.data_ptr(), (const uint32_t*)rec.data_ptr(),  \
                                       (uint32_t*)out.data_ptr(), nw, (int)CL);                                 \
    TORCH_CHECK(e == cudaSuccess, "sp launch: ", cudaGetErrorString(e));                                        \
    return;                                                                                                     \
  }
  SP_LIST(SPX)
  TORCH_CHECK(false, "sp: no instantiation U=", U, " MODE=", MODE, " NW=", NW);
}

// Ring probes: continuous streaming of a CTA's contiguous region (as our GEMV kernels do), nothing else.
// rp_tma<S, R>: one producer thread streams NCH chunks of S bytes through an R-slot shared-memory ring (bulk copies,
// full / empty mbarriers); NC consumer warps wait for each chunk, read one word per lane and release it.
// rp_ldg<D, NW>: every warp streams its share of the CTA's region (its own contiguous span) with D 16-byte loads per lane
// in flight (a register ring, fully unrolled), xoring the data.
