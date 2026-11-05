// probe49 xr: does x traffic (every CTA reading the activations of its K range from L2) slow the weight stream?
// xr<S, XS, R, NC, MC, RD, WR>: one producer thread streams the CTA's W span in chunks of S bytes through an R-slot
// shared-memory ring (bulk copies, as rp::tma); with every W chunk it also copies an x chunk of XS bytes from a buffer
// shared by all CTAs (x of the chunk's k range) into an x ring on the same full barrier. MC = 2: CTA pairs (cluster 2)
// get the x chunk by one multicast copy, issued by the ranks in turn (the empty barriers count both CTAs' consumers).
// Consumers: wait for the chunk, read W (WR: the whole chunk, 16 B per lane per step, as a decoding kernel would) and
// RD 16-byte loads per lane from the x chunk (the B-fragment reads of a kernel whose warps cover 2 strips), release.
// rot: x chunk order rotated per CTA (pair), so CTAs do not all read the same x lines at once.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

namespace xr {
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
template <int S, int XS, int R, int NC, int MC, int RD, int WR>
__global__ void __launch_bounds__(NC * 32 + 32) kern(const unsigned char* __restrict__ w, const unsigned char* __restrict__ xg,
                                                      uint32_t* __restrict__ out, int nch, int xtot, int rot) {
  extern __shared__ __align__(1024) unsigned char ring[];
  __shared__ __align__(8) uint64_t full[R], empty[R];
  unsigned char* xring = ring + R * S;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr int CL = MC == 3 ? 2 : MC;
  uint32_t rank = 0;
  if constexpr (MC > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (threadIdx.x == NC * 32) {
    for (int i = 0; i < R; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&full[i])));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s2u(&empty[i])), "r"(NC * CL));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (MC > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  else __syncthreads();
  const int grp = blockIdx.x / CL;
  const int nx = xtot / (XS > 0 ? XS : 1);   // x chunks in the x buffer
  if (warp == NC) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int j = 0; j < nch; j++) {
        const int s = j % R;
        if (j >= R) mbar_wait(s2u(&empty[s]), ((j / R) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&full[s])), "r"(S + XS) : "memory");
        const unsigned char* src = w + ((size_t)blockIdx.x * nch + j) * S;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(s2u(ring) + s * S), "l"(src), "r"(S), "r"(s2u(&full[s])), "l"(pol) : "memory");
        if constexpr (XS > 0) {
          const int xc = (j + (rot ? (grp * 7) % nx : 0)) % nx;
          const unsigned char* xs = xg + (size_t)xc * XS;
          if constexpr (MC == 1 || MC == 3) {
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(s2u(xring) + s * XS), "l"(xs), "r"(XS), "r"(s2u(&full[s])) : "memory");
          } else {
            if ((uint32_t)(j % MC) == rank) {
              const uint16_t mask = (1u << MC) - 1;
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                           :: "r"(s2u(xring) + s * XS), "l"(xs), "r"(XS), "r"(s2u(&full[s])), "h"(mask) : "memory");
            }
          }
        }
      }
    }
  } else {
    uint32_t acc = 0;
    for (int j = 0; j < nch; j++) {
      const int s = j % R;
      mbar_wait(s2u(&full[s]), (j / R) & 1);
      if constexpr (WR) {
#pragma unroll
        for (int q = 0; q < S / (NC * 512); q++) {
          const uint4 v = *(const uint4*)(ring + s * S + ((q * NC + warp) * 32 + lane) * 16);
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      } else {
        acc ^= *(const uint32_t*)(ring + s * S + (warp * 32 + lane) * 4 % S);
      }
      if constexpr (XS > 0 && RD > 0) {
#pragma unroll
        for (int q = 0; q < RD; q++) {
          const uint4 v = *(const uint4*)(xring + s * XS + (((q * NC + warp) * 32 + lane) * 16) % XS);
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
      __syncwarp();
      if (lane == 0) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(s2u(&empty[s])) : "memory");
        if constexpr (MC > 1) {
          for (int p = 1; p < CL; p++) {
            uint32_t rem;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(s2u(&empty[s])), "r"((rank + p) % CL));
            asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rem) : "memory");
          }
        }
      }
    }
    for (int o = 16; o; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[blockIdx.x * NC + warp] = acc;
  }
  if constexpr (MC > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
}  // namespace xr

#ifndef XR_LIST
#define XR_LIST(X) X(24576, 8192, 4, 16, 1, 0, 0)
#endif
// xr_run: (S, XS, R, NC, MC, RD, WR) must be instantiated in XR_LIST; nch chunks per CTA; xtot bytes of x
void xr_run(torch::Tensor w, torch::Tensor xg, torch::Tensor out, int64_t S, int64_t XS, int64_t R, int64_t NC, int64_t MC,
            int64_t RD, int64_t WR, int64_t ctas, int64_t nch, int64_t xtot, int64_t rot) {
  auto st = at::cuda::getCurrentCUDAStream();
#define XRX(s, xs, r, nc, mc, rd, wr)                                                                               \
  if (S == s && XS == xs && R == r && NC == nc && MC == mc && RD == rd && WR == wr) {                              \
    auto kf = xr::kern<s, xs, r, nc, mc, rd, wr>;                                                                  \
    const int smem = r * (s + xs);                                                                                 \
    static bool init = false;                                                                                      \
    if (!init) {                                                                                                   \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                 \
      if (mc > 1) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                     \
      init = true;                                                                                                 \
    }                                                                                                              \
    cudaLaunchConfig_t cfg = {};                                                                                   \
    cudaLaunchAttribute at[1];                                                                                     \
    cfg.gridDim = dim3(ctas); cfg.blockDim = dim3(nc * 32 + 32); cfg.dynamicSmemBytes = smem; cfg.stream = st;     \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = mc == 3 ? 2 : mc; at[0].val.clusterDim.y = 1;       \
    at[0].val.clusterDim.z = 1; cfg.attrs = at; cfg.numAttrs = 1;                                                  \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, (const unsigned char*)w.data_ptr(), (const unsigned char*)xg.data_ptr(), \
                                       (uint32_t*)out.data_ptr(), (int)nch, (int)xtot, (int)rot);                   \
    TORCH_CHECK(e == cudaSuccess, "xr launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                        \
  }
  XR_LIST(XRX)
  TORCH_CHECK(false, "xr: no instantiation");
}
