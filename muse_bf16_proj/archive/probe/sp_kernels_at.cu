// Stream probe kernels: what a small memory-bound kernel costs on this GPU, piece by piece.
// sp_k<U, MODE>: every warp issues U 16-byte loads per lane at t = 0 (512 B per warp-load, warp-loads of consecutive
// warps adjacent), xors them, and one lane writes one word. MODE bits add the pieces our kernels have:
//   1 records first: each warp loads a 4 B record word first and the data addresses depend on it
//   2 CTA reduction: every warp writes a float to shared memory, bar.sync, warp 0 sums and writes
//   4 cluster barrier at the end (barrier.cluster arrive + wait); launched as clusters of CL
//   8 DSMEM push: after the CTA reduction, rank != 0 st.async 16 B into rank 0's buffer (mbarrier complete_tx), rank 0
//     waits for CL - 1 pushes (launched as clusters of CL)
//   16 bulk: instead of LDG, thread 0 issues U * NW bulk copies of 512 B into shared memory (one mbarrier), all wait
//   64 / 128 counted atomics (no cluster launch): after the CTA reduction, threads 0 .. 15 (64) or 0 .. 127 (128) add
//     (1 << 56) + value into a u64 scratch word of the CTA's group of CL CTAs (scratch at rec + 32768); the contributor
//     that gets count CL - 1 back writes the word's sum and re-zeroes it (BQ's counted fixed-point combine)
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
  if constexpr (MODE & (64 | 128)) {
    constexpr int NA = (MODE & 128) ? 128 : 16;
    unsigned long long* scr = (unsigned long long*)(rec + 32768) + (blockIdx.x / CL) * 128;
    __shared__ int xs;
    if (threadIdx.x == 0) xs = (int)x;
    __syncthreads();
    if ((int)threadIdx.x < NA) {
      const unsigned long long add = (1ull << 56) + (unsigned long long)((xs + threadIdx.x) & 0xFFFF);
      unsigned long long old;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(scr + threadIdx.x), "l"(add));
      if ((int)(old >> 56) == CL - 1) {
        out[blockIdx.x * NW + 1 + (threadIdx.x & 7)] = (uint32_t)((old + add) & 0xFFFFFFFFull);
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(scr + threadIdx.x), "l"(0ull) : "memory");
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
    cfg.attrs = at; cfg.numAttrs = (CL > 1 && !(mode & (64 | 128))) ? 1 : 0;                                                              \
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
namespace rp {
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
template <int S, int R, int NC>
__global__ void __launch_bounds__(NC * 32 + 32) tma(const unsigned char* __restrict__ w, uint32_t* __restrict__ out, int nch, int so) {
  extern __shared__ __align__(128) unsigned char ring[];
  __shared__ __align__(8) uint64_t full[R], empty[R];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == NC * 32) {
    for (int i = 0; i < R; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s2u(&full[i])));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s2u(&empty[i])), "r"(NC));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == NC) {
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int j = 0; j < nch; j++) {
        const int s = j % R;
        if (j >= R) mbar_wait(s2u(&empty[s]), ((j / R) - 1) & 1);
        // so: chunk j of every CTA adjacent in memory (stream order); else each CTA streams its own contiguous span
        const unsigned char* src = so ? w + ((size_t)j * gridDim.x + blockIdx.x) * S : w + ((size_t)blockIdx.x * nch + j) * S;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(s2u(&full[s])), "r"(S) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(s2u(ring) + s * S), "l"(src), "r"(S), "r"(s2u(&full[s])), "l"(pol) : "memory");
      }
    }
    return;
  }
  uint32_t x = 0;
  for (int j = 0; j < nch; j++) {
    const int s = j % R;
    mbar_wait(s2u(&full[s]), (j / R) & 1);
    x ^= *(const uint32_t*)(ring + s * S + (warp * 32 + lane) * 4 % S);
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(s2u(&empty[s])) : "memory");
  }
  for (int o = 16; o; o >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, o);
  if (lane == 0) out[blockIdx.x * NC + warp] = x;
}
template <int D, int NW>
__global__ void __launch_bounds__(NW * 32) ldg(const uint4* __restrict__ w, uint32_t* __restrict__ out, int nper) {
  // warp span: nper warp-loads of 512 B, contiguous
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint4* p = w + ((size_t)(blockIdx.x * NW + warp) * nper) * 32 + lane;
  uint4 v[D];
#pragma unroll
  for (int u = 0; u < D; u++)
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p + u * 32));
  uint32_t x = 0;
  for (int j0 = 0; j0 < nper; j0 += D) {
#pragma unroll
    for (int u = 0; u < D; u++) {
      x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
      const int jn = j0 + u + D;
      if (jn < nper)
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p + (size_t)jn * 32));
    }
  }
  for (int o = 16; o; o >>= 1) x ^= __shfl_xor_sync(0xffffffffu, x, o);
  if (lane == 0) out[blockIdx.x * NW + warp] = x;
}
}  // namespace rp

#ifndef RP_TMA_LIST
#define RP_TMA_LIST(X) X(6144, 16, 4)
#endif
#ifndef RP_LDG_LIST
#define RP_LDG_LIST(X) X(8, 8)
#endif
// kind 0: tma (A = S bytes per chunk, B = R slots, C = NC consumer warps, nper = chunks per CTA, so);
// kind 1: ldg (A = D, B = NW, nper = warp-loads per warp)
void rp_run(torch::Tensor w, torch::Tensor out, int64_t kind, int64_t A, int64_t B, int64_t C, int64_t ctas, int64_t nper, int64_t so) {
  auto st = at::cuda::getCurrentCUDAStream();
#define RPT(s, r, nc)                                                                                          \
  if (kind == 0 && A == s && B == r && C == nc) {                                                             \
    auto kf = rp::tma<s, r, nc>;                                                                              \
    static bool init = false;                                                                                 \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, s * r); init = true; } \
    kf<<<ctas, nc * 32 + 32, s * r, st>>>((const unsigned char*)w.data_ptr(), (uint32_t*)out.data_ptr(), (int)nper, (int)so); \
    return;                                                                                                   \
  }
#define RPL(d, nw)                                                                                             \
  if (kind == 1 && A == d && B == nw) {                                                                       \
    rp::ldg<d, nw><<<ctas, nw * 32, 0, st>>>((const uint4*)w.data_ptr(), (uint32_t*)out.data_ptr(), (int)nper); \
    return;                                                                                                   \
  }
  RP_TMA_LIST(RPT)
  RP_LDG_LIST(RPL)
  TORCH_CHECK(false, "rp: no instantiation");
}
