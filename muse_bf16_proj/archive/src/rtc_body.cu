// Router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]) on wgmma
// with A and B swapped: A = a 64-expert tile of W (hi and lo, shared memory), B = an NT-token tile of x. A cluster of
// CS = 16 CTAs covers all of K (8 k-blocks each); the 16 partial tiles meet at distributed owners inside the cluster
// (rank r owns NT / 16 token columns of the tile: every CTA pushes those columns' partial sums into the owner's receive
// buffer with st.async on the owner's mbarrier), so each output is written once, with a fixed summation order, no
// atomics and no zeroing pass. Grid: m tiles x 4 expert tiles x CS. CTA: one consumer warpgroup + one producer warp.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtc {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B (8 rows of 128 B)
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

// @@WGSS@@

template <int NT, int STG, int CS = 16>
struct Geo {
  static constexpr int KBC = 128 / CS;                 // k-blocks per CTA
  static constexpr int WT = 64 * 128;                  // one W tile (hi or lo): 64 experts x 64 k, 128B swizzle
  static constexpr int XT = NT * 128;                  // x tile: NT tokens x 64 k
  static constexpr int STAGE = 2 * WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int TPR = NT / CS;                  // token columns a rank owns
  static constexpr int RECV = CS * 64 * TPR * 4;       // [source rank][64 experts][TPR tokens] fp32
  static constexpr int SMEM = 1024 + RING + RECV + (2 * STG + 1) * 8 + 64;
  static_assert(NT % 32 == 0 && TPR % 2 == 0, "NT");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int NT, int STG, int CS = 16>
__global__ void __launch_bounds__(160, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap hmap, const __grid_constant__ CUtensorMap lmap,
     float* __restrict__ out, int m) {
  using GG = Geo<NT, STG, CS>;
  constexpr int KBC = GG::KBC, TPR = GG::TPR;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem), recv = sb + GG::RING;
  uint64_t* full = (uint64_t*)(smem + GG::RING + GG::RECV);
  uint64_t* empty = full + STG;
  uint64_t* rbar = empty + STG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ks = blockIdx.x % CS, tile = blockIdx.x / CS;   // ks == %cluster_ctarank (cluster = CS consecutive CTAs)
  const int et = tile % 4, tt = tile / 4, e0 = et * 64, t0 = tt * NT, kb0 = ks * KBC;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(dst, &hmap, (kb0 + s) * 64, e0, bar);
    tma_2d(dst + GG::WT, &lmap, (kb0 + s) * 64, e0, bar);
    tma_2d(dst + 2 * GG::WT, &xmap, (kb0 + s) * 64, t0, bar);
  };
  if (tid == 128) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&hmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&lmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), 1); }
    mbar_init(s2u(rbar), 1);
    mbar_expect_tx(s2u(rbar), (CS - 1) * 64 * TPR * 4);   // the other ranks' pushes into my token columns
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KBC; s++) issue(s);
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // every rank's receive barrier is set up
  if (warp == 4) {
    if (lane == 0)
      for (int s = STG; s < KBC; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    return;
  }
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < KBC; s++) {
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    const uint32_t ha = sb + slot * GG::STAGE, la = ha + GG::WT, xa = ha + 2 * GG::WT;
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; k++) {
      wgmma_ss<NT>(acc, make_desc(ha + k * 32), make_desc(xa + k * 32), (s | k) != 0);
      wgmma_ss<NT>(acc, make_desc(la + k * 32), make_desc(xa + k * 32), 1);
    }
    wg_commit();
    wg_wait<1>();
    if (s > 0 && s - 1 + STG < KBC && tid == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));   // slot s - 1 retired
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  // acc[4 j + c]: expert 16 w + l / 4 + 8 (c >> 1), token 8 j + 2 (l % 4) + (c & 1); a token pair lies in one owner's columns
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  const int er = 16 * warp + (lane >> 2);
#pragma unroll
  for (int j = 0; j < NT / 8; j++) {
    const int t = 8 * j + 2 * (lane & 3), own = t / TPR, tl = t % TPR;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int e = er + 8 * h;
      const uint32_t off = (uint32_t)(((ks * 64 + e) * TPR + tl) * 4);
      const float v0 = acc[4 * j + 2 * h], v1 = acc[4 * j + 2 * h + 1];
      if (own == ks) {
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(recv + off), "f"(v0), "f"(v1) : "memory");
      } else {
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(recv + off), "r"(own));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(own));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(dst), "f"(v0), "f"(v1), "r"(bar) : "memory");
      }
    }
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");      // this CTA's own columns are in place
  mbar_wait_cl(s2u(rbar), 0);                          // and every other rank's
  const float* rv = (const float*)(smem + GG::RING);
  for (int q = tid; q < 64 * TPR; q += 128) {
    const int e = q % 64, tl = q / 64, tok = t0 + ks * TPR + tl;
    float sum = 0.f;
#pragma unroll
    for (int r = 0; r < CS; r++) sum += rv[(r * 64 + e) * TPR + tl];
    if (tok < m) out[(size_t)tok * 256 + e0 + e] = sum;
  }
}
}  // namespace rtc

static PFN_cuTensorMapEncodeTiled_v12000 rtc_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtc_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtc_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// hi, lo: BF16 [256, 8192]; x: BF16 [m, 8192]; out: FP32 [m, 256]
void rtc_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t STG, int64_t CS) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 8192 && hi.size(0) == 256, "rtc: router shape");
  const int G0 = ((m + (int)NT - 1) / (int)NT) * 4;   // output tiles; times the cluster size below
  CUtensorMap xmap = rtc_map(x.data_ptr(), m, K, (int)NT);
  CUtensorMap hmap = rtc_map(hi.data_ptr(), 256, K, 64);
  CUtensorMap lmap = rtc_map(lo.data_ptr(), 256, K, 64);
  auto st = at::cuda::getCurrentCUDAStream();
#define RTCL(nt, stg, cs)                                                                                          \
  if (NT == nt && STG == stg && CS == cs) {                                                                         \
    using GG = rtc::Geo<nt, stg, cs>;                                                                               \
    auto kf = rtc::kern<nt, stg, cs>;                                                                               \
    const int G = G0 * cs;                                                                                          \
    static bool init = false;                                                                                       \
    if (!init) {                                                                                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                              \
      cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                                  \
      init = true;                                                                                                  \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(160); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;       \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, hmap, lmap, out.data_ptr<float>(), m);                        \
    TORCH_CHECK(e == cudaSuccess, "rtc launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  RTCL(64, 8, 16) RTCL(128, 5, 16) RTCL(64, 8, 8) RTCL(64, 6, 8) RTCL(128, 5, 8) RTCL(128, 4, 8)
  TORCH_CHECK(false, "rtc: no instantiation NT=", NT, " STG=", STG, " CS=", CS);
}

// clusters of this configuration that can be resident at once
int64_t rtc_maxclusters(int64_t NT, int64_t STG, int64_t CS) {
#define RTCM(nt, stg, cs)                                                                                          \
  if (NT == nt && STG == stg && CS == cs) {                                                                         \
    using GG = rtc::Geo<nt, stg, cs>;                                                                               \
    auto kf = rtc::kern<nt, stg, cs>;                                                                               \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                \
    cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                                    \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3(8 * cs); lc.blockDim = dim3(160); lc.dynamicSmemBytes = GG::SMEM;                            \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    int n = 0;                                                                                                      \
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)kf, &lc);                                             \
    return e == cudaSuccess ? n : -(int)e;                                                                          \
  }
  RTCM(64, 8, 16) RTCM(128, 5, 16) RTCM(64, 8, 8) RTCM(64, 6, 8) RTCM(128, 5, 8) RTCM(128, 4, 8)
  return 0;
}
