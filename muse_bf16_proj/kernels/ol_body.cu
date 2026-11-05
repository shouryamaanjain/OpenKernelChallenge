// Uncompressed swap-AB GEMM for small m on a short K (the o projection: N = 8192, K = 1024): out [m, N] = x W^T with
// A = a 64-row tile of W and B = an NT-token tile of x, both from shared memory (wgmma m64nNTk16). Every CTA owns 64
// weight rows over the whole K; all KB stages are issued at t = 0 (one TMA pair per k-block, own mbarrier each), so
// the loads queue at once and the wgmma chain follows them. Epilogue: fp32 -> bf16 tile [NT][64] in shared memory,
// one TMA store (tokens >= m clipped by the tensor map). CTA = one consumer warpgroup + one producer warp.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace ol {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_2d_ef(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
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

template <int NT, int KB>
struct Geo {
  static constexpr int WT = 64 * 128;                  // W tile: 64 rows x 64 k, 128B swizzle
  static constexpr int XT = NT * 128;                  // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int OUT = NT * 64 * 2;              // bf16 output tile [NT][64]
  static constexpr int SMEM = 1024 + KB * STAGE + OUT + KB * 8 + 16;
  static_assert(NT % 16 == 0 && NT <= 64, "NT");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int NT, int KB>
__global__ void __launch_bounds__(160, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<NT, KB>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem), otile = sb + KB * GG::STAGE;
  uint64_t* full = (uint64_t*)(smem + KB * GG::STAGE + GG::OUT);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.x * 64;
  if (tid == 128) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int s = 0; s < KB; s++) mbar_init(s2u(&full[s]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int s = 0; s < KB; s++) {   // every k-block at t = 0
      const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE;
      mbar_expect_tx(bar, GG::STAGE);
      tma_2d_ef(dst, &wmap, s * 64, r0, bar, pol);
      tma_2d(dst + GG::WT, &xmap, s * 64, 0, bar);
    }
  }
  __syncthreads();
  if (warp == 4) return;
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < KB; s++) {
    mbar_wait(s2u(&full[s]), 0);
    const uint32_t wa = sb + s * GG::STAGE, xa = wa + GG::WT;
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma_ss<NT>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), (s | k) != 0);
    wg_commit();
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  // acc[4 j + c]: row 16 w + l / 4 + 8 (c >> 1) of the tile, token 8 j + 2 (l % 4) + (c & 1)
  __nv_bfloat16* ot = (__nv_bfloat16*)(smem + KB * GG::STAGE);
  const int rr = 16 * warp + (lane >> 2);
#pragma unroll
  for (int j = 0; j < NT / 8; j++) {
    const int t = 8 * j + 2 * (lane & 3);
    ot[t * 64 + rr] = __float2bfloat16_rn(acc[4 * j]);
    ot[(t + 1) * 64 + rr] = __float2bfloat16_rn(acc[4 * j + 1]);
    ot[t * 64 + rr + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
    ot[(t + 1) * 64 + rr + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (tid == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"((uint64_t)&omap), "r"(r0), "r"(0), "r"(otile) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}
}  // namespace ol

static PFN_cuTensorMapEncodeTiled_v12000 ol_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap ol_map(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool swz) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = ol_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// w: BF16 [N, K] (uncompressed, row-major); x: BF16 [m, K]; out: BF16 [m, N]; NT >= m (one token tile)
void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT) {
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(m <= NT && N % 64 == 0 && K % 64 == 0, "ol: shape");
  CUtensorMap xmap = ol_map(x.data_ptr(), m, K, 64, (int)NT, true);
  CUtensorMap wmap = ol_map(w.data_ptr(), N, K, 64, 64, true);
  CUtensorMap omap = ol_map(out.data_ptr(), m, out.size(1), 64, (int)NT, false);
  auto st = at::cuda::getCurrentCUDAStream();
#define OLL(nt, kb)                                                                                                \
  if (NT == nt && K == kb * 64) {                                                                                   \
    using GG = ol::Geo<nt, kb>;                                                                                     \
    auto kf = ol::kern<nt, kb>;                                                                                     \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<N / 64, 160, GG::SMEM, st>>>(xmap, wmap, omap);                                                            \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "ol launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  OLL(32, 16) OLL(16, 16)
  TORCH_CHECK(false, "ol: no instantiation NT=", NT, " K=", K);
}
