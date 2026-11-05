// rtc2: router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]).
// rtc with a leaner pipeline: one warpgroup per CTA and no producer warp (thread 0 refills a stage right after the
// wgmma group that read it retired, so no empty barriers), the hi and lo tiles of a k-block in one TMA box (packed W
// [4 expert tiles][128 k-blocks][hi 64 rows | lo 64 rows][64 k]), and the cluster's K partials summed in fragment
// order: float4 slot v (= j * 128 + thread) is owned by rank v / OWN; every rank pushes the slots it does not own
// (st.async v4 on the owner's mbarrier) and adds the CS - 1 it receives for its own. Grid: token tiles x 4 expert tiles
// x CS (cluster along K). A = 64 experts of W (hi, lo), B = NT tokens of x: SS wgmma m64nNTk16.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtc2x {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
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
// D[64 x NT] += A[64 x 16] (smem) * B[16 x NT] (smem), fp32 accumulate, bf16 inputs, both K-major
template <int NT> DEV void wgmma_ss(float* d, uint64_t a, uint64_t b);
template <> DEV void wgmma_ss<16>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                 "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                 "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                 "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(a), "l"(b));
}

template <> DEV void wgmma_ss<128>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(a), "l"(b));
}

template <int NT, int CS, int STG>
struct Geo {
  static constexpr int KBC = 128 / CS;                 // k-blocks per CTA
  static constexpr int WT = 128 * 128;                 // hi + lo tile of one k-block: 128 rows x 64 k bf16
  static constexpr int XT = NT * 128;                  // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int NV = NT / 8 * 128;              // float4 slots of a CTA's partial tile
  static constexpr int OWN = NV / CS;                  // slots each rank owns
  static constexpr int RECV = CS * OWN * 16;           // [source rank][OWN] float4 (own slot included)
  static constexpr int SMEM = 1024 + RING + RECV + (STG + 1) * 8 + 64;
  static_assert(NV % CS == 0, "ownership split");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int NT, int CS, int STG>
__global__ void __launch_bounds__(128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, float* __restrict__ out, int m) {
  using GG = Geo<NT, CS, STG>;
  constexpr int KBC = GG::KBC, OWN = GG::OWN;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem), recv = sb + GG::RING;
  uint64_t* full = (uint64_t*)(smem + GG::RING + GG::RECV);
  uint64_t* rbar = full + STG;
  const int tid = threadIdx.x;
  const int ks = blockIdx.x % CS, tile = blockIdx.x / CS;   // ks == %cluster_ctarank (cluster = CS consecutive CTAs)
  const int et = tile % 4, t0 = (tile / 4) * NT, kb0 = ks * KBC;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(dst, &wmap, 0, (et * 128 + kb0 + s) * 128, bar);
    tma_2d(dst + GG::WT, &xmap, (kb0 + s) * 64, t0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int i = 0; i < STG; i++) mbar_init(s2u(&full[i]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KBC; s++) issue(s);
    mbar_init(s2u(rbar), 1);
    mbar_expect_tx(s2u(rbar), (CS - 1) * OWN * 16);   // the other ranks' pushes into my slots
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // every rank's receive barrier is set up
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < KBC; s++) {
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    const uint32_t ha = sb + slot * GG::STAGE, la = ha + 64 * 128, xa = ha + GG::WT;
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; k++) {
      wgmma_ss<NT>(acc, make_desc(ha + k * 32), make_desc(xa + k * 32));
      wgmma_ss<NT>(acc, make_desc(la + k * 32), make_desc(xa + k * 32));
    }
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    if (tid == 0 && s > 0 && s - 1 + STG < KBC) issue(s - 1 + STG);   // the group of k-block s - 1 retired
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NT / 8; j++) {
    const int v = j * 128 + tid, o = v / OWN;
    const uint32_t loc = recv + (uint32_t)((ks * OWN + v % OWN) * 16);   // slot of this rank in owner o's buffer
    if (o == ks) {
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(loc), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
    } else {
      uint32_t dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(bar) : "memory");
    }
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");      // this rank's own slots are in place
  mbar_wait_cl(s2u(rbar), 0);                          // and every other rank's
  const float4* rv = (const float4*)(smem + GG::RING);
  for (int t = tid; t < OWN; t += 128) {
    float4 a = rv[t];
#pragma unroll
    for (int r = 1; r < CS; r++) { const float4 b = rv[r * OWN + t]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
    // slot v = ks OWN + t holds acc[4 j .. 4 j + 3] of thread src: experts e, e + 8 x tokens tk, tk + 1
    const int v = ks * OWN + t, j = v / 128, src = v % 128, w = src >> 5, l = src & 31;
    const int e = et * 64 + 16 * w + (l >> 2), tk = t0 + 8 * j + 2 * (l & 3);
    if (tk < m) { out[(size_t)tk * 256 + e] = a.x; out[(size_t)tk * 256 + e + 8] = a.z; }
    if (tk + 1 < m) { out[(size_t)(tk + 1) * 256 + e] = a.y; out[(size_t)(tk + 1) * 256 + e + 8] = a.w; }
  }
  // no closing cluster barrier: a rank's receive barrier completes only after every push into it has landed, and the
  // pushes it sent were complete_tx-accounted at their owners, so every rank may exit right after its own sums
}
}  // namespace rtc2

static PFN_cuTensorMapEncodeTiled_v12000 rtc2x_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtc2x_map(const void* ptr, int64_t rows, int K, int box_rows, int promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtc2x_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 promo == 64 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// wp: packed BF16 [4][128][128][64] (hi rows 0-63, lo rows 64-127 of each expert tile and k-block); x: BF16 [m, 8192];
// out: FP32 [m, 256]
void rtc2x_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 8192 && wp.numel() == (int64_t)256 * 8192 * 2, "rtc2: router shape");
  CUtensorMap xmap = rtc2x_map(x.data_ptr(), m, K, (int)NT, (int)PROMO);
  CUtensorMap wmap = rtc2x_map(wp.data_ptr(), (int64_t)4 * 128 * 128, 64, 128, (int)PROMO);
  auto st = at::cuda::getCurrentCUDAStream();
#define RTC2L(nt, cs, stg)                                                                                         \
  if (NT == nt && CS == cs && STG == stg) {                                                                         \
    using GG = rtc2x::Geo<nt, cs, stg>;                                                                              \
    auto kf = rtc2x::kern<nt, cs, stg>;                                                                              \
    static bool init = false;                                                                                       \
    if (!init) {                                                                                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                              \
      cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                                  \
      init = true;                                                                                                  \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)(((m + nt - 1) / nt) * 4 * cs)); lc.blockDim = dim3(128);                          \
    lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;                                                                 \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, out.data_ptr<float>(), m);                              \
    TORCH_CHECK(e == cudaSuccess, "rtc2 launch: ", cudaGetErrorString(e));                                          \
    return;                                                                                                         \
  }
  RTC2_LIST
  TORCH_CHECK(false, "rtc2: no instantiation NT=", NT, " CS=", CS, " STG=", STG);
}
