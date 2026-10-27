// Router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]) on wgmma.
// CTA tile: MT tokens x NC experts x one range of KBC x k-blocks; every stage brings the x tile and the hi and lo W
// tiles of one k-block (TMA, 128B swizzle), and each consumer warpgroup (64 tokens) runs the hi and the lo wgmma on the
// same x descriptor, so x is read once for both parts. The KSPL K ranges of a tile are added with fp32 red.add straight
// into the output: the tile's K range 0 CTA zeroes its output block at the start and publishes the call epoch (its
// own call counter, as rt2), the other CTAs wait for that epoch before adding (they finish long after it is published).
// tick holds one call counter per CTA and ready one epoch per tile; both belong to one (MT, NC, KSPL) configuration.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtw {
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
DEV void red_v2(float* p, float a, float b) { asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(a), "f"(b) : "memory"); }

// @@WGSS@@

template <int MT, int NC, int STG>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile: MT tokens x 64 k (bf16), 128B swizzle
  static constexpr int WT = NC * 128;          // one W tile: NC experts x 64 k
  static constexpr int STAGE = XT + 2 * WT;    // x, hi, lo
  static constexpr int RING = STG * STAGE;
  static constexpr int SMEM = 1024 + RING + (2 * STG + 2) * 8 + 64;
};

template <int MT, int NC, int STG>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap hmap, const __grid_constant__ CUtensorMap lmap,
     float* __restrict__ out, unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, int KSPL, int KBC, int pk,
     const __grid_constant__ CUtensorMap xmapt, int xtbt) {
  // xmapt / xtbt: the last token tile when it is partial (box = ceil8 of its rows: a box past m takes TMA's slow
  // out-of-bounds path); the rows past m in that stage stay stale and only feed outputs that are never stored
  constexpr int NCW = MT / 64, NCH = NC / 8, ET = 256 / NC;
  using GG = Geo<MT, NC, STG>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::RING);
  uint64_t* empty = full + STG;
  uint64_t* rdy = empty + STG;               // the output block may take red.adds (zeroed for this call)
  const int tid = threadIdx.x, wgi = tid >> 7;
  const int ks = blockIdx.x % KSPL, tile = blockIdx.x / KSPL;
  const int mt = tile / ET, et = tile % ET;
  const int kb0 = ks * KBC, t0 = mt * MT, e0 = et * NC;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
    const bool tl = t0 + MT > m;
    mbar_expect_tx(bar, tl ? (uint32_t)(xtbt + 2 * GG::WT) : (uint32_t)GG::STAGE);
    tma_2d(dst, tl ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
    if (pk) {   // packed [expert tile][k-block][hi, lo][NC][64]: the stage's hi and lo tiles are one contiguous block
      tma_2d(dst + GG::XT, &hmap, 0, ((et * (KSPL * KBC) + kb0 + s) * 2) * NC, bar);
    } else {
      tma_2d(dst + GG::XT, &hmap, (kb0 + s) * 64, e0, bar);
      tma_2d(dst + GG::XT + GG::WT, &lmap, (kb0 + s) * 64, e0, bar);
    }
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&hmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&lmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
    mbar_init(s2u(rdy), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KBC; s++) issue(s);
  }
  __syncthreads();
  float acc[NC / 2];
#pragma unroll
  for (int i = 0; i < NC / 2; i++) acc[i] = 0.f;
  if (wgi == 0) {
    const int w = tid >> 5, l = tid & 31;
    if (tid == 0) {
      for (int s = STG; s < KBC; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }
    } else if (w == 1) {
      // call epoch (per-CTA counter: no contention); K range 0 zeroes the output block and publishes it, the others
      // wait for it. Either way the consumers learn through rdy that their red.adds may go.
      unsigned ep = 0;
      if (l == 0) ep = atomicAdd(tick + blockIdx.x, 1u) + 1u;
      ep = __shfl_sync(0xffffffffu, ep, 0);
      if (ks == 0) {
        const int rows = min(MT, m - t0);
        for (int q = l; q < rows * (NC / 4); q += 32) {
          const int t = q / (NC / 4), c4 = q % (NC / 4);
          *(float4*)(out + (size_t)(t0 + t) * 256 + e0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __threadfence();
        __syncwarp();
        if (l == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(ep) : "memory");
      } else if (l == 0) {
        unsigned v;
        long long spins = 0;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
          if (++spins > (1ll << 24)) __trap();   // the zeroing CTA never published: give up loudly
        } while ((int)(v - ep) < 0);
      }
      if (l == 0) mbar_arrive(s2u(rdy));
    }
  } else {
    const int cw = wgi - 1;
    for (int s = 0; s < KBC; s++) {
      const int slot = s % STG;
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      const uint32_t xa = sb + slot * GG::STAGE + cw * 64 * 128;
      const uint32_t ha = sb + slot * GG::STAGE + GG::XT, la = ha + GG::WT;
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) {
        wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(ha + k * 32), (s | k) != 0);
        wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(la + k * 32), 1);
      }
      wg_commit();
      wg_wait<1>();
      if (s > 0 && (tid & 127) == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));
    }
    wg_wait<0>();
    // d[4j + {0,1,2,3}] = (token tw + l/4 (+8), expert 8 j + 2 (l%4) (+1))
    const int w = (tid & 127) >> 5, l = tid & 31;
    const int t = t0 + cw * 64 + w * 16 + (l >> 2);
    mbar_wait(s2u(rdy), 0);
#pragma unroll
    for (int j = 0; j < NCH; j++) {
      const int e = e0 + 8 * j + 2 * (l & 3);
      if (t < m) red_v2(out + (size_t)t * 256 + e, acc[4 * j], acc[4 * j + 1]);
      if (t + 8 < m) red_v2(out + (size_t)(t + 8) * 256 + e, acc[4 * j + 2], acc[4 * j + 3]);
    }
  }
}
}  // namespace rtw

static PFN_cuTensorMapEncodeTiled_v12000 rtw_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtw_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtw_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// hi, lo: BF16 [256, K]; x: BF16 [m, K]; out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles].
// Packed mode (lo empty): hi = [256 / NC][K / 64][2][NC][64] BF16 (hi and lo of a k-block adjacent, contiguous).
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,
             int64_t MT, int64_t NC, int64_t KSPL, int64_t STG) {
  const int pk = lo.numel() == 0 ? 1 : 0;
  const int m = x.size(0), K = x.size(1);
  const int KB = K / 64, KBC = KB / (int)KSPL;
  TORCH_CHECK(KB % KSPL == 0, "rtw: K must split into KSPL ranges of whole k-blocks");
  const int mtiles = (m + (int)MT - 1) / (int)MT, tiles = mtiles * (256 / (int)NC), G = tiles * (int)KSPL;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= tiles, "rtw: tick / ready too small");
  CUtensorMap xmap = rtw_map(x.data_ptr(), m, K, (int)MT);
  const int rt = m - (mtiles - 1) * (int)MT, bt = rt < (int)MT ? ((rt + 7) & ~7) : (int)MT;
  CUtensorMap xmapt = bt < (int)MT ? rtw_map(x.data_ptr(), m, K, bt) : xmap;
  CUtensorMap hmap = pk ? rtw_map(hi.data_ptr(), (int)hi.numel() / 64, 64, 2 * (int)NC) : rtw_map(hi.data_ptr(), 256, K, (int)NC);
  CUtensorMap lmap = pk ? hmap : rtw_map(lo.data_ptr(), 256, K, (int)NC);
  auto st = at::cuda::getCurrentCUDAStream();
#define RTWL(mt, nc, stg)                                                                                          \
  if (MT == mt && NC == nc && STG == stg) {                                                                         \
    using GG = rtw::Geo<mt, nc, stg>;                                                                               \
    auto kf = rtw::kern<mt, nc, stg>;                                                                               \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, (mt / 64 + 1) * 128, GG::SMEM, st>>>(xmap, hmap, lmap, out.data_ptr<float>(), (unsigned*)tick.data_ptr(),  \
                                                 (unsigned*)ready.data_ptr(), m, (int)KSPL, KBC, pk, xmapt, bt * 128); \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtw launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  RTWL(64, 64, 4) RTWL(64, 64, 8) RTWL(128, 64, 4) RTWL(64, 128, 4) RTWL(128, 128, 3) RTWL(64, 32, 8) RTWL(128, 32, 6)
  RTWL(256, 32, 4) RTWL(256, 32, 5) RTWL(128, 32, 8) RTWL(192, 32, 5) RTWL(128, 48, 6)
  TORCH_CHECK(false, "rtw: no instantiation for MT=", MT, " NC=", NC, " STG=", STG);
}
