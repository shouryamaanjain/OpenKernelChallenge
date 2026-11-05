// Dense GEMM for 65 <= m <= 256 (x BF16 [m, K], W BF16 [N, K], out BF16 [m, N]) on wgmma, with K split across a
// thread block cluster. CTA tile: MT tokens x NC weight rows x one K range of KS k-blocks; the CL CTAs of a
// cluster take the CL K ranges of the same NC rows and add their partials through distributed shared memory
// (each CTA sums and writes MT / CL of the tokens). Large tiles + the cluster K split read x and W from L2 far
// fewer times than cuBLAS's 64x64 full-K tiles at these shapes (L2 -> SM traffic is what bounds them).
// Warpgroup 0 = producer (one thread issues the TMA loads of each stage: x tile MT x 64 k and W tile NC x 64 k, both
// 128B swizzled); warpgroups 1 .. MT/64 = consumers, each 64 tokens: 4 x wgmma.m64nNCk16 per stage (A = x, B = W,
// both K-major in shared memory).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace dg {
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
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV float4 ld_dsmem4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}

// @@WGSS@@

template <int MT, int NC, int CL, int STG, bool PUSH = false>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile: MT tokens x 64 k (bf16), 128B swizzle; multiple of 1024
  static constexpr int WT = NC * 128;          // W tile: NC rows x 64 k; multiple of 1024 (NC % 8 == 0)
  static constexpr int STAGE = XT + WT;
  static constexpr int RING = STG * STAGE;
  static constexpr int TPR = MT / CL;          // tokens each cluster rank sums and writes
  static constexpr int CHUNK = TPR * NC * 4;   // one rank's slice of a partial, in fragment order
  static constexpr int RECV = (CL - 1) * CHUNK;   // slices received from the other ranks
  // after the main loop the ring holds the staging slices [0, CL * CHUNK) and the receive buffer after them
  // push: the slices land in a receive buffer of their own after the ring (no aliasing, so no barrier before sending)
  static constexpr int BODY = PUSH ? RING + RECV : (RING > (2 * CL - 1) * CHUNK ? RING : (2 * CL - 1) * CHUNK);
  static constexpr int RECV0 = PUSH ? RING : CL * CHUNK;
  static constexpr int SMEM = 1024 + BODY + (2 * STG + 1) * 8 + 64;
};

DEV void bulk_s2s(uint32_t dst_cluster, uint32_t src, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src), "r"(bytes), "r"(bar_cluster) : "memory");
}

template <int MT, int NC, int CL, int STG, bool PUSH = false>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, __nv_bfloat16* __restrict__ out,
     int m, int N, int KS, long long* dbg, int ntiles, int pk) {
#define DG_TS(k) if (dbg && threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); dbg[blockIdx.x * 8 + (k)] = t_; }
#define DG_CK(k) if (dbg && threadIdx.x == 128) { dbg[2048 + blockIdx.x * 8 + (k)] = clock64(); }
  DG_TS(0)
  constexpr int NCW = MT / 64, NTH = (NCW + 1) * 128;
  using GG = Geo<MT, NC, CL, STG, PUSH>;
  constexpr int TPR = GG::TPR, NCH = NC / 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  uint64_t* rbar = empty + STG;
  const int tid = threadIdx.x, wgi = tid >> 7;
  const int rank = blockIdx.x % CL, tile = (blockIdx.x / CL) % ntiles, t0 = (blockIdx.x / CL / ntiles) * MT;   // token tile offset
  const int kb0 = rank * KS, n0 = tile * NC;
  // thread 0 (the producer) sets up the barriers and issues the first stages straight away; everyone else syncs after
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]);
    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(sb + slot * GG::STAGE, &xmap, (kb0 + s) * 64, t0, bar);
    if (pk) tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, 0, (tile * (KS * CL) + kb0 + s) * NC, bar);   // packed: contiguous
    else tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, (kb0 + s) * 64, n0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
    mbar_init(s2u(rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KS; s++) issue(s);
    if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);   // the slices of the other ranks land here
  }
  __syncthreads();
  // push: announce the receive barrier now (relaxed); senders wait on this phase just before pushing
  if (PUSH && CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[NC / 2];
#pragma unroll
  for (int i = 0; i < NC / 2; i++) acc[i] = 0.f;
  if (wgi == 0) {
    if (tid == 0) {
      for (int s = STG; s < KS; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }
    }
  } else {
    const int cw = wgi - 1;
    for (int s = 0; s < KS; s++) {
      const int slot = s % STG;
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      if (s == 0) { DG_TS(1) }
      const uint32_t xa = sb + slot * GG::STAGE + cw * 64 * 128;
      const uint32_t wa = sb + slot * GG::STAGE + GG::XT;
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);
      wg_commit();
      wg_wait<1>();
      if (s > 0 && (tid & 127) == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));
    }
    wg_wait<0>();
    DG_TS(2)
  }
  // K-range partials. Rank r owns tokens [r TPR, (r + 1) TPR). A consumer warp holds 16 tokens (one owner): the owner's
  // warps keep their accumulators; every other warp writes its fragments, in their register order ([j][lane][4]), to a
  // staging slice for the owner, and one bulk copy per owner moves each slice into that owner's receive buffer. The
  // owner's warp with the same position reads exactly its own fragment positions back: no layout change anywhere.
  constexpr int FR = NCH * 32 * 16;                       // bytes of one warp's fragments
  const int w = (tid & 127) >> 5, l = tid & 31, cw = wgi - 1;
  const int tw = cw * 64 + w * 16;                        // first token of this consumer warp
  const int own = tw / TPR, wo = (tw - own * TPR) / 16;   // owner rank, warp index inside the owner's tokens
  if (PUSH && CL > 1) {
    // each non-owner warp pushes its fragments from registers into the owner's receive slot (st.async completing on
    // the owner's mbarrier) as soon as its own wgmma retired; owners wait for (CL - 1) slices, add and store
    if (wgi > 0) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive barrier is set up
      if (own != rank) {
        const int slot = rank < own ? rank : rank - 1;
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sb + GG::RECV0 + (uint32_t)(slot * GG::CHUNK + wo * FR + l * 16)), "r"(own));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(own));
#pragma unroll
        for (int j = 0; j < NCH; j++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(bar) : "memory");
      } else {
        mbar_wait(s2u(rbar), 0);
#pragma unroll
        for (int q = 0; q < CL - 1; q++) {
          const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
          for (int j = 0; j < NCH; j++) {
            float4 v;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
            acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
          }
        }
      }
    }
  }
  if (!PUSH && CL > 1) {
    if (wgi > 0) named_sync(1, NCW * 128);                // every consumer is done with the ring (staging aliases it)
    if (wgi > 0 && own != rank) {
      const uint32_t st = sb + (uint32_t)((own * (TPR / 16) + wo) * FR + l * 16);
#pragma unroll
      for (int j = 0; j < NCH; j++)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(st + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]),
                     "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    DG_TS(3)
    // every rank is past its main loop (its ring may now receive) and has its receive barrier set up. Relaxed arrive:
    // the ring's last reads (wgmma) are retired and the slices travel by bulk copy with complete_tx on the receiver's
    // mbarrier, so no memory fence is needed (a release here costs a GPU-scope MEMBAR under full memory load)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (tid == 0) {
#pragma unroll
      for (int q = 1; q < CL; q++) {
        const int r = (rank + q) % CL;
        const int slot = rank < r ? rank : rank - 1;          // slot of sender `rank` at owner r
        bulk_s2s(mapa(sb + GG::RECV0 + slot * GG::CHUNK, r), sb + r * GG::CHUNK, GG::CHUNK, mapa(s2u(rbar), r));
      }
    }
    if (wgi > 0 && own == rank) {
      mbar_wait(s2u(rbar), 0);
#pragma unroll
      for (int q = 0; q < CL - 1; q++) {
        const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
        for (int j = 0; j < NCH; j++) {
          float4 v;
          asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
          acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
        }
      }
    }
    DG_TS(5)
    // once every rank has its slices, every copy out of this CTA is done: arrive now, wait before exiting
    if (wgi == 0 || own != rank) mbar_wait(s2u(rbar), 0);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if (wgi > 0 && own == rank) {
    // d[4j + {0,1,2,3}] = (token tw + l/4 (+8), row 8 j + 2 (l%4) (+1)) -> bf16 pairs
    const int t = t0 + tw + (l >> 2);
#pragma unroll
    for (int j = 0; j < NCH; j++) {
      const int n = n0 + 8 * j + 2 * (l & 3);
      if (n < N) {
        __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]), h1 = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
        if (t < m) *(__nv_bfloat162*)(out + (size_t)t * N + n) = h0;
        if (t + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t + 8) * N + n) = h1;
      }
    }
  }
  DG_TS(6)
  if (!PUSH && CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  DG_TS(4)
  DG_CK(7)
}
}  // namespace dg

static PFN_cuTensorMapEncodeTiled_v12000 dg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap dg_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = dg_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg) {
  long long* dbgp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  // w: BF16 [N, K], or packed [ceil(N / NC)][K / 64][NC][64] as [rows, 64] (each stage's W tile one contiguous block)
  const int m = x.size(0), K = x.size(1), N = out.size(1), pk = w.size(1) == 64 && K != 64 ? 1 : 0;
  TORCH_CHECK(K % (64 * CL) == 0, "dg: K must split into CL ranges of whole k-blocks");   // STG >= 100: push epilogue
  const int KS = K / 64 / (int)CL, ntiles = (N + (int)NC - 1) / (int)NC, ttiles = (m + (int)MT - 1) / (int)MT;
  CUtensorMap xmap = dg_map(x.data_ptr(), m, K, (int)MT);
  CUtensorMap wmap = pk ? dg_map(w.data_ptr(), (int)w.size(0), 64, (int)NC) : dg_map(w.data_ptr(), N, K, (int)NC);
  auto st = at::cuda::getCurrentCUDAStream();
#define DGL(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, stg)
#define DGP(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 100))
#define DGX(mt, nc, cl, stg, push, code)                                                                            \
  if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \
    using GG = dg::Geo<mt, nc, cl, stg, push>;                                                                      \
    auto kf = dg::kern<mt, nc, cl, stg, push>;                                                                      \
    static bool init = false;                                                                                       \
    if (!init) {                                                                                                    \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                              \
      if (cl > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                       \
      init = true;                                                                                                  \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)(ttiles * ntiles * cl)); lc.blockDim = dim3((mt / 64 + 1) * 128); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, (__nv_bfloat16*)out.data_ptr(), m, N, KS, dbgp, ntiles, pk);              \
    TORCH_CHECK(e == cudaSuccess, "dg launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  DGL(64, 64, 1, 8) DGL(64, 64, 1, 12)
  DGL(128, 136, 4, 4) DGL(128, 136, 2, 4) DGL(128, 136, 1, 4) DGL(128, 80, 4, 5) DGL(128, 72, 4, 5)
  DGL(256, 136, 2, 3) DGL(128, 144, 4, 4) DGL(128, 144, 2, 4)
  DGL(128, 144, 4, 6) DGL(128, 136, 2, 6) DGL(128, 80, 4, 8) DGL(128, 136, 2, 5) DGL(128, 136, 1, 6)
  DGL(64, 80, 4, 8) DGL(64, 80, 4, 12) DGL(64, 136, 4, 6) DGL(64, 144, 4, 6) DGL(64, 136, 2, 6) DGL(64, 136, 1, 8)
  DGL(128, 72, 2, 6) DGL(128, 80, 2, 6) DGL(128, 72, 2, 8) DGL(128, 64, 2, 8) DGL(128, 96, 2, 5)
  DGL(128, 128, 2, 4) DGL(128, 128, 2, 5) DGL(128, 128, 1, 5) DGL(128, 144, 2, 4) DGL(128, 72, 1, 8) DGL(128, 64, 1, 8)
  DGP(128, 144, 4, 4) DGP(128, 80, 4, 7) DGP(128, 72, 2, 8) DGP(128, 64, 2, 8) DGP(64, 80, 4, 8) DGP(128, 136, 2, 5)
  TORCH_CHECK(false, "dg: no instantiation for MT=", MT, " NC=", NC, " CL=", CL, " STG=", STG);
}
