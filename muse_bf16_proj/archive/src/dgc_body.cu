// Dense GEMM for 65 <= m <= 256 on 12-bit compressed BF16 weights (x BF16 [m, K], out BF16 [m, N]), wgmma with K split
// across a thread block cluster (same tiling and cluster reduction as dg). Each stage brings an x tile (TMA 2D, 128B
// swizzle) and the tile's compressed weights (one bulk copy of NC x 96 B: low bytes, then 4-bit codes); a decoder
// (warps 1-3) expands the codes into the BF16 W tile that wgmma reads (128B swizzled, K-major), and writes the exact
// value of every escaped weight over its decoded placeholder. Consumers (warpgroups 1 .. MT/64) run 4 x
// wgmma.m64nNCk16 per stage (A = x, B = W).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace dgc {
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
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_s2s(uint32_t dst_cluster, uint32_t src, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src), "r"(bytes), "r"(bar_cluster) : "memory");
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
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }

// @@WGSS@@

constexpr int MAXE = 256;                       // escape records per CTA

template <int MT, int NC, int CL, int STG, int SD>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile (bytes), multiple of 1024
  static constexpr int WC = NC * 96;           // compressed W tile: [8 chunks][NC][8 B] low bytes, [8][NC][4 B] codes
  static constexpr int SLOT = XT + ((WC + 1023) / 1024) * 1024;
  static constexpr int WT = NC * 128;          // decoded W tile, multiple of 1024
  static constexpr int RING = STG * SLOT + SD * WT;
  static constexpr int TPR = MT / CL;
  static constexpr int CHUNK = TPR * NC * 4;
  static constexpr int RECV = (CL - 1) * CHUNK;
  // after the main loop the ring holds the staging slices [0, CL * CHUNK) and the receive buffer after them
  static constexpr int BODY = RING > (2 * CL - 1) * CHUNK ? RING : (2 * CL - 1) * CHUNK;
  static constexpr int RECV0 = CL * CHUNK;
  static constexpr int ESC = MAXE * 8;
  static constexpr int SMEM = 1024 + BODY + ESC + (2 * STG + 2 * SD + 1) * 8 + 64;
};

// wc: [ntiles][KB][WC] compressed blocks; esc: [ntiles * CL][MAXE] u64: lo = s << 24 | n << 8 | k (s = 255 ends),
// hi = exact BF16 bits
template <int MT, int NC, int CL, int STG, int SD>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wc, const unsigned long long* __restrict__ esc,
     __nv_bfloat16* __restrict__ out, int m, int N, int KS, int KB, uint32_t base4, long long* dbg) {
  long long ck_mma = 0, ck_a = 0, ck_dec = 0, ck_b = 0, t0c = clock64();
  constexpr int NCW = MT / 64, NCH = NC / 8;
  using GG = Geo<MT, NC, CL, STG, SD>;
  constexpr int TPR = GG::TPR;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t wdb = sb + STG * GG::SLOT;                         // decoded W ring
  unsigned long long* escs = (unsigned long long*)(smem + GG::BODY);
  uint64_t* full = (uint64_t*)(smem + GG::BODY + GG::ESC);
  uint64_t* empty = full + STG;
  uint64_t* dfull = empty + STG;
  uint64_t* dempty = dfull + SD;
  uint64_t* rbar = dempty + SD;
  const int tid = threadIdx.x, wgi = tid >> 7;
  const int rank = blockIdx.x % CL, tile = blockIdx.x / CL;
  const int kb0 = rank * KS, n0 = tile * NC;
  const uint8_t* wtile = wc + ((size_t)tile * KB + kb0) * GG::WC;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]);
    mbar_expect_tx(bar, GG::XT + GG::WC);
    tma_2d(sb + slot * GG::SLOT, &xmap, (kb0 + s) * 64, 0, bar);
    bulk_g2s(sb + slot * GG::SLOT + GG::XT, wtile + (size_t)s * GG::WC, GG::WC, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
    mbar_init(s2u(rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KS; s++) issue(s);
    if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);
  }
  // escape records of this CTA (read by the decoder only)
  for (int i = tid; i < MAXE; i += (NCW + 1) * 128) escs[i] = esc[(size_t)blockIdx.x * MAXE + i];
  __syncthreads();
  float acc[NC / 2];
#pragma unroll
  for (int i = 0; i < NC / 2; i++) acc[i] = 0.f;
  // Warp 0 lane 0 is the producer. Warps 1 .. 4 NCW + 3 all decode (the consumer warps too: their wgmma runs
  // asynchronously): stage s + 1 is decoded into wd[(s + 1) % 2] while the tensor cores work on stage s.
  constexpr int NTD = (NCW + 1) * 128 - 32;               // decoding threads
  if (tid == 0) {
    for (int s = STG; s < KS; s++) {
      mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
      issue(s);
    }
  } else if (tid >= 32) {
    const int dt = tid - 32;
    int ei = 0;
    auto decode = [&](int s) {                            // stage s -> decoded tile wd[s % 2], escapes patched
      const int slot = s % STG;
      const uint32_t cb = sb + slot * GG::SLOT + GG::XT, wd = wdb + (s & 1) * GG::WT;
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      constexpr int NIT = (NC * 8 + NTD - 1) / NTD;
      uint32_t L0[NIT], L1[NIT], CW[NIT];
#pragma unroll
      for (int it = 0; it < NIT; it++) {
        const int i = dt + it * NTD;
        if (i < NC * 8) {
          const int c = i / NC, n = i - c * NC;
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(L0[it]), "=r"(L1[it]) : "r"(cb + (uint32_t)(c * NC + n) * 8));
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(CW[it]) : "r"(cb + (uint32_t)(NC * 64 + (c * NC + n) * 4)));
        }
      }
#pragma unroll
      for (int it = 0; it < NIT; it++) {
        const int i = dt + it * NTD;
        if (i < NC * 8) {
          const int c = i / NC, n = i - c * NC;
          const uint32_t cw = CW[it], l0 = L0[it], l1 = L1[it];
          const uint32_t lo = cw & 0x0F0F0F0Fu, hi = (cw >> 4) & 0x0F0F0F0Fu;
          const uint32_t hl = (lo & 0x07070707u) + base4 + ((lo & 0x08080808u) << 4);
          const uint32_t hh = (hi & 0x07070707u) + base4 + ((hi & 0x08080808u) << 4);
          asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(wd + (uint32_t)(n * 128 + ((c ^ (n & 7)) << 4))),
                       "r"(prmt(l0, hl, 0x5140)), "r"(prmt(l0, hl, 0x7362)), "r"(prmt(l1, hh, 0x5140)), "r"(prmt(l1, hh, 0x7362)) : "memory");
        }
      }
      // escapes of stage s: the thread that decoded the position writes its exact value (program order)
      for (;; ei++) {
        const unsigned long long er = escs[ei];
        if ((int)(er >> 24 & 0xFF) != s) break;
        const int n = (int)(er >> 8 & 0xFF), k = (int)(er & 0x3F);
        if (((k >> 3) * NC + n) % NTD == dt) {
          const uint32_t ad = wd + (uint32_t)(n * 128 + (((k >> 3) ^ (n & 7)) << 4) + (k & 7) * 2);
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(ad), "h"((unsigned short)(er >> 32)) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // wgmma reads the tile through the async proxy
    };
    decode(0);
    named_sync(1, NTD);
    for (int s = 0; s < KS; s++) {
      long long c0 = clock64();
      if (wgi > 0) {
        const int cw = wgi - 1;
        const uint32_t xa = sb + (s % STG) * GG::SLOT + cw * 64 * 128;
        const uint32_t wa = wdb + (s & 1) * GG::WT;
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);
        wg_commit();
        wg_wait<1>();                                   // stage s - 1 is done: its x slot and decoded tile are free
        if (s > 0 && (tid & 127) == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));
      }
      long long c1 = clock64();
      named_sync(1, NTD);                               // wd[(s + 1) % 2] is free
      long long c2 = clock64();
      if (s + 1 < KS) decode(s + 1);
      long long c3 = clock64();
      named_sync(1, NTD);                               // stage s + 1 is decoded
      long long c4 = clock64();
      ck_mma += c1 - c0; ck_a += c2 - c1; ck_dec += c3 - c2; ck_b += c4 - c3;
    }
    if (dbg && tid == 128) { dbg[blockIdx.x * 8 + 0] = ck_mma; dbg[blockIdx.x * 8 + 1] = ck_a; dbg[blockIdx.x * 8 + 2] = ck_dec; dbg[blockIdx.x * 8 + 3] = ck_b; dbg[blockIdx.x * 8 + 4] = clock64() - t0c; }
    if (dbg && tid == 32) { dbg[2048 + blockIdx.x * 8 + 0] = ck_mma; dbg[2048 + blockIdx.x * 8 + 1] = ck_a; dbg[2048 + blockIdx.x * 8 + 2] = ck_dec; dbg[2048 + blockIdx.x * 8 + 3] = ck_b; }
    if (wgi > 0) wg_wait<0>();
  }
  // K-range partials (as dg): owners keep their accumulators, other warps send fragments in register order
  constexpr int FR = NCH * 32 * 16;
  const int w = (tid & 127) >> 5, l = tid & 31, cw = wgi - 1;
  const int tw = cw * 64 + w * 16;
  const int own = tw / TPR, wo = (tw - own * TPR) / 16;
  if (CL > 1) {
    if (wgi > 0) named_sync(1, NCW * 128);
    if (wgi > 0 && own != rank) {
      const uint32_t st = sb + (uint32_t)((own * (TPR / 16) + wo) * FR + l * 16);
#pragma unroll
      for (int j = 0; j < NCH; j++)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(st + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]),
                     "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    // every rank is past its main loop (its ring may now receive) and has its receive barrier set up
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid == 0) {
#pragma unroll
      for (int q = 1; q < CL; q++) {
        const int r = (rank + q) % CL;
        const int slot = rank < r ? rank : rank - 1;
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
    if (wgi == 0 || own != rank) mbar_wait(s2u(rbar), 0);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if (wgi > 0 && own == rank) {
    const int t = tw + (l >> 2);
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
  if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
}  // namespace dgc

static PFN_cuTensorMapEncodeTiled_v12000 dgc_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// wc: compressed tiles [ntiles][KB][NC * 96] (dgc layout), esc: [ntiles * CL][256] u64 records
void dgc_run(torch::Tensor wc, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t base, int64_t MT, int64_t NC,
             int64_t CL, int64_t STG, int64_t SD, torch::Tensor dbg) {
  long long* dbgp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(K % (64 * CL) == 0, "dgc: K must split into CL ranges of whole k-blocks");
  const int KB = K / 64, KS = KB / (int)CL, ntiles = (N + (int)NC - 1) / (int)NC;
  CUtensorMap xmap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)MT};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = dgc_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  }
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
  auto st = at::cuda::getCurrentCUDAStream();
#define DGCL(mt, nc, cl, stg, sd)                                                                                   \
  if (MT == mt && NC == nc && CL == cl && STG == stg && SD == sd) {                                                 \
    using GG = dgc::Geo<mt, nc, cl, stg, sd>;                                                                       \
    auto kf = dgc::kern<mt, nc, cl, stg, sd>;                                                                       \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }    \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)(ntiles * cl)); lc.blockDim = dim3((mt / 64 + 1) * 128); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, (const uint8_t*)wc.data_ptr(), (const unsigned long long*)esc.data_ptr(), \
                                       (__nv_bfloat16*)out.data_ptr(), m, N, KS, KB, b4, dbgp);                           \
    TORCH_CHECK(e == cudaSuccess, "dgc launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  DGCL(128, 136, 4, 4, 2) DGCL(128, 136, 2, 4, 2) DGCL(128, 136, 1, 4, 2) DGCL(128, 144, 4, 4, 2) DGCL(128, 144, 2, 4, 2)
  DGCL(128, 80, 4, 5, 2) DGCL(128, 144, 4, 6, 2) DGCL(128, 136, 2, 6, 2) DGCL(128, 80, 4, 8, 2) DGCL(128, 136, 1, 6, 2)
  DGCL(64, 136, 4, 8, 2) DGCL(64, 144, 4, 8, 2) DGCL(64, 136, 2, 8, 2) DGCL(64, 80, 4, 10, 2) DGCL(64, 136, 1, 8, 2)
  TORCH_CHECK(false, "dgc: no instantiation for MT=", MT, " NC=", NC, " CL=", CL, " STG=", STG, " SD=", SD);
}
