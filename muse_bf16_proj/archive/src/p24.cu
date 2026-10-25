// probe 24: the m=128 memory pattern on its own. Every CTA streams its W region (DRAM, 1536 B units through per-warp
// cp.async rings) and, per k-block, one 16 KB x tile (128 tokens x 64 k, 128B swizzle, L2-resident x) through a TMA
// ring of XS slots. Consumers touch both and release the x slot. No math: this measures whether the loads alone can
// run at the DRAM floor for 64-row tiles (x bytes = 2.7x W bytes) or 128-row tiles (1.3x), and what multicast buys.
// Also: DSMEM push cost of a K-split epilogue (st.async of P bytes per CTA into the partner, cluster of 2).
namespace p24 {
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_arrive_remote(uint32_t bar_local, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(bar_local), "r"(rank));
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// mode bits: 1 = no W, 2 = no x. ROWS = W rows per CTA (64: 8 warps = 4 strips x 2 k phases; 128: 8 strips, all k).
// MC: cluster of 2 CTAs with adjacent row tiles and the same k range; each issues half of every x tile with multicast.
template <int ROWS, int XS, int MC>
__global__ void __launch_bounds__(288, 1) mix(const uint8_t* __restrict__ w, const __grid_constant__ CUtensorMap xmap,
                                              int KBc, int nkr, int mode, long long* tl, float* sink) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  constexpr int R = 4, NWC = 8;
  constexpr int XT = 16384;
  const uint32_t xring = sb, wring = sb + XS * XT;
  uint64_t* full = (uint64_t*)(smem + XS * XT + NWC * R * 1536);
  uint64_t* empty = full + XS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  long long t0 = gt();
  uint32_t rank = 0;
  if (MC) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  constexpr int USE = ROWS == 64 ? 4 : 8;            // consumer warps per x tile
  if (threadIdx.x == 0) {
    for (int i = 0; i < XS; i++) {
      mbar_init((uint32_t)__cvta_generic_to_shared(&full[i]), 1);
      mbar_init((uint32_t)__cvta_generic_to_shared(&empty[i]), USE * (MC ? 2 : 1));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (MC) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  // k range of this CTA: CTAs c with the same c % nkr share a k range (rows differ); MC pairs are adjacent CTAs
  const int c = blockIdx.x;
  const int kr = MC ? (c / 2) % nkr : c % nkr;
  const int kb0 = kr * KBc;
  long long tfirst = 0;
  if (warp == NWC) {
    if (!(mode & 2) && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
      for (int kb = 0; kb < KBc; kb++) {
        const int slot = kb % XS;
        if (kb >= XS) mbar_wait((uint32_t)__cvta_generic_to_shared(&empty[slot]), ((kb / XS) - 1) & 1);
        const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&full[slot]);
        mbar_expect_tx(bar, XT);
        if (!MC) {
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       :: "r"(xring + slot * XT), "l"((uint64_t)&xmap), "r"((kb0 + kb) * 64), "r"(0), "r"(bar) : "memory");
        } else {
          // rank q loads token rows [64 q, 64 q + 64) of the tile into both CTAs (same smem offset, both barriers)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                       :: "r"(xring + slot * XT + rank * 8192), "l"((uint64_t)&xmap), "r"((kb0 + kb) * 64), "r"((int)rank * 64), "r"(bar), "h"((uint16_t)3) : "memory");
        }
      }
    }
  } else {
    // W: this CTA's region = ROWS / 16 strips x KBc units, strip-major; warp handles strip s and k phase kq
    const int s = ROWS == 64 ? warp % 4 : warp, kq = ROWS == 64 ? warp / 4 : 0, kst = ROWS == 64 ? 2 : 1;
    const int nu = (KBc - kq + kst - 1) / kst;
    const uint8_t* wl = w + ((size_t)c * (ROWS / 16) + s) * KBc * 1536 + lane * 16;
    const uint32_t ring = wring + warp * R * 1536;
    auto issue = [&](int n) {
      const uint8_t* p = wl + (size_t)(kq + kst * n) * 1536;
      const uint32_t d = ring + (n % R) * 1536;
      cp16(d + lane * 16, p); cp16(d + 512 + lane * 16, p + 512); cp16(d + 1024 + lane * 16, p + 1024);
    };
    for (int n = 0; n < R; n++) { if (n < nu && !(mode & 1)) issue(n); cp_commit(); }
    float acc = 0.f;
    for (int n = 0; n < nu; n++) {
      const int kb = kq + kst * n, slot = kb % XS;
      cp_wait<R - 1>(); __syncwarp();
      if (!(mode & 1)) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(ring + (n % R) * 1536 + lane * 4)); acc += __int_as_float(v & 0x3f800001u); }
      if (!(mode & 2)) {
        mbar_wait((uint32_t)__cvta_generic_to_shared(&full[slot]), (kb / XS) & 1);
        uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(xring + slot * XT + lane * 4 + warp * 128));
        acc += __int_as_float(v & 0x3f800001u);
        __syncwarp();
        if (lane == 0) {
          mbar_arrive((uint32_t)__cvta_generic_to_shared(&empty[slot]));
          if (MC) mbar_arrive_remote((uint32_t)__cvta_generic_to_shared(&empty[slot]), rank ^ 1u);
        }
      }
      if (n == 0) tfirst = gt();
      __syncwarp();
      if (n + R < nu && !(mode & 1)) issue(n + R);
      cp_commit();
    }
    cp_wait<0>();
    if (acc == 12345.f) sink[0] = acc;
  }
  __syncthreads();
  if (MC) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  if (threadIdx.x == 0) { tl[c * 4] = t0; tl[c * 4 + 1] = tfirst; tl[c * 4 + 2] = gt(); }
}

// DSMEM push: every CTA of a cluster of 2 pushes P bytes (st.async v4 from 256 threads) into the partner and waits for
// the partner's P bytes; stamps start / pushed / received
__global__ void __launch_bounds__(256, 1) push(int P, long long* tl, float* sink) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);
  uint64_t* bar = (uint64_t*)(smem_raw + 2 * P);
  uint32_t rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const uint32_t lbar = (uint32_t)__cvta_generic_to_shared(bar);
  if (threadIdx.x == 0) { mbar_init(lbar, 1); mbar_expect_tx(lbar, P); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  long long t0 = gt();
  uint32_t dst, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sb + P), "r"(rank ^ 1u));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(lbar), "r"(rank ^ 1u));
  for (int o = threadIdx.x * 16; o < P; o += 256 * 16) {
    const float4 v = *(const float4*)(smem_raw + o);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(dst + o), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
  }
  long long t1 = gt();
  mbar_wait_cl(lbar, 0);
  long long t2 = gt();
  float a = 0.f;
  for (int o = threadIdx.x * 16; o < P; o += 256 * 16) a += *(const float*)(smem_raw + P + o);
  if (a == 12345.f) sink[0] = a;
  if (threadIdx.x == 0) { tl[blockIdx.x * 4] = t0; tl[blockIdx.x * 4 + 1] = t1; tl[blockIdx.x * 4 + 2] = t2; }
}
}  // namespace p24

static PFN_cuTensorMapEncodeTiled_v12000 p24_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
  }
  return fn;
}

// x: [128, K] bf16 (L2-resident); w: W units; G CTAs; ROWS 64/128; XS; MC 0/1; KBc k-blocks per CTA; nkr k ranges
void p24_mix(torch::Tensor w, torch::Tensor x, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t ROWS, int64_t XS,
             int64_t MC, int64_t KBc, int64_t nkr, int64_t mode) {
  auto st = at::cuda::getCurrentCUDAStream();
  CUtensorMap map;
  const int box_rows = MC ? 64 : 128;
  cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)x.size(1) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  p24_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(288); lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = MC ? 2 : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  long long* tp = (long long*)tl.data_ptr();
  float* sp = (float*)sink.data_ptr();
#define P24L(rows, xs, mc)                                                                                             \
  if (ROWS == rows && XS == xs && MC == mc) {                                                                          \
    const int smem = 1024 + xs * 16384 + 8 * 4 * 1536 + 2 * xs * 8 + 64;                                              \
    auto kf = p24::mix<rows, xs, mc>;                                                                                  \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                      \
    lc.dynamicSmemBytes = smem;                                                                                        \
    cudaLaunchKernelEx(&lc, kf, wp, map, (int)KBc, (int)nkr, (int)mode, tp, sp);                                       \
    return;                                                                                                            \
  }
  P24L(64, 4, 0) P24L(64, 6, 0) P24L(64, 8, 0) P24L(64, 10, 0) P24L(64, 4, 1) P24L(64, 8, 1) P24L(64, 10, 1)
  P24L(128, 4, 0) P24L(128, 8, 0) P24L(128, 10, 0) P24L(128, 8, 1)
  TORCH_CHECK(false, "p24_mix: no instantiation");
}

void p24_push(torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t P) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = 2 * (int)P + 64;
  cudaFuncSetAttribute(p24::push, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(256); lc.dynamicSmemBytes = smem; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, p24::push, (int)P, (long long*)tl.data_ptr(), (float*)sink.data_ptr());
}
