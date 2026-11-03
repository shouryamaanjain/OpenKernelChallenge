
// olc: compressed one-shot GEMM for the o projection at small m (N = 8192, K = 1024): ol's structure (every k-block
// requested at t = 0 with its own mbarrier, one consumer warpgroup + one producer warp, BF16 tile + one TMA store) on
// the 12-bit wq units of NWG = 1 / CL = 1 (stream order: k-block j of row group rg at (j RG + rg) * 6144 B; warp w's
// 1536 B unit = rows 16 w .. 16 w + 15), decoded in registers into the RS wgmma A operand (B = the x tile, TMA 2D,
// 128B swizzle). Escapes are exact as in wq: per-warp records (plan_wq, KQ = 1) put the true high byte into A.
// 25% fewer weight bytes than ol (12.6 vs 16.8 MB) without wq's ring mechanics (wq one-shot lost to ol on the H200).
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif

namespace olc {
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
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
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
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db);
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

template <int NT, int KB>
struct Geo {
  static constexpr int WB = 6144;                      // one k-block of the CTA's 64 rows: 4 warps x 1536 B units
  static constexpr int XT = NT * 128;                  // x tile: NT tokens x 64 k (bf16, 128B swizzle)
  static constexpr int STAGE = WB + XT;                // a multiple of 1024 (x tiles stay 1024 B aligned)
  static constexpr int OUT = NT * 64 * 2;              // bf16 output tile [NT][64]
  static constexpr int RECS = 4 * 40 * 4;              // escape records of the CTA's 4 warps (plan_wq rows)
  static constexpr int SMEM = 1024 + KB * STAGE + OUT + RECS + (KB + 1) * 8 + 16;
  static_assert(STAGE % 1024 == 0 && (NT == 16 || NT == 32), "olc: NT");
  static_assert(SMEM <= 232448, "olc: shared memory");
};

template <int NT, int KB>
__global__ void __launch_bounds__(160, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap,
     const uint8_t* __restrict__ w, const uint32_t* __restrict__ esc, int rgn, uint32_t base4) {
  using GG = Geo<NT, KB>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem), otile = sb + KB * GG::STAGE, recs = otile + GG::OUT;
  uint64_t* full = (uint64_t*)(smem + KB * GG::STAGE + GG::OUT + GG::RECS);   // full[KB] = the records
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg = blockIdx.x, r0 = rg * 64;
  if (tid == 128) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    for (int s = 0; s <= KB; s++) mbar_init(s2u(&full[s]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(&full[KB]), GG::RECS);
    bulk_g2s(recs, esc + (size_t)rg * 160, GG::RECS, s2u(&full[KB]));
    for (int s = 0; s < KB; s++) {   // every k-block at t = 0
      const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE;
      mbar_expect_tx(bar, GG::STAGE);
      bulk_g2s_ef(dst, w + ((size_t)s * rgn + rg) * GG::WB, GG::WB, bar, pol);
      tma_2d(dst + GG::WB, &xmap, s * 64, 0, bar);
    }
  }
  __syncthreads();
  if (warp == 4) return;
  const uint32_t wrecs = recs + warp * 160;
  mbar_wait(s2u(&full[KB]), 0);
  uint32_t myrec;
  {
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
  }
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
  uint32_t A[2][16];
  // k-block s: wait for its W chunk + x tile, decode this lane's 32 weights into the A fragments, patch escapes
  auto prep = [&](const int s, uint32_t (&Ab)[16]) {
    mbar_wait(s2u(&full[s]), 0);
    const uint32_t ua = sb + s * GG::STAGE + warp * 1536 + lane * 16;
    const uint4 w0 = lds128(ua), w1 = lds128(ua + 512), w2 = lds128(ua + 1024);
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int q = 0; q < 4; q++) {
      HG2(cw[q], base4, hg, hg8)
      Ab[4 * q + 0] = prmt(lg[q], hg, 0x5140);
      Ab[4 * q + 1] = prmt(lg8[q], hg8, 0x5140);
      Ab[4 * q + 2] = prmt(lg[q], hg, 0x7362);
      Ab[4 * q + 3] = prmt(lg8[q], hg8, 0x7362);
    }
    while ((myrec & 0xFFu) == (uint32_t)s) {   // true high byte of an escaped weight
      const int e = (myrec >> 13) & 31;
      const uint32_t hb = (myrec >> 18) & 0xFFu;
      const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
      const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
      for (int q = 0; q < 16; q++)
        if ((e >> 1) == q) Ab[q] = (Ab[q] & msk) | val;
      const uint32_t nx = myrec >> 26;
      myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
    }
  };
  prep(0, A[0]);
#pragma unroll 1
  for (int s = 0; s < KB; s += 2) {
    // even k-block: buffer 0 (decoded), then decode s + 1 into buffer 1 while its group runs
    wg_fence();
    {
      const uint64_t d0 = make_desc(sb + s * GG::STAGE + GG::WB);
#pragma unroll
      for (int q = 0; q < 4; q++) wgmma_rs<NT>(acc, A[0] + 4 * q, d0 + 2 * q);
    }
    wg_commit();
    wg_wait<1>();
    if (s + 1 < KB) prep(s + 1, A[1]);
    if (s + 1 < KB) {
      wg_fence();
      const uint64_t d1 = make_desc(sb + (s + 1) * GG::STAGE + GG::WB);
#pragma unroll
      for (int q = 0; q < 4; q++) wgmma_rs<NT>(acc, A[1] + 4 * q, d1 + 2 * q);
      wg_commit();
      wg_wait<1>();
      if (s + 2 < KB) prep(s + 2, A[0]);
    }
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
}  // namespace olc

// w: wq units, NWG = 1 / CL = 1 stream order [KB][N / 64][6144]; esc: plan_wq records [N / 64 * 4][40] int32;
// x: BF16 [m, K]; out: BF16 [m, N]; NT >= m (one token tile)
void olc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m <= NT && N % 64 == 0 && K == KB * 64, "olc: shape");
  TORCH_CHECK(w.numel() == (int64_t)KB * (N / 64) * 6144 && esc.numel() == (int64_t)(N / 64) * 160, "olc: units / records");
  CUtensorMap xmap = ol_map(x.data_ptr(), m, K, 64, (int)NT, true);
  CUtensorMap omap = ol_map(out.data_ptr(), m, N, 64, (int)NT, false);
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
  auto st = at::cuda::getCurrentCUDAStream();
#define OLCL(nt, kb)                                                                                                \
  if (NT == nt && KB == kb) {                                                                                       \
    using GG = olc::Geo<nt, kb>;                                                                                    \
    auto kf = olc::kern<nt, kb>;                                                                                    \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<N / 64, 160, GG::SMEM, st>>>(xmap, omap, (const uint8_t*)w.data_ptr(), (const uint32_t*)esc.data_ptr(), N / 64, b4); \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "olc launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  OLCL(32, 16) OLCL(16, 16)
  TORCH_CHECK(false, "olc: no instantiation NT=", NT, " KB=", KB);
}
