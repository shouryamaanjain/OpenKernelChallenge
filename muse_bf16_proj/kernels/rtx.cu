// rtx (agent_router3, Oct 27): router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo,
// FP32 accumulation, out FP32 [m, 256]) with W as the wgmma A operand and x as B (N = NT tokens, up to 256), so the
// tensor cores run wide tiles and shared memory is read ~2x less per MAC than with x as A (rtw / rtws).
// A per k-block: ES = 0: 64 experts as two A tiles (hi rows, lo rows; two wgmma into one accumulator);
//                ES = 1: 32 experts interleaved in ONE 64-row A tile: rows 16 g + q = hi, 16 g + 8 + q = lo of expert
//                8 g + q (q < 8), so every thread holds the hi and the lo accumulator of one expert (wgmma D rows r and
//                r + 8 of a warp) and adds them in registers at the end.
// A 5th warp (helper) takes the call epoch, zeroes the output block (K range 0) and publishes the epoch, or polls it
// (other K ranges), during the mainloop; the epilogue only waits on its shared-memory barrier.
// Grid: token tiles x expert tiles x KS K ranges of KBC k-blocks (consecutive blockIdx = K ranges of one tile), one
// warpgroup per CTA, no clusters. Thread 0 issues every stage's TMA (x box + packed W box) and refills a stage as soon
// as the wgmma group that read it retired. Epilogue: the partial tile is staged in shared memory (128B-swizzled
// [rows][32 experts] fp32 boxes) and added into out with TMA bulk tensor reduce-adds (cp.reduce.async.bulk.tensor
// .add.f32, done in L2), each K range starting at a different chunk so the KS CTAs of a tile do not queue on the same
// lines. The tile's K range 0 CTA zeroes its output block at the start and publishes the call epoch (per-CTA call
// counter, as rtw); the other CTAs wait for the epoch before their reduce (published long before they get there).
// x rows past m (partial last token tile) only feed partial rows that the TMA reduce clips (out-of-bounds rows).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtx {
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
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// D[64 x N] += A[64 x 16] (smem) * B[16 x N] (smem), fp32 accumulate, bf16 inputs, both K-major
template <int N> DEV void wgmma_ss(float* d, uint64_t a, uint64_t b);
#define RTX_WG_REGS8(o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), "+f"(d[o + 7])
template <> DEV void wgmma_ss<64>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0; }"
               : RTX_WG_REGS8(0), RTX_WG_REGS8(8), RTX_WG_REGS8(16), RTX_WG_REGS8(24) : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0; }"
               : RTX_WG_REGS8(0), RTX_WG_REGS8(8), RTX_WG_REGS8(16), RTX_WG_REGS8(24), RTX_WG_REGS8(32), RTX_WG_REGS8(40),
                 RTX_WG_REGS8(48), RTX_WG_REGS8(56)
               : "l"(a), "l"(b));
}
template <> DEV void wgmma_ss<256>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
               "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, "
               "%88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, "
               "%110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, 1, 1, 1, 0, 0; }"
               : RTX_WG_REGS8(0), RTX_WG_REGS8(8), RTX_WG_REGS8(16), RTX_WG_REGS8(24), RTX_WG_REGS8(32), RTX_WG_REGS8(40),
                 RTX_WG_REGS8(48), RTX_WG_REGS8(56), RTX_WG_REGS8(64), RTX_WG_REGS8(72), RTX_WG_REGS8(80), RTX_WG_REGS8(88),
                 RTX_WG_REGS8(96), RTX_WG_REGS8(104), RTX_WG_REGS8(112), RTX_WG_REGS8(120)
               : "l"(a), "l"(b));
}

template <int NT, int ES, int KBC, int STG>
struct Geo {
  static constexpr int E = ES ? 32 : 64;               // experts per CTA
  static constexpr int ETL = 256 / E;                  // expert tiles
  static constexpr int WR = ES ? 64 : 128;             // packed W rows per k-block (stacked: 64; hi 64 + lo 64)
  static constexpr int WT = WR * 128;                  // W bytes per k-block
  static constexpr int XT = NT * 128;                  // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int OUTB = E * NT * 4;              // staged partial: [E / 32 halves][NT rows][32 experts] fp32
  static constexpr int EPI = OUTB;                     // epilogue area (aliases the ring)
  static constexpr int AREA = RING > EPI ? RING : EPI;
  static constexpr int SMEM = 1024 + AREA + (STG + 2) * 8 + 64;
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG <= KBC, "ring deeper than the K range");
};

// tl (optional, may be null): per-CTA globaltimer stamps [8]: 0 start, 1 first stage landed, 2 last stage landed,
// 3 mainloop done, 4 staged, 5 epoch seen, 6 reduce complete
template <int NT, int ES, int KBC, int STG>
__global__ void __launch_bounds__(160, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
     float* __restrict__ out, unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, int KS,
     const __grid_constant__ CUtensorMap xmapt, int xtbt, long long* __restrict__ tl, int abl, int opt) {
  // abl (diagnostics, inexact): 1 no wgmma, 2 no epilogue (no reduce), 4 no x loads, 8 no W loads
  // opt: bits 0-3 log2(rows per reduce chunk) (0 = 5: 32 rows), bit 4 x box before the W box
  using GG = Geo<NT, ES, KBC, STG>;
  constexpr int E = GG::E;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::AREA);
  uint64_t* epb = full + STG;                  // the helper warp saw this call's epoch (the output block is zeroed)
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const int ks = blockIdx.x % KS, tile = blockIdx.x / KS;
  const int et = tile % GG::ETL, t0 = (tile / GG::ETL) * NT, e0 = et * E, kb0 = ks * KBC;
  const bool tl_ = tl != nullptr;
  if (tl_ && tid == 0) tl[blockIdx.x * 8 + 0] = gtime();
  const bool tail = t0 + NT > m;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
    const uint32_t xb = (abl & 4) ? 0u : (tail ? (uint32_t)xtbt : (uint32_t)GG::XT), wb = (abl & 8) ? 0u : (uint32_t)GG::WT;
    if (xb + wb == 0) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); return; }
    mbar_expect_tx(bar, xb + wb);
    if (xb && (opt & 16)) tma_2d(dst + GG::WT, tail ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
    if (wb) tma_2d(dst, &wmap, 0, (et * 128 + kb0 + s) * GG::WR, bar);
    if (xb && !(opt & 16)) tma_2d(dst + GG::WT, tail ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int i = 0; i < STG; i++) mbar_init(s2u(&full[i]), 1);
    mbar_init(s2u(epb), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG; s++) issue(s);
  }
  __syncthreads();
  if (w == 4) {
    // helper warp: call epoch (per-CTA counter, no contention); K range 0 zeroes the output block and publishes the
    // epoch, the other K ranges poll for it; then arrive on epb
    unsigned ep = 0;
    if (l == 0) ep = atomicAdd(tick + blockIdx.x, 1u) + 1u;
    ep = __shfl_sync(0xffffffffu, ep, 0);
    if (ks == 0) {
      const int rows = min(NT, m - t0);
      for (int q = l; q < rows * (E / 4); q += 32) {
        const int t = q / (E / 4), c4 = q % (E / 4);
        *(float4*)(out + (size_t)(t0 + t) * 256 + e0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncwarp();
      if (l == 0) {
        __threadfence();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(ep) : "memory");
      }
    } else if (l == 0) {
      unsigned v;
      long long spins = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
        if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
      } while ((int)(v - ep) < 0);
    }
    if (l == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epb)) : "memory");
    return;
  }
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int s = 0; s < KBC; s++) {
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    if (tl_ && tid == 0 && s == 0) tl[blockIdx.x * 8 + 1] = gtime();
    if (tl_ && tid == 0 && s == KBC - 1) tl[blockIdx.x * 8 + 2] = gtime();
    const uint32_t wa = sb + slot * GG::STAGE, xa = wa + GG::WT;
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    wg_fence();
    if (!(abl & 1)) {
#pragma unroll
      for (int k = 0; k < 4; k++) {
        wgmma_ss<NT>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32));
        if (!ES) wgmma_ss<NT>(acc, make_desc(wa + 64 * 128 + k * 32), make_desc(xa + k * 32));
      }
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
  if (tl_ && tid == 0) tl[blockIdx.x * 8 + 3] = gtime();
  if (abl & 2) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 2; i++) a += acc[i];
    if (a == -1.2345f) out[tid] = a;   // never: keeps the accumulators live
    return;
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");   // every stage consumed: the ring becomes the epilogue area
  float* stg = (float*)smem;
  if (ES) {
    // d[4j + c] (row 16 w + l / 4: hi) + d[4j + 2 + c] (row + 8: lo) = expert 8 w + l / 4, token 8 j + 2 (l % 4) + c
#pragma unroll
    for (int j = 0; j < NT / 8; j++)
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int e = 8 * w + (l >> 2), t = 8 * j + 2 * (l & 3) + c, ch = e >> 2;
        stg[t * 32 + ((ch ^ (t & 7)) << 2) + (e & 3)] = acc[4 * j + c] + acc[4 * j + 2 + c];
      }
  } else {
    // d[4j + r]: expert row 16 w + l / 4 + 8 (r >> 1), token 8 j + 2 (l % 4) + (r & 1); staged at
    // [hf][t][32] with the 16 B chunk (e % 32) / 4 swizzled by t % 8 (the tensor map's 128B swizzle)
#pragma unroll
    for (int j = 0; j < NT / 8; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int e = 16 * w + (l >> 2) + 8 * (r >> 1), t = 8 * j + 2 * (l & 3) + (r & 1);
        const int hf = e >> 5, ch = (e & 31) >> 2;
        stg[hf * NT * 32 + t * 32 + ((ch ^ (t & 7)) << 2) + (e & 3)] = acc[4 * j + r];
      }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (tid == 0) {
    if (tl_) tl[blockIdx.x * 8 + 4] = gtime();
    mbar_wait(s2u(epb), 0);   // the output block is zeroed for this call (helper warp)
    asm volatile("fence.proxy.async.global;" ::: "memory");
    if (tl_) tl[blockIdx.x * 8 + 5] = gtime();
    const int RB = (opt & 15) ? 1 << (opt & 15) : 32, NRB = NT / RB, NCH = (E / 32) * NRB;   // RB = the omap box rows
    const int rot = ks % NCH;
    for (int i = 0; i < NCH; i++) {
      const int q = (i + rot) % NCH, hf = q / NRB, rb = q % NRB;
      if (t0 + rb * RB >= m) continue;   // chunk entirely past m
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(e0 + 32 * hf), "r"(t0 + rb * RB), "r"(s2u(stg + hf * NT * 32 + rb * RB * 32))
                   : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    if (tl_) tl[blockIdx.x * 8 + 6] = gtime();
  }
}

}  // namespace rtx

static PFN_cuTensorMapEncodeTiled_v12000 rtx_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtx_map(CUtensorMapDataType dt, const void* ptr, int64_t rows, int64_t cols, int esize, int box_c,
                           int box_r, int promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * esize};
  cuuint32_t box[2] = {(cuuint32_t)box_c, (cuuint32_t)box_r};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtx_get_encode()(&map, dt, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                promo == 64 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                : promo == 256 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

#ifndef RTX_LIST   // (NT, ES, KBC, STG): every ("rtx", NT, ES, KBC, STG, PROMO) candidate must be listed here
#define RTX_LIST RTXL(128, 1, 8, 4) RTXL(128, 1, 8, 5) RTXL(128, 1, 8, 3) RTXL(128, 1, 8, 6) RTXL(128, 0, 4, 3) \
                 RTXL(128, 0, 4, 4) RTXL(256, 1, 8, 4) RTXL(256, 1, 8, 3) RTXL(256, 1, 8, 5) RTXL(128, 0, 8, 4) \
                 RTXL(128, 0, 8, 5) RTXL(128, 1, 16, 8)
#endif

// wp: packed BF16 rows: ES = 1: [8 expert tiles][128 k-blocks][4 groups][hi 8 rows | lo 8 rows][64 k];
//                       ES = 0: [4 expert tiles][128 k-blocks][hi 64 rows | lo 64 rows][64 k] (rtc2's router_pk64)
// x: BF16 [m, 8192]; out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles]; tl: int64 [grid * 8] or empty
void rtx_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t NT, int64_t ES, int64_t KBC, int64_t STG, int64_t PROMO, int64_t ABL) {
  // PROMO: bits 0-11 L2 promotion of the x / W maps (0, 64, 128, 256); bits 12+ the kernel's opt word
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 8192 && wp.numel() == (int64_t)256 * 8192 * 2, "rtx: router shape");
  TORCH_CHECK(128 % KBC == 0, "rtx: KBC must divide 128");
  const int KS = 128 / (int)KBC, E = ES ? 32 : 64, ETL = 256 / E;
  const int mtiles = (m + (int)NT - 1) / (int)NT, tiles = mtiles * ETL, G = tiles * KS;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= tiles, "rtx: tick / ready too small");
  const int opt = (int)(PROMO >> 12), promo = (int)(PROMO & 4095), rbr = (opt & 15) ? 1 << (opt & 15) : 32;
  TORCH_CHECK(rbr <= NT && rbr <= 256, "rtx: reduce chunk rows");
  CUtensorMap xmap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x.data_ptr(), m, K, 2, 64, (int)NT, promo);
  const int rt = m - (mtiles - 1) * (int)NT, bt = rt < (int)NT ? ((rt + 7) & ~7) : (int)NT;
  CUtensorMap xmapt = bt < (int)NT ? rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x.data_ptr(), m, K, 2, 64, bt, promo) : xmap;
  const int WR = ES ? 64 : 128;
  CUtensorMap wmap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, wp.data_ptr(), (int64_t)256 * 8192 * 2 / 64, 64, 2, 64, WR, promo);
  CUtensorMap omap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, out.data_ptr(), m, 256, 4, 32, rbr, 0);
  long long* tlp = tl.numel() >= (int64_t)G * 8 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTXL(nt, es, kbc, stg)                                                                                     \
  if (NT == nt && ES == es && KBC == kbc && STG == stg) {                                                           \
    using GG = rtx::Geo<nt, es, kbc, stg>;                                                                          \
    auto kf = rtx::kern<nt, es, kbc, stg>;                                                                          \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, 160, GG::SMEM, st>>>(xmap, wmap, omap, out.data_ptr<float>(), (unsigned*)tick.data_ptr(),               \
                                 (unsigned*)ready.data_ptr(), m, KS, xmapt, bt * 128, tlp, (int)ABL, opt);                         \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtx launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  RTX_LIST
  TORCH_CHECK(false, "rtx: no instantiation for NT=", NT, " ES=", ES, " KBC=", KBC, " STG=", STG);
}

