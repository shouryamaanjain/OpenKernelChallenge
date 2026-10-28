// rtz (agent_router4): router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, FP32 out).
// The router kernels before (rtw / rtws / rtc2 / rtx) feed their tiles by TMA, whose per-SM rate is capped at ~50 GB/s
// for L2-resident data (H100 micro-benchmark: 128 KB per SM in 2.8 us vs 1.3 us by cp.async / LDG). rtz moves both
// operands with per-thread cp.async 16 B copies into 128B-swizzled K-major shared-memory tiles (SS wgmma):
//  - W hi / lo, pre-packed in prepare() as [8 m64 tiles][128 k-blocks][64 rows][64 k] where tile row 16 w + g is the
//    hi of expert 32 tile + 8 w + g and row 16 w + 8 + g its lo (A operand, M = 64);
//  - x (128 tokens x the CTA's K range) as the B operand (N = 128 tokens). Rows past m are zero-filled.
// CTA = 128 tokens x RW m64 W tiles (RW consumer warpgroups) x KBC k-blocks, STG ring stages of one k-block each
// (STG >= KBC: everything resident, all copies issued at t = 0). Every consumer thread copies its share of each stage
// and signals the stage's mbarrier with cp.async.mbarrier.arrive.noinc. hi and lo of an expert land in one thread's
// accumulator (rows g, g + 8) and are added before the epilogue, which stages the CTA's fp32 partial
// [128 tokens][32 RW experts] in shared memory and adds it into the output with red.global.add.v4.f32. K range 0 of
// each output tile zeroes the tile at the start and publishes the call epoch (rtw's protocol: tick = per-CTA call
// counter, ready = per-tile epoch); a helper warpgroup does that while the consumers load and compute.
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

namespace rtz {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
template <int PF> DEV void cp16x(uint32_t dst, const void* src, uint32_t n) {
  if constexpr (PF == 2) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
  else if constexpr (PF == 4) asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory"); }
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
DEV void red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

#define RTZ_F8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
// D[64 x 128] += A[64 x 16] (smem) * B[16 x 128] (smem), both K-major 128B-swizzled
DEV void wgmma_ss128(float* d, uint64_t a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
               "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
               "%64, %65, 1, 1, 1, 0, 0; }"
               : RTZ_F8(0), RTZ_F8(8), RTZ_F8(16), RTZ_F8(24), RTZ_F8(32), RTZ_F8(40), RTZ_F8(48), RTZ_F8(56)
               : "l"(a), "l"(b));
}

// D[64 x 128] += A[64 x 16] (registers, m16n8k16 A-fragment layout per warp) * B[16 x 128] (smem)
DEV void wgmma_rs128(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("{ wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, "
               "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, "
               "%47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
               "{%64, %65, %66, %67}, %68, 1, 1, 1, 0; }"
               : RTZ_F8(0), RTZ_F8(8), RTZ_F8(16), RTZ_F8(24), RTZ_F8(32), RTZ_F8(40), RTZ_F8(48), RTZ_F8(56)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
DEV void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

template <int RW, int KBC, int STG, int NH>
struct Geo {
  static constexpr int NCT = RW * 128, NTH = NCT + NH * 128;   // consumer warpgroups (one per m64 W tile) + NH helpers
  static constexpr int XT = 128 * 128;                    // x tile of one k-block: 128 tokens x 64 k bf16
  static constexpr int WT = 64 * 128;                     // one m64 W tile of one k-block
  static constexpr int STAGE = XT + RW * WT;
  static constexpr int NS = STG < KBC ? STG : KBC;        // stages actually allocated
  static constexpr int RING = NS * STAGE;
  static constexpr int CH = STAGE / 16;                   // 16 B chunks per stage
  static constexpr int PS = 32 * RW + 4;                  // staging row stride (floats): conflict-free fragment stores
  static constexpr int PB = 128 * PS * 4;                 // staging (aliases the ring after the main loop)
  static constexpr int OFF_BAR = RING > PB ? RING : PB;
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * NS + 2) * 8 + 16;
  static_assert(128 % KBC == 0 && (RW == 1 || RW == 2) && NH >= 1 && NH <= 3, "shape");
  // register split when the launch allocation is short (>= 384 threads): helpers drop to 48, consumers grow
  static constexpr int L = (65536 / NTH) / 8 * 8 > 255 ? 255 : (65536 / NTH) / 8 * 8;
  // setmaxnreg moves registers within the CTA's launch allocation (L per thread): consumers may only grow by what the
  // helpers free, or setmaxnreg.inc waits forever
  static constexpr int CR0 = L + ((L - 48) * NH * 128 / NCT) / 8 * 8;
  static constexpr int CR = CR0 > 240 ? 240 : CR0;
  static_assert(CR * NCT + 48 * NH * 128 <= L * NTH, "register split exceeds the launch allocation");
  static constexpr bool SPLIT = NTH >= 384;
  static_assert(SMEM <= 232448, "shared memory");
};

// ABL (timing ablations, inexact): 1 no wgmma, 2 no reds, 4 no W copies, 8 no x copies
// OPT: 1 = A (W) by ldmatrix into registers (RS wgmma: only B uses the wgmma smem path), 2 / 4 = L2::128B / L2::256B
// prefetch qualifier on the x copies; bits 3-4 = copy issuers: 0 consumers, 1 helper warps (all but the epoch warp),
// 2 both (cp.async has a per-warp in-flight cap of ~16 KB: the more issuing warps, the faster the stream)
template <int RW, int KBC, int STG, int NH, int ABL, int OPT>
__global__ void __launch_bounds__((RW + NH) * 128, 1)
kern(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ tick,
     unsigned* __restrict__ ready, int m, long long* __restrict__ tl) {
  using GG = Geo<RW, KBC, STG, NH>;
  constexpr int NCT = GG::NCT, NS = GG::NS, RG = 8 / RW, S = 128 / KBC, Q = 8 * RW;
  constexpr int LDR = (OPT >> 3) & 3;
  constexpr int NLC = LDR != 1 ? NCT : 0, NLH = LDR != 0 ? NH * 128 - 32 : 0, NLD = NLC + NLH;   // copy issuers
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  float* P = (float*)smem;
  uint64_t* full = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* empty = full + NS;
  uint64_t* rdy = empty + NS;
  const int tid = threadIdx.x;
  const int ks = blockIdx.x % S, tile = blockIdx.x / S;   // tile = tt * RG + rg
  const int rg = tile % RG, tt = tile / RG;
  const int t0 = tt * 128, e0 = rg * 32 * RW, kb0 = ks * KBC;
  long long* tlc = tl ? tl + (size_t)blockIdx.x * 16 : nullptr;
  if (tlc && tid == 0) tlc[0] = gtime();
  unsigned epf = 0;
  if (tid == NCT) epf = atomicAdd(tick + blockIdx.x, 1u);   // call epoch - 1, in flight while the copies go out
  if (tid == 0) {
    for (int j = 0; j < NS; j++) { mbar_init(s2u(&full[j]), NLD); mbar_init(s2u(&empty[j]), NCT); }
    mbar_init(s2u(rdy), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // stage of k-block j: [x 128 rows][W tile 0: 64 rows][W tile 1 ...], each row 128 B, 16 B chunk c of row r at
  // ((c ^ (r & 7)) << 4) (the 128B swizzle); chunk q of the stage (row q >> 3, column q & 7) comes from issuer q % NLD
  auto issue = [&](const int j, const int li) {
    const int slot = j % NS, kb = kb0 + j;
    const uint32_t st = sb + slot * GG::STAGE;
#pragma unroll
    for (int i = 0; i < (GG::CH + NLD - 1) / NLD; i++) {
      const int q = li + i * NLD, r = q >> 3, cc = q & 7;
      if (GG::CH % NLD == 0 || q < GG::CH) {
        const uint32_t dst = st + r * 128 + ((cc ^ (r & 7)) << 4);
        if (r < 128) {
          if (!(ABL & 8)) {
            const int tok = t0 + r;
            cp16x<(OPT & 6)>(dst, x + (size_t)(tok < m ? tok : 0) * 8192 + kb * 64 + cc * 8, tok < m ? 16u : 0u);
          }
        } else if (!(ABL & 4)) {
          const int wr = r - 128, wt = wr >> 6, row = wr & 63;
          cp16(dst, wp + (((size_t)(rg * RW + wt) * 128 + kb) * 64 + row) * 64 + cc * 8, 16u);
        }
      }
    }
    cp_arrive(s2u(&full[slot]));
  };
  if (tid >= NCT) {
    if constexpr (GG::SPLIT) asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" ::: "memory");
    const int h = tid - NCT, hw = h >> 5, hl = h & 31;
    if (hw == 0) {
      // epoch warp: K range 0 zeroes the output tile (the stores do not need the epoch) and publishes the epoch, the
      // other K ranges wait for it; either way the consumers learn through rdy that their red.adds may go
      if (ks == 0) {
        const int rows = min(128, m - t0);
        for (int q = hl; q < rows * Q; q += 32)
          *(float4*)(out + (size_t)(t0 + q / Q) * 256 + e0 + 4 * (q % Q)) = make_float4(0.f, 0.f, 0.f, 0.f);
        __threadfence();
        __syncwarp();
        if (hl == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(epf + 1u) : "memory");
      } else if (hl == 0) {
        unsigned v;
        long long spins = 0;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
          if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
        } while ((int)(v - (epf + 1u)) < 0);
      }
      if (hl == 0) {
        if (tlc) tlc[6] = gtime();
        mbar_arrive(s2u(rdy));
      }
    } else if (LDR != 0) {
      const int li = NLC + h - 32;
#pragma unroll 1
      for (int j = 0; j < KBC; j++) {
        if (j >= NS) mbar_wait(s2u(&empty[j % NS]), ((j / NS) - 1) & 1);
        issue(j, li);
      }
    }
    return;
  }
  if constexpr (GG::SPLIT) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(GG::CR) : "memory");
  const int rw = tid >> 7, w = (tid >> 5) & 3, l = tid & 31;
  if (LDR != 1) {
#pragma unroll
    for (int j = 0; j < NS; j++) issue(j, tid);
  }
  if (tlc && tid == 0) tlc[1] = gtime();
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  // ldmatrix.x4 of this warp's 16 W rows x one k16 step: lane i addresses row 8 ((i >> 3) & 1) + (i & 7) of the warp's
  // rows, 16 B chunk 2 s + (i >> 4) -> registers = the m16n8k16 A fragment (a0 rows 0-7 / k 0-7, a1 rows 8-15, a2 / a3 k 8-15)
  const int lrow = 16 * w + ((l >> 3) & 1) * 8 + (l & 7), lch = l >> 4;
  uint32_t af[2][4][4];
  auto lda = [&](const int j, uint32_t (&A)[4][4]) {
    const uint32_t wa = sb + (j % NS) * GG::STAGE + GG::XT + rw * GG::WT + lrow * 128;
#pragma unroll
    for (int s = 0; s < 4; s++) ldsm4(A[s], wa + (((2 * s + lch) ^ (lrow & 7)) << 4));
  };
  // slot of k-block j - 1 is free once every consumer warpgroup retired that group: refill it (consumers issue) or
  // tell the loaders (empty barrier)
  auto release = [&](const int j) {
    if (NS < KBC && j >= 1 && j - 1 + NS < KBC) {
      if (LDR != 0) mbar_arrive(s2u(&empty[(j - 1) % NS]));
      if (LDR != 1) {
        asm volatile("bar.sync 3, %0;" :: "n"(NCT) : "memory");
        issue(j - 1 + NS, tid);
      }
    }
  };
  if constexpr (OPT & 1) {
    // RS path: fully unrolled (static register buffers, no divergent code between the ldmatrix and the wgmma, or
    // ptxas serializes every wgmma: C7520)
    mbar_wait(s2u(&full[0]), 0);
    if (tlc && tid == 0) { tlc[2] = gtime(); tlc[8] = tlc[2]; }
    lda(0, af[0]);
#pragma unroll
    for (int j = 0; j < KBC; j++) {
      const uint32_t xa = sb + (j % NS) * GG::STAGE;
      if (!(ABL & 1)) {
#pragma unroll
        for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; s++) wgmma_rs128(acc, af[j & 1][s], make_desc(xa + s * 32));
        wg_commit();
      }
      if (j + 1 < KBC) {   // A of k-block j + 1 (its stage landed; the group that read that register buffer retired)
        mbar_wait(s2u(&full[(j + 1) % NS]), ((j + 1) / NS) & 1);
        if (tlc && tid == 0 && j + 1 < 8) tlc[8 + j + 1] = gtime();
        wg_wait<1>();
        lda(j + 1, af[(j + 1) & 1]);
      }
      release(j);
    }
  } else {
#pragma unroll 1
    for (int j = 0; j < KBC; j++) {
      const int slot = j % NS;
      mbar_wait(s2u(&full[slot]), (j / NS) & 1);
      if (tlc && tid == 0) { if (j == 0) tlc[2] = gtime(); if (j < 8) tlc[8 + j] = gtime(); }
      const uint32_t xa = sb + slot * GG::STAGE, wa = xa + GG::XT + rw * GG::WT;
      if (!(ABL & 1)) {
#pragma unroll
        for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; s++) wgmma_ss128(acc, make_desc(wa + s * 32), make_desc(xa + s * 32));
        wg_commit();
      }
      if (NS < KBC && j >= 1 && j - 1 + NS < KBC) wg_wait<1>();
      release(j);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tlc && tid == 0) tlc[3] = gtime();
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");   // every warpgroup is done reading the ring (staging aliases it)
  {   // fold hi + lo (rows g and g + 8) and stage P[token][expert]
    const int g = l >> 2, t = l & 3, col = 32 * rw + 8 * w + g;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int tok = 8 * j + 2 * t;
      P[tok * GG::PS + col] = acc[4 * j] + acc[4 * j + 2];
      P[(tok + 1) * GG::PS + col] = acc[4 * j + 1] + acc[4 * j + 3];
    }
  }
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");
  mbar_wait(s2u(rdy), 0);
  if (tlc && tid == 0) tlc[4] = gtime();
  if (!(ABL & 2)) {
#pragma unroll
    for (int idx = tid; idx < 128 * Q; idx += NCT) {
      const int tok = idx / Q, q = idx % Q;
      const float4 v = *(const float4*)(P + tok * GG::PS + 4 * q);
      if (t0 + tok < m) red4(out + (size_t)(t0 + tok) * 256 + e0 + 4 * q, v);
    }
  }
  if (tlc && tid == 0) { tlc[5] = gtime(); unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); tlc[7] = sm; }
}
}  // namespace rtz

// wp: packed BF16 hi / lo [8 m64 tiles][128 k-blocks][64 rows][64 k] (see pack_rtz in the harness); x: BF16 [m, 8192];
// out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles]; tl: int64 [grid * 16] or empty.
void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t ABL, int64_t OPT) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && wp.numel() == (int64_t)256 * 8192 * 2 && m >= 1 && m <= 256, "rtz: router shape");
  const int TT = (m + 127) / 128, RG = 8 / (int)RW, S = 128 / (int)KBC, G = TT * RG * S;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= TT * RG, "rtz: tick / ready too small");
  long long* tlp = tl.numel() >= (int64_t)G * 16 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTZL(rw, kbc, stg, nh, abl, opt)                                                                                    \
  if (RW == rw && KBC == kbc && STG == stg && NH == nh && ABL == abl && OPT == opt) {                                                         \
    using GG = rtz::Geo<rw, kbc, stg, nh>;                                                                              \
    auto kf = rtz::kern<rw, kbc, stg, nh, abl, opt>;                                                                         \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, GG::NTH, GG::SMEM, st>>>((const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(),       \
                                     out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtz launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
#ifndef RTZ_LIST
#define RTZ_LIST RTZL(1, 8, 8, 1, 0, 1) RTZL(2, 8, 6, 1, 0, 1)
#endif
  RTZ_LIST
  TORCH_CHECK(false, "rtz: no instantiation RW=", RW, " KBC=", KBC, " STG=", STG, " NH=", NH, " ABL=", ABL, " OPT=", OPT);
}
