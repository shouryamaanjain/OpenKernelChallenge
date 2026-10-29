#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define RTZ_LIST RTZL(1, 8, 8, 1, 3, 1, 0, 2176) RTZL(2, 8, 7, 2, 3, 1, 0, 2177)
// rtzy (agent_m256, Oct 29): copy of src/rtz.cu (agent_router4) with OPT 512 = NZ = 4 dedicated zeroing CTAs (blockIdx
// 0..3, the otherwise idle SMs: zero the output and publish every tile's call epoch at t ~ 0; no work CTA zeroes, the
// helper warp 0 of every work CTA only polls) and OPT 1024 = staged first issue (every loader issues stage 0, sleeps
// ~0.3 us, then the other initial stages: all CTAs' first-k-block requests reach the memory system before the bulk).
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

namespace rtzy {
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
DEV void bulk_red_f32(float* g, uint32_t s, uint32_t bytes) {   // TMA-engine FP32 add of a smem row into global memory
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(g), "r"(s), "r"(bytes) : "memory");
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

template <int RW, int KBC, int STG, int NH, int LDR, int CL>
struct Geo {
  static constexpr int NCT = RW * 128, NTH = NCT + NH * 128;   // consumer warpgroups (one per m64 W tile) + NH helpers
  static constexpr int XT = 128 * 128;                    // x tile of one k-block: 128 tokens x 64 k bf16
  static constexpr int WT = 64 * 128;                     // one m64 W tile of one k-block
  static constexpr int STAGE = XT + RW * WT;
  static constexpr int NS = STG < KBC ? STG : KBC;        // stages actually allocated
  static constexpr int RING = NS * STAGE;
  // epilogue: CL = 2 pairs K ranges 2 i, 2 i + 1 in a cluster; rank r keeps half of the tile (RW = 2: W tile r's 32
  // experts, RW = 1: tokens 64 r .. 64 r + 63), receives the partner's partial of that half by st.async (RECV bytes)
  // and red.adds only its half: half the red traffic
  static constexpr int OT = (CL == 2 && RW == 1) ? 64 : 128;           // tokens of the tile this CTA adds
  static constexpr int OE = (CL == 2 && RW == 2) ? 32 : 32 * RW;       // experts of the tile this CTA adds
  static constexpr int PS = OE + 4;                       // staging row stride (floats): conflict-free fragment stores
  static constexpr int PB = OT * PS * 4;                  // staging (aliases the ring after the main loop)
  static constexpr int RECV = CL == 2 ? 128 * (RW == 2 ? 32 : 16) * 4 : 0;   // [thread][floats of the half]
  static constexpr int OFF_RECV = RING > PB ? RING : PB;
  static constexpr int OFF_BAR = OFF_RECV + RECV;
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * NS + 3) * 8 + 16;
  // copy issuers: LDR 0 = consumers, 1 = helper warpgroups, 2 = both. Loader li owns chunk column li & 7 and rows
  // (li >> 3) + i NLD / 8 of the x tile (XI per stage) and of the W tiles (WI per stage): with NLD a multiple of 64
  // every chunk of a thread has the same column and swizzle phase, so its copies are base + compile-time offsets
  // LDR 3: the helpers issue the first NS stages, the consumers the refills (so helper warp 0 is free for the epoch
  // right after its first issue round); both sets must be the same size (full[] counts NLD arrivals per phase)
  static constexpr int NLC = (LDR == 0 || LDR == 2) ? NCT : 0, NLH = LDR != 0 ? NH * 128 : 0, NLD = NLC + NLH;
  static_assert(LDR != 3 || NH * 128 == NCT, "LDR 3 needs as many helper threads as consumer threads");
  static constexpr int XI = 1024 / NLD, WI = RW * 512 / NLD;
  static constexpr int HR = NLH ? 64 : 48;                 // helper registers after the split
  static_assert(128 % KBC == 0 && (RW == 1 || RW == 2) && NH >= 1 && NH <= 3, "shape");
  static_assert(NLD % 64 == 0 && 1024 % NLD == 0 && (RW * 512) % NLD == 0, "loader count");
  static_assert(SMEM <= 232448, "shared memory");
  // register split when the launch allocation is short (>= 384 threads): helpers drop to HR, consumers grow by what
  // they free *within the launch allocation* (L per thread), or setmaxnreg.inc waits forever
  static constexpr int L = (65536 / NTH) / 8 * 8 > 255 ? 255 : (65536 / NTH) / 8 * 8;
  static constexpr int CR0 = L + ((L - HR) * NH * 128 / NCT) / 8 * 8;
  static constexpr int CR = CR0 > 240 ? 240 : CR0;
  static constexpr bool SPLIT = NTH >= 384;
  static_assert(!SPLIT || CR * NCT + HR * NH * 128 <= L * NTH, "register split exceeds the launch allocation");
};

// ABL (timing ablations, inexact): 1 no wgmma, 2 no reds, 4 no W copies, 8 no x copies; 16 epilogue stamps
// (diagnostic, exact; overwrite the k-block stamps 4-7)
// OPT: 1 = A (W) by ldmatrix into registers (RS wgmma: only B uses the wgmma smem path), 2 / 4 = L2::128B / L2::256B
// prefetch qualifier on the x copies, 512 = zeroing CTAs (grid + 4), 1024 = staged first issue, 2048 = bulk-reduce
// epilogue (one cp.reduce.async.bulk .add.f32 per staged token row instead of element-wise red.global.add.v4)
template <int RW, int KBC, int STG, int NH, int LDR, int CL, int ABL, int OPT>
__global__ void __launch_bounds__((RW + NH) * 128, 1)
kern(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ tick,
     unsigned* __restrict__ ready, int m, long long* __restrict__ tl) {
  using GG = Geo<RW, KBC, STG, NH, LDR, CL>;
  static_assert(!(OPT & 128) || CL == 1, "tile-fastest CTA order needs CL == 1");
  constexpr int NCT = GG::NCT, NS = GG::NS, RG = 8 / RW, S = 128 / KBC, Q = 8 * RW;
  constexpr int NLC = GG::NLC, NLD = GG::NLD, XI = GG::XI, WI = GG::WI;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  float* P = (float*)smem;
  uint64_t* full = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* empty = full + NS;
  uint64_t* rdy = empty + NS;
  uint64_t* rbar = rdy + 1;   // CL = 2: the partner's half-partial landed
  const int tid = threadIdx.x;
  constexpr bool ZCTA = OPT & 512;          // 4 zeroing CTAs (blockIdx 0..3) in front of the work CTAs
  static_assert(!ZCTA || CL == 1, "zeroing CTAs need CL == 1");
  long long* tlc = tl ? tl + (size_t)blockIdx.x * 16 : nullptr;
  if (tlc && tid == 0) tlc[0] = gtime();
  if constexpr (ZCTA) {
    if ((int)blockIdx.x < 4) {
      // zeroing CTA z: output columns [64 z, 64 z + 64) of rows < m, then publish the epoch of every tile they cover
      // (RW = 1: rg = 2 z, 2 z + 1; RW = 2: rg = z; all token tiles)
      // publish = one release increment of each covered tile's ready counter (no tick round trip on this path: the
      // ready counters advance once per call, like every work CTA's tick, so ready >= epoch <=> zeroed for this call);
      // one fence (thread 0 after the CTA barrier: cumulative over the CTA's zeroing stores)
      const int z = (int)blockIdx.x;
      for (int q = tid; q < m * 16; q += (int)blockDim.x)
        *(float4*)(out + (size_t)(q >> 4) * 256 + 64 * z + 4 * (q & 15)) = make_float4(0.f, 0.f, 0.f, 0.f);
      __syncthreads();
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        const int TTn = (m + 127) / 128;
        for (int tt_ = 0; tt_ < TTn; tt_++)
          for (int r_ = (64 * z) / (32 * RW); r_ < (64 * z + 64) / (32 * RW); r_++)
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ready + tt_ * RG + r_) : "memory");
        if (tlc) tlc[6] = gtime();
      }
      return;
    }
  }
  const int bw = ZCTA ? (int)blockIdx.x - 4 : (int)blockIdx.x;   // work CTA index
  const int nwork = ZCTA ? (int)gridDim.x - 4 : (int)gridDim.x;
  // CTA order: OPT & 128 (CL = 1 only): tile fastest (the CTAs sharing an x tile are consecutive), else K range fastest
  const int ntile = nwork / S;
  const int ks = (OPT & 128) ? bw / ntile : bw % S;
  const int tile = (OPT & 128) ? bw % ntile : bw / S;   // tile = tt * RG + rg
  const int rg = tile % RG, tt = tile / RG;
  const int t0 = tt * 128, e0 = rg * 32 * RW, kb0 = ks * KBC;
  // call epoch: K range 0 (zc) zeroes the output tile and publishes the epoch; the other K ranges' helper thread 0
  // waits for it; both after helper warp 0 issued its copies
  const bool zc = !ZCTA && ks == 0;
  unsigned epf = 0;   // call epoch - 1 (the atomic is in flight while the copies go out)
  if (tid == NCT) epf = atomicAdd(tick + blockIdx.x, 1u);
  auto zero_tile = [&](const int i0, const int stride) {
    const int rows = min(128, m - t0);
    for (int q = i0; q < rows * Q; q += stride)
      *(float4*)(out + (size_t)(t0 + q / Q) * 256 + e0 + 4 * (q % Q)) = make_float4(0.f, 0.f, 0.f, 0.f);
  };
  auto publish = [&]() {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(epf + 1u) : "memory");
    if (tlc) tlc[6] = gtime();
    mbar_arrive(s2u(rdy));
  };
  if (tid == 0) {
    for (int j = 0; j < NS; j++) { mbar_init(s2u(&full[j]), NLD); mbar_init(s2u(&empty[j]), NCT); }
    mbar_init(s2u(rdy), 1);
    if (CL == 2) { mbar_init(s2u(rbar), 1); mbar_expect_tx(s2u(rbar), GG::RECV); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // the receive barrier is set up
  // loader li: chunk column xc = li & 7, rows r_i = (li >> 3) + i NLD / 8 of the stage's x tile (i < XI) and of its W
  // rows (i < WI); smem row r at r * 128, chunk c at ((c ^ (r & 7)) << 4) (the 128B swizzle; r & 7 == (li >> 3) & 7)
  auto issue_all = [&](const int li, const int j0, const int j1, const bool wait_empty) {
    const int xr0 = li >> 3, xc = li & 7;
    const uint32_t cofs = (uint32_t)((xc ^ (xr0 & 7)) << 4);
    const __nv_bfloat16* xs[XI];
    uint32_t xz[XI];
#pragma unroll
    for (int i = 0; i < XI; i++) {
      const int tok = t0 + xr0 + i * (NLD / 8);
      xs[i] = x + (size_t)(tok < m ? tok : 0) * 8192 + (size_t)kb0 * 64 + xc * 8;
      xz[i] = tok < m ? 16u : 0u;
    }
    const __nv_bfloat16* ws = wp + ((size_t)(rg * RW) * 128 + kb0) * 4096 + (size_t)xr0 * 64 + xc * 8;
    for (int j = j0; j < j1; j++) {
      const int slot = j % NS;
      if (wait_empty && j >= NS) mbar_wait(s2u(&empty[slot]), ((j / NS) - 1) & 1);
      const uint32_t st = sb + slot * GG::STAGE + (uint32_t)xr0 * 128 + cofs;
      if (!(ABL & 8)) {
#pragma unroll
        for (int i = 0; i < XI; i++) cp16x<(OPT & 6)>(st + i * (NLD / 8) * 128, xs[i] + j * 64, xz[i]);
      }
      if (!(ABL & 4)) {
#pragma unroll
        for (int i = 0; i < WI; i++) {
          // W row r = xr0 + i NLD / 8 of the stage: tile r >> 6 (+ 128 k-blocks x 4096 elements), row r & 63
          const int r = xr0 + i * (NLD / 8);
          cp16(st + GG::XT + i * (NLD / 8) * 128, ws + (size_t)(r >> 6) * 128 * 4096 - (size_t)(r >> 6) * 64 * 64 + (size_t)j * 4096 + (size_t)i * (NLD / 8) * 64, 16u);
        }
      }
      cp_arrive(s2u(&full[slot]));
    }
  };
  if (tid >= NCT) {
    if constexpr (GG::SPLIT) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(GG::HR) : "memory");
    const int h = tid - NCT, hw = h >> 5, hl = h & 31;
    // OPT & 256: the zeroing CTA's helper warp 0 zeroes and publishes before issuing its copies (its share of the
    // stages goes out ~1 fence later) instead of after its whole issue loop (refill waits included)
    if ((OPT & 256) && zc && hw == 0) {
      zero_tile(hl, 32);
      __threadfence();
      __syncwarp();
      if (hl == 0) publish();
    }
    if (LDR != 0) {
      if (OPT & 1024) {   // stage 0 first; the rest after the whole grid's first requests went out
        issue_all(NLC + h, 0, 1, false);
        __nanosleep(300);
        issue_all(NLC + h, 1, LDR == 3 ? NS : KBC, LDR != 3);
      } else {
        issue_all(NLC + h, 0, LDR == 3 ? NS : KBC, LDR != 3);
      }
    }
    if (hw == 0) {
      if (zc) {   // (zeroing by the consumers instead cost the zeroing CTA up to 4 us: its fence waits behind the copies)
        if (!(OPT & 256)) {
          zero_tile(hl, 32);
          __threadfence();
          __syncwarp();
          if (hl == 0) publish();
        }
      } else if (hl == 0) {
        unsigned v;
        long long spins = 0;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
          if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
        } while ((int)(v - (epf + 1u)) < 0);
        if (tlc) tlc[6] = gtime();
        mbar_arrive(s2u(rdy));
      }
    }
    return;
  }
  if constexpr (GG::SPLIT) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(GG::CR) : "memory");
  const int rw = tid >> 7, w = (tid >> 5) & 3, l = tid & 31;
  if (LDR == 0 || LDR == 2) {
    if (OPT & 1024) { issue_all(tid, 0, 1, false); __nanosleep(300); issue_all(tid, 1, NS, false); }
    else issue_all(tid, 0, NS, false);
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
      if (LDR == 1 || LDR == 2) mbar_arrive(s2u(&empty[(j - 1) % NS]));
      if (LDR != 1) {
        asm volatile("bar.sync 3, %0;" :: "n"(NCT) : "memory");
        issue_all(tid, j - 1 + NS, j + NS, false);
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
  {
    // fold hi + lo (rows g and g + 8): f[2 j + h] = expert 32 rw + 8 w + g, token 8 j + 2 t + h
    const int g = l >> 2, t = l & 3;
    float f[32];
#pragma unroll
    for (int j = 0; j < 16; j++) { f[2 * j] = acc[4 * j] + acc[4 * j + 2]; f[2 * j + 1] = acc[4 * j + 1] + acc[4 * j + 3]; }
    int col = 32 * rw + 8 * w + g;
    bool stage_me = true;
    int jlo = 0, jn = 16;
    if constexpr (CL == 2) {
      uint32_t rank;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
      const uint32_t rv = s2u(smem + GG::OFF_RECV) + (uint32_t)(tid & 127) * (RW == 2 ? 128 : 64);
      // RW = 2: warpgroup rw != rank sends all 32 values; RW = 1: every thread sends the 16 of the other token half
      const bool sender = RW == 2 ? (rw != (int)rank) : true;
      if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[12 + (tid >> 7)] = gtime();   // epilogue stamps (diagnostic)
      if (sender) {
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // partner's receive barrier is initialized
        if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[14] = gtime();
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(rv), "r"(rank ^ 1u));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(rank ^ 1u));
        // values f[2 j0 .. 2 j0 + 4 nv) (static indices per branch: no local-memory array)
        auto push = [&](const int j0, const int nv) {
#pragma unroll
          for (int v = 0; v < nv; v++)
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                         :: "r"(dst + v * 16), "f"(f[2 * j0 + 4 * v]), "f"(f[2 * j0 + 4 * v + 1]), "f"(f[2 * j0 + 4 * v + 2]),
                            "f"(f[2 * j0 + 4 * v + 3]), "r"(bar) : "memory");
        };
        if (RW == 2) push(0, 8);
        else if (rank == 0) push(8, 4);
        else push(0, 4);
      }
      if (RW == 2) stage_me = !sender;
      if (stage_me) {
        jlo = RW == 2 ? 0 : 8 * (int)rank;
        jn = RW == 2 ? 16 : 8;
        mbar_wait(s2u(rbar), 0);   // the partner's values for my half (fragment order of the same thread index)
        if ((ABL & 16) && tlc && (tid & 127) == 0) tlc[15] = gtime();
        const float4* rp = (const float4*)(smem + GG::OFF_RECV + (size_t)(tid & 127) * (RW == 2 ? 128 : 64));
        auto addr = [&](const int j0, const int nv) {
#pragma unroll
          for (int v = 0; v < nv; v++) {
            const float4 u = rp[v];
            f[2 * j0 + 4 * v] += u.x; f[2 * j0 + 4 * v + 1] += u.y; f[2 * j0 + 4 * v + 2] += u.z; f[2 * j0 + 4 * v + 3] += u.w;
          }
        };
        if (RW == 2) addr(0, 8);
        else if (rank == 0) addr(0, 4);
        else addr(8, 4);
        if (RW == 2) col = 8 * w + g;
      }
    }
    if (stage_me) {   // stage P[token - token0 of the half][expert col of the half]
#pragma unroll
      for (int j = 0; j < 16; j++) {
        if (j >= jlo && j < jlo + jn) {
          const int tok = 8 * (j - jlo) + 2 * t;
          P[tok * GG::PS + col] = f[2 * j];
          P[(tok + 1) * GG::PS + col] = f[2 * j + 1];
        }
      }
    }
    if constexpr (OPT & 2048) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // P is read by the async proxy
  }
  asm volatile("bar.sync 2, %0;" :: "n"(NCT) : "memory");
  mbar_wait(s2u(rdy), 0);
  if (tlc && tid == 0) tlc[4] = gtime();
  if (!(ABL & 2)) {
    int tb = t0, eb = e0;
    if constexpr (CL == 2) {
      uint32_t rank;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
      if (RW == 2) eb += 32 * (int)rank; else tb += 64 * (int)rank;
    }
    if constexpr (OPT & 2048) {
      static_assert(CL == 1 && (GG::PS * 4) % 16 == 0 && (GG::OE * 4) % 16 == 0, "bulk reduce rows");
      if (tid < GG::OT && tb + tid < m) {
        bulk_red_f32(out + (size_t)(tb + tid) * 256 + eb, s2u(P + tid * GG::PS), GG::OE * 4);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // P stays valid until read
      }
    } else {
      constexpr int OQ = GG::OE / 4;
#pragma unroll
      for (int idx = tid; idx < GG::OT * OQ; idx += NCT) {
        const int tok = idx / OQ, q = idx % OQ;
        const float4 v = *(const float4*)(P + tok * GG::PS + 4 * q);
        if (tb + tok < m) red4(out + (size_t)(tb + tok) * 256 + eb + 4 * q, v);
      }
    }
  }
  if (tlc && tid == 0) { tlc[5] = gtime(); unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); tlc[7] = sm; }
}
}  // namespace rtzy

// wp: packed BF16 hi / lo [8 m64 tiles][128 k-blocks][64 rows][64 k] (see pack_rtz in the harness); x: BF16 [m, 8192];
// out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles]; tl: int64 [grid * 16] or empty.
void rtzy_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && wp.numel() == (int64_t)256 * 8192 * 2 && m >= 1 && m <= 256, "rtzy: router shape");
  const int TT = (m + 127) / 128, RG = 8 / (int)RW, S = 128 / (int)KBC, G = TT * RG * S + ((OPT & 512) ? 4 : 0);
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= TT * RG, "rtzy: tick / ready too small");
  long long* tlp = tl.numel() >= (int64_t)G * 16 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTZL(rw, kbc, stg, nh, ldr, cl, abl, opt)                                                                 \
  if (RW == rw && KBC == kbc && STG == stg && NH == nh && LDR == ldr && CL == cl && ABL == abl && (OPT & ~64) == opt) { \
    using GG = rtzy::Geo<rw, kbc, stg, nh, ldr, cl>;                                                                 \
    auto kf = rtzy::kern<rw, kbc, stg, nh, ldr, cl, abl, opt>;                                                       \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    if (cl == 1 && !(OPT & 64)) {   /* plain launch: a cluster attribute (even of size 1) halves shared-data ingress */ \
      kf<<<G, GG::NTH, GG::SMEM, st>>>((const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(),   \
                                       out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
      cudaError_t e = cudaGetLastError();                                                                           \
      TORCH_CHECK(e == cudaSuccess, "rtzy launch: ", cudaGetErrorString(e));                                         \
      return;                                                                                                       \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(GG::NTH); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;   \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(), \
                                       out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
    TORCH_CHECK(e == cudaSuccess, "rtzy launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
#ifndef RTZ_LIST
#define RTZ_LIST RTZL(1, 8, 8, 2, 1, 1, 0, 1) RTZL(2, 8, 6, 2, 1, 1, 0, 1)
#endif
  RTZ_LIST
  TORCH_CHECK(false, "rtzy: no instantiation RW=", RW, " KBC=", KBC, " STG=", STG, " NH=", NH, " LDR=", LDR, " CL=", CL, " ABL=", ABL, " OPT=", OPT);
}
