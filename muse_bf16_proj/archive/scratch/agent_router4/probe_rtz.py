# okc: problem=muse_bf16_proj
"""probe_rtz (agent_router4): router m = 128 / 256 on the judge GPU: rtz (cp.async-fed SS/RS wgmma, src in
scratch/agent_router4/rtz.cu) vs the current picks rtc2 / rtw / rtws, plus ingress micro-benchmarks. kernel_fn is plain
torch; everything else happens in prepare(). Result lines start with [RZ] and are re-printed at the end."""
import os
import statistics
import time
import atexit
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


CUDA_SRC = r"""#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
#define RTZ_LIST RTZL(1, 8, 8, 1, 3, 1, 0, 129) RTZL(1, 8, 8, 1, 3, 1, 0, 1) RTZL(1, 8, 8, 1, 0, 1, 0, 0) RTZL(1, 8, 8, 1, 0, 1, 0, 129) RTZL(1, 8, 8, 2, 1, 1, 0, 129) RTZL(1, 8, 8, 1, 3, 1, 0, 128) RTZL(1, 8, 8, 1, 0, 2, 0, 1) RTZL(1, 8, 8, 1, 3, 1, 1, 129) RTZL(1, 8, 8, 1, 3, 1, 3, 129) RTZL(1, 8, 8, 1, 3, 1, 7, 129) RTZL(1, 8, 8, 1, 3, 1, 11, 129) RTZL(1, 8, 8, 1, 3, 1, 12, 129) RTZL(2, 8, 6, 2, 3, 1, 0, 129) RTZL(2, 8, 6, 2, 3, 1, 0, 1) RTZL(2, 8, 7, 2, 3, 1, 0, 129) RTZL(2, 8, 6, 2, 1, 1, 0, 129) RTZL(2, 8, 6, 1, 0, 1, 0, 129) RTZL(2, 8, 6, 2, 3, 1, 0, 128) RTZL(2, 8, 6, 2, 3, 2, 0, 1) RTZL(2, 8, 6, 2, 3, 1, 1, 129) RTZL(2, 8, 6, 2, 3, 1, 3, 129) RTZL(2, 8, 6, 2, 3, 1, 7, 129) RTZL(2, 8, 6, 2, 3, 1, 11, 129) RTZL(2, 8, 6, 2, 3, 1, 12, 129)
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

// ABL (timing ablations, inexact): 1 no wgmma, 2 no reds, 4 no W copies, 8 no x copies
// OPT: 1 = A (W) by ldmatrix into registers (RS wgmma: only B uses the wgmma smem path), 2 / 4 = L2::128B / L2::256B
// prefetch qualifier on the x copies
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
  // CTA order: OPT & 128 (CL = 1 only): tile fastest (the CTAs sharing an x tile are consecutive), else K range fastest
  const int ntile = (int)gridDim.x / S;
  const int ks = (OPT & 128) ? (int)blockIdx.x / ntile : (int)blockIdx.x % S;
  const int tile = (OPT & 128) ? (int)blockIdx.x % ntile : (int)blockIdx.x / S;   // tile = tt * RG + rg
  const int rg = tile % RG, tt = tile / RG;
  const int t0 = tt * 128, e0 = rg * 32 * RW, kb0 = ks * KBC;
  long long* tlc = tl ? tl + (size_t)blockIdx.x * 16 : nullptr;
  if (tlc && tid == 0) tlc[0] = gtime();
  // call epoch: K range 0 (zc) zeroes the output tile and publishes the epoch; the other K ranges' helper thread 0
  // waits for it; both after helper warp 0 issued its copies
  const bool zc = ks == 0;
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
    if (LDR != 0) issue_all(NLC + h, 0, LDR == 3 ? NS : KBC, LDR != 3);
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
  if (LDR == 0 || LDR == 2) issue_all(tid, 0, NS, false);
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
      if (sender) {
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // partner's receive barrier is initialized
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
    constexpr int OQ = GG::OE / 4;
#pragma unroll
    for (int idx = tid; idx < GG::OT * OQ; idx += NCT) {
      const int tok = idx / OQ, q = idx % OQ;
      const float4 v = *(const float4*)(P + tok * GG::PS + 4 * q);
      if (tb + tok < m) red4(out + (size_t)(tb + tok) * 256 + eb + 4 * q, v);
    }
  }
  if (tlc && tid == 0) { tlc[5] = gtime(); unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); tlc[7] = sm; }
}
}  // namespace rtz

// wp: packed BF16 hi / lo [8 m64 tiles][128 k-blocks][64 rows][64 k] (see pack_rtz in the harness); x: BF16 [m, 8192];
// out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles]; tl: int64 [grid * 16] or empty.
void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && wp.numel() == (int64_t)256 * 8192 * 2 && m >= 1 && m <= 256, "rtz: router shape");
  const int TT = (m + 127) / 128, RG = 8 / (int)RW, S = 128 / (int)KBC, G = TT * RG * S;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= TT * RG, "rtz: tick / ready too small");
  long long* tlp = tl.numel() >= (int64_t)G * 16 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTZL(rw, kbc, stg, nh, ldr, cl, abl, opt)                                                                 \
  if (RW == rw && KBC == kbc && STG == stg && NH == nh && LDR == ldr && CL == cl && ABL == abl && (OPT & ~64) == opt) { \
    using GG = rtz::Geo<rw, kbc, stg, nh, ldr, cl>;                                                                 \
    auto kf = rtz::kern<rw, kbc, stg, nh, ldr, cl, abl, opt>;                                                       \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    if (cl == 1 && !(OPT & 64)) {   /* plain launch: a cluster attribute (even of size 1) halves shared-data ingress */ \
      kf<<<G, GG::NTH, GG::SMEM, st>>>((const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(),   \
                                       out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
      cudaError_t e = cudaGetLastError();                                                                           \
      TORCH_CHECK(e == cudaSuccess, "rtz launch: ", cudaGetErrorString(e));                                         \
      return;                                                                                                       \
    }                                                                                                               \
    cudaLaunchConfig_t lc = {};                                                                                     \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(GG::NTH); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;   \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)wp.data_ptr(), \
                                       out.data_ptr<float>(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, tlp); \
    TORCH_CHECK(e == cudaSuccess, "rtz launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
#ifndef RTZ_LIST
#define RTZ_LIST RTZL(1, 8, 8, 2, 1, 1, 0, 1) RTZL(2, 8, 6, 2, 1, 1, 0, 1)
#endif
  RTZ_LIST
  TORCH_CHECK(false, "rtz: no instantiation RW=", RW, " KBC=", KBC, " STG=", STG, " NH=", NH, " LDR=", LDR, " CL=", CL, " ABL=", ABL, " OPT=", OPT);
}

// agent_router4 micro-benchmarks: (1) per-SM ingress of bulk copies with all bytes in flight (sharing, multicast),
// (2) LDG.128 straight into registers, (3) fp32 red.add tails (K-split partial sums into an FP32 output).
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

namespace mb {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV uint32_t smid() { uint32_t r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

// (1) every CTA copies NCH chunks of CH bytes (one bulk copy each) of region (cta / SH) into shared memory; MC = 1: CTA
// pairs (cluster 2) share a region and each issues half the chunks multicast to both. All copies at t = 0.
// tl[cta * 4 + {0: start, 1: issued, 2: done, 3: smid}]
__global__ void __launch_bounds__(128, 1) ing(const unsigned char* __restrict__ src, long long region, int NCH, int CH, int SH,
                                              int MC, unsigned long long* tl, int* sink, int NI) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ uint64_t bar;
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  const unsigned char* base = src + (long long)(blockIdx.x / SH) * region;
  if (tid == 0) {
    mbar_init(s2u(&bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (MC) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else {
    __syncthreads();
  }
  if (tid == 0) mbar_expect_tx(s2u(&bar), (uint32_t)NCH * CH);
  __syncthreads();
  if ((tid & 31) == 0 && (tid >> 5) < NI) {
    uint32_t rank = 0;
    if (MC) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (int i = tid >> 5; i < NCH; i += NI) {
      const uint32_t dst = s2u(smem + (size_t)i * CH);
      if (!MC) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "l"(base + (size_t)i * CH), "r"(CH), "r"(s2u(&bar)) : "memory");
      } else if ((i & 1) == (int)rank) {
        const uint16_t mask = 3;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                     :: "r"(dst), "l"(base + (size_t)i * CH), "r"(CH), "r"(s2u(&bar)), "h"(mask) : "memory");
      }
    }
  }
  const uint64_t t1 = gtime();
  mbar_wait(s2u(&bar), 0);
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t1; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[NCH * CH - 3] == 0x13) sink[0] = 1;
  }
  if (MC) {   // keep the pair alive until both copies into the partner landed (they did: each waited its own barrier)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
}

// (2) LDG.128 straight into registers: every thread loads NL x 16 B (all at t = 0) of region (cta / SH), warp-contiguous
// 512 B per load instruction, then xor-folds them.
template <int NL>
__global__ void __launch_bounds__(512, 1) ldg(const uint4* __restrict__ src, long long region16, int SH, unsigned long long* tl, int* sink) {
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  const uint4* base = src + (long long)(blockIdx.x / SH) * region16;
  uint4 v[NL];
#pragma unroll
  for (int i = 0; i < NL; i++) {
    const uint4* p = base + (size_t)i * blockDim.x + tid;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[i].x), "=r"(v[i].y), "=r"(v[i].z), "=r"(v[i].w) : "l"(p));
  }
  uint32_t a = 0;
#pragma unroll
  for (int i = 0; i < NL; i++) a ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
  const uint64_t t2 = gtime();
  __syncthreads();
  if (a == 0x1234567u) sink[0] = 1;
  if (tid == 0) { tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid(); }
}

// (2b) cp.async 16 B (LDGSTS .cg) into shared memory: blockDim threads, all copies at t = 0, one commit group, wait all.
__global__ void __launch_bounds__(512, 1) cpa(const unsigned char* __restrict__ src, long long region, int bytes, int SH,
                                              unsigned long long* tl, int* sink) {
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  const unsigned char* base = src + (long long)(blockIdx.x / SH) * region;
  for (int i = tid * 16; i < bytes; i += blockDim.x * 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s2u(smem + i)), "l"(base + i) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[bytes - 3] == 0x13) sink[0] = 1;
  }
}

// (2c) cp.async variants of the rtz copy pattern: every thread copies `bytes / blockDim / 16` chunks of a CTA region of
// R rows x 128 B (row stride RS bytes, R * 128 = bytes), chunk q = row q >> 3, column q & 7 (a warp = 4 rows x 128 B).
// MODE bits: 1 src-size operand (zfill form), 2 128B-swizzled destination, 4 completion by cp.async.mbarrier.arrive.noinc
// per 16 KB stage (else one commit group + wait_group 0), 8 stage-major issue order with 8 stages
__global__ void __launch_bounds__(512, 1) cpv(const unsigned char* __restrict__ src, long long region, int bytes, int RS, int SH,
                                              int MODE, unsigned long long* tl, int* sink) {
  extern __shared__ __align__(1024) unsigned char smem[];
  uint64_t* bars = (uint64_t*)(smem + bytes);   // dynamic: a static __shared__ array would offset the dynamic area
  const int tid = threadIdx.x, nth = blockDim.x;
  const uint64_t t0 = gtime();
  const unsigned char* base = src + (long long)(blockIdx.x / SH) * region;
  const int nst = bytes / 16384;   // 16 KB stages = 128 rows each
  if (tid == 0) { for (int i = 0; i < nst; i++) mbar_init(s2u(&bars[i]), nth); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  for (int sidx = 0; sidx < nst; sidx++) {
    for (int q = tid; q < 1024; q += nth) {
      const int r = q >> 3, c = q & 7, R = sidx * 128 + r;
      const uint32_t dst = s2u(smem + sidx * 16384 + r * 128 + (((MODE & 2) ? (c ^ (r & 7)) : c) << 4));
      const unsigned char* g = base + (size_t)R * RS + c * 16;
      if (MODE & 1) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(g), "r"(16) : "memory");
      else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(g) : "memory");
    }
    if (MODE & 4) asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(s2u(&bars[sidx])) : "memory");
  }
  if (MODE & 4) {
    for (int sidx = 0; sidx < nst; sidx++) mbar_wait(s2u(&bars[sidx]), 0);
  } else {
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
  }
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[bytes - 3] == 0x13) sink[0] = 1;
  }
}

// (2d) the rtz x pattern: NST stages; stage s = 128 rows x 128 B at column s * 128 B of a [rows, RS bytes] matrix
// (CTA region offset (cta / SH) * region bytes); thread li copies chunk column li & 7 of rows (li >> 3) + i * nth / 8.
// MODE 1: row-major order instead (a warp covers 512 contiguous bytes of one row: 4 stages of that row)
__global__ void __launch_bounds__(512, 1) xpat(const unsigned char* __restrict__ src, long long region, int NST, int RS, int SH,
                                               int MODE, unsigned long long* tl, int* sink) {
  extern __shared__ __align__(1024) unsigned char smem[];
  uint64_t* bars = (uint64_t*)(smem + NST * 16384);
  const int tid = threadIdx.x, nth = blockDim.x;
  const uint64_t t0 = gtime();
  const unsigned char* base = src + (long long)(blockIdx.x / SH) * region;
  if (MODE >= 2) {
    if (tid == 0) { for (int i = 0; i < NST; i++) mbar_init(s2u(&bars[i]), nth); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
  }
  if (MODE != 1) {
    const int r0 = tid >> 3, c = tid & 7;
    for (int s = 0; s < NST; s++) {
      for (int r = r0; r < 128; r += nth / 8)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s2u(smem + s * 16384 + r * 128 + c * 16)), "l"(base + (size_t)r * RS + s * 128 + c * 16) : "memory");
      if (MODE == 2) asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(s2u(&bars[s])) : "memory");
      if (MODE == 3) asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if (MODE == 3) {   // per-thread in-order completion: wait_group (NST - 1 - s), then a plain arrive
#define XW(n) asm volatile("cp.async.wait_group " #n ";" ::: "memory"); mbar_arrive(s2u(&bars[NST - 1 - n]));
      XW(7) XW(6) XW(5) XW(4) XW(3) XW(2) XW(1) XW(0)
#undef XW
    }
    if (MODE >= 2) {
      for (int s = 0; s < NST; s++) mbar_wait(s2u(&bars[s]), 0);
      const uint64_t t2 = gtime();
      if (tid == 0) { tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid(); }
      if (smem[5] == 0x7f && smem[NST * 16384 - 3] == 0x13) sink[0] = 1;
      return;
    }
  } else {
    // 32 lanes = 512 B of one row (4 stages x 128 B); rows of a warp: w, w + nwarps, ...
    const int lane = tid & 31, w = tid >> 5, nw = nth >> 5;
    for (int s4 = 0; s4 < NST / 4; s4++)
      for (int r = w; r < 128; r += nw) {
        const int s = s4 * 4 + (lane >> 3), c = lane & 7;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s2u(smem + s * 16384 + r * 128 + c * 16)), "l"(base + (size_t)r * RS + s * 128 + c * 16) : "memory");
      }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[NST * 16384 - 3] == 0x13) sink[0] = 1;
  }
}

// (2e) both ingress paths at once: thread 0 issues TA bytes of region A (shared by SHA CTAs; MC: cluster pairs share it
// and each issues half, multicast) as 16 KB TMA bulk copies into smem [0, TA); all threads cp.async CB bytes of region
// B (shared by SHB CTAs) into smem [TA, TA + CB). TA or CB may be 0.
__global__ void __launch_bounds__(256, 1) mix(const unsigned char* __restrict__ srcA, const unsigned char* __restrict__ srcB, int TA, int SHA,
                                              int MC, int CB, int SHB, unsigned long long* tl, int* sink) {
  extern __shared__ __align__(1024) unsigned char smem[];
  uint64_t* bar = (uint64_t*)(smem + TA + CB);
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  const unsigned char* a = srcA + (long long)(blockIdx.x / SHA) * TA;
  const unsigned char* b = srcB + (long long)(blockIdx.x / SHB) * CB;
  if (tid == 0) {
    mbar_init(s2u(bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // cp.async part first (local, no cluster dependence)
  for (int i = tid * 16; i < CB; i += 256 * 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s2u(smem + TA + i)), "l"(b + i) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
  if (MC) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  if (tid == 0 && TA > 0) {
    mbar_expect_tx(s2u(bar), (uint32_t)TA);
    uint32_t rank = 0;
    if (MC) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (int i = 0; i < TA / 16384; i++) {
      const uint32_t dst = s2u(smem + (size_t)i * 16384);
      if (!MC) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "l"(a + (size_t)i * 16384), "r"(16384), "r"(s2u(bar)) : "memory");
      } else if ((i & 1) == (int)rank) {
        const uint16_t mask = 3;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                     :: "r"(dst), "l"(a + (size_t)i * 16384), "r"(16384), "r"(s2u(bar)), "h"(mask) : "memory");
      }
    }
  }
  if (tid == 0 && TA == 0) mbar_arrive(s2u(bar));
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  mbar_wait(s2u(bar), 0);
  __syncthreads();
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[TA + CB - 3] == 0x13) sink[0] = 1;
  }
  if (MC) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
}

// (3) red.add tails: every CTA adds P floats (v4 / v2 / v1 ops, or plain v4 stores with MODE 3) into tile (cta / S) of out;
// 256 threads, consecutive threads on consecutive 16 B. DELAY: spin that many ns first (models the main loop).
__global__ void __launch_bounds__(256, 1) red(float* __restrict__ out, int P, int S, int MODE, int DELAY, unsigned long long* tl) {
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  if (DELAY) { while (gtime() - t0 < (uint64_t)DELAY) { } }
  const uint64_t t1 = gtime();
  float* base = out + (size_t)(blockIdx.x / S) * P;
  const float v = 1.0f + (blockIdx.x % S);
  if (MODE == 0) {
    for (int i = tid * 4; i < P; i += 256 * 4)
      asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(base + i), "f"(v), "f"(v), "f"(v), "f"(v) : "memory");
  } else if (MODE == 1) {
    for (int i = tid * 2; i < P; i += 256 * 2)
      asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(base + i), "f"(v), "f"(v) : "memory");
  } else if (MODE == 2) {
    for (int i = tid; i < P; i += 256) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(base + i), "f"(v) : "memory");
  } else {
    float* b2 = out + (size_t)blockIdx.x * P;   // distinct regions, plain stores
    for (int i = tid * 4; i < P; i += 256 * 4) *(float4*)(b2 + i) = make_float4(v, v, v, v);
  }
  const uint64_t t2 = gtime();
  if (tid == 0) { tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t1; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid(); }
}
}  // namespace mb

void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(mb::cpa, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 1024); set = true; }
  const int nth = (int)(NTH & 1023), cla = (int)(NTH >> 10);   // NTH bit 10+: launch with a cluster attribute of that size
  if (!cla) {
    mb::cpa<<<(int)G, nth, (int)bytes, st>>>((const unsigned char*)src.data_ptr(), (long long)region, (int)bytes, (int)SH,
                                            (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
    return;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(nth); lc.dynamicSmemBytes = (int)bytes; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cla; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&lc, mb::cpa, (const unsigned char*)src.data_ptr(), (long long)region, (int)bytes, (int)SH,
                                     (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
  TORCH_CHECK(e == cudaSuccess, "cpa launch: ", cudaGetErrorString(e));
}

void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = (int)(NCH * CH) + 1024;
  static int set = 0;
  if (smem > set) { cudaFuncSetAttribute(mb::ing, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 1024); set = smem; }
  if (MC < 0) {   // plain launch (no cluster attribute)
    mb::ing<<<(int)G, 128, smem, st>>>((const unsigned char*)src.data_ptr(), (long long)region, (int)NCH, (int)CH,
                                       (int)SH, 0, (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr(), (int)NI);
    return;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(128); lc.dynamicSmemBytes = smem; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = MC ? 2 : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&lc, mb::ing, (const unsigned char*)src.data_ptr(), (long long)region, (int)NCH, (int)CH,
                                     (int)SH, (int)MC, (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr(), (int)NI);
  TORCH_CHECK(e == cudaSuccess, "ing launch: ", cudaGetErrorString(e));
}

void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH) {
  auto st = at::cuda::getCurrentCUDAStream();
#define LDGL(nl) if (NL == nl) { mb::ldg<nl><<<(int)G, (int)NTH, 0, st>>>((const uint4*)src.data_ptr(), region / 16, (int)SH, (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr()); return; }
  LDGL(32)
  TORCH_CHECK(false, "ldg: NL");
}

void cpv_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t RS, int64_t SH, int64_t MODE, torch::Tensor tl, torch::Tensor sink, int64_t NTH) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(mb::cpv, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 2048); set = true; }
  mb::cpv<<<(int)G, (int)NTH, (int)bytes + 256, st>>>((const unsigned char*)src.data_ptr(), (long long)region, (int)bytes, (int)RS, (int)SH, (int)MODE,
                                                (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
}

void xpat_run(torch::Tensor src, int64_t G, int64_t region, int64_t NST, int64_t RS, int64_t SH, int64_t MODE, torch::Tensor tl, torch::Tensor sink, int64_t NTH) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(mb::xpat, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 2048); set = true; }
  mb::xpat<<<(int)G, (int)NTH, (int)NST * 16384 + 256, st>>>((const unsigned char*)src.data_ptr(), (long long)region, (int)NST, (int)RS, (int)SH, (int)MODE,
                                                       (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
}

void mix_run(torch::Tensor srcA, torch::Tensor srcB, int64_t G, int64_t TA, int64_t SHA, int64_t MC, int64_t CB, int64_t SHB, torch::Tensor tl, torch::Tensor sink) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(mb::mix, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 2048); set = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(256); lc.dynamicSmemBytes = (int)(TA + CB) + 64; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = MC ? 2 : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&lc, mb::mix, (const unsigned char*)srcA.data_ptr(), (const unsigned char*)srcB.data_ptr(), (int)TA, (int)SHA,
                                     (int)MC, (int)CB, (int)SHB, (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
  TORCH_CHECK(e == cudaSuccess, "mix launch: ", cudaGetErrorString(e));
}

void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl) {
  auto st = at::cuda::getCurrentCUDAStream();
  mb::red<<<(int)G, 256, 0, st>>>(out.data_ptr<float>(), (int)P, (int)S, (int)MODE, (int)DELAY, (unsigned long long*)tl.data_ptr());
}

// rtc2: router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]).
// rtc with a leaner pipeline: one warpgroup per CTA and no producer warp (thread 0 refills a stage right after the
// wgmma group that read it retired, so no empty barriers), the hi and lo tiles of a k-block in one TMA box (packed W
// [4 expert tiles][128 k-blocks][hi 64 rows | lo 64 rows][64 k]), and the cluster's K partials summed in fragment
// order: float4 slot v (= j * 128 + thread) is owned by rank v / OWN; every rank pushes the slots it does not own
// (st.async v4 on the owner's mbarrier) and adds the CS - 1 it receives for its own. Grid: token tiles x 4 expert tiles
// x CS (cluster along K). A = 64 experts of W (hi, lo), B = NT tokens of x: SS wgmma m64nNTk16.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtc2 {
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
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, float* __restrict__ out, int m,
     const __grid_constant__ CUtensorMap xmapt, int xtbt) {
  // xmapt / xtbt: the last token tile when it is partial (box = ceil8 of its rows: a box past m takes TMA's slow
  // out-of-bounds path); the rows past m in that stage stay stale and only feed outputs that are never stored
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
    const bool tl = t0 + NT > m;
    mbar_expect_tx(bar, tl ? (uint32_t)(GG::WT + xtbt) : (uint32_t)GG::STAGE);
    tma_2d(dst, &wmap, 0, (et * 128 + kb0 + s) * 128, bar);
    tma_2d(dst + GG::WT, tl ? &xmapt : &xmap, (kb0 + s) * 64, t0, bar);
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

static PFN_cuTensorMapEncodeTiled_v12000 rtc2_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtc2_map(const void* ptr, int64_t rows, int K, int box_rows, int promo) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtc2_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 promo == 64 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// wp: packed BF16 [4][128][128][64] (hi rows 0-63, lo rows 64-127 of each expert tile and k-block); x: BF16 [m, 8192];
// out: FP32 [m, 256]
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 8192 && wp.numel() == (int64_t)256 * 8192 * 2, "rtc2: router shape");
  CUtensorMap xmap = rtc2_map(x.data_ptr(), m, K, (int)NT, (int)PROMO);
  const int mtiles = (m + (int)NT - 1) / (int)NT, rt = m - (mtiles - 1) * (int)NT, bt = rt < (int)NT ? ((rt + 7) & ~7) : (int)NT;
  CUtensorMap xmapt = bt < (int)NT ? rtc2_map(x.data_ptr(), m, K, bt, (int)PROMO) : xmap;
  CUtensorMap wmap = rtc2_map(wp.data_ptr(), (int64_t)4 * 128 * 128, 64, 128, (int)PROMO);
  auto st = at::cuda::getCurrentCUDAStream();
#define RTC2L(nt, cs, stg)                                                                                         \
  if (NT == nt && CS == cs && STG == stg) {                                                                         \
    using GG = rtc2::Geo<nt, cs, stg>;                                                                              \
    auto kf = rtc2::kern<nt, cs, stg>;                                                                              \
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
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, out.data_ptr<float>(), m, xmapt, bt * 128);             \
    TORCH_CHECK(e == cudaSuccess, "rtc2 launch: ", cudaGetErrorString(e));                                          \
    return;                                                                                                         \
  }
  RTC2L(64, 8, 8)
  TORCH_CHECK(false, "rtc2: no instantiation NT=", NT, " CS=", CS, " STG=", STG);
}

#undef RTWL

// Router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]) on wgmma.
// CTA tile: MT tokens x NC experts x one range of KBC x k-blocks; every stage brings the x tile and the hi and lo W
// tiles of one k-block (TMA, 128B swizzle), and each consumer warpgroup (64 tokens) runs the hi and the lo wgmma on the
// same x descriptor, so x is read once for both parts. The KSPL K ranges of a tile are added with fp32 red.add straight
// into the output: the tile's K range 0 CTA zeroes its output block at the start and publishes the call epoch (its
// own call counter, as rt2), the other CTAs wait for that epoch before adding (they finish long after it is published).
// tick holds one call counter per CTA and ready one epoch per tile; both belong to one (MT, NC, KSPL) configuration.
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

// generated by src/gen_wgss.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A and B from smem descriptors
template <int N> DEV void wgmma_ss(float* d, uint64_t da, uint64_t db, int acc);
template <> DEV void wgmma_ss<16>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<48>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<72>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<80>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<112>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %58, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<136>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %70, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<144>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<152>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %78, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<160>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %82, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<176>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %90, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}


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
  RTWL(128, 32, 6)
  TORCH_CHECK(false, "rtw: no instantiation for MT=", MT, " NC=", NC, " STG=", STG);
}

#undef RTWL

#define RTWS_LIST RTWL(128, 16, 6) RTWL(64, 32, 8)
// rtws (from scratch/agent_router, Oct 27): rtw with hi and lo run as one wgmma (N = 2 NC over the packed tile), so
// x is read from shared memory once instead of twice; same packed W / tick / ready / epoch protocol as rtwp.
#ifndef RTWS_LIST
#define RTWS_LIST RTWL(128, 32, 8) RTWL(128, 16, 6) RTWL(64, 32, 8)
#endif
// agent_router rtws: rtw (src/rtw.cu snapshot) with the packed hi / lo W tile used as ONE wgmma B operand of N = 2 NC
// (rows 0..NC-1 hi, NC..2NC-1 lo of the same experts): one m64n(2NC)k16 per k16 step instead of two m64nNCk16 on the
// same x A tile, so x is read from shared memory once per k16 (rtw: twice). hi and lo columns of an expert sit in the
// same thread (columns c and c + NC), folded before the split-K fp32 red.add. Packed W only: [256/NC][128][2][NC][64].
// Router GEMM for 33 <= m <= 256 (x BF16 [m, 8192], W FP32 [256, 8192] as BF16 hi + lo, out FP32 [m, 256]) on wgmma.
// CTA tile: MT tokens x NC experts x one range of KBC x k-blocks; every stage brings the x tile and the hi and lo W
// tiles of one k-block (TMA, 128B swizzle), and each consumer warpgroup (64 tokens) runs the hi and the lo wgmma on the
// same x descriptor, so x is read once for both parts. The KSPL K ranges of a tile are added with fp32 red.add straight
// into the output: the tile's K range 0 CTA zeroes its output block at the start and publishes the call epoch (its
// own call counter, as rt2), the other CTAs wait for that epoch before adding (they finish long after it is published).
// tick holds one call counter per CTA and ready one epoch per tile; both belong to one (MT, NC, KSPL) configuration.
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rtws {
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

// generated by src/gen_wgss.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A and B from smem descriptors
template <int N> DEV void wgmma_ss(float* d, uint64_t da, uint64_t db, int acc);
template <> DEV void wgmma_ss<16>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<48>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<72>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<80>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<112>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %58, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<136>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %70, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<144>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<152>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %78, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<160>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %82, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<176>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %90, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}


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
  float acc[NC];
#pragma unroll
  for (int i = 0; i < NC; i++) acc[i] = 0.f;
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
        wgmma_ss<2 * NC>(acc, make_desc(xa + k * 32), make_desc(ha + k * 32), (s | k) != 0);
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
      const int jl = j + NCH;   // the lo columns of the same experts
      if (t < m) red_v2(out + (size_t)t * 256 + e, acc[4 * j] + acc[4 * jl], acc[4 * j + 1] + acc[4 * jl + 1]);
      if (t + 8 < m) red_v2(out + (size_t)(t + 8) * 256 + e, acc[4 * j + 2] + acc[4 * jl + 2], acc[4 * j + 3] + acc[4 * jl + 3]);
    }
  }
}
}  // namespace rtws

static PFN_cuTensorMapEncodeTiled_v12000 rtws_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap rtws_map(const void* ptr, int rows, int K, int box_rows) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rtws_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// hi, lo: BF16 [256, K]; x: BF16 [m, K]; out: FP32 [m, 256]; tick: int32 [>= grid]; ready: int32 [>= tiles].
// Packed mode (lo empty): hi = [256 / NC][K / 64][2][NC][64] BF16 (hi and lo of a k-block adjacent, contiguous).
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready,
             int64_t MT, int64_t NC, int64_t KSPL, int64_t STG) {
  const int pk = lo.numel() == 0 ? 1 : 0;
  TORCH_CHECK(pk, "rtws: packed W only (lo must be empty)");
  const int m = x.size(0), K = x.size(1);
  const int KB = K / 64, KBC = KB / (int)KSPL;
  TORCH_CHECK(KB % KSPL == 0, "rtw: K must split into KSPL ranges of whole k-blocks");
  const int mtiles = (m + (int)MT - 1) / (int)MT, tiles = mtiles * (256 / (int)NC), G = tiles * (int)KSPL;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= tiles, "rtw: tick / ready too small");
  CUtensorMap xmap = rtws_map(x.data_ptr(), m, K, (int)MT);
  const int rt = m - (mtiles - 1) * (int)MT, bt = rt < (int)MT ? ((rt + 7) & ~7) : (int)MT;
  CUtensorMap xmapt = bt < (int)MT ? rtws_map(x.data_ptr(), m, K, bt) : xmap;
  CUtensorMap hmap = pk ? rtws_map(hi.data_ptr(), (int)hi.numel() / 64, 64, 2 * (int)NC) : rtws_map(hi.data_ptr(), 256, K, (int)NC);
  CUtensorMap lmap = pk ? hmap : rtws_map(lo.data_ptr(), 256, K, (int)NC);
  auto st = at::cuda::getCurrentCUDAStream();
#define RTWL(mt, nc, stg)                                                                                          \
  if (MT == mt && NC == nc && STG == stg) {                                                                         \
    using GG = rtws::Geo<mt, nc, stg>;                                                                               \
    auto kf = rtws::kern<mt, nc, stg>;                                                                               \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, (mt / 64 + 1) * 128, GG::SMEM, st>>>(xmap, hmap, lmap, out.data_ptr<float>(), (unsigned*)tick.data_ptr(),  \
                                                 (unsigned*)ready.data_ptr(), m, (int)KSPL, KBC, pk, xmapt, bt * 128); \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtw launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  RTWS_LIST
  TORCH_CHECK(false, "rtws: no instantiation for MT=", MT, " NC=", NC, " STG=", STG);
}
"""
CPP_SRC = r"""
void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI);
void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl);
"""
FUNCS = ['rtz_run', 'rtc2_run', 'rtw_run', 'rtws_run', 'ing_run', 'cpa_run', 'ldg_run', 'red_run']
RTZ = {128: [(1, 8, 8, 1, 3, 1, 0, 129), (1, 8, 8, 1, 3, 1, 0, 65), (1, 8, 8, 1, 3, 1, 0, 1), (1, 8, 8, 1, 3, 1, 0, 193), (1, 8, 8, 1, 0, 1, 0, 64), (1, 8, 8, 1, 0, 1, 0, 129), (1, 8, 8, 2, 1, 1, 0, 129), (1, 8, 8, 1, 3, 1, 0, 128), (1, 8, 8, 1, 0, 2, 0, 1), (1, 8, 8, 1, 3, 1, 1, 129), (1, 8, 8, 1, 3, 1, 3, 129), (1, 8, 8, 1, 3, 1, 7, 129), (1, 8, 8, 1, 3, 1, 11, 129), (1, 8, 8, 1, 3, 1, 12, 129)], 256: [(2, 8, 6, 2, 3, 1, 0, 129), (2, 8, 6, 2, 3, 1, 0, 65), (2, 8, 6, 2, 3, 1, 0, 1), (2, 8, 6, 2, 3, 1, 0, 193), (2, 8, 7, 2, 3, 1, 0, 129), (2, 8, 6, 2, 1, 1, 0, 129), (2, 8, 6, 1, 0, 1, 0, 129), (2, 8, 6, 2, 3, 1, 0, 128), (2, 8, 6, 2, 3, 2, 0, 1), (2, 8, 6, 2, 3, 1, 1, 129), (2, 8, 6, 2, 3, 1, 3, 129), (2, 8, 6, 2, 3, 1, 7, 129), (2, 8, 6, 2, 3, 1, 11, 129), (2, 8, 6, 2, 3, 1, 12, 129)]}
BASE = {128: [('rtc2', (64, 8, 8, 64)), ('rtc2', (64, 8, 8, 128)), ('rtws', (128, 16, 8, 6))], 256: [('rtw', (128, 32, 8, 6)), ('rtws', (64, 32, 4, 8)), ('rtwp', (128, 32, 8, 6))]}
TLC = {128: [(1, 8, 8, 1, 3, 1, 0, 129), (1, 8, 8, 1, 0, 1, 0, 64)], 256: [(2, 8, 6, 2, 3, 1, 0, 129), (2, 8, 6, 2, 3, 1, 0, 65)]}
NEAR = [(33, 128), (100, 128), (129, 256), (200, 256)]
NEAR_RTZ = {128: [(1, 8, 8, 1, 3, 1, 0, 129), (1, 8, 8, 1, 0, 1, 0, 64), (1, 8, 8, 1, 0, 1, 0, 129)], 256: [(2, 8, 6, 2, 3, 1, 0, 129), (2, 8, 6, 2, 3, 1, 0, 65), (2, 8, 6, 1, 0, 1, 0, 129)]}

_OUT = []
atexit.register(lambda: print("\n".join(["[RZ-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _inputs(m, seed, outliers, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, 8192), generator=g, device=dev)
    if outliers:
        idx = torch.randperm(8192, generator=g, device=dev)[:81]
        x[:, idx] *= 30
    pr = torch.rand((m,), generator=g, device=dev) < 0.125
    if m >= 8:
        pr[torch.randint(m, (1,), generator=g, device=dev)] = True
    cols = torch.randint(8192, (m,), generator=g, device=dev)
    sg = torch.randint(2, (m,), generator=g, device=dev) * 2 - 1
    pw = torch.randint(3, 8, (m,), generator=g, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (sg * 2.0 ** pw).float()[:, None])
    return torch.where(pr[:, None], spike, x).to(torch.bfloat16)


def _check(fn, m, w, hi, lo, dev, reps=2):
    """FP64 rel L2 < 2e-5 (normal and outlier inputs, each run `reps` times: the epoch protocol), every row < 1e-4 (judge
    row rule with the 0.1 floor), and all-one-hot inputs bitwise equal to fp32 2^p (hi + lo)."""
    worst = 0.0
    for sd in (7, 11):
        for outl in (False, True):
            x = _inputs(m, sd, outl, dev)
            ref = x.double() @ w.double().t()
            for _ in range(reps):
                out = torch.full((m, 256), float("nan"), device=dev)
                fn(x, out)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
                rows = (out.double() - ref).norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
                worst = max(worst, err)
                if not (err < 2e-5 and float(rows.max()) < 1e-4):
                    return False, f"err {err:.2e} row {float(rows.max()):.2e}"
    g = torch.Generator(device=dev).manual_seed(9)
    cols = torch.randint(8192, (m,), generator=g, device=dev)
    vals = ((torch.randint(2, (m,), generator=g, device=dev) * 2 - 1) * 2.0 ** torch.randint(3, 8, (m,), generator=g, device=dev)).float()
    xo = torch.zeros((m, 8192), device=dev)
    xo[torch.arange(m, device=dev), cols] = vals
    out = torch.full((m, 256), float("nan"), device=dev)
    fn(xo.to(torch.bfloat16), out)
    torch.cuda.synchronize()
    exp = vals[:, None] * (hi.float() + lo.float())[:, cols].t()
    if not bool(torch.equal(out, exp)):
        return False, f"one-hot not exact ({int((out != exp).sum())} mismatches)"
    return True, f"err {worst:.1e}"


def _probe(dev, w, hi, lo, t_start):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("rtz_probe_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=FUNCS,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    pr = torch.cuda.get_device_properties(dev)
    _p(f"[RZ] {pr.name} SMs {pr.multi_processor_count} compiled {time.time() - t0:.0f}s")
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    FAST = bool(os.environ.get("PROBE_FAST"))
    RR, RN = (2, 5) if FAST else (7, 31)

    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record()
                ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

    def tline(fn, tl, G, nst, reps=7):
        g = _graph(fn)
        vals = []
        for _ in range(reps):
            FL.sum(); g.replay(); torch.cuda.synchronize()
            a_ = tl[:G * nst].view(G, nst).double()
            vals.append((a_ - a_[:, 0].min()) / 1e3)
        del g
        return torch.stack(vals).median(dim=0).values

    z = torch.zeros(1, device=dev)
    gfix = _graph(lambda: z.add_(1))
    PK, SY = {}, {}

    def pk(key, f):
        if key not in PK:
            PK[key] = f()
        return PK[key]

    def sync(key):
        if key not in SY:
            SY[key] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
        return SY[key]

    def pack_rtz():   # [8 m64 tiles][128 kb][64 rows][64 k]: row 16 w + 8 h + g = (h ? lo : hi) of expert 32 tile + 8 w + g
        return torch.stack([hi.view(8, 4, 8, 128, 64), lo.view(8, 4, 8, 128, 64)], dim=2).permute(0, 4, 1, 2, 3, 5).contiguous().view(-1)

    def pack64():
        return torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)],
                           dim=2).contiguous().view(-1, 64)

    def pack_nc(nc):
        return torch.stack([hi.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3), lo.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3)],
                           dim=2).contiguous().view(-1, 64)

    emp = torch.empty(0, dtype=torch.bfloat16, device=dev)
    nol = torch.empty(0, dtype=torch.int64, device=dev)

    def runner(kind, c, tl=None):
        tl = nol if tl is None else tl
        if kind == "rtz":
            return lambda x, out: ext.rtz_run(pk("rtz", pack_rtz), x, out, *sync(("rtz",) + c), tl, *c)
        if kind == "rtc2":
            return lambda x, out: ext.rtc2_run(pk("e0", pack64), x, out, *c)
        if kind == "rtw":
            return lambda x, out: ext.rtw_run(hi, lo, x, out, *sync(("rtw",) + c), *c)
        if kind == "rtwp":
            return lambda x, out: ext.rtw_run(pk(("nc", c[1]), lambda: pack_nc(c[1])), emp, x, out, *sync(("rtwp",) + c), *c)
        if kind == "rtws":
            return lambda x, out: ext.rtws_run(pk(("nc", c[1]), lambda: pack_nc(c[1])), emp, x, out, *sync(("rtws",) + c), *c)
        raise ValueError(kind)

    def nm_of(kind, c):
        return f"{kind}{c}".replace(" ", "")

    # --- ingress micro-benchmarks (128 CTAs, 128 KB per CTA, all copies issued at t = 0; done = median / max over CTAs)
    try:
        src = torch.randint(0, 255, (96 << 20,), dtype=torch.uint8, device=dev)
        sink = torch.zeros(4, dtype=torch.int32, device=dev)
        tlm = torch.zeros(4 * 1024, dtype=torch.int64, device=dev)
        K = 128 * 1024
        mbs = []
        for sh in (1, 4, 8):
            mbs += [(f"cp.async SH{sh} plain", lambda sh=sh: ext.cpa_run(src, 128, K, K, sh, tlm, sink, 256)),
                    (f"TMA-bulk SH{sh} plain", lambda sh=sh: ext.ing_run(src, 128, K, 8, 16384, sh, -1, tlm, sink, 1)),
                    (f"LDG SH{sh} plain", lambda sh=sh: ext.ldg_run(src, 128, K, 32, sh, tlm, sink, 256))]
        mbs += [("cp.async SH8 cluster-attr1", lambda: ext.cpa_run(src, 128, K, K, 8, tlm, sink, 256 + 1024)),
                ("cp.async SH8 cluster2", lambda: ext.cpa_run(src, 128, K, K, 8, tlm, sink, 256 + 2048)),
                ("TMA-bulk SH8 cluster-attr1", lambda: ext.ing_run(src, 128, K, 8, 16384, 8, 0, tlm, sink, 1)),
                ("TMA-bulk SH4 multicast2", lambda: ext.ing_run(src, 128, K, 8, 16384, 4, 1, tlm, sink, 1)),
                ("cp.async SH8 128thr", lambda: ext.cpa_run(src, 128, K, K, 8, tlm, sink, 128)),
                ("cp.async SH8 512thr", lambda: ext.cpa_run(src, 128, K, K, 8, tlm, sink, 512))]
        line = []
        for nm, fn in mbs:
            v = tline(fn, tlm, 128, 4, reps=5)
            line.append(f"{nm} {float(v[:, 2].median()):.2f}/{float(v[:, 2].max()):.2f}")
        _p("[RZ] ingress 128KB/CTA cold done med/max us: " + " | ".join(line))
        outr = torch.zeros(4 << 20, dtype=torch.float32, device=dev)
        reds = [(f"red {p * 4 // 1024}KB/CTA S16 v4", lambda p=p: ext.red_run(outr, 128, p, 16, 0, 0, tlm)) for p in (2048, 4096, 8192)]
        gs = [_graph(fn) for _, fn in reds] + [gfix]
        tg(gs, 3)
        res = [tg(gs, 15) for _ in range(3)]
        _p("[RZ] red.add tails (graph t us): " + " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(reds)))
        del src, outr, gs
    except Exception as e:
        _p(f"[RZ] micro-benchmarks failed: {str(e)[:200]}")

    good = {}
    for m in (128, 256):
        if time.time() - t_start > 230:
            _p(f"[RZ] m={m} skipped (time)")
            continue
        named, keep = [], []
        cands = [(k, c) for k, c in BASE[m]] + [("rtz", c) for c in RTZ[m]]
        for kind, c in cands:
            nm = nm_of(kind, c)
            abl = kind == "rtz" and c[6] != 0
            try:
                fn = runner(kind, c)
                if abl:
                    xx = _inputs(m, 3, False, dev); oo = torch.empty((m, 256), device=dev); fn(xx, oo); fn(xx, oo); torch.cuda.synchronize()
                    ok, msg = True, "ablation"
                else:
                    ok, msg = _check(fn, m, w, hi, lo, dev)
            except Exception as e:
                ok, msg = False, str(e)[:120]
            if not ok:
                _p(f"[RZ] m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep += [x, out]
            named.append((nm + (" ABL" if abl else ""), _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm))
        _p(f"[RZ] == m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} [min..max])")
        for t, a, b, nm in sorted(rows):
            _p(f"[RZ] m={m} {t:5.2f} [{a:5.2f}..{b:5.2f}] {nm}")
        good[m] = [nm for t, a, b, nm in sorted(rows) if not nm.endswith("ABL")]
        del named, gs
        for c in TLC[m]:
            if time.time() - t_start > 250:
                break
            try:
                TT = (m + 127) // 128
                G = TT * (8 // c[0]) * (128 // c[1])
                tl = torch.zeros(G * 16, dtype=torch.int64, device=dev)
                x = _inputs(m, 3, False, dev)
                out = torch.empty((m, 256), device=dev)
                f = runner("rtz", c, tl)
                v = tline(lambda: f(x, out), tl, G, 16)
                names = ["start", "issued", "kb0", "loop", "rdy", "end", "epoch"]
                _p(f"[RZ] TL m={m} {nm_of('rtz', c)}: " + " ".join(f"{names[i]} {float(v[:, i].median()):.2f}/{float(v[:, i].max()):.2f}" for i in range(7))
                   + " | kb " + " ".join(f"{float(v[:, 8 + j].median()):.2f}" for j in range(8)))
            except Exception as e:
                _p(f"[RZ] TL m={m} failed: {str(e)[:100]}")
    # off-bucket m: exactness of the bucket's main rtz configs at m, timed next to the bucket's baselines
    for m, b in NEAR:
        if time.time() - t_start > 262:
            _p(f"[RZ] near m={m} skipped (time)")
            continue
        named, keep = [], []
        for kind, c in [(k, c) for k, c in BASE[b]] + [("rtz", c) for c in NEAR_RTZ[b]]:
            nm = nm_of(kind, c)
            try:
                fn = runner(kind, c)
                ok, msg = _check(fn, m, w, hi, lo, dev, reps=1)
            except Exception as e:
                ok, msg = False, str(e)[:120]
            if not ok:
                _p(f"[RZ] near m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep += [x, out]
            named.append((nm, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        if not named:
            continue
        gs = [g for _, g in named] + [gfix]
        tg(gs, 3)
        res = [tg(gs, RN) for _ in range(min(RR, 3))]
        rows = sorted((statistics.median(r[i] - r[-1] for r in res), nm) for i, (nm, _) in enumerate(named))
        _p(f"[RZ] near m={m} (bucket {b}; all exact unless FAIL above): " + " | ".join(f"{nm} {t:.2f}" for t, nm in rows))
        del named, gs
    _p(f"[RZ] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    dev = weights["qkv_gate"].device
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(dev, r, hi, lo, t_start)
    except Exception as e:
        _p(f"[RZ] probe failed: {str(e)[:300]}")
    torch.cuda.synchronize()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
