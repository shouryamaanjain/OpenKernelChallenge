"""Fused small-batch path (bs <= 8: every expert has <= 8 tokens).

Each CTA owns a contiguous range of (expert, 16-feature) pairs. For its features it runs the W13 units (one m-tile
of 8 gate + 8 up rows x full K, split over the 8 consumer warps, reduced by the reducer warp into SwiGLU features in
shared memory), then multiplies them by the matching 16-K chunks of W2 for all 4096 output rows and adds the partial
outputs into y (fp32, global) with atomics. No grid-wide handoff between W13 and W2: every CTA streams its weights
without waiting for other CTAs. The CTA that brings a token's contribution count to its total runs that token's
post-expert norm and weighted sum (and clears y for the next call).
"""

import torch
from torch.utils.cpp_extension import load_inline

FUSED_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
constexpr int NCW = 8;                        // consumer warps
constexpr int W_PROD = NCW, W_RED = NCW + 1;  // + producer, reducer (and two idle warps: setmaxnreg works per warpgroup)
constexpr int NTHREADS = (NCW + 4) * 32;
constexpr int NPART = 4;                      // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;                    // W13 unit granule: 16 rows x 128 K (1024 B codes + 128 B scales)
constexpr int STAGE = 32 * GRAN;              // ring slot / W13 unit (one m-tile x full K): 36 KB
constexpr int NSLOT = 4;
constexpr int NMT1 = 512;                     // W13 m-tiles per expert (8 gate + 8 up rows each)
constexpr int MAXB = 8;                       // tokens per call on this path
constexpr int BLK2 = 144;                     // W2f block: 16 rows x 16 K (128 B codes + 16 B scales)
constexpr int RB2 = 8 * BLK2;                 // one 16-K chunk of a 128-row block
constexpr int MAXF = 1024;                    // inter columns per CTA (features of its slices)
constexpr int MAXFP = MAXF + 8;               // row pitch (bank offset per token row)
constexpr int REG_SUPPORT = 56, REG_CONSUMER = 224;
constexpr unsigned FULL = 0xffffffffu;

struct FDesc {
  int kind;    // 0 stop, 1 W13 unit, 2 W2 slot
  int e;       // local expert
  int mt;      // W13: m-tile; W2: first 128-row block
  int nrb;     // W2: 128-row blocks in the slot
  int c0, nc;  // W2: first 16-K chunk (of the expert), chunks
  int sl;      // slice of this CTA
  int last;    // W13: last unit of its slice
};

struct FSched {
  int E;                      // active local experts
  int le[NEXP];               // active local experts, increasing
  int cnt[NEXP];              // tokens per local expert
  int tok[NEXP][MAXB];        // token of (expert, slot)
  float tw[NEXP][MAXB];       // routing weight of (expert, slot)
  int nsl;                    // slices of this CTA (0, 1 or 2)
  int sl_e[2], sl_q0[2], sl_q1[2], sl_f0[2];  // expert, pair range [q0, q1), first inter column
  int target[MAXB];           // contributions per token over all CTAs
  int ncta[NEXP];             // CTAs per active expert (index into le)
  int rt_e[64], rt_j[64];     // route r = 8 t + k: local expert (NEXP if not local) and its slot
  float rt_w[64];
  int ncomb, comb[2 * MAXB];  // tokens this CTA combines
  int early;                  // slot 0's W13 unit was requested during the routing
  int cr_n, cr_k1, cr_e[TOPK], cr_j[TOPK], cr_t[TOPK];  // combine pass: routes (expert, slot, token index)
  float cr_w[TOPK];
  float gs1[NEXP], gs2[NEXP];
  float cred[NCW][TOPK];      // combine: per-warp sums of squares per route
  FDesc pdesc[NPART];
  alignas(16) __nv_bfloat16 inter[MAXB][MAXFP];  // SwiGLU features of this CTA's slices [token][column]
};

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;
constexpr int STG_OFF = PART_OFF + NPART * NCW * 32 * 16;         // per warp 2 x [4 blocks][8 columns][16 rows] fp32
constexpr int BAR_OFF = STG_OFF + NCW * 2 * 512 * 4;
constexpr int NBARS = 2 * NSLOT + 2 * NPART + 2;  // full, empty per slot; part full / empty; slice ready
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(FDesc) + 15) / 16 * 16;
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(FSched);
static_assert(SMEM_BYTES <= 232448, "shared memory");

struct FParams {
  const __nv_bfloat16* x;
  const int* ids;
  const float* topw;
  int M, local_start;
  const uint8_t* w1;     // [32][512][36864] W13 units
  const uint8_t* w2f;    // [32][32 rb][256 c][8 m][144] W2 blocks
  const float* gs1;      // global scales x 2^7
  const float* gs2;
  const float* postw;    // 1 + post_norm_w
  float* y;              // [32][8][4096] partial expert outputs (zero between calls)
  int* tcnt;             // [8] contributions per token (zero between calls)
  const int* split;      // per %smid: cumulative share of the work (2^20 fixed point) by measured SM bandwidth
  int nsm;
  __nv_bfloat16* out;
};

#ifdef FAB
__device__ long long g_fab[132 * 8 * 8];
#define FAB_ADD(i, v) (g_fab[(blockIdx.x * 8 + warp) * 8 + (i)] += (v))
#else
#define FAB_ADD(i, v) do {} while (0)
#endif
#ifdef FTRACE
__device__ unsigned long long g_ftrace[132 * 32];
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define FTR(slot) do { g_ftrace[blockIdx.x * 32 + (slot)] = gtime(); } while (0)
#define g_ftrace_n(v) (g_ftrace[blockIdx.x * 32 + 8] = (unsigned long long)(v))
#else
#define FTR(slot) do {} while (0)
#define g_ftrace_n(v) do {} while (0)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(lane)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive_release(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bulk_red_add(float* gdst, uint32_t ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(gdst), "r"(ssrc), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void red_add(float* p, float v) {
#ifndef FDBG_NORED
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#endif
}
// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (with the 2^126 code bias, code * scale = value * 2^-7)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// one lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}

// W13 unit: this warp's K slice (granules 4 warp .. 4 warp + 3) of one m-tile, B (x rows) in registers
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                          float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * 4 * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < 4; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}

// this warp's 512-K slice of the x rows of expert e's tokens (zero columns past its count)
__device__ __forceinline__ void load_bx(const FParams& p, const FSched& S, int e, int warp, int lane, uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const bool valid = g < S.cnt[e];
  const int t = valid ? S.tok[e][g] : 0;
  const __nv_bfloat16* src = p.x + (size_t)t * HD + warp * 512 + 16 * c;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
    bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
  }
}

// W2 slot MMAs, K 128-row blocks: two chunks per iteration, every shared-memory load of the iteration issued before
// the decodes (no branches between blocks, so the blocks' chains overlap); K == 1 alternates two accumulators
template <int K>
__device__ __forceinline__ void w2_mma(const unsigned char* wp, const __nv_bfloat16* irow, int fb, int nc, int lane,
                                       float (&acc)[4][4]) {
  const int g = lane >> 2;
#pragma unroll 1
  for (int c = 0; c < nc; c += 2) {
    const bool two = c + 1 < nc;
    uint32_t b0[2], b1[2], q[2][K], sv[2][K];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int cc = two ? c + h : c;  // odd count: the last chunk is loaded twice, its second MMA skipped
      b0[h] = *reinterpret_cast<const uint32_t*>(irow + fb + 16 * cc);
      b1[h] = *reinterpret_cast<const uint32_t*>(irow + fb + 16 * cc + 8);
#pragma unroll
      for (int r = 0; r < K; r++) {
        const unsigned char* blk = wp + (r * nc + cc) * RB2;
        q[h][r] = *reinterpret_cast<const uint32_t*>(blk + lane * 4);
        sv[h][r] = *reinterpret_cast<const uint16_t*>(blk + 128 + 2 * g);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int r = 0; r < K; r++) {
        uint32_t a0, a1, a2, a3;
        dequant(q[h][r], scale2(sv[h][r], 0), scale2(sv[h][r], 1), a0, a1, a2, a3);
        if (h == 0 || two) mma16816(acc[K == 1 ? h : r], a0, a1, a2, a3, b0[h], b1[h]);
      }
    }
  }
}

// W2 slot: this warp's m-tile of each 128-row block in the slot, all of the slot's 16-K chunks, B = this CTA's inter
// features; the partial output rows are added into y
__device__ __forceinline__ void w2_slot(const FParams& p, const FSched& S, const FDesc& d, const unsigned char* sp,
                                        float* stg_base, int& wfl, int warp, int lane) {
  const int g = lane >> 2, cq = lane & 3;
  const int fb = S.sl_f0[d.sl] + 16 * (d.c0 - S.sl_q0[d.sl]) + 2 * cq;
  const __nv_bfloat16* irow = &S.inter[g][0];
  float acc[4][4];
#pragma unroll
  for (int r = 0; r < 4; r++)
#pragma unroll
    for (int k = 0; k < 4; k++) acc[r][k] = 0.f;
  const unsigned char* wp = sp + warp * BLK2;
  if (d.nrb == 4) w2_mma<4>(wp, irow, fb, d.nc, lane, acc);
  else if (d.nrb == 2) w2_mma<2>(wp, irow, fb, d.nc, lane, acc);
  else {
    w2_mma<1>(wp, irow, fb, d.nc, lane, acc);
#pragma unroll
    for (int k = 0; k < 4; k++) acc[0][k] += acc[1][k];
  }
  // y[e][block][column][128 rows]: this warp's 16 rows of each block, per token column, staged and added with one
  // bulk reduction each (the TMA unit does the fp32 adds in L2)
  const int N = S.cnt[d.e];
  const int j0 = 2 * cq, j1 = j0 + 1;
  float* stg = stg_base + (warp * 2 + (wfl & 1)) * 512;
#ifdef FAB
  const long long tf0 = clock64();
#endif
#ifndef FDBG_NOWAITR
  if (lane == 0) bulk_wait_read1();  // the bulk adds that read this buffer two flushes ago are done reading
#endif
  __syncwarp();
#pragma unroll
  for (int r = 0; r < 4; r++) {
    if (r < d.nrb) {
      stg[(r * 8 + j0) * 16 + g] = acc[r][0];
      stg[(r * 8 + j0) * 16 + g + 8] = acc[r][2];
      stg[(r * 8 + j1) * 16 + g] = acc[r][1];
      stg[(r * 8 + j1) * 16 + g + 8] = acc[r][3];
    }
  }
  fence_proxy_async_smem();
  __syncwarp();
#ifdef FDBG_NOFLUSH
  if (lane == 0 && stg[0] == 12345.f) {
#else
  if (lane == 0) {
#endif
    for (int r = 0; r < d.nrb; r++) {
      const int rb = (d.mt + r) & 31;
      for (int j = 0; j < N; j++)
        bulk_red_add(p.y + (size_t)((d.e * 32 + rb) * MAXB + j) * 128 + warp * 16, smem_u32(stg + (r * 8 + j) * 16), 64);
    }
    bulk_commit();
  }
#ifdef FAB
  if (lane == 0) FAB_ADD(7, clock64() - tf0);
#endif
  wfl++;
}

// consumers -> reducer: partial sums of a W13 unit (or the stop marker)
__device__ __forceinline__ void post(FSched& S, float4* part, uint32_t bars_s, int na, const FDesc& d, const float* acc,
                                     int warp, int lane) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (2 * NSLOT + b) * 8, pempty = bars_s + (2 * NSLOT + NPART + b) * 8;
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
  if (acc != nullptr) part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  // every lane's partial must be visible to the reducer: warp barrier, then a release arrival
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}

// the CTA's work items in order: W13 units of every slice, then the W2 slots of every slice
__device__ void producer(const FParams& p, FSched& S, FDesc* descs, uint32_t ring_s, uint32_t bars_s) {
  const uint64_t pol = l2_evict_first();
  int n = 0;
  const int skip = S.early;  // item 0 was issued by thread 0 during the routing
  auto slot_for = [&](int n_) {
    const int slot = n_ % NSLOT;
    mbar_wait(bars_s + (NSLOT + slot) * 8, ((n_ / NSLOT) & 1) ^ 1);
    return slot;
  };
  for (int s = 0; s < S.nsl; s++) {
    const int e = S.sl_e[s], m1 = 2 * S.sl_q1[s];
#pragma unroll 1
    for (int mt = 2 * S.sl_q0[s]; mt < m1; mt++, n++) {
      if (n < skip) continue;
      const int slot = slot_for(n);
      FDesc d;
      d.kind = 1; d.e = e; d.mt = mt; d.nrb = 0; d.c0 = 0; d.nc = 0; d.sl = s; d.last = mt == m1 - 1;
      descs[slot] = d;
      const uint32_t full = bars_s + slot * 8;
      mbar_expect_tx(full, STAGE);
      tma_load_ef(ring_s + slot * STAGE, p.w1 + ((size_t)e * NMT1 + mt) * STAGE, STAGE, full, pol);
    }
  }
  for (int s = 0; s < S.nsl; s++) {
    const int e = S.sl_e[s], q0 = S.sl_q0[s], q1 = S.sl_q1[s];
#pragma unroll 1
    for (int c0 = q0; c0 < q1; c0 += 32) {
      const int nc = min(32, q1 - c0);
      const int k = nc <= 8 ? 4 : nc <= 16 ? 2 : 1;  // 128-row blocks per slot (k nc chunks <= 32 blocks of 1152 B)
      const int rot = (blockIdx.x * k) & 31;         // CTAs start at different rows: spread the atomics
#pragma unroll 1
      for (int i = 0; i < 32; i += k, n++) {
        const int slot = slot_for(n);
        const int rb = (i + rot) & 31;
        FDesc d;
        d.kind = 2; d.e = e; d.mt = rb; d.nrb = k; d.c0 = c0; d.nc = nc; d.sl = s; d.last = 0;
        descs[slot] = d;
        const uint32_t full = bars_s + slot * 8;
        mbar_expect_tx(full, (uint32_t)(k * nc * RB2));
        for (int r = 0; r < k; r++)
          tma_load_ef(ring_s + slot * STAGE + r * nc * RB2, p.w2f + (((size_t)e * 32 + ((rb + r) & 31)) * 256 + c0) * RB2,
                      nc * RB2, full, pol);
      }
    }
  }
  const int slot = slot_for(n);
  descs[slot].kind = 0;
  mbar_arrive(bars_s + slot * 8);
}

__device__ void consumer(const FParams& p, FSched& S, const FDesc* descs, const unsigned char* ring, float4* part,
                         float* stg, uint32_t bars_s, int warp, int lane) {
  int n = 0, na = 0, cur_e = -1, rdy = 0, wfl = 0;
  uint4 bq[8][2];
  if (S.nsl > 0) {  // the first expert's x rows, ahead of the first weights
    cur_e = S.sl_e[0];
    load_bx(p, S, cur_e, warp, lane, bq);
  }
#ifdef FAB
  long long ta = clock64();
#endif
  for (;;) {
    const int slot = n % NSLOT;
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
    const FDesc d = descs[slot];
#ifdef FAB
    long long tb = clock64();
    if (lane == 0) FAB_ADD(d.kind == 2 ? 4 : 0, tb - ta);
#endif
    if (n == 0 && warp == 0 && lane == 0) FTR(2);
    if (d.kind == 0) break;
    if (d.kind == 1) {
      if (d.e != cur_e) {
        load_bx(p, S, d.e, warp, lane, bq);
        cur_e = d.e;
      }
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#ifdef FAB
      { const long long tc = clock64(); if (lane == 0) { FAB_ADD(1, tc - tb); FAB_ADD(3, 1); } tb = tc; }
#endif
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      post(S, part, bars_s, na++, d, acc, warp, lane);
#ifdef FAB
      { const long long tc = clock64(); if (lane == 0) FAB_ADD(2, tc - tb); }
#endif
    } else {
      if (!((rdy >> d.sl) & 1)) {
        if (warp == 0 && lane == 0 && rdy == 0) FTR(3);
        mbar_wait(bars_s + (2 * NSLOT + 2 * NPART + d.sl) * 8, 0);
        if (warp == 0 && lane == 0 && rdy == 0) FTR(4);
        rdy |= 1 << d.sl;
      }
#ifdef FAB
      tb = clock64();
#endif
#ifndef FDBG_NOW2
      w2_slot(p, S, d, ring + slot * STAGE, stg, wfl, warp, lane);
#endif
      __syncwarp();
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef FAB
      { const long long tc = clock64(); if (lane == 0) { FAB_ADD(5, tc - tb); FAB_ADD(6, 1); } }
#endif
    }
#ifdef FAB
    ta = clock64();
#endif
    n++;
  }
  if (lane == 0) bulk_wait_all();  // this warp's partial outputs are in y
  if (warp == 0 && lane == 0) FTR(5);
  FDesc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
}

// reducer warp: per W13 unit, sum the 8 warps' partials and write its 8 SwiGLU features (x 8 token columns)
__device__ void reducer(FSched& S, float4* part, uint32_t bars_s, int lane) {
  const int g = lane >> 2, c = lane & 3;
  for (int n = 0;; n++) {
    const int b = n % NPART;
    const uint32_t pfull = bars_s + (2 * NSLOT + b) * 8, pempty = bars_s + (2 * NSLOT + NPART + b) * 8;
    mbar_wait(pfull, (n / NPART) & 1);
    const FDesc d = S.pdesc[b];
    if (d.kind == 0) break;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < NCW; w++) {
      const float4 t = part[(b * NCW + w) * 32 + lane];
      v[0] += t.x; v[1] += t.y; v[2] += t.z; v[3] += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(pempty);
    const float gsc = S.gs1[d.e];
    const int col = S.sl_f0[d.sl] + 8 * (d.mt - 2 * S.sl_q0[d.sl]) + g;
    const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;
    S.inter[2 * c][col] = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
    S.inter[2 * c + 1][col] = __float2bfloat16(gb / (1.f + __expf(-gb)) * ub);
    if (d.last) {
      __syncwarp();
      if (lane == 0) mbar_arrive_release(bars_s + (2 * NSLOT + 2 * NPART + d.sl) * 8);
      if (lane == 0 && d.sl == 0) FTR(9);
    }
  }
}

// The CTA's tokens (S.comb): out = sum over a token's local routes of topw * q / rms(q), q = gs2 * y * (1 + w).
// Compact on purpose (it runs once, at the very end, with its code fetched cold): rolled loops; every route's y slice
// goes to shared memory with cp.async in one round trip, then one barrier for all sums of squares. The y rows read
// are cleared for the next call. 256 threads (the consumer warps), 16 features each.
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ void combine_all(const FParams& p, FSched& S, int tid, float* qs) {
  const int warp = tid >> 5, lane = tid & 31;
  const int f = tid * 16, rb = f >> 7, fo = f & 127;
  float pw[16];
#pragma unroll
  for (int k = 0; k < 16; k += 4) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(p.postw + f + k));
    pw[k] = v.x; pw[k + 1] = v.y; pw[k + 2] = v.z; pw[k + 3] = v.w;
  }
  // passes of whole tokens with <= 8 routes (the staging ring holds 8 rows of q)
#pragma unroll 1
  for (int k0 = 0; k0 < S.ncomb;) {
  if (tid == 0) {  // routes of tokens k0 .. k1 - 1: (expert, slot, token index)
    int nr = 0, k1 = k0;
    for (; k1 < S.ncomb; k1++) {
      const int t = S.comb[k1];
      int c = 0;
      for (int k = 0; k < TOPK; k++) c += S.rt_e[t * TOPK + k] < NEXP;
      if (nr + c > TOPK) break;
      for (int k = 0; k < TOPK; k++) {
        const int r = t * TOPK + k;
        if (S.rt_e[r] < NEXP) { S.cr_e[nr] = S.rt_e[r]; S.cr_j[nr] = S.rt_j[r]; S.cr_w[nr] = S.rt_w[r]; S.cr_t[nr] = k1; nr++; }
      }
      p.tcnt[t] = 0;
    }
    S.cr_n = nr;
    S.cr_k1 = k1;
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  if (tid == 0) FTR(12);
  const int nr = S.cr_n, k1 = S.cr_k1;
#pragma unroll 1
  for (int i = 0; i < nr; i++) {
    const float* yr = p.y + (size_t)((S.cr_e[i] * 32 + rb) * MAXB + S.cr_j[i]) * 128 + fo;
#pragma unroll 1
    for (int k = 0; k < 4; k++) cp_async16(smem_u32(qs + i * HD + f + 4 * k), yr + 4 * k);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll 1
  for (int i = 0; i < nr; i++) {
    float* yr = p.y + (size_t)((S.cr_e[i] * 32 + rb) * MAXB + S.cr_j[i]) * 128 + fo;
    float* q = qs + i * HD + f;
    const float gsc = S.gs2[S.cr_e[i]];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 16; k++) {
      const float v = q[k] * gsc * pw[k];
      q[k] = v;
      ss += v * v;
    }
#pragma unroll 1
    for (int k = 0; k < 4; k++) __stcg(reinterpret_cast<float4*>(yr) + k, make_float4(0.f, 0.f, 0.f, 0.f));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) S.cred[warp][i] = ss;
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  if (tid == 0) FTR(13);
#pragma unroll 1
  for (int k = k0; k < k1; k++) {
    float acc[16];
#pragma unroll
    for (int u = 0; u < 16; u++) acc[u] = 0.f;
#pragma unroll 1
    for (int i = 0; i < nr; i++) {
      if (S.cr_t[i] != k) continue;
      float tot = 0.f;
#pragma unroll 1
      for (int w = 0; w < NCW; w++) tot += S.cred[w][i];
      const float sc = S.cr_w[i] * rsqrtf(tot * (1.f / HD) + 1e-8f);
      const float* q = qs + i * HD + f;
#pragma unroll
      for (int u = 0; u < 16; u++) acc[u] += sc * q[u];
    }
    uint32_t pk[8];
#pragma unroll
    for (int u = 0; u < 8; u++)
      pk[u] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16(acc[2 * u])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(acc[2 * u + 1])) << 16);
    uint4* o = reinterpret_cast<uint4*>(p.out + (size_t)S.comb[k] * HD + f);
    o[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    o[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
  }
  k0 = k1;
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // S.cr_*, S.cred and the staged rows are reused
  }
}

__global__ void __launch_bounds__(NTHREADS, 1) fused_kernel(const FParams p) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  float* stg = reinterpret_cast<float*>(smem + STG_OFF);
  FDesc* descs = reinterpret_cast<FDesc*>(smem + DESC_OFF);
  FSched& S = *reinterpret_cast<FSched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  const int np = p.M * TOPK;  // <= 64
  if (tid == 0) FTR(0);
  if (warp == 0) {
    // routing ids first (their DRAM round trip overlaps the barrier set-up)
    const int r0 = lane, r1 = lane + 32;
    int e0 = NEXP, e1 = NEXP;
    float w0 = 0.f, w1 = 0.f;
    if (r0 < np) { const int v = __ldg(p.ids + r0) - p.local_start; if ((unsigned)v < (unsigned)NEXP) e0 = v; w0 = __ldg(p.topw + r0); }
    if (r1 < np) { const int v = __ldg(p.ids + r1) - p.local_start; if ((unsigned)v < (unsigned)NEXP) e1 = v; w1 = __ldg(p.topw + r1); }
    const float gs1v = __ldg(p.gs1 + lane), gs2v = __ldg(p.gs2 + lane);
    if (lane == 0) {
      for (int s = 0; s < NSLOT; s++) {
        mbar_init(bars_s + s * 8, 1);
        mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      }
      for (int i = 0; i < NPART; i++) {
        mbar_init(bars_s + (2 * NSLOT + i) * 8, NCW);
        mbar_init(bars_s + (2 * NSLOT + NPART + i) * 8, 1);
      }
      mbar_init(bars_s + (2 * NSLOT + 2 * NPART) * 8, 1);
      mbar_init(bars_s + (2 * NSLOT + 2 * NPART + 1) * 8, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    S.cnt[lane] = 0;
    S.ncta[lane] = 0;
    if (lane < MAXB) S.target[lane] = 0;
    S.gs1[lane] = gs1v;
    S.gs2[lane] = gs2v;
    __syncwarp();
    // per local expert, its routes in token order: routes 0..31, then 32..63 (rank among equal experts by lane)
    {
      const unsigned m = __match_any_sync(FULL, e0);
      const int rank = __popc(m & ((1u << lane) - 1));
      if (e0 < NEXP) { S.tok[e0][rank] = r0 / TOPK; S.tw[e0][rank] = w0; }
      if (e0 < NEXP && rank == 0) S.cnt[e0] = __popc(m);
      S.rt_e[r0] = e0; S.rt_j[r0] = rank; S.rt_w[r0] = w0;
    }
    __syncwarp();
    {
      const unsigned m = __match_any_sync(FULL, e1);
      const int rank = __popc(m & ((1u << lane) - 1));
      const int base = e1 < NEXP ? S.cnt[e1] : 0;
      __syncwarp();
      if (e1 < NEXP) { S.tok[e1][base + rank] = r1 / TOPK; S.tw[e1][base + rank] = w1; }
      if (e1 < NEXP && rank == 0) S.cnt[e1] = base + __popc(m);
      S.rt_e[r1] = e1; S.rt_j[r1] = base + rank; S.rt_w[r1] = w1;
    }
    __syncwarp();
    const int c = S.cnt[lane];
    const unsigned act = __ballot_sync(FULL, c > 0);
    const int E = __popc(act);
    if (c > 0) S.le[__popc(act & ((1u << lane) - 1))] = lane;
    __syncwarp();
    // this CTA's pairs [p0, p1) of the 256 E (expert, 16-feature) pairs
    const int P = 256 * E;
    if (lane == 0) {
      S.E = E;
      S.early = 0;
      S.ncomb = 0;
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      // this SM's share of the work in proportion to its measured streaming bandwidth (SMs differ systematically)
      const int p0 = (int)(((long long)P * __ldg(p.split + smid)) >> 20), p1 = (int)(((long long)P * __ldg(p.split + smid + 1)) >> 20);
      int nsl = 0;
      if (p1 > p0) {
        const int i0 = p0 / 256, i1 = (p1 - 1) / 256;
        S.sl_e[0] = S.le[i0]; S.sl_q0[0] = p0 - 256 * i0; S.sl_q1[0] = min(p1, 256 * (i0 + 1)) - 256 * i0;
        S.sl_f0[0] = 0;
        nsl = 1;
        if (i1 > i0) {
          S.sl_e[1] = S.le[i1]; S.sl_q0[1] = 0; S.sl_q1[1] = p1 - 256 * i1;
          S.sl_f0[1] = 16 * (S.sl_q1[0] - S.sl_q0[0]);
          nsl = 2;
        }
        // the first weights now, ahead of the rest of the set-up (the producer's code is still cold)
        FDesc d;
        d.kind = 1; d.e = S.sl_e[0]; d.mt = 2 * S.sl_q0[0]; d.nrb = 0; d.c0 = 0; d.nc = 0; d.sl = 0;
        d.last = d.mt == 2 * S.sl_q1[0] - 1;
        descs[0] = d;
        mbar_expect_tx(bars_s, STAGE);
        tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE, STAGE, bars_s, l2_evict_first());
        S.early = 1;
      }
      S.nsl = nsl;
    }
    // contributions per token: the CTAs (SMs) whose range overlaps each of its experts
    for (int sm = lane; sm < p.nsm; sm += 32) {
      const int q0 = (int)(((long long)P * __ldg(p.split + sm)) >> 20), q1 = (int)(((long long)P * __ldg(p.split + sm + 1)) >> 20);
      if (q1 > q0)
        for (int i = q0 / 256; i <= (q1 - 1) / 256; i++) atomicAdd(&S.ncta[i], 1);
    }
    __syncwarp();
    if (lane < E) {
      const int e = S.le[lane], ncta = S.ncta[lane];
      for (int j = 0; j < S.cnt[e]; j++) atomicAdd(&S.target[S.tok[e][j]], ncta);
    }
    // a token with no local route: its output row is zero (written by CTA t)
    if (b < p.M) {
      const unsigned loc = __ballot_sync(FULL, (r0 >> 3) == b ? e0 < NEXP : (r1 >> 3) == b ? e1 < NEXP : false);
      if (loc == 0) {
        uint4* o = reinterpret_cast<uint4*>(p.out + (size_t)b * HD);
        for (int i = lane; i < HD / 8; i += 32) o[i] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  __syncthreads();
  if (tid == 0) FTR(1);
#ifdef FTRACE
  if (tid == 0) {
    g_ftrace[blockIdx.x * 32 + 16] = S.nsl;
    g_ftrace[blockIdx.x * 32 + 17] = S.nsl > 0 ? S.sl_q1[0] - S.sl_q0[0] + (S.nsl > 1 ? S.sl_q1[1] - S.sl_q0[1] : 0) : 0;
    g_ftrace[blockIdx.x * 32 + 18] = S.nsl > 0 ? S.cnt[S.sl_e[0]] : 0;
    g_ftrace[blockIdx.x * 32 + 19] = S.nsl > 1 ? S.cnt[S.sl_e[1]] : 0;
    g_ftrace[blockIdx.x * 32 + 20] = S.nsl > 0 ? S.sl_e[0] : 0;
  }
#endif
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s);
      __syncwarp();
    } else if (warp == W_RED) {
      reducer(S, part, bars_s, lane);
    } else if (warp == W_RED + 1) {
      for (int i = lane; i < HD * 4 / 128; i += 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char*>(p.postw) + i * 128));
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
    consumer(p, S, descs, ring, part, stg, bars_s, warp, lane);
    // this warp's bulk additions to y are complete (consumer end); make them visible GPU-wide before counting
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __threadfence();
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (tid == 0) FTR(6);
    if (warp == 0) {
      // one (slice, token) contribution per lane, all counted at once; the last contributor of a token combines it
      int k = lane, t = -1;
      for (int s = 0; s < S.nsl; s++) {
        const int e = S.sl_e[s];
        if (t < 0 && k < S.cnt[e]) t = S.tok[e][k];
        if (t < 0) k -= S.cnt[e];
      }
      bool last = false;
      if (t >= 0) last = atomicAdd(p.tcnt + t, 1) + 1 == S.target[t];
      const unsigned lm = __ballot_sync(FULL, last);
      if (last) S.comb[__popc(lm & ((1u << lane) - 1))] = t;
      if (lane == 0) S.ncomb = __popc(lm);
      __threadfence();
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
#ifndef FDBG_NOCOMB
    if (tid == 0 && S.ncomb > 0) FTR(10);
    combine_all(p, S, tid, reinterpret_cast<float*>(ring));
    if (tid == 0 && S.ncomb > 0) FTR(11);
#else
    if (tid == 0) for (int i = 0; i < S.ncomb; i++) p.tcnt[S.comb[i]] = 0;
#endif
    if (tid == 0) { FTR(7); g_ftrace_n(S.ncomb); }
  }
}

}  // namespace

void fused_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                   torch::Tensor w2f, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor y,
                   torch::Tensor tcnt, torch::Tensor split, torch::Tensor out, int64_t grid) {
  FParams p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = (int)local_start;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2f = w2f.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.y = y.data_ptr<float>();
  p.tcnt = tcnt.data_ptr<int>();
  p.split = split.data_ptr<int>();
  p.nsm = (int)split.numel() - 1;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    init = true;
  }
  fused_kernel<<<(int)grid, NTHREADS, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
}

// prepare(): every SM streams the same bytes through a 4 x 36 KB TMA ring at once; per SM: %smid and elapsed ns
__global__ void __launch_bounds__(64, 1) calib_kernel(const uint8_t* buf, long long per_cta, long long* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = smem_u32(sm), bars = base + NSLOT * STAGE;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (NSLOT + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int n = (int)(per_cta / STAGE);
  const uint8_t* my = buf + (long long)blockIdx.x * per_cta;
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  if (warp == 1 && lane == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < n; i++) {
      if (i >= NSLOT) mbar_wait(bars + (NSLOT + s) * 8, ph ^ 1);
      mbar_expect_tx(bars + s * 8, STAGE);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(base + s * STAGE), "l"(my + (long long)i * STAGE), "r"(STAGE), "r"(bars + s * 8) : "memory");
      if (++s == NSLOT) { s = 0; ph ^= 1; }
    }
  } else if (warp == 0) {
    int s = 0, ph = 0;
    for (int i = 0; i < n; i++) {
      mbar_wait(bars + s * 8, ph);
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + (NSLOT + s) * 8);
      if (++s == NSLOT) { s = 0; ph ^= 1; }
    }
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (lane == 0) {
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      out[blockIdx.x * 2] = smid;
      out[blockIdx.x * 2 + 1] = (long long)(t1 - t0);
    }
  }
}
void sm_calib(torch::Tensor buf, int64_t per_cta, torch::Tensor out, int64_t grid) {
  const int smem = NSLOT * STAGE + 2 * NSLOT * 8;
  cudaFuncSetAttribute(calib_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  calib_kernel<<<(int)grid, 64, smem, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<uint8_t>(), per_cta,
                                                                          reinterpret_cast<long long*>(out.data_ptr()));
}
"""

FTRACE_CU = r"""
torch::Tensor get_ftrace() {
  auto t = torch::empty({132 * 32}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_ftrace, sizeof(unsigned long long) * 132 * 32, 0, cudaMemcpyDeviceToDevice);
  return t;
}
"""

FAB_CU = r"""
torch::Tensor get_fab() {
  auto t = torch::empty({132 * 8 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_fab, sizeof(long long) * 132 * 8 * 8, 0, cudaMemcpyDeviceToDevice);
  return t;
}
void clear_fab() { static long long z[132 * 8 * 8] = {0}; cudaMemcpyToSymbol(g_fab, z, sizeof(z)); }
"""

FUSED_CPP = """
void fused_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                   torch::Tensor w2f, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor y,
                   torch::Tensor tcnt, torch::Tensor split, torch::Tensor out, int64_t grid);
void sm_calib(torch::Tensor buf, int64_t per_cta, torch::Tensor out, int64_t grid);
"""

_fext = None
FEXTRA = []


def fmodule():
    global _fext
    if _fext is None:
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + FEXTRA
        tr = "-DFTRACE" in FEXTRA
        fab = "-DFAB" in FEXTRA
        _fext = load_inline("muse_moe_fused1" + "".join(f.replace("-D", "_").replace("=", "") for f in FEXTRA),
                            cpp_sources=FUSED_CPP + ("torch::Tensor get_ftrace();" if tr else "") + ("torch::Tensor get_fab();void clear_fab();" if fab else ""),
                            cuda_sources=FUSED_SRC + (FTRACE_CU if tr else "") + (FAB_CU if fab else ""),
                            functions=["fused_forward", "sm_calib"] + (["get_ftrace"] if tr else []) + (["get_fab", "clear_fab"] if fab else []),
                            extra_cuda_cflags=flags, verbose=False)
    return _fext


def repack_w2f(w, sf, e5m3, place):
    """W2 of one expert: w uint8 [4096, 2048], sf e4m3 [4096, 256] -> uint8 [32 rb, 256 c, 8 m, 144]: block
    (rb, c, m) = rows 128 rb + 16 m + [0, 16), K [16 c, 16 c + 16): 128 B codes (lane l = 4 g + q: its 8 codes of
    the mma k-step, rows g and g + 8, K 16 c + 2 q + {0, 1, 8, 9}, bit positions as the W13 units') + 16 B scales
    (E5M3 of sf * 2^7) [g][rows g, g + 8]."""
    dev = w.device
    R, K = 4096, 4096
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, K).to(torch.int64)
    sfv = sf.float()
    codes = torch.where((sfv < 0).repeat_interleave(16, dim=1), codes ^ 8, codes)
    codes = torch.where((sfv == 0).repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
    sbytes = e5m3(sfv.abs()).to(torch.int64)
    lane = torch.arange(32, device=dev)
    g, q = lane // 4, lane % 4
    rb = torch.arange(32, device=dev).view(32, 1, 1, 1)
    c = torch.arange(256, device=dev).view(1, 256, 1, 1)
    m = torch.arange(8, device=dev).view(1, 1, 8, 1)
    rg = 128 * rb + 16 * m + g.view(1, 1, 1, 32)
    rh = rg + 8
    kb = 16 * c + 2 * q.view(1, 1, 1, 32)
    word = (place(codes[rg, kb], 6, 7, 8, 15) | place(codes[rg, kb + 1], 22, 23, 24, 31)
            | place(codes[rh, kb], 28, 29, 30, 5) | place(codes[rh, kb + 1], 12, 13, 14, 21)
            | place(codes[rg, kb + 8], 25, 26, 27, 2) | place(codes[rg, kb + 9], 9, 10, 11, 18)
            | place(codes[rh, kb + 8], 4, 0, 1, 3) | place(codes[rh, kb + 9], 20, 16, 17, 19))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)  # [32, 256, 8, 32]
    code_bytes = word.contiguous().view(torch.uint8).view(32, 256, 8, 128)
    gg = torch.arange(8, device=dev).view(1, 1, 1, 8, 1)
    hh = torch.arange(2, device=dev).view(1, 1, 1, 1, 2)
    srow = (128 * torch.arange(32, device=dev).view(32, 1, 1, 1, 1) + 16 * torch.arange(8, device=dev).view(1, 1, 8, 1, 1)
            + gg + 8 * hh)
    sc = sbytes[srow, torch.arange(256, device=dev).view(1, 256, 1, 1, 1)].to(torch.uint8)  # [32, 256, 8, 8, 2]
    scale_bytes = sc.contiguous().view(32, 256, 8, 16)
    return torch.cat([code_bytes, scale_bytes], dim=-1).contiguous()


def sm_split(device, reps=6, per_kb=1152):
    """Per-%smid share of the work by measured streaming bandwidth (all SMs streaming at once): a hardware property
    of this GPU (SMs in less populated GPCs get ~25% more DRAM bandwidth), measured once in prepare().
    Returns int32 [nsm + 1]: cumulative shares in 2^20 fixed point, indexed by %smid."""
    m = fmodule()
    grid = torch.cuda.get_device_properties(device).multi_processor_count
    per = per_kb * 1024
    buf = torch.randint(0, 256, (grid * per,), dtype=torch.uint8, device=device)
    flush = torch.empty(64 << 20, dtype=torch.float32, device=device)
    out = torch.zeros(grid * 2, dtype=torch.int64, device=device)
    bw = {}
    for _ in range(reps):
        flush.fill_(1.0)
        m.sm_calib(buf, per, out, grid)
        torch.cuda.synchronize()
        o = out.view(grid, 2).cpu().tolist()
        for smid, ns in o:
            bw.setdefault(int(smid), []).append(per / max(ns, 1))
    del buf, flush
    nsm = max(bw) + 1
    w = [sorted(bw[s])[len(bw[s]) // 2] if s in bw else 0.0 for s in range(nsm)]
    tot = sum(w)
    cum, acc = [], 0.0
    for s in range(nsm):
        cum.append(int(round(acc / tot * (1 << 20))))
        acc += w[s]
    cum.append(1 << 20)
    return torch.tensor(cum, dtype=torch.int32, device=device), w
