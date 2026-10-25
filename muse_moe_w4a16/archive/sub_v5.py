# okc: problem=muse_moe_w4a16
"""Routed experts (NVFP4 weights, BF16 activations) in one persistent CUDA kernel.

One CTA per SM: a producer warp streams weight stages (36 KB each) with TMA bulk copies into a 4-slot
shared-memory ring, and 8 consumer warps decode E2M1 with shifts and masks (the bf16 exponent bias is
folded into the block scale) and run mma.sync m16n8k16 (weights as A, tokens as N, FP32 accumulators).

Work is a queue of units, handed out dynamically: a unit is MT m-tiles (16 weight rows each) of one
expert over the full K, for one chunk of up to 32 of its tokens. All W13 units come first (experts
heaviest first), then all W2 units; a W2 unit waits on its expert's W13 completion counter, while the
producer keeps streaming. Inside a stage the 8 consumer warps split K; partial sums meet in shared
memory and the last warp to arrive runs the epilogue: SwiGLU into `inter`, or the post-expert scale
(1 + w), BF16 rounding and per-pair sums of squares. A grid barrier then precedes the normalized
weighted sum over each token's experts.

prepare() repacks the weights losslessly: per (m-tile, 512-wide K piece) 4 KB of codes laid out so a
lane's 32-bit word holds its 8 E2M1 codes of one mma k-step in decode-friendly bit positions, and
512 B of block scales re-encoded as E5M3 of sf * 2^7 (exact).
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
constexpr int NCW = 8;                       // consumer warps
constexpr int NTHREADS = (NCW + 1) * 32;     // + producer warp
constexpr int PIECE = 4608;                  // one m-tile x 512 K: 4096 B codes + 512 B scales
constexpr int STAGE = 8 * PIECE;             // 36 KB: one ring slot
constexpr int NSLOT = 4;
constexpr int NRED = 2;
constexpr int RED_FLOATS = 4 * 4 * 4 * 32;   // [MT<=4][NT<=4][4][32 lanes]
constexpr int MAXM = 1024;
constexpr int MAXPAIRS = MAXM * TOPK;
constexpr int CHUNK = 32;                    // tokens per unit (4 n-tiles)
constexpr int NMT1 = 512, NMT2 = 256;        // m-tiles per expert: W13 (8 gate + 8 up rows each), W2
constexpr unsigned FULL = 0xffffffffu;

// control words in global memory (zero between calls)
constexpr int C_QUEUE = 0, C_DONE1 = 1, C_BAR = 40;

struct Desc {
  int kind;   // 0 stop, 1 W13, 2 W2
  int e, a, mt0, mt, nt, st, col0, ncols, pad;
};

struct Sched {
  int cnt[NEXP];
  int off[NEXP + 1];
  int order[NEXP];
  int nch[NEXP];
  int mtv[NEXP];
  int ub1[NEXP + 1];
  int ub2[NEXP + 1];
  int wcnt[NCW][NEXP];
  int wpos[NCW][NEXP];
  int n_active, total1, total2;
  int red_cnt[NRED];
  int red_done[NRED];
  int ready[NEXP];
  unsigned short pairs[MAXPAIRS];
};

constexpr int RING_OFF = 0;
constexpr int RED_OFF = RING_OFF + NSLOT * STAGE;
constexpr int BAR_OFF = RED_OFF + NRED * RED_FLOATS * 4;
constexpr int DESC_OFF = BAR_OFF + 3 * NSLOT * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* topw;
  int M, local_start;
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;
  __nv_bfloat16* zbuf;
  float* ss;
  __nv_bfloat16* out;
  int* ctrl;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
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
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void red_add_shared(uint32_t addr, float v) {
  asm volatile("red.shared.add.f32 [%0], %1;" ::"r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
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
// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (with the 2^126 code bias,
// code * scale = value * 2^-7)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled.
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2((q << 3) & 0x81C081C0u, Sh);
  a2 = hmul2((q << 6) & 0x81C081C0u, Sg);
  a3 = hmul2(((q >> 3) & 0x01800180u) | ((q >> 7) & 0x00400040u) | ((q << 1) & 0x80008000u), Sh);
}

__device__ void grid_barrier(int* ctrl) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile int* vgen = ctrl + C_BAR + 1;
    const int gen = *vgen;
    __threadfence();
    if (atomicAdd(ctrl + C_BAR, 1) == (int)gridDim.x - 1) {
      atomicExch(ctrl + C_BAR, 0);
      __threadfence();
      atomicAdd(ctrl + C_BAR + 1, 1);
    } else {
      while (*vgen == gen) __nanosleep(32);
    }
    __threadfence();
  }
  __syncthreads();
}

// warp 0: expert order (heaviest first), pair-list offsets, unit prefix sums
__device__ void build_order(Sched& S, int lane) {
  const int n = S.cnt[lane];
  const int key = (n << 5) | (31 - lane);
  int rank = 0;
#pragma unroll 8
  for (int k = 0; k < 32; k++) rank += __shfl_sync(FULL, key, k) > key;
  const int n_active = __popc(__ballot_sync(FULL, n > 0));
  if (n > 0) S.order[rank] = lane;
  int incl = n;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  S.off[lane] = incl - n;
  if (lane == 31) S.off[NEXP] = incl;
  __syncwarp();
  int nch = 0, mt = 1, u1 = 0, u2 = 0;
  if (lane < n_active) {
    const int ne = S.cnt[S.order[lane]];
    nch = (ne + CHUNK - 1) / CHUNK;
    const int csz = (ne + nch - 1) / nch;
    const int ntm = (csz + 7) / 8;
    mt = ntm == 1 ? 1 : (ntm == 2 ? 2 : 4);
    u1 = (NMT1 / mt) * nch;
    u2 = (NMT2 / mt) * nch;
  }
  int i1 = u1, i2 = u2;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t1 = __shfl_up_sync(FULL, i1, d);
    const int t2 = __shfl_up_sync(FULL, i2, d);
    if (lane >= d) { i1 += t1; i2 += t2; }
  }
  S.nch[lane] = nch;
  S.mtv[lane] = mt;
  S.ub1[lane] = i1 - u1;
  S.ub2[lane] = i2 - u2;
  if (lane == 31) {
    S.ub1[NEXP] = i1;
    S.ub2[NEXP] = i2;
    S.total1 = i1;
    S.total2 = i2;
    S.n_active = n_active;
  }
}

// consumer warps: per-expert pair lists in token order (deterministic, identical in every CTA)
__device__ void build_pairs(Sched& S, const Params& p, int warp, int lane) {
  const int npairs = p.M * TOPK;
  const int seg = ((npairs + NCW - 1) / NCW + 31) / 32 * 32;
  const int beg = warp * seg, end = min(npairs, beg + seg);
  S.wcnt[warp][lane] = 0;
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    int e = NEXP;
    if (i < end) {
      const int le = p.ids[i] - p.local_start;
      if ((unsigned)le < (unsigned)NEXP) e = le;
    }
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[warp][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  {
    int base = S.off[lane];
    for (int w = 0; w < warp; w++) base += S.wcnt[w][lane];
    S.wpos[warp][lane] = base;
  }
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    int e = NEXP;
    if (i < end) {
      const int le = p.ids[i] - p.local_start;
      if ((unsigned)le < (unsigned)NEXP) e = le;
    }
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP) {
      const int rank = __popc(m & ((1u << lane) - 1));
      S.pairs[S.wpos[warp][e] + rank] = (unsigned short)i;
    }
    __syncwarp();
    if (e < NEXP && lane == __ffs(m) - 1) S.wpos[warp][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}

__device__ __forceinline__ void decode_unit(const Sched& S, int u, Desc& d) {
  int r;
  const int* ub;
  if (u < S.total1) { d.kind = 1; r = u; ub = S.ub1; }
  else if (u < S.total1 + S.total2) { d.kind = 2; r = u - S.total1; ub = S.ub2; }
  else { d.kind = 0; return; }
  int lo = 0, hi = S.n_active - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (ub[mid] <= r) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  d.a = a;
  d.e = S.order[a];
  const int nch = S.nch[a];
  d.mt = S.mtv[a];
  r -= ub[a];
  const int grp = r / nch, ch = r - grp * nch;
  d.mt0 = grp * d.mt;
  const int n = S.cnt[d.e];
  d.col0 = ch * n / nch;
  d.ncols = (ch + 1) * n / nch - d.col0;
  d.nt = (d.ncols + 7) >> 3;
  d.st = 0;
}

__device__ void producer(const Params& p, const Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s) {
  int u = blockIdx.x;
  int u_nx = gridDim.x + atomicAdd(p.ctrl + C_QUEUE, 1);
  int n = 0;
  for (;;) {
    Desc d;
    decode_unit(S, u, d);
    const int nst = d.kind ? d.mt : 1;
    for (int st = 0; st < nst; st++, n++) {
      const int slot = n % NSLOT;
      const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
                     descb = bars_s + (2 * NSLOT + slot) * 8;
      mbar_wait(empty, ((n / NSLOT) & 1) ^ 1);
      d.st = st;
      descs[slot] = d;
      mbar_arrive(descb);
      if (d.kind == 0) break;
      mbar_expect_tx(full, STAGE);
      const int pps = 8 / d.mt;
      const uint8_t* src = (d.kind == 1 ? p.w1 + ((size_t)d.e * NMT1 + d.mt0) * STAGE
                                         : p.w2 + ((size_t)d.e * NMT2 + d.mt0) * STAGE) +
                           (size_t)st * pps * PIECE;
      for (int i = 0; i < d.mt; i++)
        tma_load(ring_s + slot * STAGE + i * pps * PIECE, src + (size_t)i * STAGE, pps * PIECE, full);
    }
    if (d.kind == 0) break;
    u = u_nx;
    u_nx = gridDim.x + atomicAdd(p.ctrl + C_QUEUE, 1);
  }
}

template <int MT, int NT, bool G2>
__device__ __forceinline__ void stage_compute(const Params& p, const Sched& S, const Desc& d, const unsigned char* st_smem,
                                              uint32_t full, uint32_t parity, int warp, int lane, bool reuse,
                                              uint4 (&bq)[(8 / MT) * NT][2], float (&acc)[MT][NT][4]) {
  constexpr int PPS = 8 / MT, CPW = 8 / MT;
  const int g = lane >> 2, c = lane & 3;
  const int pp = warp / MT, jj0 = (warp % MT) * CPW;
  if (!reuse) {
    const int kbase = (d.st * PPS + pp) * 512 + jj0 * 64 + 16 * c;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int col = nt * 8 + g;
      const bool valid = col < d.ncols;
      const int pair = valid ? (int)S.pairs[S.off[d.e] + d.col0 + col] : 0;
      const __nv_bfloat16* src = G2 ? p.inter + (size_t)pair * HD + kbase : p.x + (size_t)(pair >> 3) * HD + kbase;
#pragma unroll
      for (int jj = 0; jj < CPW; jj++) {
        if (valid) {
          if (G2) {
            bq[jj * NT + nt][0] = __ldcg(reinterpret_cast<const uint4*>(src + jj * 64));
            bq[jj * NT + nt][1] = __ldcg(reinterpret_cast<const uint4*>(src + jj * 64 + 8));
          } else {
            bq[jj * NT + nt][0] = __ldg(reinterpret_cast<const uint4*>(src + jj * 64));
            bq[jj * NT + nt][1] = __ldg(reinterpret_cast<const uint4*>(src + jj * 64 + 8));
          }
        } else {
          bq[jj * NT + nt][0] = make_uint4(0, 0, 0, 0);
          bq[jj * NT + nt][1] = make_uint4(0, 0, 0, 0);
        }
      }
    }
  }
  if (d.st == 0) {
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int k = 0; k < 4; k++) acc[i][nt][k] = 0.f;
  }
  mbar_wait(full, parity);
  // scale words: CPW chunks x 2 bytes per m-tile
  uint32_t sw[MT][CPW / 2];
#pragma unroll
  for (int i = 0; i < MT; i++) {
    const unsigned char* sp = st_smem + (i * PPS + pp) * PIECE + 4096 + lane * 16 + jj0 * 2;
    if constexpr (CPW == 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(sp);
      sw[i][0] = v.x; sw[i][1] = v.y; sw[i][2] = v.z; sw[i][3] = v.w;
    } else if constexpr (CPW == 4) {
      const uint2 v = *reinterpret_cast<const uint2*>(sp);
      sw[i][0] = v.x; sw[i][1] = v.y;
    } else {
      sw[i][0] = *reinterpret_cast<const uint32_t*>(sp);
    }
  }
#pragma unroll
  for (int jj = 0; jj < CPW; jj++) {
    uint4 q4[MT];
    uint32_t Sg[MT], Sh[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      q4[i] = *reinterpret_cast<const uint4*>(st_smem + (i * PPS + pp) * PIECE + (jj0 + jj) * 512 + lane * 16);
      Sg[i] = scale2(sw[i][jj >> 1], (jj & 1) * 2);
      Sh[i] = scale2(sw[i][jj >> 1], (jj & 1) * 2 + 1);
    }
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int i = 0; i < MT; i++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4[i], s), Sg[i], Sh[i], a0, a1, a2, a3);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          const uint4& b = bq[jj * NT + nt][s >> 1];
          mma16816(acc[i][nt], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        }
      }
    }
  }
}

template <int MT, int NT, bool G2>
__device__ __forceinline__ void unit_finish(const Params& p, Sched& S, const Desc& d, float* red, int ucount, int lane,
                                            float (&acc)[MT][NT][4]) {
  const int rb = ucount % NRED, gen = ucount / NRED;
  float* rbuf = red + rb * RED_FLOATS;
  const uint32_t rbuf_s = smem_u32(rbuf);
  while (*reinterpret_cast<volatile int*>(&S.red_done[rb]) != gen) {
  }
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int k = 0; k < 4; k++) red_add_shared(rbuf_s + ((((i * 4 + nt) * 4 + k) * 32) + lane) * 4, acc[i][nt][k]);
  __threadfence_block();
  __syncwarp();
  int last = 0;
  if (lane == 0) last = atomicAdd(&S.red_cnt[rb], 1) == (gen + 1) * NCW - 1;
  last = __shfl_sync(FULL, last, 0);
  if (!last) return;
  __threadfence_block();
  float v[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int k = 0; k < 4; k++) {
        volatile float* q = rbuf + (((i * 4 + nt) * 4 + k) * 32) + lane;
        v[i][nt][k] = *q;
        *q = 0.f;
      }
  __threadfence_block();
  __syncwarp();
  if (lane == 0) *reinterpret_cast<volatile int*>(&S.red_done[rb]) = gen + 1;

  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  if (!G2) {
    const float gsc = p.gs1[d.e];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int ca = nt * 8 + 2 * c, cb = ca + 1;
      const int pa = ca < d.ncols ? (int)S.pairs[base + ca] : -1;
      const int pb = cb < d.ncols ? (int)S.pairs[base + cb] : -1;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int f = 8 * (d.mt0 + i) + g;
        const float ga = v[i][nt][0] * gsc, gb = v[i][nt][1] * gsc;
        const float ua = v[i][nt][2] * gsc, ub = v[i][nt][3] * gsc;
        if (pa >= 0) p.inter[(size_t)pa * HD + f] = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
        if (pb >= 0) p.inter[(size_t)pb * HD + f] = __float2bfloat16(gb / (1.f + __expf(-gb)) * ub);
      }
      if (d.mt0 == 0 && g == 0) {
        if (pa >= 0) p.ss[pa] = 0.f;
        if (pb >= 0) p.ss[pb] = 0.f;
      }
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicAdd(p.ctrl + C_DONE1 + d.e, MT);
  } else {
    const float gsc = p.gs2[d.e];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int ca = nt * 8 + 2 * c, cb = ca + 1;
      const int pa = ca < d.ncols ? (int)S.pairs[base + ca] : -1;
      const int pb = cb < d.ncols ? (int)S.pairs[base + cb] : -1;
      float ssa = 0.f, ssb = 0.f;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int f0 = 16 * (d.mt0 + i) + g, f1 = f0 + 8;
        const float w0 = p.postw[f0] * gsc, w1 = p.postw[f1] * gsc;
        const __nv_bfloat16 za0 = __float2bfloat16(v[i][nt][0] * w0), zb0 = __float2bfloat16(v[i][nt][1] * w0);
        const __nv_bfloat16 za1 = __float2bfloat16(v[i][nt][2] * w1), zb1 = __float2bfloat16(v[i][nt][3] * w1);
        float t;
        t = __bfloat162float(za0); ssa += t * t;
        t = __bfloat162float(za1); ssa += t * t;
        t = __bfloat162float(zb0); ssb += t * t;
        t = __bfloat162float(zb1); ssb += t * t;
        if (pa >= 0) { p.zbuf[(size_t)pa * HD + f0] = za0; p.zbuf[(size_t)pa * HD + f1] = za1; }
        if (pb >= 0) { p.zbuf[(size_t)pb * HD + f0] = zb0; p.zbuf[(size_t)pb * HD + f1] = zb1; }
      }
      ssa += __shfl_xor_sync(FULL, ssa, 4);
      ssa += __shfl_xor_sync(FULL, ssa, 8);
      ssa += __shfl_xor_sync(FULL, ssa, 16);
      ssb += __shfl_xor_sync(FULL, ssb, 4);
      ssb += __shfl_xor_sync(FULL, ssb, 8);
      ssb += __shfl_xor_sync(FULL, ssb, 16);
      if (g == 0) {
        if (pa >= 0) atomicAdd(p.ss + pa, ssa);
        if (pb >= 0) atomicAdd(p.ss + pb, ssb);
      }
    }
  }
}

// All MT stages of one unit (the first one's descriptor already read), then its reduction and epilogue.
template <int MT, int NT, int NB>
__device__ __forceinline__ void run_unit(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring,
                                         uint32_t bars_s, Desc d, int& n, int& ucount, float* red, int warp, int lane,
                                         bool reuse, uint4 (&bq)[NB][2]) {
  static_assert(NB == (8 / MT) * NT, "B fragment buffer size");
  float acc[MT][NT][4];
#pragma unroll
  for (int st = 0; st < MT; st++) {
    const int slot = n % NSLOT;
    const uint32_t parity = (n / NSLOT) & 1;
    const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
                   descb = bars_s + (2 * NSLOT + slot) * 8;
    if (st > 0) {
      mbar_wait(descb, parity);
      d = descs[slot];
    }
    const unsigned char* st_smem = ring + slot * STAGE;
    if (d.kind == 1) stage_compute<MT, NT, false>(p, S, d, st_smem, full, parity, warp, lane, reuse && st == 0, bq, acc);
    else stage_compute<MT, NT, true>(p, S, d, st_smem, full, parity, warp, lane, reuse && st == 0, bq, acc);
    __syncwarp();
    if (lane == 0) mbar_arrive(empty);
    n++;
  }
  if (d.kind == 1) unit_finish<MT, NT, false>(p, S, d, red, ucount, lane, acc);
  else unit_finish<MT, NT, true>(p, S, d, red, ucount, lane, acc);
  ucount++;
}

__device__ void consumer(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring, uint32_t bars_s,
                         float* red, int warp, int lane) {
  int n = 0, ucount = 0;
  int last_e = -1, last_col0 = -1, last_kind = -1;
  for (;;) {
    const int slot = n % NSLOT;
    const uint32_t parity = (n / NSLOT) & 1;
    mbar_wait(bars_s + (2 * NSLOT + slot) * 8, parity);
    const Desc d = descs[slot];
    if (d.kind == 0) break;
    if (d.kind == 2 && !S.ready[d.e]) {
      const int target = NMT1 * S.nch[d.a];
      while (ld_acquire(p.ctrl + C_DONE1 + d.e) < target) __nanosleep(64);
      if (lane == 0) S.ready[d.e] = 1;
    }
    const int code = d.mt * 8 + d.nt;
    const bool reuse = code == 9 && d.e == last_e && d.col0 == last_col0 && d.kind == last_kind;
    last_e = code == 9 ? d.e : -1;
    last_col0 = d.col0;
    last_kind = d.kind;
    switch (code) {
      case 9: { uint4 bq[8][2]; run_unit<1, 1, 8>(p, S, descs, ring, bars_s, d, n, ucount, red, warp, lane, false, bq); } break;
      case 10: { uint4 bq[16][2]; run_unit<1, 2, 16>(p, S, descs, ring, bars_s, d, n, ucount, red, warp, lane, false, bq); } break;
      case 17: { uint4 bq[4][2]; run_unit<2, 1, 4>(p, S, descs, ring, bars_s, d, n, ucount, red, warp, lane, false, bq); } break;
      case 18: { uint4 bq[8][2]; run_unit<2, 2, 8>(p, S, descs, ring, bars_s, d, n, ucount, red, warp, lane, false, bq); } break;
      case 33: { uint4 bq[2][2]; run_unit<4, 1, 2>(p, S, descs, ring, bars_s, d, n, ucount, red, warp, lane, false, bq); } break;
      case 34: { uint4 bq[4][2]; run_unit<4, 2, 4>(p, S, descs, ring, bars_s, d, n, ucount, red, warp, lane, false, bq); } break;
      case 35: { uint4 bq[6][2]; run_unit<4, 3, 6>(p, S, descs, ring, bars_s, d, n, ucount, red, warp, lane, false, bq); } break;
      case 36: { uint4 bq[8][2]; run_unit<4, 4, 8>(p, S, descs, ring, bars_s, d, n, ucount, red, warp, lane, false, bq); } break;
      default: break;  // other (mt, nt) pairs do not occur
    }
  }
}

__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float* red = reinterpret_cast<float*>(smem + RED_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, 1);
      mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < NEXP) { S.cnt[tid] = 0; S.ready[tid] = 0; }
  if (tid < NRED) { S.red_cnt[tid] = 0; S.red_done[tid] = 0; }
  for (int i = tid; i < NRED * RED_FLOATS; i += NTHREADS) red[i] = 0.f;
  __syncthreads();
  const int npairs = p.M * TOPK;
  for (int i = tid; i < npairs; i += NTHREADS) {
    const int e = p.ids[i] - p.local_start;
    if ((unsigned)e < (unsigned)NEXP) atomicAdd(&S.cnt[e], 1);
  }
  __syncthreads();
  if (warp == 0) build_order(S, lane);
  __syncthreads();
  if (warp == NCW) {
    if (lane == 0) producer(p, S, descs, ring_s, bars_s);
  } else {
    build_pairs(S, p, warp, lane);
    consumer(p, S, descs, ring, bars_s, red, warp, lane);
  }
  grid_barrier(p.ctrl);

  // out[t] = sum over local slots of topw * z / rms(z): one warp per token, 8 features per lane per step
  const int gw = blockIdx.x * (NTHREADS / 32) + warp, nw = gridDim.x * (NTHREADS / 32);
  for (int t = gw; t < p.M; t += nw) {
    float coef = 0.f;
    int pr = -1;
    if (lane < TOPK) {
      const int e = p.ids[t * TOPK + lane] - p.local_start;
      if ((unsigned)e < (unsigned)NEXP) {
        pr = t * TOPK + lane;
        coef = p.topw[pr] * rsqrtf(__ldcg(p.ss + pr) * (1.f / HD) + 1e-8f);
      }
    }
    float cf[TOPK];
    int prs[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; j++) { cf[j] = __shfl_sync(FULL, coef, j); prs[j] = __shfl_sync(FULL, pr, j); }
#pragma unroll 4
    for (int r = 0; r < HD / 256; r++) {
      const int f = (r * 32 + lane) * 8;
      float o[8];
#pragma unroll
      for (int k = 0; k < 8; k++) o[k] = 0.f;
#pragma unroll
      for (int j = 0; j < TOPK; j++) {
        if (prs[j] >= 0) {
          const uint4 z = __ldcg(reinterpret_cast<const uint4*>(p.zbuf + (size_t)prs[j] * HD + f));
          const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&z);
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const float2 a = __bfloat1622float2(h[k]);
            o[2 * k] += cf[j] * a.x;
            o[2 * k + 1] += cf[j] * a.y;
          }
        }
      }
      uint4 ov;
      __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
      for (int k = 0; k < 4; k++) oh[k] = __floats2bfloat162_rn(o[2 * k], o[2 * k + 1]);
      *reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f) = ov;
    }
  }
  if (blockIdx.x == 0 && tid <= NEXP) p.ctrl[tid] = 0;  // queue + W13 completion counters, for the next call
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor ss, torch::Tensor out, torch::Tensor ctrl, int64_t grid) {
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = (int)local_start;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.zbuf = reinterpret_cast<__nv_bfloat16*>(zbuf.data_ptr());
  p.ss = ss.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ctrl = ctrl.data_ptr<int>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    init = true;
  }
  moe_kernel<<<(int)grid, NTHREADS, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
}

int64_t smem_bytes() { return SMEM_BYTES; }
"""

CPP_SRC = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor ss, torch::Tensor out, torch::Tensor ctrl, int64_t grid);
int64_t smem_bytes();
"""

_ext = None


def _module():
    global _ext
    if _ext is None:
        _ext = load_inline("muse_moe_v5", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["moe_forward", "smem_bytes"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math", "-lineinfo"],
                           verbose=False)
    return _ext


LOCAL = 32
MAX_M = 1024


def _e5m3(sf_abs):
    """|E4M3| scales -> E5M3 bytes of sf * 2^7 (bias 15), exact; 0 -> 0."""
    v = sf_abs * 128.0
    exp = torch.floor(torch.log2(v.clamp(min=1e-30)))
    mant = torch.round((v / torch.exp2(exp) - 1.0) * 8.0)
    carry = mant >= 8
    exp = torch.where(carry, exp + 1, exp)
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    byte = ((exp + 15).clamp(0, 31).to(torch.int32) << 3) | mant.to(torch.int32)
    byte = torch.where(v > 0, byte, torch.zeros_like(byte))
    dec = torch.exp2(((byte >> 3) - 15).float()) * (1 + (byte & 7).float() / 8) / 128.0
    ok = torch.where(v > 0, dec == sf_abs, torch.ones_like(v, dtype=torch.bool))
    assert bool(ok.all()), "scale re-encoding is not exact"
    return byte


def _place(cv, m, e0, e1, s):
    return ((cv & 1) << m) | (((cv >> 1) & 1) << e0) | (((cv >> 2) & 1) << e1) | (((cv >> 3) & 1) << s)


def _repack(w, sf, rows):
    """One expert's matrix: w uint8 [R, K/2], sf e4m3 [R, K/16], rows [n_mt, 16] (row of each m-tile row)
    -> uint8 [n_mt, 8 pieces, 4608]."""
    dev = w.device
    R = w.shape[0]
    K = w.shape[1] * 2
    assert K == 4096
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, K).to(torch.int64)
    sfv = sf.float()
    codes = torch.where((sfv < 0).repeat_interleave(16, dim=1), codes ^ 8, codes)
    codes = torch.where((sfv == 0).repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
    sbytes = _e5m3(sfv.abs()).to(torch.int64)
    n_mt = rows.shape[0]
    lane = torch.arange(32, device=dev)
    g, c = lane // 4, lane % 4
    p = torch.arange(8, device=dev).view(8, 1, 1, 1)
    j = torch.arange(8, device=dev).view(1, 8, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 1, 4)
    k0 = (512 * p + 64 * j + 16 * c.view(1, 1, 32, 1) + 4 * s).view(1, 8, 8, 32, 4)
    rg = rows[:, g].view(n_mt, 1, 1, 32, 1)
    rh = rows[:, g + 8].view(n_mt, 1, 1, 32, 1)
    word = (_place(codes[rg, k0], 6, 7, 8, 15) | _place(codes[rg, k0 + 1], 22, 23, 24, 31)
            | _place(codes[rh, k0], 3, 4, 5, 12) | _place(codes[rh, k0 + 1], 19, 20, 21, 28)
            | _place(codes[rg, k0 + 2], 0, 1, 2, 9) | _place(codes[rg, k0 + 3], 16, 17, 18, 25)
            | _place(codes[rh, k0 + 2], 13, 10, 11, 14) | _place(codes[rh, k0 + 3], 29, 26, 27, 30))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)  # [n_mt, 8p, 8j, 32, 4]
    code_bytes = word.contiguous().view(torch.uint8).view(n_mt, 8, 4096)
    # scales: [n_mt, 8p, 32 lanes, 8j, 2 (rows g, g+8)] of block 32p + 4j + c
    h = torch.arange(2, device=dev)
    srow = rows[:, (g.view(32, 1) + 8 * h.view(1, 2))].view(n_mt, 1, 32, 1, 2)
    blk = (32 * torch.arange(8, device=dev).view(8, 1, 1, 1) + 4 * torch.arange(8, device=dev).view(1, 1, 8, 1)
           + c.view(1, 32, 1, 1)).view(1, 8, 32, 8, 1)
    scale_bytes = sbytes[srow, blk].to(torch.uint8).view(n_mt, 8, 512)
    return torch.cat([code_bytes, scale_bytes], dim=-1).contiguous()


def prepare(weights: Weights):
    device = weights["w13"].device
    I = weights["w13"].shape[1] // 2
    assert I == 4096 and weights["w2"].shape[1] == 4096
    ar8 = torch.arange(8, device=device)
    mt1 = torch.arange(512, device=device).view(512, 1)
    rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)            # [512, 16]: 8 gate + 8 up rows
    rows2 = 16 * torch.arange(256, device=device).view(256, 1) + torch.arange(16, device=device)  # [256, 16]
    w1 = torch.empty((LOCAL, 512, 8, 4608), dtype=torch.uint8, device=device)
    w2 = torch.empty((LOCAL, 256, 8, 4608), dtype=torch.uint8, device=device)
    for e in range(LOCAL):
        w1[e] = _repack(weights["w13"][e], weights["w13_sf"][e], rows13)
        w2[e] = _repack(weights["w2"][e], weights["w2_sf"][e], rows2)
    state = {
        "w1": w1,
        "w2": w2,
        "gs1": (weights["w13_gs"][:LOCAL].float() * 128.0).contiguous(),
        "gs2": (weights["w2_gs"][:LOCAL].float() * 128.0).contiguous(),
        "postw": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "inter": torch.empty((MAX_M * 8, 4096), dtype=torch.bfloat16, device=device),
        "zbuf": torch.empty((MAX_M * 8, 4096), dtype=torch.bfloat16, device=device),
        "ss": torch.zeros((MAX_M * 8,), dtype=torch.float32, device=device),
        "ctrl": torch.zeros((64,), dtype=torch.int32, device=device),
        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
    }
    _module()
    torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    assert cfg["local_count"] == LOCAL
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert M <= MAX_M
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    _module().moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                          state["w1"], state["w2"], state["gs1"], state["gs2"], state["postw"], state["inter"],
                          state["zbuf"], state["ss"], out, state["ctrl"], state["grid"])
    return out
