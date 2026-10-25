# okc: problem=muse_moe_w4a16
"""Routed experts, NVFP4 weights, BF16 activations: one persistent CUDA kernel of independent warps.

Each warp walks its own stream of tasks: W13 tasks (an expert's 16 gate + 16 up rows, a K range, up
to 16 of its tokens), then W2 tasks (32 output rows), then output tasks (one token, 256 features).
Weights stream from HBM straight into registers four 64-wide K chunks ahead (across task
boundaries), E2M1 codes decode through a lane-replicated shared-memory LUT (exact values) times the
E4M3 block scale as BF16, and mma.sync m16n8k16 accumulates in FP32. When there are few tasks
(small batches), K is split over warps: partial sums meet in FP32 global atomics and the last part
runs the epilogue (and clears the sums for the next call). Per-expert completion counters order
the phases instead of grid barriers, so W2 weights stream while W13 finishes.

Pairs are indexed token * 8 + slot. Weights are repacked once in prepare(): each lane's 8 E2M1
codes for an mma k-step sit in one 32-bit word, 4 k-steps per 16 bytes, and the K order inside
each 64-wide chunk is permuted so each lane's B operand is 16 contiguous activations of a single
16-wide scale block (one scale per row per chunk).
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
constexpr int KCH = 64;          // 64-wide K chunks per row
constexpr int U1 = 256;          // W13 units per expert (16 gate + 16 up rows)
constexpr int U2 = 128;          // W2 units per expert (32 rows)
constexpr int NWARP = 16;
constexpr int COLS = 16;         // tokens per pass (2 n-tiles)
constexpr int LUT_BYTES = 65536;
constexpr int MAXPAIRS = 4104;
constexpr int KS_MAX_M = 64;     // split-K scratch sized for up to this many tokens
constexpr int OUT_SLICE = 256;   // output task: one token, 256 features

struct Sched {
  int count[NEXP];
  int offset[NEXP + 1];
  int fill[NEXP];
  int active[NEXP];
  int passes[NEXP];
  int base1[NEXP + 1];  // task prefix over active experts, phase 1
  int base2[NEXP + 1];
  int n_active, ks1, ks2, T1, T2, T3;
  int pairs[MAXPAIRS];
};

struct Params {
  const __nv_bfloat16* x;   // [M, HD]
  const int* ids;           // [M, 8]
  const float* topw;        // [M, 8]
  int M, local_start;
  const uint4* w13;         // [32][U1][64][2][32] x 16B
  const uint4* s13;         // [32][U1][8][2][32] x 16B
  const float* gs13;        // [32], global scale * 2^-7
  const uint4* w2;          // [32][U2][64][2][32] x 16B
  const uint4* s2;
  const float* gs2;
  const float* postw;       // [HD], 1 + post_norm_w
  __nv_bfloat16* inter;     // [M*8, 4096]
  __nv_bfloat16* ybuf;      // [M*8, 4096]
  float* sumsq;             // [M*8]
  float* h13;               // [KS_MAX_M*8, 8192] split-K sums (kept zero between calls)
  float* y32;               // [KS_MAX_M*8, 4096]
  int* cnt1;                // [32*U1*2]  split-K arrivals per (expert, unit, pass<2)
  int* cnt2;                // [32*U2*2]
  int* done1;               // [32] W13 unit-passes complete
  int* done2;               // [32]
  int* fin;                 // [1]
  __nv_bfloat16* out;       // [M, HD]
};

__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_cg(const void* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ float ldcg_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ uint32_t lut(uint32_t off) {
  uint32_t v;
  asm("ld.shared.u32 %0, [%1+1024];" : "=r"(v) : "r"(off));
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
// E5M3 scale byte (sf * 2^7, bias 15) -> bf16x2 of sf * 2^7 in both halves.
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x38003800u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ int local_of(int id, int local_start) {
  return ((id - local_start) % 256 + 256) % 256;
}

struct Task {
  int phase;  // 1, 2, or 0 = none
  int e, u, part, pass, col0, ncols, kc0;
  const uint4* wb;  // this lane's weight words for chunk kc0 (m-tile 0); m-tile 1 at +32
  const uint4* sb;  // this lane's scale words for chunk group kc0/8 (m-tile 0); m-tile 1 at +32
  const __nv_bfloat16* b[2];  // this lane's B row (column g of n-tile 0/1) at chunk kc0, 16*c
  bool bv[2];
};

__device__ __forceinline__ void decode_task(const Sched& S, int t, int lane, const Params& p, Task& k) {
  k.phase = 0;
  int base, ks, units;
  const int* bases;
  if (t < S.T1) { k.phase = 1; bases = S.base1; ks = S.ks1; units = U1; }
  else if (t < S.T1 + S.T2) { k.phase = 2; t -= S.T1; bases = S.base2; ks = S.ks2; units = U2; }
  else return;
  // active expert index: largest a with bases[a] <= t
  const int mine = lane < S.n_active ? bases[lane] : 0x7fffffff;
  const int a = __popc(__ballot_sync(0xffffffff, mine <= t)) - 1;
  base = bases[a];
  k.e = S.active[a];
  int r = t - base;
  k.part = r % ks; r /= ks;
  k.u = r % units;
  k.pass = r / units;
  k.col0 = k.pass * COLS;
  k.ncols = min(COLS, S.count[k.e] - k.col0);
  const int kspan = KCH / ks;
  k.kc0 = k.part * kspan;
  const int g = lane >> 2, c = lane & 3;
  if (k.phase == 1) {
    k.wb = p.w13 + ((size_t)(k.e * U1 + k.u) * KCH + k.kc0) * 64 + lane;
    k.sb = p.s13 + ((size_t)(k.e * U1 + k.u) * 8 + k.kc0 / 8) * 64 + lane;
  } else {
    k.wb = p.w2 + ((size_t)(k.e * U2 + k.u) * KCH + k.kc0) * 64 + lane;
    k.sb = p.s2 + ((size_t)(k.e * U2 + k.u) * 8 + k.kc0 / 8) * 64 + lane;
  }
#pragma unroll
  for (int nt = 0; nt < 2; nt++) {
    const int col = nt * 8 + g;
    k.bv[nt] = col < k.ncols;
    const int pair = k.bv[nt] ? S.pairs[S.offset[k.e] + k.col0 + col] : 0;
    const __nv_bfloat16* row = k.phase == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + (size_t)pair * HD;
    k.b[nt] = row + k.kc0 * 64 + 16 * c;
  }
}

struct ProdTask {
  int phase, kspan;
  const uint4* wb;
  const uint4* sb;
};

__device__ __forceinline__ void decode_prod(const Sched& S, int t, int lane, const Params& p, ProdTask& k) {
  k.phase = 0;
  int ks, units;
  const int* bases;
  if (t < S.T1) { k.phase = 1; bases = S.base1; ks = S.ks1; units = U1; }
  else if (t < S.T1 + S.T2) { k.phase = 2; t -= S.T1; bases = S.base2; ks = S.ks2; units = U2; }
  else return;
  const int mine = lane < S.n_active ? bases[lane] : 0x7fffffff;
  const int a = __popc(__ballot_sync(0xffffffff, mine <= t)) - 1;
  const int e = S.active[a];
  int r = t - bases[a];
  const int part = r % ks;
  const int u = (r / ks) % units;
  k.kspan = KCH / ks;
  const int kc0 = part * k.kspan;
  if (k.phase == 1) {
    k.wb = p.w13 + ((size_t)(e * U1 + u) * KCH + kc0) * 64 + lane;
    k.sb = p.s13 + ((size_t)(e * U1 + u) * 8 + kc0 / 8) * 64 + lane;
  } else {
    k.wb = p.w2 + ((size_t)(e * U2 + u) * KCH + kc0) * 64 + lane;
    k.sb = p.s2 + ((size_t)(e * U2 + u) * 8 + kc0 / 8) * 64 + lane;
  }
}

__device__ __forceinline__ void wait_count(const int* ctr, int target) {
  while (ld_acquire(ctr) < target) __nanosleep(64);
}

__device__ void build_sched(Sched& S, const Params& p, int nwarps_total) {
  const int n_entries = p.M * TOPK;
  for (int i = threadIdx.x; i < NEXP; i += blockDim.x) { S.count[i] = 0; S.fill[i] = 0; }
  __syncthreads();
  for (int i = threadIdx.x; i < n_entries; i += blockDim.x) {
    const int e = local_of(p.ids[i], p.local_start);
    if (e < NEXP) atomicAdd(&S.count[e], 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int acc = 0, na = 0, units = 0;
    for (int e = 0; e < NEXP; e++) {
      S.offset[e] = acc;
      acc += S.count[e];
      S.passes[e] = (S.count[e] + COLS - 1) / COLS;
      if (S.count[e]) { S.active[na++] = e; units += S.passes[e]; }
    }
    S.offset[NEXP] = acc;
    S.n_active = na;
    // split K over warps while the task count is small (scratch exists only for small batches)
    int ks1 = 1, ks2 = 1;
    if (p.M <= KS_MAX_M) {
      while (ks1 < 4 && units * U1 * ks1 * 2 < 3 * nwarps_total) ks1 *= 2;
      while (ks2 < 4 && units * U2 * ks2 * 2 < 3 * nwarps_total) ks2 *= 2;
    }
    S.ks1 = ks1; S.ks2 = ks2;
    int b1 = 0, b2 = 0;
    for (int a = 0; a < na; a++) {
      S.base1[a] = b1; S.base2[a] = b2;
      b1 += U1 * ks1 * S.passes[S.active[a]];
      b2 += U2 * ks2 * S.passes[S.active[a]];
    }
    S.base1[na] = b1; S.base2[na] = b2;
    S.T1 = b1; S.T2 = b2;
    S.T3 = p.M * (HD / OUT_SLICE);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < n_entries; i += blockDim.x) {
    const int e = local_of(p.ids[i], p.local_start);
    if (e < NEXP) S.pairs[S.offset[e] + atomicAdd(&S.fill[e], 1)] = i;
  }
  __syncthreads();
}

__device__ void init_lut(unsigned char* smem) {
  uint32_t* t = reinterpret_cast<uint32_t*>(smem);
  for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) {
    const int b = i >> 5, l = i & 31;
    const uint32_t m0 = b & 7, m1 = (b >> 4) & 7;
    // bf16 of {0, .5, 1, 1.5, 2, 3, 4, 6}: 0.5 is 0x3F00, codes c >= 2 are 0x3F00 + (c << 6)
    const uint32_t lo = (m0 == 0 ? 0u : m0 == 1 ? 0x3F00u : 0x3F00u + (m0 << 6)) | ((b & 8) ? 0x8000u : 0u);
    const uint32_t hi = (m1 == 0 ? 0u : m1 == 1 ? 0x3F00u : 0x3F00u + (m1 << 6)) | ((b & 0x80) ? 0x8000u : 0u);
    t[b * 64 + l] = lo | (hi << 16);
  }
}

// One chunk: 2 m-tiles x 4 k-steps x 2 n-tiles.
__device__ __forceinline__ void chunk_mma(float (&acc)[2][2][4], const uint4& w0, const uint4& w1,
                                          uint32_t S0g, uint32_t S0h, uint32_t S1g, uint32_t S1h,
                                          const uint4 (&bq)[2][2], bool two, uint32_t lane4) {
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t q0 = sel4(w0, s), q1 = sel4(w1, s);
    const uint32_t a00 = hmul2(lut(__byte_perm(q0, lane4, 0x5504)), S0g);
    const uint32_t a01 = hmul2(lut(__byte_perm(q0, lane4, 0x5514)), S0h);
    const uint32_t a02 = hmul2(lut(__byte_perm(q0, lane4, 0x5524)), S0g);
    const uint32_t a03 = hmul2(lut(__byte_perm(q0, lane4, 0x5534)), S0h);
    const uint32_t a10 = hmul2(lut(__byte_perm(q1, lane4, 0x5504)), S1g);
    const uint32_t a11 = hmul2(lut(__byte_perm(q1, lane4, 0x5514)), S1h);
    const uint32_t a12 = hmul2(lut(__byte_perm(q1, lane4, 0x5524)), S1g);
    const uint32_t a13 = hmul2(lut(__byte_perm(q1, lane4, 0x5534)), S1h);
    {
      const uint4& b = bq[0][s >> 1];
      const uint32_t b0 = (s & 1) ? b.z : b.x, b1 = (s & 1) ? b.w : b.y;
      mma16816(acc[0][0], a00, a01, a02, a03, b0, b1);
      mma16816(acc[1][0], a10, a11, a12, a13, b0, b1);
    }
    if (two) {
      const uint4& b = bq[1][s >> 1];
      const uint32_t b0 = (s & 1) ? b.z : b.x, b1 = (s & 1) ? b.w : b.y;
      mma16816(acc[0][1], a00, a01, a02, a03, b0, b1);
      mma16816(acc[1][1], a10, a11, a12, a13, b0, b1);
    }
  }
}

__device__ __forceinline__ void load_b(uint4 (&bq)[2][2], const Task& k, int j, bool phase2) {
  // B for chunk kc0 + j of task k
#pragma unroll
  for (int nt = 0; nt < 2; nt++) {
    if (k.bv[nt]) {
      const __nv_bfloat16* src = k.b[nt] + j * 64;
      if (phase2) { bq[nt][0] = ldg_cg(src); bq[nt][1] = ldg_cg(src + 8); }
      else { bq[nt][0] = ldg_nc(src); bq[nt][1] = ldg_nc(src + 8); }
    } else {
      bq[nt][0] = make_uint4(0, 0, 0, 0); bq[nt][1] = make_uint4(0, 0, 0, 0);
    }
  }
}

// Epilogue of a complete unit-pass from sums v[m][nt][i] (already times the global scale).
__device__ void unit_epilogue(const Params& p, const Sched& S, const Task& k, float (&v)[2][2][4], int lane) {
  const int g = lane >> 2, c = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; nt++) {
    const int colA = nt * 8 + 2 * c, colB = colA + 1;
    const int pairA = colA < k.ncols ? S.pairs[S.offset[k.e] + k.col0 + colA] : -1;
    const int pairB = colB < k.ncols ? S.pairs[S.offset[k.e] + k.col0 + colB] : -1;
    if (k.phase == 1) {
      const int f0 = 16 * k.u + g, f1 = f0 + 8;
      float o[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float gt = v[0][nt][i], up = v[1][nt][i];
        o[i] = gt / (1.f + __expf(-gt)) * up;
      }
      if (pairA >= 0) {
        p.inter[(size_t)pairA * HD + f0] = __float2bfloat16(o[0]);
        p.inter[(size_t)pairA * HD + f1] = __float2bfloat16(o[2]);
        if (k.u == 0 && g == 0) p.sumsq[pairA] = 0.f;
      }
      if (pairB >= 0) {
        p.inter[(size_t)pairB * HD + f0] = __float2bfloat16(o[1]);
        p.inter[(size_t)pairB * HD + f1] = __float2bfloat16(o[3]);
        if (k.u == 0 && g == 0) p.sumsq[pairB] = 0.f;
      }
    } else {
      float ssA = 0.f, ssB = 0.f;
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const int f0 = 32 * k.u + 16 * m + g, f1 = f0 + 8;
        const float w0 = p.postw[f0], w1 = p.postw[f1];
        const __nv_bfloat16 t0 = __float2bfloat16(__bfloat162float(__float2bfloat16(v[m][nt][0])) * w0);
        const __nv_bfloat16 t1 = __float2bfloat16(__bfloat162float(__float2bfloat16(v[m][nt][1])) * w0);
        const __nv_bfloat16 t2 = __float2bfloat16(__bfloat162float(__float2bfloat16(v[m][nt][2])) * w1);
        const __nv_bfloat16 t3 = __float2bfloat16(__bfloat162float(__float2bfloat16(v[m][nt][3])) * w1);
        float f;
        f = __bfloat162float(t0); ssA += f * f;
        f = __bfloat162float(t2); ssA += f * f;
        f = __bfloat162float(t1); ssB += f * f;
        f = __bfloat162float(t3); ssB += f * f;
        if (pairA >= 0) { p.ybuf[(size_t)pairA * HD + f0] = t0; p.ybuf[(size_t)pairA * HD + f1] = t2; }
        if (pairB >= 0) { p.ybuf[(size_t)pairB * HD + f0] = t1; p.ybuf[(size_t)pairB * HD + f1] = t3; }
      }
      ssA += __shfl_xor_sync(0xffffffff, ssA, 4);
      ssA += __shfl_xor_sync(0xffffffff, ssA, 8);
      ssA += __shfl_xor_sync(0xffffffff, ssA, 16);
      ssB += __shfl_xor_sync(0xffffffff, ssB, 4);
      ssB += __shfl_xor_sync(0xffffffff, ssB, 8);
      ssB += __shfl_xor_sync(0xffffffff, ssB, 16);
      if (g == 0) {
        if (pairA >= 0) atomicAdd(p.sumsq + pairA, ssA);
        if (pairB >= 0) atomicAdd(p.sumsq + pairB, ssB);
      }
    }
  }
}

__device__ void finish_task(const Params& p, const Sched& S, const Task& k, float (&acc)[2][2][4], int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = k.phase == 1 ? p.gs13[k.e] : p.gs2[k.e];
  const int ks = k.phase == 1 ? S.ks1 : S.ks2;
  float v[2][2][4];
  bool complete = true;
  if (ks == 1) {
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int i = 0; i < 4; i++) v[m][nt][i] = acc[m][nt][i] * gsc;
  } else {
    // split K: add the partial sums, then the last part runs the epilogue and clears them
    const int width = k.phase == 1 ? 2 * HD : HD;
    float* sums = k.phase == 1 ? p.h13 : p.y32;
#pragma unroll
    for (int nt = 0; nt < 2; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = nt * 8 + 2 * c + h;
        if (col >= k.ncols) continue;
        const int pair = S.pairs[S.offset[k.e] + k.col0 + col];
#pragma unroll
        for (int m = 0; m < 2; m++) {
          const int r0 = k.phase == 1 ? (m ? HD : 0) + 16 * k.u + g : 32 * k.u + 16 * m + g;
          red_add(sums + (size_t)pair * width + r0, acc[m][nt][h]);
          red_add(sums + (size_t)pair * width + r0 + 8, acc[m][nt][2 + h]);
        }
      }
    __threadfence();
    __syncwarp();
    int* ctr = (k.phase == 1 ? p.cnt1 + (k.e * U1 + k.u) * 2 : p.cnt2 + (k.e * U2 + k.u) * 2) + (k.pass & 1);
    int old = 0;
    if (lane == 0) old = atomicAdd(ctr, 1);
    old = __shfl_sync(0xffffffff, old, 0);
    complete = old == ks - 1;
    if (!complete) return;
    __threadfence();
#pragma unroll
    for (int nt = 0; nt < 2; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = nt * 8 + 2 * c + h;
        const bool ok = col < k.ncols;
        const int pair = ok ? S.pairs[S.offset[k.e] + k.col0 + col] : 0;
#pragma unroll
        for (int m = 0; m < 2; m++) {
          const int r0 = k.phase == 1 ? (m ? HD : 0) + 16 * k.u + g : 32 * k.u + 16 * m + g;
          float* q0 = sums + (size_t)pair * width + r0;
          v[m][nt][h] = ok ? ldcg_f(q0) * gsc : 0.f;
          v[m][nt][2 + h] = ok ? ldcg_f(q0 + 8) * gsc : 0.f;
          if (ok) { q0[0] = 0.f; q0[8] = 0.f; }
        }
      }
    if (lane == 0) *ctr = 0;
  }
  unit_epilogue(p, S, k, v, lane);
  __threadfence();
  __syncwarp();
  if (lane == 0) {
    if (k.phase == 1) {
      atomicAdd(p.done1 + k.e, 1);
    } else {
      const int target = U2 * S.passes[k.e];
      if (atomicAdd(p.done2 + k.e, 1) == target - 1) p.done1[k.e] = 0;  // every W2 task of e saw done1
    }
  }
}

__global__ void __launch_bounds__(NWARP * 32, 1) moe_v4(Params p) {
  extern __shared__ __align__(1024) unsigned char smem[];
  Sched& S = *reinterpret_cast<Sched*>(smem + LUT_BYTES);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nw = gridDim.x * NWARP;
  const int gw = warp * gridDim.x + blockIdx.x;  // consecutive tasks go to different SMs
  init_lut(smem);
  build_sched(S, p, nw);  // ends with __syncthreads
  const uint32_t lane4 = lane * 4;

  // ---- phases 1 and 2: a stream of 64-wide K chunks over this warp's tasks ----
  Task cur;
  decode_task(S, gw, lane, p, cur);
  // producer: weights (and scales at 8-chunk group starts) four chunks ahead of the consumer
  uint4 W[4][2];
  uint4 SC[2][2];
  int pt = gw, pkc = 0, pq = 0;
  ProdTask pd;
  decode_prod(S, pt, lane, p, pd);
  auto produce = [&](int slot) {
    if (pd.phase == 0) return;
    W[slot][0] = ldg_nc(pd.wb + pkc * 64);
    W[slot][1] = ldg_nc(pd.wb + pkc * 64 + 32);
    if ((pkc & 7) == 0) {
      SC[(pq >> 3) & 1][0] = ldg_nc(pd.sb + (pkc >> 3) * 64);
      SC[(pq >> 3) & 1][1] = ldg_nc(pd.sb + (pkc >> 3) * 64 + 32);
    }
    pq++;
    if (++pkc == pd.kspan) {
      pkc = 0;
      pt += nw;
      decode_prod(S, pt, lane, p, pd);
    }
  };
  produce(0); produce(1); produce(2); produce(3);
  int q = 0;  // consumer stream position
  int t = gw;
  while (cur.phase != 0) {
    const bool ph2 = cur.phase == 2;
    if (ph2) {
      // inter rows of this expert are complete once all its W13 unit-passes are
      if (lane == 0) wait_count(p.done1 + cur.e, U1 * S.passes[cur.e]);
      __syncwarp();
    }
    const int ks = ph2 ? S.ks2 : S.ks1;
    const int kspan = KCH / ks;
    const bool two = cur.ncols > 8;
    float acc[2][2][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[m][nt][i] = 0.f;
    uint4 B[2][2][2];
    load_b(B[0], cur, 0, ph2);
    load_b(B[1], cur, 1, ph2);
    for (int j0 = 0; j0 < kspan; j0 += 4) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int j = j0 + i;
        const uint4 w0 = W[i][0], w1 = W[i][1];
        const int sg = (q >> 3) & 1, sj = q & 7;
        const uint32_t s0w = sel4(SC[sg][0], sj >> 1), s1w = sel4(SC[sg][1], sj >> 1);
        const int sb = (sj & 1) * 2;
        const uint32_t S0g = scale2(s0w, sb), S0h = scale2(s0w, sb + 1);
        const uint32_t S1g = scale2(s1w, sb), S1h = scale2(s1w, sb + 1);
        uint4 bq[2][2];
        bq[0][0] = B[i & 1][0][0]; bq[0][1] = B[i & 1][0][1];
        bq[1][0] = B[i & 1][1][0]; bq[1][1] = B[i & 1][1][1];
        if (j + 2 < kspan) load_b(B[i & 1], cur, j + 2, ph2);
        produce(i);
        chunk_mma(acc, w0, w1, S0g, S0h, S1g, S1h, bq, two, lane4);
        q++;
      }
    }
    finish_task(p, S, cur, acc, lane);
    t += nw;
    decode_task(S, t, lane, p, cur);
  }

  // ---- phase 3: out[token, slice] = sum over its local pairs of coef * ybuf ----
  for (int o = gw; o < S.T3; o += nw) {
    const int tok = o / (HD / OUT_SLICE), f = (o % (HD / OUT_SLICE)) * OUT_SLICE + lane * 8;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
#pragma unroll 1
    for (int j = 0; j < TOPK; j++) {
      const int e = local_of(p.ids[tok * TOPK + j], p.local_start);
      if (e >= NEXP) continue;
      wait_count(p.done2 + e, U2 * S.passes[e]);
      const int pr = tok * TOPK + j;
      const float coef = p.topw[pr] * rsqrtf(ldcg_f(p.sumsq + pr) / HD + 1e-8f);
      const uint4 v = ldg_cg(p.ybuf + (size_t)pr * HD + f);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 a = __bfloat1622float2(h[i]);
        acc[2 * i] += coef * a.x;
        acc[2 * i + 1] += coef * a.y;
      }
    }
    uint4 ov;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; i++) oh[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    *reinterpret_cast<uint4*>(p.out + (size_t)tok * HD + f) = ov;
  }

  // the last warp out clears the completion counters for the next call
  __syncwarp();
  if (lane == 0) {
    __threadfence();
    if (atomicAdd(p.fin, 1) == nw - 1) {
      for (int e = 0; e < NEXP; e++) p.done2[e] = 0;
      *p.fin = 0;
      __threadfence();
    }
  }
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start,
                 torch::Tensor w13, torch::Tensor s13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor postw,
                 torch::Tensor inter, torch::Tensor ybuf, torch::Tensor sumsq, torch::Tensor h13,
                 torch::Tensor y32, torch::Tensor ctrs, torch::Tensor out, int64_t grid) {
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = (int)local_start;
  p.w13 = reinterpret_cast<const uint4*>(w13.data_ptr());
  p.s13 = reinterpret_cast<const uint4*>(s13.data_ptr());
  p.gs13 = gs13.data_ptr<float>();
  p.w2 = reinterpret_cast<const uint4*>(w2.data_ptr());
  p.s2 = reinterpret_cast<const uint4*>(s2.data_ptr());
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.ybuf = reinterpret_cast<__nv_bfloat16*>(ybuf.data_ptr());
  p.sumsq = sumsq.data_ptr<float>();
  p.h13 = h13.data_ptr<float>();
  p.y32 = y32.data_ptr<float>();
  int* c = ctrs.data_ptr<int>();
  p.cnt1 = c;
  p.cnt2 = c + 32 * U1 * 2;
  p.done1 = p.cnt2 + 32 * U2 * 2;
  p.done2 = p.done1 + 32;
  p.fin = p.done2 + 32;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int smem = LUT_BYTES + sizeof(Sched);
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moe_v4, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  moe_v4<<<grid, NWARP * 32, smem, at::cuda::getCurrentCUDAStream()>>>(p);
}

int64_t counters_size() { return 32 * U1 * 2 + 32 * U2 * 2 + 32 + 32 + 1; }
"""

CPP_SRC = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start,
                 torch::Tensor w13, torch::Tensor s13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor postw,
                 torch::Tensor inter, torch::Tensor ybuf, torch::Tensor sumsq, torch::Tensor h13,
                 torch::Tensor y32, torch::Tensor ctrs, torch::Tensor out, int64_t grid);
int64_t counters_size();
"""

_ext = None


def _module():
    global _ext
    if _ext is None:
        _ext = load_inline("muse_moe_v4b", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["moe_forward", "counters_size"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math", "-lineinfo"],
                           verbose=False)
    return _ext


LOCAL = 32
MAX_M = 512
KS_MAX_M = 64


def _layout_index(device):
    """For one 64-wide K chunk of a 16-row m-tile: per lane (32), k-step s (4), byte j (4),
    nibble h (2): (row within the m-tile, physical k within the chunk)."""
    lane = torch.arange(32, device=device).view(32, 1, 1, 1)
    s = torch.arange(4, device=device).view(1, 4, 1, 1)
    j = torch.arange(4, device=device).view(1, 1, 4, 1)
    h = torch.arange(2, device=device).view(1, 1, 1, 2)
    g, c = lane // 4, lane % 4
    a = 2 * j + h
    kk = 2 * c + (a & 1) + 8 * (a >= 4).long()
    row = g + 8 * ((a >> 1) & 1)
    kphys = 16 * ((kk & 7) >> 1) + 4 * s + 2 * (kk >= 8).long() + (kk & 1)
    return row.expand(32, 4, 4, 2), kphys.expand(32, 4, 4, 2)


def _e5m3(sf):
    """E4M3 scales -> E5M3 bytes of |sf| * 2^7 (bias 15), exact; 0 -> 0."""
    v = sf.float().abs() * 128.0
    exp = torch.floor(torch.log2(v.clamp(min=1e-30)))
    mant = torch.round((v / torch.exp2(exp) - 1.0) * 8.0)
    carry = mant >= 8
    exp = torch.where(carry, exp + 1, exp)
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    byte = ((exp + 15).clamp(0, 31).to(torch.int32) << 3) | mant.to(torch.int32)
    byte = torch.where(v > 0, byte, torch.zeros_like(byte))
    dec = torch.exp2(((byte >> 3) - 15).float()) * (1 + (byte & 7).float() / 8) / 128.0
    ok = torch.where(v > 0, dec == sf.float().abs(), torch.ones_like(v, dtype=torch.bool))
    assert bool(ok.all()), "scale re-encoding is not exact"
    return byte.to(torch.uint8)


def _repack(w, sf, rows_of_unit, n_units):
    """w uint8 [R, K/2], sf e4m3 [R, K/16] for one expert -> (codes [U, 64, 2, 32, 16] uint8,
    scales [U, 8, 2, 32, 16] uint8). rows_of_unit: [U, 2, 16] row indices."""
    device = w.device
    R = w.shape[0]
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, -1)
    sfv = sf.float()
    # negative scale: flip the codes' signs; zero scale: zero the codes (both lossless)
    codes = torch.where((sfv < 0).repeat_interleave(16, dim=1), codes ^ 0x8, codes)
    codes = torch.where((sfv == 0).repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
    sbytes = _e5m3(sfv)
    row_l, k_l = _layout_index(device)
    rows = rows_of_unit[:, :, row_l.flatten()].view(n_units, 1, 2, 32, 4, 4, 2)
    kc = torch.arange(64, device=device).view(1, 64, 1, 1, 1, 1, 1)
    vals = codes[rows, 64 * kc + k_l.view(1, 1, 1, 32, 4, 4, 2)]
    packed = (vals[..., 0] | (vals[..., 1] << 4)).to(torch.uint8).reshape(n_units, 64, 2, 32, 16)
    lane = torch.arange(32, device=device)
    g, c = lane // 4, lane % 4
    srows = rows_of_unit[:, :, torch.stack([g, g + 8], dim=-1).flatten()].view(n_units, 1, 2, 32, 1, 2)
    kcs = torch.arange(64, device=device)
    blk = (4 * kcs.view(8, 8, 1) + c.view(1, 1, 32)).permute(0, 2, 1).reshape(1, 8, 1, 32, 8, 1)
    scales = sbytes[srows, blk].reshape(n_units, 8, 2, 32, 16)
    return packed.contiguous(), scales.contiguous()


def prepare(weights: Weights):
    device = weights["w13"].device
    I = weights["w13"].shape[1] // 2
    assert I == 4096 and weights["w2"].shape[1] == 4096
    ar16 = torch.arange(16, device=device)
    u1 = torch.arange(256, device=device).view(256, 1)
    rows13 = torch.stack([16 * u1 + ar16, I + 16 * u1 + ar16], dim=1)  # [256, 2, 16]
    rows2 = (32 * torch.arange(128, device=device).view(128, 1, 1) + 16 * torch.arange(2, device=device).view(1, 2, 1)
             + ar16.view(1, 1, 16))  # [128, 2, 16]
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(LOCAL):
        a, b = _repack(weights["w13"][e], weights["w13_sf"][e], rows13, 256)
        w13p.append(a); s13p.append(b)
        a, b = _repack(weights["w2"][e], weights["w2_sf"][e], rows2, 128)
        w2p.append(a); s2p.append(b)
    mod = _module()
    state = {
        "w13": torch.stack(w13p).contiguous(),
        "s13": torch.stack(s13p).contiguous(),
        "gs13": (weights["w13_gs"][:LOCAL].float() / 128.0).contiguous(),
        "w2": torch.stack(w2p).contiguous(),
        "s2": torch.stack(s2p).contiguous(),
        "gs2": (weights["w2_gs"][:LOCAL].float() / 128.0).contiguous(),
        "postw": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "inter": torch.empty((MAX_M * 8, 4096), dtype=torch.bfloat16, device=device),
        "ybuf": torch.empty((MAX_M * 8, 4096), dtype=torch.bfloat16, device=device),
        "sumsq": torch.empty((MAX_M * 8,), dtype=torch.float32, device=device),
        "h13": torch.zeros((KS_MAX_M * 8, 8192), dtype=torch.float32, device=device),
        "y32": torch.zeros((KS_MAX_M * 8, 4096), dtype=torch.float32, device=device),
        "ctrs": torch.zeros((mod.counters_size(),), dtype=torch.int32, device=device),
        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
    }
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
                          state["w13"], state["s13"], state["gs13"], state["w2"], state["s2"], state["gs2"],
                          state["postw"], state["inter"], state["ybuf"], state["sumsq"], state["h13"],
                          state["y32"], state["ctrs"], out, state["grid"])
    return out
