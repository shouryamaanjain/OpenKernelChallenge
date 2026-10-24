# okc: problem=muse_moe_w4a16
"""Routed experts, NVFP4 weights, BF16 activations, in one persistent CUDA kernel.

One CTA per SM, 8 warps. Phase 1 runs W13 tasks (one local expert, 16 gate + 16 up rows), phase 2
W2 tasks (32 output rows), phase 3 the per-token normalized weighted sum; grid barriers between.
A task's K is split over the CTA's 8 warps (512 each); each warp streams its part of the weights
with cp.async into its own double-buffered shared-memory slots (the next task's weights are in
flight while this one computes, also across the phase barrier), decodes E2M1 through a
lane-replicated shared-memory LUT (exact values), multiplies by the E4M3 block scale as BF16 and
runs mma.sync m16n8k16 with FP32 accumulation; the warps' partial sums meet in shared memory and
one warp runs the epilogue (SwiGLU into inter, or the post-expert scale, BF16 rounding and the
per-pair sum of squares). Pairs are indexed token * 8 + slot.

Weights are repacked once in prepare(): each lane's 8 E2M1 codes for one mma k-step sit in one
32-bit word, 4 k-steps per 16 bytes, and the K order inside every 64-wide chunk is permuted so that
each lane's B operand is 16 contiguous activations from a single 16-wide scale block.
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
constexpr int KCH = 64;               // 64-wide K chunks
constexpr int U1 = 256;               // W13 tasks per expert
constexpr int U2 = 128;               // W2 tasks per expert
constexpr int NWARP = 8;
constexpr int CPW = KCH / NWARP;      // chunks per warp per task: 8
constexpr int MAXCOLS = 32;           // tokens per pass (4 n-tiles)
constexpr int LUT_BYTES = 65536;
constexpr int SLOT_BYTES = CPW * 2 * 32 * 16;            // 8 KB per warp per task
constexpr int RING_OFF = LUT_BYTES;
constexpr int RING_BYTES = NWARP * 2 * SLOT_BYTES;       // 128 KB
constexpr int RED_OFF = RING_OFF + RING_BYTES;
constexpr int RED_FLOATS = 2 * 4 * 4 * 32;              // [m][nt][i][lane]
constexpr int RED_BYTES = 2 * RED_FLOATS * 4;           // two buffers, 8 KB
constexpr int RT_OFF = RED_OFF + RED_BYTES;
constexpr int MAXPAIRS = 2304;

struct Routing {
  int count[NEXP];
  int offset[NEXP + 1];
  int fill[NEXP];
  int active[NEXP];
  int n_active;
  int pairs[MAXPAIRS];
};
constexpr int SMEM_BYTES = RT_OFF + sizeof(Routing);

struct Params {
  const __nv_bfloat16* x;   // [M, HD]
  const int* ids;           // [M, 8]
  const float* topw;        // [M, 8]
  int M;
  int local_start;
  const uint4* w13;         // [32][U1][64][2][32] x 16B
  const uint4* s13;         // [32][U1][8][2][32] x 16B
  const float* gs13;        // [32], global scale * 2^-7
  const uint4* w2;          // [32][U2][64][2][32] x 16B
  const uint4* s2;          // [32][U2][8][2][32] x 16B
  const float* gs2;
  const float* postw;       // [HD], 1 + post_norm_w
  __nv_bfloat16* inter;     // [M*8, 4096]
  __nv_bfloat16* ybuf;      // [M*8, 4096]
  float* sumsq;             // [M*8]
  __nv_bfloat16* out;       // [M, HD]
  unsigned int* bar;        // [2], grid barrier
};

__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_cg(const void* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
  return r;
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ uint32_t lut(uint32_t off) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1+1024];" : "=r"(v) : "r"(off));
  return v;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// E5M3 scale byte (sf * 2^7, bias 15) -> bf16x2 of sf * 2^7 in both halves.
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  uint32_t b = __byte_perm(word, 0, 0x4440 | byte);
  return b * 0x00100010u + 0x38003800u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ void grid_barrier(unsigned int* bar) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned int* vgen = bar + 1;
    const unsigned int gen = *vgen;
    __threadfence();
    if (atomicAdd(bar, 1u) == gridDim.x - 1) {
      atomicExch(bar, 0u);
      __threadfence();
      atomicAdd(bar + 1, 1u);
    } else {
      while (*vgen == gen) __nanosleep(20);
    }
    __threadfence();
  }
  __syncthreads();
}

// A unit is (phase, task, pass): the weights of one task for one pass over <= 32 of its tokens.
struct Unit {
  int gemm;   // 1 or 2; 0 = none
  int e, u, col0, ncols;
};

__device__ __forceinline__ bool next_unit(const Routing& r, int gemm, int& t, int& col0, int stride, Unit& out) {
  // advance (t, col0) within phase `gemm`; returns false when the phase has no more units
  const int units = gemm == 1 ? U1 : U2;
  const int total = r.n_active * units;
  while (t < total) {
    const int e = r.active[t / units];
    const int n = r.count[e];
    if (col0 < n) {
      out.gemm = gemm; out.e = e; out.u = t % units; out.col0 = col0; out.ncols = min(MAXCOLS, n - col0);
      col0 += MAXCOLS;
      return true;
    }
    t += stride;
    col0 = 0;
  }
  return false;
}

// Issue this warp's cp.async for a unit's weights into slot `slot` and load its scales.
__device__ __forceinline__ void prefetch_unit(const Params& p, const Unit& un, int warp, int lane, uint32_t ring,
                                              int slot, uint4 (&sq)[2]) {
  if (un.gemm == 0) return;
  const uint4* wb = un.gemm == 1 ? p.w13 + ((size_t)(un.e * U1 + un.u) * KCH * 2) * 32
                                 : p.w2 + ((size_t)(un.e * U2 + un.u) * KCH * 2) * 32;
  const uint4* sb = un.gemm == 1 ? p.s13 + ((size_t)(un.e * U1 + un.u) * 8 * 2) * 32
                                 : p.s2 + ((size_t)(un.e * U2 + un.u) * 8 * 2) * 32;
  const uint32_t dst = ring + (warp * 2 + slot) * SLOT_BYTES + lane * 16;
#pragma unroll
  for (int j = 0; j < CPW; j++) {
    const int kc = warp * CPW + j;
#pragma unroll
    for (int m = 0; m < 2; m++) cp_async16(dst + (j * 2 + m) * 512, wb + (kc * 2 + m) * 32 + lane);
  }
  sq[0] = ldg_nc(sb + (warp * 2 + 0) * 32 + lane);
  sq[1] = ldg_nc(sb + (warp * 2 + 1) * 32 + lane);
}

template <int NT>
__device__ __forceinline__ void compute_unit(const Params& p, const Routing& r, const Unit& un, int warp, int lane,
                                             uint32_t slot_addr, const uint4 (&sq)[2], float* red) {
  const int g = lane >> 2, c = lane & 3;
  const uint32_t lane4 = lane * 4;
  // B row pointers (this lane's column g of each n-tile), at this warp's K range
  const __nv_bfloat16* brow[NT];
  bool bvalid[NT];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int col = nt * 8 + g;
    bvalid[nt] = col < un.ncols;
    const int pair = bvalid[nt] ? r.pairs[r.offset[un.e] + un.col0 + col] : 0;
    const __nv_bfloat16* rowp = un.gemm == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + (size_t)pair * HD;
    brow[nt] = rowp + warp * CPW * 64 + 16 * c;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[m][nt][i] = 0.f;
  uint4 bq[2][NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    if (un.gemm == 1) {
      bq[0][nt][0] = bvalid[nt] ? ldg_nc(brow[nt]) : make_uint4(0, 0, 0, 0);
      bq[0][nt][1] = bvalid[nt] ? ldg_nc(brow[nt] + 8) : make_uint4(0, 0, 0, 0);
    } else {
      bq[0][nt][0] = bvalid[nt] ? ldg_cg(brow[nt]) : make_uint4(0, 0, 0, 0);
      bq[0][nt][1] = bvalid[nt] ? ldg_cg(brow[nt] + 8) : make_uint4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (int j = 0; j < CPW; j++) {
    const int cur = j & 1, nxt = cur ^ 1;
    if (j + 1 < CPW) {
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        const __nv_bfloat16* src = brow[nt] + (j + 1) * 64;
        if (un.gemm == 1) {
          bq[nxt][nt][0] = bvalid[nt] ? ldg_nc(src) : make_uint4(0, 0, 0, 0);
          bq[nxt][nt][1] = bvalid[nt] ? ldg_nc(src + 8) : make_uint4(0, 0, 0, 0);
        } else {
          bq[nxt][nt][0] = bvalid[nt] ? ldg_cg(src) : make_uint4(0, 0, 0, 0);
          bq[nxt][nt][1] = bvalid[nt] ? ldg_cg(src + 8) : make_uint4(0, 0, 0, 0);
        }
      }
    }
    const uint4 w0 = lds128(slot_addr + (j * 2 + 0) * 512);
    const uint4 w1 = lds128(slot_addr + (j * 2 + 1) * 512);
    // scales of chunk j (this warp's kc group): word j/2, bytes 2*(j%2) (row g), +1 (row g+8)
    const uint32_t s0w = sel4(sq[0], j >> 1), s1w = sel4(sq[1], j >> 1);
    const int sb = (j & 1) * 2;
    const uint32_t S0g = scale2(s0w, sb), S0h = scale2(s0w, sb + 1);
    const uint32_t S1g = scale2(s1w, sb), S1h = scale2(s1w, sb + 1);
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
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        const uint4& b = bq[cur][nt][s >> 1];
        const uint32_t b0 = (s & 1) ? b.z : b.x;
        const uint32_t b1 = (s & 1) ? b.w : b.y;
        mma16816(acc[0][nt], a00, a01, a02, a03, b0, b1);
        mma16816(acc[1][nt], a10, a11, a12, a13, b0, b1);
      }
    }
  }
  // partial sums into the shared reduction buffer
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int i = 0; i < 4; i++) atomicAdd(red + ((m * 4 + nt) * 4 + i) * 32 + lane, acc[m][nt][i]);
}

template <int NT>
__device__ __forceinline__ void epilogue(const Params& p, const Routing& r, const Unit& un, int lane, float* red) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = un.gemm == 1 ? p.gs13[un.e] : p.gs2[un.e];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    float a[2][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float* q = red + ((m * 4 + nt) * 4 + i) * 32 + lane;
        a[m][i] = *q * gsc;
        *q = 0.f;
      }
    const int colA = nt * 8 + 2 * c, colB = colA + 1;
    const int pairA = colA < un.ncols ? r.pairs[r.offset[un.e] + un.col0 + colA] : -1;
    const int pairB = colB < un.ncols ? r.pairs[r.offset[un.e] + un.col0 + colB] : -1;
    if (un.gemm == 1) {
      const int f0 = 16 * un.u + g, f1 = f0 + 8;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float gt = a[0][i], up = a[1][i];
        v[i] = gt / (1.f + __expf(-gt)) * up;
      }
      if (pairA >= 0) {
        p.inter[(size_t)pairA * HD + f0] = __float2bfloat16(v[0]);
        p.inter[(size_t)pairA * HD + f1] = __float2bfloat16(v[2]);
      }
      if (pairB >= 0) {
        p.inter[(size_t)pairB * HD + f0] = __float2bfloat16(v[1]);
        p.inter[(size_t)pairB * HD + f1] = __float2bfloat16(v[3]);
      }
    } else {
      float ssA = 0.f, ssB = 0.f;
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const int f0 = 32 * un.u + 16 * m + g, f1 = f0 + 8;
        const float w0 = p.postw[f0], w1 = p.postw[f1];
        const __nv_bfloat16 t0 = __float2bfloat16(__bfloat162float(__float2bfloat16(a[m][0])) * w0);
        const __nv_bfloat16 t1 = __float2bfloat16(__bfloat162float(__float2bfloat16(a[m][1])) * w0);
        const __nv_bfloat16 t2 = __float2bfloat16(__bfloat162float(__float2bfloat16(a[m][2])) * w1);
        const __nv_bfloat16 t3 = __float2bfloat16(__bfloat162float(__float2bfloat16(a[m][3])) * w1);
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

__device__ void init_lut(unsigned char* smem) {
  uint32_t* t = reinterpret_cast<uint32_t*>(smem);
  for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) {
    const int b = i >> 5, l = i & 31;
    const uint32_t mag[8] = {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0};
    const uint32_t lo = mag[b & 7] | ((b & 8) ? 0x8000u : 0u);
    const uint32_t hi = mag[(b >> 4) & 7] | ((b & 0x80) ? 0x8000u : 0u);
    t[b * 64 + l] = lo | (hi << 16);
  }
}

__device__ void build_routing(Routing& r, const int* ids, int n_entries, int local_start) {
  for (int i = threadIdx.x; i < NEXP; i += blockDim.x) { r.count[i] = 0; r.fill[i] = 0; }
  __syncthreads();
  for (int i = threadIdx.x; i < n_entries; i += blockDim.x) {
    const int e = ((ids[i] - local_start) % 256 + 256) % 256;
    if (e < NEXP) atomicAdd(&r.count[e], 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int acc = 0, na = 0;
    for (int e = 0; e < NEXP; e++) {
      r.offset[e] = acc;
      acc += r.count[e];
      if (r.count[e]) r.active[na++] = e;
    }
    r.offset[NEXP] = acc;
    r.n_active = na;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < n_entries; i += blockDim.x) {
    const int e = ((ids[i] - local_start) % 256 + 256) % 256;
    if (e < NEXP) r.pairs[r.offset[e] + atomicAdd(&r.fill[e], 1)] = i;
  }
  __syncthreads();
}

__global__ void __launch_bounds__(256, 1) moe_fused(Params p) {
  extern __shared__ __align__(1024) unsigned char smem[];
  Routing& r = *reinterpret_cast<Routing*>(smem + RT_OFF);
  float* redbase = reinterpret_cast<float*>(smem + RED_OFF);
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem + RING_OFF);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

  init_lut(smem);
  for (int i = threadIdx.x; i < 2 * RED_FLOATS; i += blockDim.x) redbase[i] = 0.f;
  build_routing(r, p.ids, p.M * TOPK, p.local_start);
  // zero the per-pair sums of squares (before barrier 1, read after it)
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i < p.M * TOPK; i += blockDim.x) p.sumsq[i] = 0.f;

  // unit iterators: phase 1 then phase 2
  int t1 = blockIdx.x, c1 = 0, t2 = blockIdx.x, c2 = 0;
  auto fetch = [&](Unit& un) {
    un.gemm = 0;
    if (next_unit(r, 1, t1, c1, gridDim.x, un)) return;
    next_unit(r, 2, t2, c2, gridDim.x, un);
  };
  Unit cur, nxt;
  uint4 sq_cur[2], sq_nxt[2];
  fetch(cur);
  prefetch_unit(p, cur, warp, lane, ring, 0, sq_cur);
  cp_commit();
  int slot = 0, k = 0;
  bool barrier1_done = false;
  while (cur.gemm != 0) {
    fetch(nxt);
    prefetch_unit(p, nxt, warp, lane, ring, slot ^ 1, sq_nxt);
    cp_commit();
    if (cur.gemm == 2 && !barrier1_done) {
      grid_barrier(p.bar);
      barrier1_done = true;
    }
    cp_wait<1>();
    float* red = redbase + (k & 1) * RED_FLOATS;
    const uint32_t slot_addr = ring + (warp * 2 + slot) * SLOT_BYTES + lane * 16;
    const int nt = (cur.ncols + 7) >> 3;
    if (nt == 1) compute_unit<1>(p, r, cur, warp, lane, slot_addr, sq_cur, red);
    else if (nt == 2) compute_unit<2>(p, r, cur, warp, lane, slot_addr, sq_cur, red);
    else compute_unit<4>(p, r, cur, warp, lane, slot_addr, sq_cur, red);
    __syncthreads();
    if (warp == (k & 7)) {
      if (nt == 1) epilogue<1>(p, r, cur, lane, red);
      else if (nt == 2) epilogue<2>(p, r, cur, lane, red);
      else epilogue<4>(p, r, cur, lane, red);
    }
    cur = nxt;
    sq_cur[0] = sq_nxt[0]; sq_cur[1] = sq_nxt[1];
    slot ^= 1;
    k++;
  }
  cp_wait<0>();
  if (!barrier1_done) grid_barrier(p.bar);
  grid_barrier(p.bar);

  // phase 3: out[t, f..f+8) for every token, 8 features per thread
  const int chunks = p.M * (HD / 8);
  for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < chunks; q += gridDim.x * blockDim.x) {
    const int t = q / (HD / 8), f = (q % (HD / 8)) * 8;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      const int e = ((p.ids[t * TOPK + j] - p.local_start) % 256 + 256) % 256;
      if (e >= NEXP) continue;
      const int pr = t * TOPK + j;
      const float coef = p.topw[pr] * rsqrtf(__ldcg(p.sumsq + pr) / HD + 1e-8f);
      const uint4 v = ldg_cg(p.ybuf + (size_t)pr * HD + f);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 a = __bfloat1622float2(h[i]);
        acc[2 * i] += coef * a.x;
        acc[2 * i + 1] += coef * a.y;
      }
    }
    uint4 o;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; i++) oh[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    *reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f) = o;
  }
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start,
                 torch::Tensor w13, torch::Tensor s13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor postw,
                 torch::Tensor inter, torch::Tensor ybuf, torch::Tensor sumsq, torch::Tensor out,
                 torch::Tensor bar, int64_t grid) {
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
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.bar = reinterpret_cast<unsigned int*>(bar.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    init = true;
  }
  moe_fused<<<grid, 256, SMEM_BYTES, stream>>>(p);
}
"""

CPP_SRC = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start,
                 torch::Tensor w13, torch::Tensor s13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor postw,
                 torch::Tensor inter, torch::Tensor ybuf, torch::Tensor sumsq, torch::Tensor out,
                 torch::Tensor bar, int64_t grid);
"""

_ext = None


def _module():
    global _ext
    if _ext is None:
        _ext = load_inline("muse_moe_v2", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["moe_forward"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math", "-lineinfo"],
                           verbose=False)
    return _ext


LOCAL = 32
MAX_M = 512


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
        "bar": torch.zeros((2,), dtype=torch.int32, device=device),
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
                          state["w13"], state["s13"], state["gs13"], state["w2"], state["s2"], state["gs2"],
                          state["postw"], state["inter"], state["ybuf"], state["sumsq"], out, state["bar"],
                          state["grid"])
    return out
