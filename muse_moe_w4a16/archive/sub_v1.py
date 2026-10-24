# okc: problem=muse_moe_w4a16
"""Routed experts, NVFP4 weights, BF16 activations: three CUDA kernels.

gemm1: per (local expert, 16 gate + 16 up rows) warp task, every token routed to that expert,
       W13 streamed once from HBM, FP4 decoded through a lane-replicated shared-memory LUT
       (exact values) times the E4M3 block scale (as BF16), mma.sync m16n8k16 with FP32
       accumulation, SwiGLU in the epilogue -> inter [pair, 4096] BF16.
gemm2: the same over W2 (32 output rows per task), the post-expert (1 + w) scale and BF16
       rounding in the epilogue, per-pair sum of squares by atomics -> ybuf [pair, 4096].
final: per token, the RMS-normalized, routing-weighted sum of its local pairs -> out BF16.

Weights are repacked once in prepare(): each lane's 8 E2M1 codes for one mma k-step sit in one
32-bit word, 4 k-steps per 16-byte load, and the K order inside every 64-wide chunk is permuted
so that each lane's B operand is 16 contiguous activations from one 16-wide scale block (so a
lane needs one scale per row per chunk). Pairs are indexed token * 8 + slot.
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
constexpr int KCH = 64;            // 64-wide K chunks (4096 / 64)
constexpr int U1 = 256;            // gemm1 tasks per expert: 16 gate + 16 up rows
constexpr int U2 = 128;            // gemm2 tasks per expert: 32 output rows
constexpr int LUT_BYTES = 65536;   // 256 entries x 256 B (32 lanes x 4 B used)
constexpr int MAXPAIRS = 4096;     // routing lists in shared memory

__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_l2(const void* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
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
// E5M3 scale byte (value sf * 2^7) -> bf16x2 holding sf * 2^7 in both halves.
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  uint32_t b = __byte_perm(word, 0, 0x4440 | byte);
  return b * 0x00100010u + 0x38003800u;
}

__device__ void init_lut(unsigned char* smem) {
  // entry b: bf16x2 (v(b & 15), v(b >> 4)), replicated for 32 lanes, 256 B per entry
  const uint16_t mag[8] = {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0};
  uint32_t* t = reinterpret_cast<uint32_t*>(smem);
  for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) {
    int b = i >> 5, l = i & 31;
    uint32_t lo = mag[b & 7] | ((b & 8) ? 0x8000u : 0u);
    uint32_t hi = mag[(b >> 4) & 7] | ((b & 0x80) ? 0x8000u : 0u);
    t[b * 64 + l] = lo | (hi << 16);
  }
}

// Routing in shared memory: per local expert, its pairs (token * 8 + slot); active experts.
struct Routing {
  int count[NEXP];
  int offset[NEXP + 1];
  int fill[NEXP];
  int active[NEXP];
  int n_active;
  int pairs[MAXPAIRS];
};

__device__ void build_routing(Routing& r, const int* ids, int n_entries, int local_start) {
  for (int i = threadIdx.x; i < NEXP; i += blockDim.x) { r.count[i] = 0; r.fill[i] = 0; }
  __syncthreads();
  for (int i = threadIdx.x; i < n_entries; i += blockDim.x) {
    int e = ids[i] - local_start;
    e = (e % 256 + 256) % 256;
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
    int e = ids[i] - local_start;
    e = (e % 256 + 256) % 256;
    if (e < NEXP) r.pairs[r.offset[e] + atomicAdd(&r.fill[e], 1)] = i;
  }
  __syncthreads();
}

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
};

// One warp task: 2 m-tiles (32 rows) x K=4096 for NT n-tiles of tokens.
// GEMM == 1: rows are (gate, up) of unit u; B rows are x[token]. Else: W2 rows, B rows inter[pair].
template <int GEMM, int NT, int D>
__device__ __forceinline__ void warp_task(const Params& p, const Routing& r, int e, int u, int col0, int ncols,
                                          int lane) {
  const int g = lane >> 2, c = lane & 3;
  const uint4* wbase = (GEMM == 1 ? p.w13 + ((size_t)(e * U1 + u) * KCH * 2) * 32
                                  : p.w2 + ((size_t)(e * U2 + u) * KCH * 2) * 32) + lane;
  const uint4* sbase = (GEMM == 1 ? p.s13 + ((size_t)(e * U1 + u) * 8 * 2) * 32
                                  : p.s2 + ((size_t)(e * U2 + u) * 8 * 2) * 32) + lane;
  // B row pointers for this lane's column (token g of each n-tile)
  const __nv_bfloat16* brow[NT];
  bool bvalid[NT];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    int col = nt * 8 + g;
    bvalid[nt] = col < ncols;
    int pair = bvalid[nt] ? r.pairs[r.offset[e] + col0 + col] : 0;
    const __nv_bfloat16* rowp = GEMM == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + (size_t)pair * HD;
    brow[nt] = rowp + 16 * c;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int m = 0; m < 2; m++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[m][nt][i] = 0.f;

  const uint32_t lane4 = lane * 4;
  uint4 wq[D][2];
#pragma unroll
  for (int i = 0; i < D; i++) {
    wq[i][0] = ldg_nc(wbase + (i * 2 + 0) * 32);
    wq[i][1] = ldg_nc(wbase + (i * 2 + 1) * 32);
  }
  uint4 sq[2], sq_next[2];
  sq[0] = ldg_nc(sbase);
  sq[1] = ldg_nc(sbase + 32);
  uint4 bq[2][NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    bq[0][nt][0] = bvalid[nt] ? ldg_l2(brow[nt]) : make_uint4(0, 0, 0, 0);
    bq[0][nt][1] = bvalid[nt] ? ldg_l2(brow[nt] + 8) : make_uint4(0, 0, 0, 0);
  }

#pragma unroll 1
  for (int kc0 = 0; kc0 < KCH; kc0 += D) {
#pragma unroll
    for (int i = 0; i < D; i++) {
      const int kc = kc0 + i;
      uint4 w0 = wq[i][0], w1 = wq[i][1];
      if (kc + D < KCH) {
        wq[i][0] = ldg_nc(wbase + ((kc + D) * 2 + 0) * 32);
        wq[i][1] = ldg_nc(wbase + ((kc + D) * 2 + 1) * 32);
      }
      if ((kc & 7) == 0 && kc + 8 < KCH) {
        sq_next[0] = ldg_nc(sbase + ((kc / 8 + 1) * 2 + 0) * 32);
        sq_next[1] = ldg_nc(sbase + ((kc / 8 + 1) * 2 + 1) * 32);
      }
      // B for the next chunk
      const int cur = i & 1, nxt = cur ^ 1;
      if (kc + 1 < KCH) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          bq[nxt][nt][0] = bvalid[nt] ? ldg_l2(brow[nt] + (kc + 1) * 64) : make_uint4(0, 0, 0, 0);
          bq[nxt][nt][1] = bvalid[nt] ? ldg_l2(brow[nt] + (kc + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
        }
      }
      // scales for this chunk: word (kc%8)/2, bytes 2*(kc%2) (row g) and 2*(kc%2)+1 (row g+8)
      const int sw = (kc & 7) >> 1, sb = (kc & 1) * 2;
      uint32_t s0w = sw == 0 ? sq[0].x : sw == 1 ? sq[0].y : sw == 2 ? sq[0].z : sq[0].w;
      uint32_t s1w = sw == 0 ? sq[1].x : sw == 1 ? sq[1].y : sw == 2 ? sq[1].z : sq[1].w;
      const uint32_t S0g = scale2(s0w, sb), S0h = scale2(s0w, sb + 1);
      const uint32_t S1g = scale2(s1w, sb), S1h = scale2(s1w, sb + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint32_t q0 = s == 0 ? w0.x : s == 1 ? w0.y : s == 2 ? w0.z : w0.w;
        const uint32_t q1 = s == 0 ? w1.x : s == 1 ? w1.y : s == 2 ? w1.z : w1.w;
        uint32_t a[2][4];
        a[0][0] = hmul2(lut(__byte_perm(q0, lane4, 0x5504)), S0g);
        a[0][1] = hmul2(lut(__byte_perm(q0, lane4, 0x5514)), S0h);
        a[0][2] = hmul2(lut(__byte_perm(q0, lane4, 0x5524)), S0g);
        a[0][3] = hmul2(lut(__byte_perm(q0, lane4, 0x5534)), S0h);
        a[1][0] = hmul2(lut(__byte_perm(q1, lane4, 0x5504)), S1g);
        a[1][1] = hmul2(lut(__byte_perm(q1, lane4, 0x5514)), S1h);
        a[1][2] = hmul2(lut(__byte_perm(q1, lane4, 0x5524)), S1g);
        a[1][3] = hmul2(lut(__byte_perm(q1, lane4, 0x5534)), S1h);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          const uint4& b = bq[cur][nt][s >> 1];
          const uint32_t b0 = (s & 1) ? b.z : b.x;
          const uint32_t b1 = (s & 1) ? b.w : b.y;
          mma16816(acc[0][nt], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
          mma16816(acc[1][nt], a[1][0], a[1][1], a[1][2], a[1][3], b0, b1);
        }
      }
      if ((kc & 7) == 7) { sq[0] = sq_next[0]; sq[1] = sq_next[1]; }
    }
  }

  // epilogue
  const float gsc = GEMM == 1 ? p.gs13[e] : p.gs2[e];
#pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    const int colA = nt * 8 + 2 * c, colB = colA + 1;
    const int pairA = colA < ncols ? r.pairs[r.offset[e] + col0 + colA] : -1;
    const int pairB = colB < ncols ? r.pairs[r.offset[e] + col0 + colB] : -1;
    if (GEMM == 1) {
      const int f0 = 16 * u + g, f1 = f0 + 8;
      // acc[0] gate, acc[1] up; c0,c1 row g cols A,B; c2,c3 row g+8 cols A,B
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float gt = acc[0][nt][i] * gsc, up = acc[1][nt][i] * gsc;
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
      if (u == 0) {
        if (pairA >= 0 && g == 0) p.sumsq[pairA] = 0.f;
        if (pairB >= 0 && g == 0) p.sumsq[pairB] = 0.f;
      }
    } else {
      float ssA = 0.f, ssB = 0.f;
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const int f0 = 32 * u + 16 * m + g, f1 = f0 + 8;
        const float w0 = p.postw[f0], w1 = p.postw[f1];
        float y0 = __bfloat162float(__float2bfloat16(acc[m][nt][0] * gsc));
        float y1 = __bfloat162float(__float2bfloat16(acc[m][nt][1] * gsc));
        float y2 = __bfloat162float(__float2bfloat16(acc[m][nt][2] * gsc));
        float y3 = __bfloat162float(__float2bfloat16(acc[m][nt][3] * gsc));
        __nv_bfloat16 t0 = __float2bfloat16(y0 * w0), t1 = __float2bfloat16(y1 * w0);
        __nv_bfloat16 t2 = __float2bfloat16(y2 * w1), t3 = __float2bfloat16(y3 * w1);
        float f;
        f = __bfloat162float(t0); ssA += f * f;
        f = __bfloat162float(t2); ssA += f * f;
        f = __bfloat162float(t1); ssB += f * f;
        f = __bfloat162float(t3); ssB += f * f;
        if (pairA >= 0) { p.ybuf[(size_t)pairA * HD + f0] = t0; p.ybuf[(size_t)pairA * HD + f1] = t2; }
        if (pairB >= 0) { p.ybuf[(size_t)pairB * HD + f0] = t1; p.ybuf[(size_t)pairB * HD + f1] = t3; }
      }
      // reduce over g (lane bits 2..4)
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

template <int GEMM>
__global__ void __launch_bounds__(256) moe_gemm(Params p) {
  extern __shared__ __align__(1024) unsigned char smem[];
  Routing& r = *reinterpret_cast<Routing*>(smem + LUT_BYTES);
  init_lut(smem);
  build_routing(r, p.ids, p.M * TOPK, p.local_start);  // ends with __syncthreads
  const int lane = threadIdx.x & 31;
  const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nwarps = gridDim.x * (blockDim.x >> 5);
  const int units = GEMM == 1 ? U1 : U2;
  const int total = r.n_active * units;
  for (int t = warp; t < total; t += nwarps) {
    const int e = r.active[t / units], u = t % units;
    const int n = r.count[e];
    for (int col0 = 0; col0 < n; col0 += 32) {
      const int nc = min(32, n - col0);
      if (nc <= 8) warp_task<GEMM, 1, 4>(p, r, e, u, col0, nc, lane);
      else if (nc <= 16) warp_task<GEMM, 2, 4>(p, r, e, u, col0, nc, lane);
      else warp_task<GEMM, 4, 2>(p, r, e, u, col0, nc, lane);
    }
  }
}

__global__ void __launch_bounds__(256) moe_final(Params p) {
  const int t = blockIdx.x;
  __shared__ float coef[TOPK];
  __shared__ int pair[TOPK];
  if (threadIdx.x < TOPK) {
    int j = threadIdx.x;
    int e = p.ids[t * TOPK + j] - p.local_start;
    e = (e % 256 + 256) % 256;
    if (e < NEXP) {
      float ss = p.sumsq[t * TOPK + j];
      coef[j] = p.topw[t * TOPK + j] * rsqrtf(ss / HD + 1e-8f);
      pair[j] = t * TOPK + j;
    } else {
      coef[j] = 0.f;
      pair[j] = -1;
    }
  }
  __syncthreads();
  const int f = threadIdx.x * 16;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; i++) acc[i] = 0.f;
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    if (pair[j] < 0) continue;
    const uint4* src = reinterpret_cast<const uint4*>(p.ybuf + (size_t)pair[j] * HD + f);
    uint4 v0 = src[0], v1 = src[1];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
      acc[2 * i] += coef[j] * a.x; acc[2 * i + 1] += coef[j] * a.y;
      acc[8 + 2 * i] += coef[j] * b.x; acc[8 + 2 * i + 1] += coef[j] * b.y;
    }
  }
  uint4 o0, o1;
  __nv_bfloat162* q0 = reinterpret_cast<__nv_bfloat162*>(&o0);
  __nv_bfloat162* q1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    q0[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    q1[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
  }
  uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
  dst[0] = o0; dst[1] = o1;
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start,
                 torch::Tensor w13, torch::Tensor s13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor postw,
                 torch::Tensor inter, torch::Tensor ybuf, torch::Tensor sumsq, torch::Tensor out,
                 int64_t grid1, int64_t grid2) {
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
  auto stream = at::cuda::getCurrentCUDAStream();
  const int smem = LUT_BYTES + sizeof(Routing);
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moe_gemm<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(moe_gemm<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  moe_gemm<1><<<grid1, 256, smem, stream>>>(p);
  moe_gemm<2><<<grid2, 256, smem, stream>>>(p);
  moe_final<<<p.M, 256, 0, stream>>>(p);
}
"""

CPP_SRC = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start,
                 torch::Tensor w13, torch::Tensor s13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor postw,
                 torch::Tensor inter, torch::Tensor ybuf, torch::Tensor sumsq, torch::Tensor out,
                 int64_t grid1, int64_t grid2);
"""

_ext = None


def _module():
    global _ext
    if _ext is None:
        _ext = load_inline("muse_moe_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["moe_forward"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math", "-lineinfo"],
                           verbose=False)
    return _ext


N_EXPERTS = 256
LOCAL = 32
MAX_M = 512
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _layout_index(device):
    """For one 64-wide K chunk of a 16-row m-tile: per lane (32), k-step s (4), byte j (4),
    nibble h (2): (row offset within the m-tile, physical k within the chunk)."""
    lane = torch.arange(32, device=device).view(32, 1, 1, 1)
    s = torch.arange(4, device=device).view(1, 4, 1, 1)
    j = torch.arange(4, device=device).view(1, 1, 4, 1)
    h = torch.arange(2, device=device).view(1, 1, 1, 2)
    g, c = lane // 4, lane % 4
    a = 2 * j + h
    kk = 2 * c + (a & 1) + 8 * (a >= 4).long()
    roff = 8 * ((a >> 1) & 1)
    row = g + roff
    hh = (kk >= 8).long()
    e = kk & 1
    cc = (kk & 7) >> 1
    kphys = 16 * cc + 4 * s + 2 * hh + e
    return row.expand(32, 4, 4, 2), kphys.expand(32, 4, 4, 2)


def _e5m3(sf):
    """E4M3 scales (>= 0) -> E5M3 bytes of sf * 2^7 (bias 15), exact; 0 -> 0."""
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
    """w uint8 [R, K/2], sf e4m3 [R, K/16] for one expert -> (packed [U, 64, 2, 32, 16] uint8,
    scales [U, 8, 2, 32, 16] uint8). rows_of_unit: [U, 2, 16] row indices."""
    device = w.device
    R, K2 = w.shape
    K = K2 * 2
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, K)  # [R, K]
    sfv = sf.float()
    # negative scale: flip the codes' signs; zero scale: zero the codes (both lossless)
    neg = (sfv < 0).repeat_interleave(16, dim=1)
    codes = torch.where(neg, codes ^ 0x8, codes)
    zero = (sfv == 0).repeat_interleave(16, dim=1)
    codes = torch.where(zero, torch.zeros_like(codes), codes)
    sbytes = _e5m3(sfv)  # [R, K/16]
    row_l, k_l = _layout_index(device)  # [32,4,4,2]
    # rows of each element: [U, 1, 2, 32, 4, 4, 2]
    rows = rows_of_unit[:, :, row_l.flatten()].view(n_units, 1, 2, 32, 4, 4, 2)
    kc = torch.arange(64, device=device).view(1, 64, 1, 1, 1, 1, 1)
    kph = 64 * kc + k_l.view(1, 1, 1, 32, 4, 4, 2)
    vals = codes[rows, kph]  # [U, 64, 2, 32, 4, 4, 2]
    packed = (vals[..., 0] | (vals[..., 1] << 4)).to(torch.uint8).reshape(n_units, 64, 2, 32, 16)
    # scales: lane (g, c), chunk kc: (row g, block 4kc + c), (row g + 8, block 4kc + c)
    lane = torch.arange(32, device=device)
    g, c = lane // 4, lane % 4
    r2 = torch.stack([g, g + 8], dim=-1)  # [32, 2]
    srows = rows_of_unit[:, :, r2.flatten()].view(n_units, 1, 2, 32, 1, 2)
    kcs = torch.arange(64, device=device).view(64)
    blk = (4 * kcs.view(8, 8, 1) + c.view(1, 1, 32)).permute(0, 2, 1)  # [8 kcg, 32 lanes, 8 kc]
    blk = blk.view(1, 8, 1, 32, 8, 1)
    sv = sbytes[srows, blk]  # [U, 8, 2, 32, 8, 2]
    scales = sv.reshape(n_units, 8, 2, 32, 16).contiguous()
    return packed.contiguous(), scales


def prepare(weights: Weights):
    device = weights["w13"].device
    I = weights["w13"].shape[1] // 2
    H = weights["w2"].shape[1]
    assert I == 4096 and H == 4096
    u1 = torch.arange(256, device=device)
    rows13 = torch.stack([16 * u1.view(256, 1) + torch.arange(16, device=device),
                          I + 16 * u1.view(256, 1) + torch.arange(16, device=device)], dim=1)  # [256, 2, 16]
    u2 = torch.arange(128, device=device)
    rows2 = (32 * u2.view(128, 1, 1) + 16 * torch.arange(2, device=device).view(1, 2, 1)
             + torch.arange(16, device=device).view(1, 1, 16))  # [128, 2, 16]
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
    }
    _module()
    torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data["config"]
    assert cfg["local_start"] == 0 and cfg["local_count"] == LOCAL
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert M <= MAX_M
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    _module().moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                          state["w13"], state["s13"], state["gs13"], state["w2"], state["s2"], state["gs2"],
                          state["postw"], state["inter"], state["ybuf"], state["sumsq"], out, sms, sms)
    return out
