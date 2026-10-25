# okc: problem=muse_attention_decode
"""v1: fused split-KV decode attention over the paged FP8 cache.

attn_kernel: stream-K split of every request's keys over the CTAs (each CTA gets an equal share
of the batch's keys, possibly spanning requests). Per segment: QK-norm (+RoPE) of the block's
queries into FP8 MMA fragments, the block's new keys/values (written to the cache by the CTA
holding the request's last key), then a cp.async gather pipeline of 128-byte K and V rows into a
swizzled shared-memory ring, FP8 mma.sync for Q.K^T and P.V (P scaled by 2^8 into E4M3's normal
range, row sums from a ones column so they match the rounded P), online softmax. Each segment
writes a partial (m, l, O).
merge_kernel: merges a row's partials, applies RMS norm x sigmoid(gate)."""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEVI __device__ __forceinline__

namespace {

constexpr int HG = 2;          // kv heads per CTA work unit (one 128-byte row slice)
constexpr int TILE = 64;       // tokens per pipeline stage
constexpr int STAGES = 4;
constexpr int NTHR = 128;
constexpr int PSTRIDE = 68;    // floats per partial row: 64 O (permuted) + m + l + pad
constexpr float OFFSET = 8.0f; // P' = 2^(x - m + OFFSET): E4M3 normal range for small P

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int* page_table;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  float* part;
  int B, Hq, Hkv, qkv_stride, max_pages, page_shift, window, rope, P, nslot;
  float qk_scale;  // sm_scale * qk_scale_factor
};

template <int L> struct Cfg {
  static constexpr int MT = (L == 1) ? 1 : 2;      // m-tiles (16 rows) per warp
  static constexpr int KW = (L == 1) ? 32 : 64;    // keys per warp per tile
  static constexpr int NTL = KW / 8;               // QK n-tiles per warp per tile
  static constexpr int KS = KW / 32;               // PV k-steps per warp per tile
  static constexpr int QROWS = (L == 1) ? 16 : 64; // q rows per kv head (L=1: 8 real + 8 zero)
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

DEVI void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
DEVI uint32_t exp2_e4m3x2(float lo, float hi) {
  uint32_t h, e;
  uint16_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(h) : "f"(hi), "f"(lo));
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(e) : "r"(h));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(e));
  return (uint32_t)r;
}
DEVI void transpose4(uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
                     uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
  uint32_t t0 = __byte_perm(x0, x1, 0x5140), t1 = __byte_perm(x0, x1, 0x7362);
  uint32_t t2 = __byte_perm(x2, x3, 0x5140), t3 = __byte_perm(x2, x3, 0x7362);
  o0 = __byte_perm(t0, t2, 0x5410); o1 = __byte_perm(t0, t2, 0x7632);
  o2 = __byte_perm(t1, t3, 0x5410); o3 = __byte_perm(t1, t3, 0x7632);
}
// 16-byte chunk swizzle inside each 128-byte half row: conflict-free for the K fragment loads
// (quarter-warp: 2 tokens x 4 chunks) and the V fragment loads (half-warp: 4 tokens x 2 chunks).
DEVI int swz(int tok) { return (tok & 6) ^ ((tok & 1) << 2); }

struct Seg {
  int b, s, lo, o0, o1;
};

// Requests' key lists: [lo_b, s_b + L), lo_b = window start of the block's first token.
template <int L>
DEVI void load_lengths(const Params& p, int* s_seq, int* s_lo, int* s_K) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int b = tid; b < p.B; b += NTHR) {
    int s = p.seq_lens[b];
    s_seq[b] = s;
    s_lo[b] = p.window ? max(0, s - p.window + 1) : 0;
  }
  __syncthreads();
  if (warp == 0) {
    int carry = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      int b = b0 + lane;
      int n = (b < p.B) ? (s_seq[b] + L - s_lo[b]) : 0;
      int x = n;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (b < p.B) s_K[b] = carry + x - n;
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) s_K[p.B] = carry;
  }
  __syncthreads();
}

template <int L>
DEVI void compute_tile(const uint8_t* tile, int pos0, int v0, int v1, bool need_mask, int s, int window,
                       const uint32_t (&qa)[Cfg<L>::MT][2][4], float (&o)[Cfg<L>::MT][9][4],
                       float (&m)[Cfg<L>::MT][2], float cs, int h, int key_off, int mt0, int g, int t) {
  constexpr int MT = Cfg<L>::MT, NTL = Cfg<L>::NTL, KS = Cfg<L>::KS;
  float sc[MT][NTL][4];
  #pragma unroll
  for (int nt = 0; nt < NTL; nt++) {
    const int key = key_off + nt * 8 + g;
    const uint4 kb = *reinterpret_cast<const uint4*>(tile + key * 256 + (((4 * h + t) ^ swz(key)) << 4));
    #pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
      mma_fp8(sc[mt][nt], qa[mt][0][0], qa[mt][0][1], qa[mt][0][2], qa[mt][0][3], kb.x, kb.y);
      mma_fp8(sc[mt][nt], qa[mt][1][0], qa[mt][1][1], qa[mt][1][2], qa[mt][1][3], kb.z, kb.w);
    }
  }
  if (need_mask) {
    #pragma unroll
    for (int mt = 0; mt < MT; mt++)
      #pragma unroll
      for (int nt = 0; nt < NTL; nt++)
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const int kp = pos0 + key_off + nt * 8 + 2 * t + (e & 1);
          const int j = (L == 1) ? 0 : 2 * (mt0 + mt) + (e >> 1);
          const bool ok = kp >= v0 && kp < v1 && kp <= s + j && (window == 0 || kp > s + j - window);
          if (!ok) sc[mt][nt][e] = -INFINITY;
        }
  }
  // Online softmax: running max in the scaled log2 domain.
  float mnew[MT][2];
  bool grow = false;
  #pragma unroll
  for (int mt = 0; mt < MT; mt++)
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      if (L == 1 && hf == 1) { mnew[mt][hf] = m[mt][hf]; continue; }
      float mx = -INFINITY;
      #pragma unroll
      for (int nt = 0; nt < NTL; nt++) mx = fmaxf(mx, fmaxf(sc[mt][nt][2 * hf], sc[mt][nt][2 * hf + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mnew[mt][hf] = fmaxf(m[mt][hf], mx * cs);
      grow |= mnew[mt][hf] > m[mt][hf];
    }
  if (__any_sync(0xffffffffu, grow)) {
    #pragma unroll
    for (int mt = 0; mt < MT; mt++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        if (L == 1 && hf == 1) continue;
        const float alpha = (mnew[mt][hf] == -INFINITY) ? 1.f : exp2f(m[mt][hf] - mnew[mt][hf]);
        #pragma unroll
        for (int i = 0; i < 9; i++) { o[mt][i][2 * hf] *= alpha; o[mt][i][2 * hf + 1] *= alpha; }
        m[mt][hf] = mnew[mt][hf];
      }
  }
  // P' = 2^(S*cs - m + OFFSET) as E4M3, packed straight into the PV A fragments (keys of
  // k-step q, logical k 4t..4t+3 <-> n-tiles 4q,4q+1 cols 2t,2t+1; 16+4t.. <-> n-tiles 4q+2,4q+3).
  uint32_t pa[MT][KS][4];
  #pragma unroll
  for (int mt = 0; mt < MT; mt++) {
    float nm[2];
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) nm[hf] = (m[mt][hf] == -INFINITY) ? 0.f : OFFSET - m[mt][hf];
    #pragma unroll
    for (int q = 0; q < KS; q++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        if (L == 1 && hf == 1) { pa[mt][q][1] = 0u; pa[mt][q][3] = 0u; continue; }
        uint32_t u[4];
        #pragma unroll
        for (int k = 0; k < 4; k++)
          u[k] = exp2_e4m3x2(fmaf(sc[mt][4 * q + k][2 * hf], cs, nm[hf]), fmaf(sc[mt][4 * q + k][2 * hf + 1], cs, nm[hf]));
        pa[mt][q][hf] = u[0] | (u[1] << 16);
        pa[mt][q][2 + hf] = u[2] | (u[3] << 16);
      }
  }
  // P.V: B fragment = V[keys][dims 8g..8g+7], byte-transposed so each register holds 4 keys of one dim.
  #pragma unroll
  for (int q = 0; q < KS; q++) {
    uint2 v[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
      const int key = key_off + 32 * q + 8 * (k >> 1) + 2 * t + (k & 1);
      v[k] = *reinterpret_cast<const uint2*>(tile + key * 256 + 128 + (((4 * h + (g >> 1)) ^ swz(key)) << 4) + ((g & 1) << 3));
    }
    uint32_t b0[8], b1[8];
    transpose4(v[0].x, v[1].x, v[2].x, v[3].x, b0[0], b0[1], b0[2], b0[3]);
    transpose4(v[0].y, v[1].y, v[2].y, v[3].y, b0[4], b0[5], b0[6], b0[7]);
    transpose4(v[4].x, v[5].x, v[6].x, v[7].x, b1[0], b1[1], b1[2], b1[3]);
    transpose4(v[4].y, v[5].y, v[6].y, v[7].y, b1[4], b1[5], b1[6], b1[7]);
    #pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) mma_fp8(o[mt][i], pa[mt][q][0], pa[mt][q][1], pa[mt][q][2], pa[mt][q][3], b0[i], b1[i]);
      mma_fp8(o[mt][8], pa[mt][q][0], pa[mt][q][1], pa[mt][q][2], pa[mt][q][3], 0x38383838u, 0x38383838u);
    }
  }
}

template <int L>
__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p) {
  constexpr int MT = Cfg<L>::MT, QROWS = Cfg<L>::QROWS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* tiles = smem;                                         // [STAGES][TILE][256]
  int* idxr = reinterpret_cast<int*>(smem + STAGES * TILE * 256); // [2*STAGES][TILE]
  uint8_t* Qs = reinterpret_cast<uint8_t*>(idxr + 2 * STAGES * TILE);  // [HG][QROWS][64]
  float* sct = reinterpret_cast<float*>(Qs + HG * QROWS * 64);   // [L][32][2] cos, sin
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);     // [L][256]: K (2 heads) | V (2 heads)
  int* s_seq = reinterpret_cast<int*>(newkv + L * 256);
  int* s_lo = s_seq + p.B;
  int* s_K = s_lo + p.B;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = blockIdx.y, cta = blockIdx.x;
  const int h = warp & 1;
  const int key_off = (L == 1) ? (warp >> 1) * 32 : 0;
  const int mt0 = (L == 1) ? 0 : (warp >> 1) * 2;
  const int row_bytes = p.Hkv * 64;
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  const int page_mask = (1 << p.page_shift) - 1;

  load_lengths<L>(p, s_seq, s_lo, s_K);
  const long long T = s_K[p.B];
  const int g0 = (int)((long long)cta * T / p.P), g1 = (int)((long long)(cta + 1) * T / p.P);
  if (g0 >= g1) return;
  int b = 0;
  while (b + 1 < p.B && s_K[b + 1] <= g0) b++;

  for (; b < p.B && s_K[b] < g1; b++) {
    const int s = s_seq[b], lo = s_lo[b];
    const int o0 = max(g0, s_K[b]) - s_K[b], o1 = min(g1, s_K[b + 1]) - s_K[b];
    const int p0 = lo + o0, p1 = lo + o1;   // key positions [p0, p1)
    const int c1 = min(p1, s);              // cache part [p0, c1)
    const int ncache = max(0, c1 - p0);
    const int ntiles = (ncache + TILE - 1) / TILE;
    const int* ptab = p.page_table + (size_t)b * p.max_pages;
    const uint8_t* kbase = p.k_cache + grp * (HG * 64);
    const uint8_t* vbase = p.v_cache + grp * (HG * 64);

    auto issue_idx = [&](int tl) {
      if (tl < ntiles) {
        int* dst = idxr + (tl % (2 * STAGES)) * TILE;
        for (int k = tid; k < TILE; k += NTHR) {
          const int pos = p0 + tl * TILE + k;
          const bool ok = pos < c1;
          cp_async4(smem_u32(dst + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
        }
      }
    };
    auto issue_gather = [&](int tl) {
      if (tl < ntiles) {
        const int* idx = idxr + (tl % (2 * STAGES)) * TILE;
        uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
        const int ch = tid & 15, half = ch >> 3, c = ch & 7;
        const uint8_t* base = half ? vbase : kbase;
        #pragma unroll
        for (int k = 0; k < TILE / 8; k++) {
          const int tk = (tid >> 4) + 8 * k;
          const int pos = p0 + tl * TILE + tk;
          const bool ok = pos < c1;
          const long long row = ok ? ((long long)idx[tk] << p.page_shift) + (pos & page_mask) : 0;
          cp_async16(smem_u32(dst + tk * 256 + half * 128 + ((c ^ swz(tk)) << 4)),
                     base + row * row_bytes + c * 16, ok ? 16 : 0);
        }
      }
    };

    // Page-table entries for the first 2*STAGES-1 tiles, then the first STAGES-1 tiles' rows.
    for (int tl = 0; tl < 2 * STAGES - 1; tl++) issue_idx(tl);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl); cp_commit(); }

    // Queries: RMS norm (+RoPE), E4M3, into Qs[h][row][64] (row = token*8 + head in group).
    if (p.rope) {
      for (int k = tid; k < L * 32; k += NTHR) {
        const int j = k >> 5, i = k & 31;
        const float ang = (float)(s + j) * __ldg(p.inv_freq + i);
        float sn, cn;
        sincosf(ang, &sn, &cn);
        sct[k * 2] = cn;
        sct[k * 2 + 1] = sn;
      }
      __syncthreads();
    }
    const bool has_new = p1 > s;
    {
      // rows: L*16 query rows, then (if has_new) L*2 key rows and L*2 value rows
      const int nq = L * 16;
      const int nrow = nq + (has_new ? L * 4 : 0);
      for (int r = tid; r < nrow; r += NTHR) {
        int j, src_off, kind;  // kind 0 = q, 1 = k, 2 = v
        int hh, i = 0;
        if (r < nq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; kind = 0;
                      src_off = (grp * 16 + qq) * 64; }
        else { const int rr = r - nq; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1;
               src_off = p.Hq * 64 + (kind == 2 ? p.Hkv * 64 : 0) + (grp * HG + hh) * 64; }
        const __nv_bfloat16* src = p.qkv + (size_t)(b * L + j) * p.qkv_stride + src_off;
        float x[64];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
          const uint4 u = __ldg(reinterpret_cast<const uint4*>(src) + k);
          const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&u);
          #pragma unroll
          for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * k + 2 * e] = f.x; x[8 * k + 2 * e + 1] = f.y; }
        }
        float scale = 1.f;
        if (kind != 2) {
          float ss = 0.f;
          #pragma unroll
          for (int k = 0; k < 64; k++) ss = fmaf(x[k], x[k], ss);
          const float r_ = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int k = 0; k < 64; k++) x[k] *= r_;
          if (p.rope) {
            #pragma unroll
            for (int k = 0; k < 32; k++) {
              const float cn = sct[(j * 32 + k) * 2], sn = sct[(j * 32 + k) * 2 + 1];
              const float a = x[2 * k], bb = x[2 * k + 1];
              x[2 * k] = a * cn - bb * sn;
              x[2 * k + 1] = a * sn + bb * cn;
            }
          }
          if (kind == 1) scale = 1.f / ks;
        } else {
          scale = 1.f / vs;
        }
        uint32_t w[16];
        #pragma unroll
        for (int k = 0; k < 16; k++)
          w[k] = e4m3x2(x[4 * k] * scale, x[4 * k + 1] * scale) | (e4m3x2(x[4 * k + 2] * scale, x[4 * k + 3] * scale) << 16);
        uint8_t* dst = (kind == 0) ? (Qs + (hh * QROWS + j * 8 + i) * 64)
                                   : (newkv + j * 256 + (kind - 1) * 128 + hh * 64);
        #pragma unroll
        for (int k = 0; k < 4; k++) reinterpret_cast<uint4*>(dst)[k] = make_uint4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
        // The CTA holding the request's last key stores the block's new rows in the cache.
        if (kind != 0 && p1 == s + L) {
          const long long crow = p.cache_loc[b * L + j];
          uint8_t* cdst = (kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64;
          #pragma unroll
          for (int k = 0; k < 4; k++) reinterpret_cast<uint4*>(cdst)[k] = make_uint4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
        }
      }
      if (L == 1) {  // zero padding rows 8..15 of each head
        for (int k = tid; k < HG * 8 * 4; k += NTHR) {
          const int hh = k >> 5, rr = 8 + ((k >> 2) & 7), c = k & 3;
          reinterpret_cast<uint4*>(Qs + (hh * QROWS + rr) * 64)[c] = make_uint4(0, 0, 0, 0);
        }
      }
    }
    __syncthreads();
    uint32_t qa[MT][2][4];
    #pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      const int r0 = (mt0 + mt) * 16 + g;
      const uint4 x0 = *reinterpret_cast<const uint4*>(Qs + (h * QROWS + r0) * 64 + t * 16);
      const uint4 x1 = *reinterpret_cast<const uint4*>(Qs + (h * QROWS + r0 + 8) * 64 + t * 16);
      qa[mt][0][0] = x0.x; qa[mt][0][1] = x1.x; qa[mt][0][2] = x0.y; qa[mt][0][3] = x1.y;
      qa[mt][1][0] = x0.z; qa[mt][1][1] = x1.z; qa[mt][1][2] = x0.w; qa[mt][1][3] = x1.w;
    }
    float o[MT][9][4];
    float m[MT][2];
    #pragma unroll
    for (int mt = 0; mt < MT; mt++) {
      m[mt][0] = m[mt][1] = -INFINITY;
      #pragma unroll
      for (int i = 0; i < 9; i++) o[mt][i][0] = o[mt][i][1] = o[mt][i][2] = o[mt][i][3] = 0.f;
    }
    const bool sliding = p.window > 0;
    const int safe_lo = sliding ? (s + L - p.window) : -2147483647;  // keys >= this are in every row's window

    for (int it = 0; it < ntiles; it++) {
      issue_gather(it + STAGES - 1);
      issue_idx(it + 2 * STAGES - 1);
      cp_commit();
      cp_wait<STAGES - 1>();
      __syncthreads();
      const int pos0 = p0 + it * TILE;
      const bool need_mask = (pos0 + TILE > c1) || (pos0 < safe_lo);
      compute_tile<L>(tiles + (it % STAGES) * TILE * 256, pos0, p0, c1, need_mask, s, p.window, qa, o, m, cs,
                      h, key_off, mt0, g, t);
    }
    cp_wait<0>();
    __syncthreads();
    if (has_new) {
      // The block's new keys as one masked tile at positions s .. s+L-1.
      uint8_t* tile = tiles;
      for (int k = tid; k < TILE * 16; k += NTHR) {
        const int tk = k >> 4, ch = k & 15, half = ch >> 3, c = ch & 7;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (tk < L) val = reinterpret_cast<const uint4*>(newkv + tk * 256 + half * 128)[c];
        *reinterpret_cast<uint4*>(tile + tk * 256 + half * 128 + ((c ^ swz(tk)) << 4)) = val;
      }
      __syncthreads();
      compute_tile<L>(tile, s, max(p0, s), p1, true, s, p.window, qa, o, m, cs, h, key_off, mt0, g, t);
      __syncthreads();
    }

    // Partials. L=1: the two key-half warps of a head merge through shared memory first.
    float* part = p.part + ((size_t)grp * p.nslot + (cta + b)) * (L * 16) * PSTRIDE;
    if (L == 1) {
      float* scr = reinterpret_cast<float*>(tiles);  // [HG][8 rows][4 t][18]
      if (warp >= 2) {
        float* d = scr + ((h * 8 + g) * 4 + t) * 18;
        #pragma unroll
        for (int i = 0; i < 8; i++) { d[2 * i] = o[0][i][0]; d[2 * i + 1] = o[0][i][1]; }
        d[16] = m[0][0];
        d[17] = o[0][8][0];
      }
      __syncthreads();
      if (warp < 2) {
        const float* d = scr + ((h * 8 + g) * 4 + t) * 18;
        const float m2 = d[16], l2 = d[17];
        const float mm = fmaxf(m[0][0], m2);
        const float w1 = (m[0][0] == -INFINITY) ? 0.f : exp2f(m[0][0] - mm);
        const float w2 = (m2 == -INFINITY) ? 0.f : exp2f(m2 - mm);
        float* prow = part + (h * 8 + g) * PSTRIDE;
        float vals[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          vals[2 * i] = o[0][i][0] * w1 + d[2 * i] * w2;
          vals[2 * i + 1] = o[0][i][1] * w1 + d[2 * i + 1] * w2;
        }
        #pragma unroll
        for (int k = 0; k < 4; k++)
          reinterpret_cast<float4*>(prow + 16 * t)[k] = make_float4(vals[4 * k], vals[4 * k + 1], vals[4 * k + 2], vals[4 * k + 3]);
        if (t == 0) { prow[64] = mm; prow[65] = o[0][8][0] * w1 + l2 * w2; }
      }
      __syncthreads();
    } else {
      #pragma unroll
      for (int mt = 0; mt < MT; mt++)
        #pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const int j = 2 * (mt0 + mt) + hf;
          float* prow = part + (j * 16 + h * 8 + g) * PSTRIDE;
          #pragma unroll
          for (int k = 0; k < 4; k++)
            reinterpret_cast<float4*>(prow + 16 * t)[k] =
                make_float4(o[mt][2 * k][2 * hf], o[mt][2 * k][2 * hf + 1], o[mt][2 * k + 1][2 * hf], o[mt][2 * k + 1][2 * hf + 1]);
          if (t == 0) { prow[64] = m[mt][hf]; prow[65] = o[mt][8][2 * hf]; }
        }
    }
  }
}

struct MParams {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const float* v_scale;
  const float* part;
  __nv_bfloat16* out;
  int B, Hq, qkv_stride, window, P, nslot;
};

// One warp per (b, j, q head) row. Partial dims are permuted: position 16t + 2i + e holds
// dim 16t + 8e + i, so lane l (positions 2l, 2l+1) owns dims 16(l/8) + l%8 and that + 8.
template <int L>
__global__ void merge_kernel(MParams p) {
  const int lane = threadIdx.x & 31;
  const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nrows = p.B * L * p.Hq;
  if (wid >= nrows) return;
  const int qh = wid % p.Hq, j = (wid / p.Hq) % L, b = wid / (p.Hq * L);
  long long Kb = 0, Kb1 = 0, T = 0;
  for (int b0 = 0; b0 < p.B; b0 += 32) {
    const int bb = b0 + lane;
    int n = 0;
    if (bb < p.B) {
      const int s = p.seq_lens[bb];
      const int lo = p.window ? max(0, s - p.window + 1) : 0;
      n = s + L - lo;
    }
    int x = n;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    const int tot = __shfl_sync(0xffffffffu, x, 31);
    if (b >= b0 && b < b0 + 32) {
      const int xe = __shfl_sync(0xffffffffu, x, b - b0), ne = __shfl_sync(0xffffffffu, n, b - b0);
      Kb = T + xe - ne;
      Kb1 = T + xe;
    }
    T += tot;
  }
  const int i0 = (int)(((Kb + 1) * p.P - 1) / T), i1 = (int)((Kb1 * p.P - 1) / T);
  const int grp = qh >> 4, qq = qh & 15;
  const float* base = p.part + ((size_t)grp * p.nslot) * (L * 16) * PSTRIDE + (j * 16 + qq) * PSTRIDE;
  const size_t sstride = (size_t)(L * 16) * PSTRIDE;
  float M = -INFINITY;
  for (int i = i0 + lane; i <= i1; i += 32) M = fmaxf(M, base[(i + b) * sstride + 64]);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  float a0 = 0.f, a1 = 0.f, lsum = 0.f;
  for (int i = i0; i <= i1; i++) {
    const float* pr = base + (i + b) * sstride;
    const float mi = pr[64];
    const float w = (mi == -INFINITY) ? 0.f : exp2f(mi - M);
    const float2 ov = reinterpret_cast<const float2*>(pr)[lane];
    a0 = fmaf(w, ov.x, a0);
    a1 = fmaf(w, ov.y, a1);
    lsum = fmaf(w, pr[65], lsum);
  }
  const float vs = __ldg(p.v_scale);
  const float inv = vs / lsum;
  const float x0 = a0 * inv, x1 = a1 * inv;
  float ss = x0 * x0 + x1 * x1;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const int d0 = 16 * (lane >> 3) + (lane & 7), d1 = d0 + 8;
  const __nv_bfloat16* gate = p.qkv + (size_t)(b * L + j) * p.qkv_stride + (size_t)(p.qkv_stride - p.Hq * 64) + qh * 64;
  const float g0 = __bfloat162float(gate[d0]), g1 = __bfloat162float(gate[d1]);
  __nv_bfloat16* out = p.out + (size_t)(b * L + j) * p.Hq * 64 + qh * 64;
  out[d0] = __float2bfloat16(x0 * r / (1.f + __expf(-g0)));
  out[d1] = __float2bfloat16(x1 * r / (1.f + __expf(-g1)));
}

}  // namespace

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor part, torch::Tensor out,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,
         int64_t P, int64_t nslot, double qk_scale) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.part = part.data_ptr<float>();
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.qkv_stride = qkv.size(-1); p.max_pages = page_table.size(1);
  p.page_shift = page_shift; p.window = window; p.rope = rope; p.P = P; p.nslot = nslot;
  p.qk_scale = (float)qk_scale;
  const int ngrp = Hkv / HG;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int qrows = (L == 1) ? 16 : 64;
  const size_t smem = STAGES * TILE * 256 + 2 * STAGES * TILE * 4 + HG * qrows * 64 + L * 64 * 4 + L * 256 + (3 * B + 1) * 4;
  dim3 grid(P, ngrp);
  if (L == 1) {
    cudaFuncSetAttribute(attn_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attn_kernel<1><<<grid, NTHR, smem, st>>>(p);
  } else {
    cudaFuncSetAttribute(attn_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attn_kernel<8><<<grid, NTHR, smem, st>>>(p);
  }
  MParams mp;
  mp.qkv = p.qkv; mp.seq_lens = p.seq_lens; mp.v_scale = p.v_scale; mp.part = p.part;
  mp.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  mp.B = B; mp.Hq = Hq; mp.qkv_stride = p.qkv_stride; mp.window = window; mp.P = P; mp.nslot = nslot;
  const int rows = B * L * Hq;
  const int mblocks = (rows * 32 + 255) / 256;
  if (L == 1) merge_kernel<1><<<mblocks, 256, 0, st>>>(mp);
  else merge_kernel<8><<<mblocks, 256, 0, st>>>(mp);
}
"""

CPP_SRC = """
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor part, torch::Tensor out,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,
         int64_t P, int64_t nslot, double qk_scale);
"""

_mod = None
_bufs = {}


def _module():
    global _mod
    if _mod is None:
        _mod = load_inline("muse_attn_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["run"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math"], verbose=False)
    return _mod


def _num_ctas(batch, length, cfg, max_pages):
    window = cfg["window"]
    keys = batch * ((window + length - 1) if window else max_pages * cfg["page_size"])
    return max(1, min(264, (keys + 127) // 128))


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert d == 64 and hq == 8 * hkv and hkv % 2 == 0 and length in (1, 8)
    page = cfg["page_size"]
    assert page & (page - 1) == 0
    qkv = data["qkv"]
    dev = qkv.device
    max_pages = data["page_table"].shape[1]
    P = _num_ctas(batch, length, cfg, max_pages)
    key = (batch, length, hq, hkv, P, cfg["rope_theta"], dev)
    if key not in _bufs:
        nslot = P + batch
        part = torch.empty((hkv // 2) * nslot * length * 16 * 68, dtype=torch.float32, device=dev)
        theta = cfg["rope_theta"] or 1.0
        inv_freq = (1.0 / (theta ** (torch.arange(0, d, 2, device=dev).float() / d))).contiguous()
        _bufs[key] = (part, inv_freq, nslot)
    part, inv_freq, nslot = _bufs[key]
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    _module().run(qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                  data["k_scale"], data["v_scale"], inv_freq, part, out, batch, length, hq, hkv,
                  page.bit_length() - 1, cfg["window"], 1 if cfg["rope_theta"] else 0, P, nslot,
                  cfg["sm_scale"] * cfg["qk_scale_factor"])
    return out
