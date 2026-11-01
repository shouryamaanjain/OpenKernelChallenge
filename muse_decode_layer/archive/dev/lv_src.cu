#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define DEVI __device__ __forceinline__
namespace lv {
constexpr float OFFSET = 8.0f;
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
  float* gpart;      // [B*NG][K][ROWS][PSTR] cluster partials (K > 1)
  int* counter;      // [B*NG*C], zero between calls
  __nv_bfloat16* out;
  int B, Hq, Hkv, qkv_stride, max_pages, page_shift, window, rope, K, ngrp, pt_prefetch;
  float qk_scale;    // sm_scale * qk_scale_factor
  int sortn;         // q_len 1 full attention: > 0 = gather the CTA's keys in page-bucket order (sorted buffer of sortn ints)
  int bshift;        // page index >> bshift = bucket (< 64)
};
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void hmma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void fp8x4_to_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
DEVI uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
DEVI float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI uint32_t map_rank(uint32_t saddr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(saddr), "r"(rank));
  return r;
}
DEVI int cluster_rank() { int r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
DEVI void mbar_arrive_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(tx) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
DEVI void st_async_v2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
DEVI void st_async_v4u(uint32_t raddr, uint4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rbar) : "memory");
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI float rcp_approx(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// ================================================================ lean verify1 sliding (q_len 8, window 2048, page 1, RoPE, 8 query
// heads per KV head). grid (16, 4 B), clusters of 16, 128 threads. blockIdx.y = (b * Hkv + kh) * 2 + th: request b, KV head kh, token
// half th (tokens 4th..4th+3: 32 query rows). CTA r takes the past positions [P - 2048 + 128 r, +128) (P = seq_lens[b]; P - 2048 is
// outside every token's window) and r = 15 also the block's 8 new keys (positions P..P+7, causal). Each thread gathers one key's K and V
// half rows straight into registers and stores them as f16 tiles; warp w = (row group rg = w & 1: tokens 4th + 2rg (rows g) and
// 4th + 2rg + 1 (rows g + 8), head g; key half kh2 = w >> 1). The key halves merge in shared memory; the 16 CTAs' normalized f16 partials
// go by DSMEM pushes to the rows' owners (row R = 8 token + head of the cluster's 32: owner R / 2), which finalize.
constexpr int LV_KS = 144;                  // key slots: 128 past + 8 new + 8 padding
constexpr int LV_NT = 256;
constexpr int LV_SMEM = 2 * LV_KS * 128 + 32 * 128 + 16 * 2 * 128 + 32 * 8 + 2 * 4 * 32 * 36 * 4 + 256 * 8 + 8 * 2 * 128 + 2 * 32 * 4 + 8 * 8 + 16;
DEVI uint32_t lv_swz(int row, int chunk) { return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
DEVI void lv_ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void lv_ldsm2(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
DEVI void lv_ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI uint32_t lv_h2ex2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
DEVI uint4 lv_ldg128(const void* a) {   // read-only 16-byte load; the L2 fills the whole 128-byte line (the other head's half)
  uint4 v;
  asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
DEVI void lv_f16chunks(const uint4 x, uint4& c0, uint4& c1) {   // 16 e4m3 -> two 8-dim f16 chunks
  fp8x4_to_f16(x.x, c0.x, c0.y); fp8x4_to_f16(x.y, c0.z, c0.w);
  fp8x4_to_f16(x.z, c1.x, c1.y); fp8x4_to_f16(x.w, c1.z, c1.w);
}

template <int VAR>   // bit 0: two independent QK accumulators per n-tile; bit 1: fixed-reference key-quarter merge
__global__ void __launch_bounds__(LV_NT, 1) lean8s_kernel(Params p) {
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache),
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.out));
  asm volatile("" :: "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "f"(p.qk_scale));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* K16 = smem;                                             // [LV_KS][128] f16 keys, swizzled 16-byte chunks
  uint8_t* V16 = K16 + LV_KS * 128;                                // [LV_KS][128] f16 values
  uint8_t* Q16 = V16 + LV_KS * 128;                                // [32][128] f16 scaled queries
  uint8_t* RXd = Q16 + 32 * 128;                                   // [16 src][2 rows][4 t][16 f16]
  float2* RXml = reinterpret_cast<float2*>(RXd + 16 * 2 * 128);    // [16 src][2 rows] (m, l)
  float* MRG = reinterpret_cast<float*>(RXml + 32);                // [2 rg][4 kq][32 lanes][36]: key-quarter merge
  float2* sct = reinterpret_cast<float2*>(MRG + 2 * 4 * 32 * 36);  // [8 positions][32 frequencies] (cos, sin)
  uint8_t* nkv = reinterpret_cast<uint8_t*>(sct + 256);            // [8 tokens][k, v][128 B] bf16 (last CTA)
  __half2* gsg = reinterpret_cast<__half2*>(nkv + 8 * 2 * 128);    // [2 rows][32] sigmoid(gate)
  int64_t* scl = reinterpret_cast<int64_t*>(gsg + 64);             // [8] cache rows of the new tokens
  uint64_t* rxbar = reinterpret_cast<uint64_t*>(scl + 8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int yb = blockIdx.y, th = yb & 1, kh = (yb >> 1) % p.Hkv, b = (yb >> 1) / p.Hkv;
  const bool last = rank == 15;
  const size_t tok0 = (size_t)b * 8;
  const __nv_bfloat16* qrow0 = p.qkv + tok0 * p.qkv_stride;
  const int* ptab = p.page_table + (size_t)b * p.max_pages;

  // ---- 1. independent loads: length, scales, the page-table row (into L2), query rows, new key/value rows, cache rows, gates
  const int P = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  {
    const int nl = (p.max_pages * 4 + 127) >> 7, nq = 2 * p.Hkv * 16 * LV_NT;
    for (int k = ((yb % (2 * p.Hkv)) * 16 + rank) * LV_NT + tid; k < nl; k += nq)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + (size_t)k * 128));
  }
  const int qr = tid >> 3, qd = (tid & 7) * 8;                     // query row qr (token 4th + qr / 8, head qr % 8), dims qd..qd+7
  const int qtok = 4 * th + (qr >> 3);
  const float fr = __ldg(p.inv_freq + (tid & 31));
  int64_t cl = 0;
  if (last && tid < 8) cl = __ldg(p.cache_loc + tok0 + tid);

  // ---- 2. keys: warp w gathers key slots 16w..16w+15, lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3), i = 0, 1
  const int kbase = P - 2048 + 128 * rank;                        // position of key slot 0 (P - 2048 is in no token's window)
  const int gk0 = 16 * warp + (lane >> 2), gc = lane & 3;
  int ent[2];
  #pragma unroll
  for (int i = 0; i < 2; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }
  {   // RoPE table for positions P..P+7 (fills the entries' latency)
    float sn, cn;
    sincosf((float)(P + (tid >> 5)) * fr, &sn, &cn);
    sct[tid] = make_float2(cn, sn);
  }
  uint4 kr[2], vr[2];
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
    } else {
      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");   // layer: the qkv GEMV's rows from here on
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)qtok * p.qkv_stride + (kh * 8 + (qr & 7)) * 64 + qd));
  uint4 nv = make_uint4(0, 0, 0, 0);
  if (last && tid < 128)   // thread -> (token tid >> 4, k/v (tid >> 3) & 1, 8-dim chunk tid & 7)
    nv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(tid >> 4) * p.qkv_stride + p.Hq * 64 + ((tid >> 3) & 1) * p.Hkv * 64 + kh * 64 + (tid & 7) * 8));
  uint4 gv = make_uint4(0, 0, 0, 0);
  if (tid < 16) {   // gates of the two owned rows R = 2 rank + lr (token 4th + R / 8, head R % 8)
    const int R = 2 * rank + (tid >> 3);
    gv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (kh * 8 + (R & 7)) * 64 + (tid & 7) * 8));
  }
  if (last && tid < 128) {
    *reinterpret_cast<uint4*>(nkv + tid * 16) = nv;
    if (tid < 8) scl[tid] = cl;
  }
  if (tid < 16) {   // sigmoid(gate) -> f16
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(gh[i]);
      gsg[(tid >> 3) * 32 + (tid & 7) * 4 + i] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * f.x)),
                                                                   rcp_approx(1.f + ex2(-1.4426950408889634f * f.y)));
    }
  }
  if (tid == 0) {   // the merge's transaction barrier: 16 sources x 2 rows x (128 + 8) B
    mbar_init(smem_u32(rxbar), 1);
    mbar_arrive_expect_tx(smem_u32(rxbar), 16u * 2u * 136u);
  }
  __syncthreads();   // RoPE table, new rows, gates
  cluster_arrive();

  // ---- 3. queries: RMS norm, RoPE, x (sm_scale * qk_scale_factor * log2 e * k_scale) -> f16 (scores come out in log2 units)
  {
    float x[8];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    #pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __bfloat1622float2(h0[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qk_scale * 1.4426950408889634f * ks;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 cs = sct[qtok * 32 + (qd >> 1) + i];
      const float a = x[2 * i], c = x[2 * i + 1];
      x[2 * i] = (a * cs.x - c * cs.y) * sc;
      x[2 * i + 1] = (a * cs.y + c * cs.x) * sc;
    }
    *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, qd >> 3)) = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
  }
  if (last && tid < 128) {   // ---- the block's new keys (RMS norm, RoPE) and values -> e4m3 -> cache rows and key slots 128..135
    const int tk = tid >> 4, kind = (tid >> 3) & 1, ch = tid & 7;
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(nkv + tid * 16);
    #pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __bfloat1622float2(hv[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) ss = fmaf(x[i], x[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (kind == 0) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 cs = sct[tk * 32 + ch * 4 + i];
        const float a = x[2 * i] * rn, c = x[2 * i + 1] * rn;
        x[2 * i] = a * cs.x - c * cs.y;
        x[2 * i + 1] = a * cs.y + c * cs.x;
      }
    }
    const float isc = 1.f / (kind == 0 ? ks : vs);
    uint2 w;
    w.x = e4m3x2(x[0] * isc, x[1] * isc) | (e4m3x2(x[2] * isc, x[3] * isc) << 16);
    w.y = e4m3x2(x[4] * isc, x[5] * isc) | (e4m3x2(x[6] * isc, x[7] * isc) << 16);
    if (th == 0) *reinterpret_cast<uint2*>((kind == 0 ? p.k_cache : p.v_cache) + (scl[tk] * p.Hkv + kh) * 64 + ch * 8) = w;
    uint4 hc;
    fp8x4_to_f16(w.x, hc.x, hc.y);
    fp8x4_to_f16(w.y, hc.z, hc.w);
    *reinterpret_cast<uint4*>((kind == 0 ? K16 : V16) + lv_swz(128 + tk, ch)) = hc;
    *reinterpret_cast<uint4*>((tid < 64 ? K16 : V16) + lv_swz(136 + ((tid >> 3) & 7), tid & 7)) = make_uint4(0, 0, 0, 0);   // padding
  }
  // ---- 4. the gathered rows as f16 tiles
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    uint4 c0, c1;
    lv_f16chunks(kr[i], c0, c1);
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    lv_f16chunks(vr[i], c0, c1);
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
  }
  __syncthreads();

  // ---- 5. warp (rg, kq): S = Q.K^T over key slots 32kq..32kq+31 (kq = 3 of the last CTA: + the new keys' n-tile), softmax with its
  // own max, O = P.V
  const int rg = warp & 1, kq = warp >> 1, kb = 32 * kq;
  const bool xn = last && kq == 3;
  const uint32_t K16u = smem_u32(K16), V16u = smem_u32(V16), Q16u = smem_u32(Q16);
  uint32_t qa[4][4];
  #pragma unroll
  for (int c = 0; c < 4; c++)
    lv_ldsm4(Q16u + lv_swz(16 * rg + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * c + (lane >> 4)), qa[c][0], qa[c][1], qa[c][2], qa[c][3]);
  float sc[5][4];
  #pragma unroll
  for (int n = 0; n < 5; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
  {
    float sx[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int n2 = 0; n2 < 2; n2++) {
      const int kr0 = kb + 16 * n2 + (lane & 7) + ((lane >> 4) << 3);
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t b0, b1, b2, b3;
        lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
        const bool hi = (VAR & 1) && c >= 2;
        hmma(hi ? sx[2 * n2] : sc[2 * n2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
        hmma(hi ? sx[2 * n2 + 1] : sc[2 * n2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
      }
    }
    if (VAR & 1) {
      #pragma unroll
      for (int n = 0; n < 4; n++)
        #pragma unroll
        for (int e = 0; e < 4; e++) sc[n][e] += sx[n][e];
    }
  }
  if (xn) {
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1;
      lv_ldsm2(K16u + lv_swz(128 + (lane & 7), 2 * c + ((lane >> 3) & 1)), b0, b1);
      hmma(sc[4], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
    }
  }
  const int jA = 4 * th + 2 * rg, jB = jA + 1;
  {   // masks: past key slot kk valid iff kk >= max(j + 1, 2048 - P) - 128 rank; new key 128 + j' iff j' <= j
    const int base = 2048 - P - 128 * rank;
    const int loA = max(jA + 1 - 128 * rank, base), loB = max(jB + 1 - 128 * rank, base);
    if (loB > kb) {
      #pragma unroll
      for (int n = 0; n < 4; n++)
        #pragma unroll
        for (int e2 = 0; e2 < 4; e2++) {
          const int kk = kb + 8 * n + 2 * t + (e2 & 1);
          if (kk < (e2 < 2 ? loA : loB)) sc[n][e2] = -INFINITY;
        }
    }
    if (xn) {
      #pragma unroll
      for (int e2 = 0; e2 < 4; e2++)
        if (2 * t + (e2 & 1) > (e2 < 2 ? jA : jB)) sc[4][e2] = -INFINITY;
    }
  }
  float mA = fmaxf(fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1])), fmaxf(fmaxf(sc[2][0], sc[2][1]), fmaxf(sc[3][0], sc[3][1])));
  float mB = fmaxf(fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3])), fmaxf(fmaxf(sc[2][2], sc[2][3]), fmaxf(sc[3][2], sc[3][3])));
  if (xn) { mA = fmaxf(mA, fmaxf(sc[4][0], sc[4][1])); mB = fmaxf(mB, fmaxf(sc[4][2], sc[4][3])); }
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 1)); mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 2));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 1)); mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 2));
  const float zA = mA == -INFINITY ? 0.f : mA, zB = mB == -INFINITY ? 0.f : mB;
  float o[8][4];
  #pragma unroll
  for (int n = 0; n < 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  __half2 lA2 = __floats2half2_rn(0.f, 0.f), lB2 = lA2;
  #pragma unroll
  for (int c2 = 0; c2 < 3; c2++) {
    if (c2 == 2 && !xn) break;
    uint32_t pa[4];
    pa[0] = lv_h2ex2(f16x2(sc[2 * c2][0] - zA, sc[2 * c2][1] - zA));
    pa[1] = lv_h2ex2(f16x2(sc[2 * c2][2] - zB, sc[2 * c2][3] - zB));
    if (c2 < 2) {
      pa[2] = lv_h2ex2(f16x2(sc[2 * c2 + 1][0] - zA, sc[2 * c2 + 1][1] - zA));
      pa[3] = lv_h2ex2(f16x2(sc[2 * c2 + 1][2] - zB, sc[2 * c2 + 1][3] - zB));
    } else {
      pa[2] = 0u; pa[3] = 0u;
    }
    lA2 = __hadd2(lA2, __hadd2(*reinterpret_cast<__half2*>(&pa[0]), *reinterpret_cast<__half2*>(&pa[2])));
    lB2 = __hadd2(lB2, __hadd2(*reinterpret_cast<__half2*>(&pa[1]), *reinterpret_cast<__half2*>(&pa[3])));
    const int vr0 = (c2 < 2 ? kb + 16 * c2 : 128) + (lane & 7) + (((lane >> 3) & 1) << 3);
    #pragma unroll
    for (int np = 0; np < 4; np++) {
      uint32_t b0, b1, b2, b3;
      lv_ldsm4t(V16u + lv_swz(vr0, 2 * np + (lane >> 4)), b0, b1, b2, b3);
      hmma(o[2 * np], pa[0], pa[1], pa[2], pa[3], b0, b1);
      hmma(o[2 * np + 1], pa[0], pa[1], pa[2], pa[3], b2, b3);
    }
  }
  float lA = __low2float(lA2) + __high2float(lA2), lB = __low2float(lB2) + __high2float(lB2);
  lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);

  // ---- 6. key quarters: the row group's 4 warps put their partials in shared memory; warps (rg, 0) and (rg, 1) combine n-tiles
  // 0..3 / 4..7 (dims 8n + 2t, +1) and push them, normalized, to the rows' owners: row A (R = 16 rg + g) -> CTA 8 rg + g / 2,
  // row B (R + 8) -> CTA 8 rg + 4 + g / 2
  {
    float* mr = MRG + ((rg * 4 + kq) * 32 + lane) * 20;   // [16 floats: O as f16, n-tile pairs per 16 B][4: mA, mB, lA, lB]
    #pragma unroll
    for (int n2 = 0; n2 < 4; n2++)
      *reinterpret_cast<uint4*>(mr + 4 * n2) = make_uint4(f16x2(o[2 * n2][0], o[2 * n2][1]), f16x2(o[2 * n2][2], o[2 * n2][3]),
                                                          f16x2(o[2 * n2 + 1][0], o[2 * n2 + 1][1]), f16x2(o[2 * n2 + 1][2], o[2 * n2 + 1][3]));
    *reinterpret_cast<float4*>(mr + 16) = make_float4(mA, mB, lA, lB);
    if (kq >= 2) {
      named_arrive(1 + rg, 128);
    } else {
      named_bar(1 + rg, 128);
      const float* m0 = MRG + (rg * 4 * 32 + lane) * 20;
      float4 ml[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) ml[k] = *reinterpret_cast<const float4*>(m0 + k * 32 * 20 + 16);
      const float MA = (VAR & 2) ? OFFSET : fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
      const float MB = (VAR & 2) ? OFFSET : fmaxf(fmaxf(ml[0].y, ml[1].y), fmaxf(ml[2].y, ml[3].y));
      float wA[4], wB[4];   // VAR & 2: fixed reference 2^(m - OFFSET) (bounded logits), no max pass
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        wA[k] = ml[k].x == -INFINITY ? 0.f : ex2(ml[k].x - MA);
        wB[k] = ml[k].y == -INFINITY ? 0.f : ex2(ml[k].y - MB);
      }
      const float LA = ml[0].z * wA[0] + ml[1].z * wA[1] + ml[2].z * wA[2] + ml[3].z * wA[3];
      const float LB = ml[0].w * wB[0] + ml[1].w * wB[1] + ml[2].w * wB[2] + ml[3].w * wB[3];
      const float iA = LA > 0.f ? rcp_approx(LA) : 0.f, iB = LB > 0.f ? rcp_approx(LB) : 0.f;
      uint32_t hA[4], hB[4];
      #pragma unroll
      for (int n2 = 0; n2 < 2; n2++) {   // n-tiles 4 kq + 2 n2, + 1 (16 bytes per partial)
        float a[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, bb[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint4 v = *reinterpret_cast<const uint4*>(m0 + k * 32 * 20 + 4 * (2 * kq + n2));
          const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
          #pragma unroll
          for (int h2 = 0; h2 < 2; h2++) {
            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * h2]));
            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * h2 + 1]));
            a[h2][0] = fmaf(fa.x, wA[k], a[h2][0]); a[h2][1] = fmaf(fa.y, wA[k], a[h2][1]);
            bb[h2][0] = fmaf(fb.x, wB[k], bb[h2][0]); bb[h2][1] = fmaf(fb.y, wB[k], bb[h2][1]);
          }
        }
        #pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
          hA[2 * n2 + h2] = f16x2(a[h2][0] * iA, a[h2][1] * iA);
          hB[2 * n2 + h2] = f16x2(bb[h2][0] * iB, bb[h2][1] * iB);
        }
      }
      cluster_wait();
      const uint32_t rxu = smem_u32(RXd), mlu = smem_u32(RXml), baru = smem_u32(rxbar);
      const int lr = g & 1;
      #pragma unroll
      for (int ab = 0; ab < 2; ab++) {
        const int own = 8 * rg + 4 * ab + (g >> 1);
        const uint32_t dst = map_rank(rxu + (rank * 2 + lr) * 128 + t * 32 + 16 * kq, own), bar = map_rank(baru, own);
        const uint32_t* h = ab ? hB : hA;
        st_async_v4u(dst, make_uint4(h[0], h[1], h[2], h[3]), bar);
        if (kq == 0 && t == 0) st_async_v2(map_rank(mlu + (rank * 2 + lr) * 8, own), ab ? MB : MA, ab ? LB : LA, bar);   // VAR & 2: (OFFSET, weight)
      }
    }
  }
  if (kq != 2) return;
  // ---- 8. owners (warps 4, 5: row lr = warp - 4, dims 2 lane, 2 lane + 1): sum the 16 partials with weights l 2^(m - M), RMS norm,
  // sigmoid(gate), store
  {
    const int lr = warp - 4, np_ = lane >> 2, tt = lane & 3;
    mbar_wait(smem_u32(rxbar), 0);
    float a0 = 0.f, a1 = 0.f, ls = 0.f;
    #pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) {   // fixed reference: weights l 2^(m - OFFSET) (bounded logits; empty partials have l = 0)
      const float2 ml = RXml[sidx * 2 + lr];
      const float w = (VAR & 2) ? ml.y : ml.y * ex2(ml.x - OFFSET);
      const float2 hv = __half22float2(*reinterpret_cast<const __half2*>(RXd + (sidx * 2 + lr) * 128 + tt * 32 + np_ * 4));
      a0 = fmaf(w, hv.x, a0); a1 = fmaf(w, hv.y, a1); ls += w;
    }
    const float inv = ls > 0.f ? vs * rcp_approx(ls) : 0.f;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float2 gg = __half22float2(gsg[lr * 32 + lane]);
    const int R = 2 * rank + lr;
    const __nv_bfloat162 ov = __floats2bfloat162_rn(a0 * r * gg.x, a1 * r * gg.y);
    *reinterpret_cast<__nv_bfloat162*>(p.out + ((tok0 + 4 * th + (R >> 3)) * p.Hq + kh * 8 + (R & 7)) * 64 + 2 * lane) = ov;
  }
}


}  // namespace lv
void run_lean8s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale, int64_t var) {
  lv::Params p = {};
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.qkv_stride = qkv.size(-1); p.max_pages = page_table.size(1);
  p.qk_scale = (float)qk_scale;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, 2 * Hkv * B, 1);
  cfg.blockDim = dim3(lv::LV_NT, 1, 1);
  cfg.dynamicSmemBytes = lv::LV_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  auto kern = var == 3 ? lv::lean8s_kernel<3> : var == 2 ? lv::lean8s_kernel<2> : var == 1 ? lv::lean8s_kernel<1> : lv::lean8s_kernel<0>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)lv::LV_SMEM);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, kern, p);
}
