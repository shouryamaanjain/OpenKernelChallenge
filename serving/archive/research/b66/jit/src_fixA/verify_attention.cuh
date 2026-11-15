// Speculative-verify attention for one Muse Spark attention-TP rank (8 query tokens per request, 8 query heads per KV
// head,
// head dim 64, paged FP8 E4M3 KV cache with page size 1 (one 128-byte K row and one V row per token and KV head).
//
// One launch per layer call does everything between the fused QKV projection and the output projection:
//   QK-norm of the block's queries and keys (+ interleaved RoPE on sliding layers) with the stock chain's rounding
//   points, FP8 E4M3 query, new K/V rows written to the cache (bit-identical to the stock chain), attention over the
//   sliding window or the whole context, merges across CTAs in f32, then RMS norm x sigmoid(gate) of the output.
//
// Numerics (same precision class as SGLang's FA3 chain; differences only from summation order):
//   S = Q.K^T with FP8 wgmma into f32; running max in f32; P = ex2(S*cs + (8 - m)) in f32 (FA3's FP8 offset of 8);
//   row sum of the unrounded f32 P; P rounded to e4m3 (satfinite) for P.V (FP8 wgmma into f32); split partials in
//   f32; output O * (rcp(l) * v_scale) rounded to bf16, then the serving norm-gate arithmetic.
//
// Kernels: attn8_kernel (two consumer warpgroups, one per KV head) and attn8w_kernel (two consumer warpgroups on
// alternating key tiles, both heads each; for long per-CTA ranges). Each CTA: 1 producer warpgroup (cp.async row
// gathers, V^T transpose) + 2 consumer warpgroups. Grid (C, K * B): K clusters of C CTAs per request; the split of
// each request's keys is computed on the device from cache_seqlens, so the launch plan depends only on B and the layer
// type.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
// Internal linkage: the kernels and their tables stay private to this module.
namespace {

constexpr int L = 8;       // block (verify) length
constexpr int HG = 2;      // KV heads per CTA
constexpr int ROWS = 128;  // query rows per CTA: 8 tokens x 16 heads
constexpr int NQ = 128, NKV = 32;
constexpr int TILE = 64;        // keys per pipeline tile
constexpr int PSTR = 68;        // f32 partial row: 64 dims, m, l, pad
constexpr float OFFSET = 8.0f;  // FA3's FP8 softmax offset (P scaled by 2^8)
constexpr int NT8 = 384;        // 1 producer + 2 consumer warpgroups
constexpr int NVT = 4;          // V^T ring slots
constexpr int PD8 = 5;          // gather prefetch distance (tiles)
constexpr int NVL = PD8 + 1;    // V landing slots
constexpr int ST8 = PD8 + NVT;  // K ring slots
constexpr int KT_BYTES = 64 * 64;
constexpr int KSTAGE = 2 * KT_BYTES;
constexpr int VT_BYTES = 64 * 64;
constexpr int VTS = 2 * VT_BYTES;
constexpr int NBARS = 24;

struct Params {
  const __nv_bfloat16* qkv;  // [B*8, qkv_stride] bf16: q (Hq*64) | k (Hkv*64) | v (Hkv*64) | gate (Hq*64)
  const int64_t* positions;  // [B*8]
  const float* cos_sin;      // [max_pos, 64] f32: cos (32) | sin (32); read on RoPE layers only
  const int* cache_seqlens;  // [B] int32: cached tokens + 8
  const int* page_table;     // [B, pt_stride] int32: cache row of each position (page size 1)
  const int64_t* cache_loc;  // [B*8]: cache row of each new token
  uint8_t* k_cache;          // [rows, Hkv*64] e4m3
  uint8_t* v_cache;
  const float* k_scale;  // [] f32 (1 in serving)
  const float* v_scale;
  float* gpart;        // [B, ngrp, K, 128, PSTR] f32 workspace (K > 1), zero between calls
  int* counter;        // [B, ngrp, C] int32 workspace (K > 1), zero between calls
  __nv_bfloat16* out;  // [B*8, Hq*64] bf16
  int B, Hq, Hkv, qkv_stride, pt_stride, window, rope, K, ngrp, norm_lanes;
  float qk_scale, eps;
};

// Shared-memory layout (bytes), the same on host and device.
struct Layout {
  int kring, vland, vt, idx, q8, sct, newkv, bars, misc, gs, kvstg, rx, total;
};
__host__ __device__ inline Layout layout8(int C) {
  Layout y;
  const int nmine_max = (ROWS + C - 1) / C;
  int o = 0;
  y.kring = o;
  o += ST8 * KSTAGE;
  y.vland = o;
  o += NVL * KSTAGE;
  y.vt = o;
  o += NVT * VTS;
  y.idx = o;
  o += 2 * ST8 * TILE * 4;
  y.q8 = o;
  o += 2 * 64 * 64;
  y.sct = o;
  o += L * 64 * 4;
  y.newkv = o;
  o += L * 256;
  y.bars = o;
  o += NBARS * 8;
  y.misc = o;
  o += 16 + 8 * 8 + 8 * 8;  // s_flag, cache rows, positions
  y.gs = o;
  o += nmine_max * 128;
  y.kvstg = o;
  o += NKV * 128;
  y.rx = o;
  o += C * nmine_max * PSTR * 4;
  y.total = o;
  return y;
}

// ---------------------------------------------------------------- PTX helpers
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
SGL_DEVICE void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
SGL_DEVICE void cp_async16f(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
SGL_DEVICE void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src) : "memory");
}
SGL_DEVICE void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
SGL_DEVICE void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
SGL_DEVICE void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
SGL_DEVICE float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
SGL_DEVICE float rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
SGL_DEVICE float rsqrt_ftz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
SGL_DEVICE float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
SGL_DEVICE float bf16r(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
SGL_DEVICE uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
SGL_DEVICE uint32_t pack4_e4m3(float x0, float x1, float x2, float x3) {
  return e4m3x2(x0, x1) | (e4m3x2(x2, x3) << 16);
}
SGL_DEVICE uint32_t map_rank(uint32_t saddr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(saddr), "r"(rank));
  return r;
}
SGL_DEVICE int cluster_rank() {
  int r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
SGL_DEVICE int cluster_size() {
  int r;
  asm volatile("mov.u32 %0, %%cluster_nctarank;\n" : "=r"(r));
  return r;
}
SGL_DEVICE void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
SGL_DEVICE void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
SGL_DEVICE void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
SGL_DEVICE void mbar_arrive_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile(
        "{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
  } while (!done);
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_wait_cta(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
SGL_DEVICE void named_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
SGL_DEVICE void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
SGL_DEVICE void st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(raddr),
      "f"(v.x),
      "f"(v.y),
      "f"(v.z),
      "f"(v.w),
      "r"(rbar)
      : "memory");
}
SGL_DEVICE void st_async_v2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n" ::"r"(raddr),
               "f"(a),
               "f"(b),
               "r"(rbar)
               : "memory");
}
SGL_DEVICE uint64_t desc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
template <int N>
SGL_DEVICE void fence_f(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++)
    asm volatile("" : "+f"(r[i])::"memory");
}
SGL_DEVICE void fence_u4(uint32_t (&r)[4]) {
  asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3])::"memory");
}
SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wg_wait0() {
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
// S (+)= Q.K^T: m64n64k32, e4m3 x e4m3 -> f32, both operands from shared memory
SGL_DEVICE void wgmma_ss_n64(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
      "30,%31},"
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// O += P.V: m64n64k32, P (e4m3) from registers, V^T (e4m3) from shared memory, f32 accumulate
SGL_DEVICE void wgmma_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%"
      "30,%31},"
      "{%32,%33,%34,%35}, %36, 1, 1, 1;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// ---------------------------------------------------------------- merges and output
struct Part4 {
  float m, l;
  float4 o;
};
// rows: n partials [stride] of (o[64], m, l), unnormalized o; merged with weights 2^(m - M)
SGL_DEVICE Part4 merge_rows(const float* rows, size_t stride, int n, int d4) {
  float M = -INFINITY;
  for (int k = 0; k < n; k++)
    M = fmaxf(M, rows[k * stride + 64]);
  Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
  if (M == -INFINITY) return a;
#pragma unroll 4
  for (int k = 0; k < n; k++) {
    const float* r = rows + k * stride;
    const float m = r[64];
    const float w = (m == -INFINITY) ? 0.f : ex2(m - M);
    const float4 o = reinterpret_cast<const float4*>(r)[d4];
    a.l = fmaf(w, r[65], a.l);
    a.o.x = fmaf(w, o.x, a.o.x);
    a.o.y = fmaf(w, o.y, a.o.y);
    a.o.z = fmaf(w, o.z, a.o.z);
    a.o.w = fmaf(w, o.w, a.o.w);
  }
  return a;
}
SGL_DEVICE Part4 merge_global(const float* gp0, size_t kstride, int K, int d4) {
  float m[16], l[16];
  float4 o[16];
#pragma unroll
  for (int k = 0; k < 16; k++) {
    m[k] = -INFINITY;
    l[k] = 0.f;
    o[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (k < K) {
      const float* r = gp0 + k * kstride;
      const float2 ml = __ldcg(reinterpret_cast<const float2*>(r + 64));
      m[k] = ml.x;
      l[k] = ml.y;
      o[k] = __ldcg(reinterpret_cast<const float4*>(r) + d4);
    }
  }
  float M = m[0];
#pragma unroll
  for (int k = 1; k < 16; k++)
    M = fmaxf(M, m[k]);
  Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
  if (M == -INFINITY) return a;
#pragma unroll
  for (int k = 0; k < 16; k++) {
    const float w = (m[k] == -INFINITY) ? 0.f : ex2(m[k] - M);
    a.l = fmaf(w, l[k], a.l);
    a.o.x = fmaf(w, o[k].x, a.o.x);
    a.o.y = fmaf(w, o[k].y, a.o.y);
    a.o.z = fmaf(w, o[k].z, a.o.z);
    a.o.w = fmaf(w, o[k].w, a.o.w);
  }
  return a;
}
SGL_DEVICE void zero_global(const float* gp0, size_t kstride, int K, int d4) {
  for (int k = 0; k < K; k++) {
    float* r = const_cast<float*>(gp0) + k * kstride;
    reinterpret_cast<float4*>(r)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (d4 == 0) {
      r[64] = 0.f;
      r[65] = 0.f;
    }
  }
}
SGL_DEVICE int arrive_last(int* ctr, int K) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ctr) : "memory");
  const int last = old == K - 1;
  if (last) *ctr = 0;
  return last;
}
// One output row (token, query head), 16 threads x 4 dims: FA3's epilogue x = bf16(o * (rcp(l) * v_scale)), then the
// serving norm-gate: f32 sum of squares, rstd = rsqrt(ss / 64 + eps), y = (x * rstd) * (1 / (1 + exp(-g))), bf16.
SGL_DEVICE void
finalize_row(const Params& p, const Part4& a, float vs, uint2 gv, size_t tok, int qh, int d4, bool act) {
  const float inv = (act && a.l > 0.f) ? rcp_approx(a.l) * vs : 0.f;
  const float x0 = bf16r(a.o.x * inv), x1 = bf16r(a.o.y * inv), x2 = bf16r(a.o.z * inv), x3 = bf16r(a.o.w * inv);
  float ss = fmaf(x0, x0, 0.f);
  ss = fmaf(x1, x1, ss);
  ss = fmaf(x2, x2, ss);
  ss = fmaf(x3, x3, ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  if (!act) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
  const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const float2 g01 = __bfloat1622float2(gh[0]), g23 = __bfloat1622float2(gh[1]);
  const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * g01.x)),
              s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * g01.y));
  const float s2 = rcp_approx(1.f + ex2(-1.4426950408889634f * g23.x)),
              s3 = rcp_approx(1.f + ex2(-1.4426950408889634f * g23.y));
  __nv_bfloat162 o01 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(x0, r), s0), __fmul_rn(__fmul_rn(x1, r), s1));
  __nv_bfloat162 o23 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(x2, r), s2), __fmul_rn(__fmul_rn(x3, r), s3));
  uint2 ov;
  ov.x = *reinterpret_cast<uint32_t*>(&o01);
  ov.y = *reinterpret_cast<uint32_t*>(&o23);
  *reinterpret_cast<uint2*>(p.out + tok * p.Hq * 64 + qh * 64 + 4 * d4) = ov;
}

// ---------------------------------------------------------------- prologue (shared by both kernels)
// Stock QK-norm sum of squares (SGLang's Triton _qk_rms_norm_fwd_kernel, 4 warps): one row is spread over 32 lanes x 2
// columns (BLOCK_M 4: partial fma(x0, x0, x1*x1), butterfly xor 16, 8, 4, 2, 1) or 16 lanes x 4 columns (BLOCK_M 8:
// fma(x0, x0, x1*x1) + fma(x2, x2, x3*x3), butterfly xor 8, 4, 2, 1). Here 8 lanes hold 8 columns each (lane u: cols
// 8u..8u+7); the same additions are done in the same tree, so the f32 sum is bit-identical.
SGL_DEVICE float stock_sumsq(const float (&x)[8], int norm_lanes) {
  if (norm_lanes == 32) {
    float t[4];
#pragma unroll
    for (int w = 0; w < 4; w++)
      t[w] = __fmaf_rn(x[2 * w], x[2 * w], __fmul_rn(x[2 * w + 1], x[2 * w + 1]));
#pragma unroll
    for (int sh = 4; sh >= 1; sh >>= 1)
#pragma unroll
      for (int w = 0; w < 4; w++)
        t[w] = __fadd_rn(t[w], __shfl_xor_sync(0xffffffffu, t[w], sh));
    return __fadd_rn(__fadd_rn(t[0], t[2]), __fadd_rn(t[1], t[3]));
  }
  float t[2];
#pragma unroll
  for (int w = 0; w < 2; w++)
    t[w] = __fadd_rn(
        __fmaf_rn(x[4 * w], x[4 * w], __fmul_rn(x[4 * w + 1], x[4 * w + 1])),
        __fmaf_rn(x[4 * w + 2], x[4 * w + 2], __fmul_rn(x[4 * w + 3], x[4 * w + 3])));
#pragma unroll
  for (int sh = 4; sh >= 1; sh >>= 1)
#pragma unroll
    for (int w = 0; w < 2; w++)
      t[w] = __fadd_rn(t[w], __shfl_xor_sync(0xffffffffu, t[w], sh));
  return __fadd_rn(t[0], t[1]);
}

// The stock chain's rounding points for one q / k row segment (8 columns per lane): x * rsqrt(div.full(sumsq, 64) +
// eps) -> bf16 -> [RoPE with the table's (cos, sin) of the token's position: fma(xe, c, -(xo*s)), fma(xo, c, xe*s),
// as the Triton kernel's contraction -> bf16]. cs4: the 4 (cos, sin) pairs of this lane's columns.
SGL_DEVICE void stock_qk(const float (&x)[8], float ssum, float eps, bool rope, const float2* cs4, float (&z)[8]) {
  const float rn = rsqrt_ftz(__fadd_rn(div_full(ssum, 64.f), eps));
#pragma unroll
  for (int e = 0; e < 8; e++)
    z[e] = bf16r(__fmul_rn(rn, x[e]));
  if (rope) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float2 c = cs4[e];
      const float xe = z[2 * e], xo = z[2 * e + 1];
      z[2 * e] = bf16r(__fmaf_rn(xe, c.x, -__fmul_rn(xo, c.y)));
      z[2 * e + 1] = bf16r(__fmaf_rn(xo, c.x, __fmul_rn(xe, c.y)));
    }
  }
}

// All threads: stage the block's q rows, new k/v rows, the new tokens' cache rows and positions, and the gate rows this
// CTA finalizes.
SGL_DEVICE void stage_inputs(
    const Params& p,
    int tid,
    size_t tok0,
    int grp,
    int rank,
    int C,
    int nmine,
    uint8_t* qstg,
    uint8_t* kvstg,
    int64_t* scl,
    int64_t* spos,
    uint8_t* gs) {
  for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      cp_async16f(smem_u32(qstg + r * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8);
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      cp_async16f(smem_u32(kvstg + rr * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + off + c * 8);
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (tid >= 32 && tid < 32 + L) cp_async8(smem_u32(spos + tid - 32), p.positions + tok0 + tid - 32);
  for (int k = tid; k < nmine * 8; k += NT8) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16f(
        smem_u32(gs + ri * 128 + c * 16),
        p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8);
  }
  cp_commit();
}

// Consumer threads (ct = 0..255): the stock chain's QK-norm (+ RoPE) of the 128 query rows and, when this CTA attends
// to the block's own keys, of the 16 new key rows; FP8 E4M3 Q into Q8 (64B-swizzled, per KV head), new K/V e4m3 rows
// into newkv, and to the cache by the CTA whose range ends at the block's last key.
//   q, k: x -> x * rsqrt(div.full(sumsq, 64) + eps) -> bf16 -> [RoPE: fma(xe, c, -(xo*s)), fma(xo, c, xe*s) -> bf16]
//         -> k: [/ k_scale -> bf16] -> e4m3 (RN, satfinite)
//   v:    bf16 -> [/ v_scale -> bf16] -> e4m3
SGL_DEVICE void prep_rows(
    const Params& p,
    int ct,
    bool has_new,
    bool writer,
    int grp,
    const uint8_t* qstg,
    const uint8_t* kvstg,
    const float* sct,
    const int64_t* scl,
    uint8_t* Q8,
    uint8_t* newkv,
    float ks,
    float vs) {
  const int row_bytes = p.Hkv * 64;
#pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += 256 / 8) {
    const int r = r0 + (ct >> 3), u = ct & 7;
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) {
      j = r >> 4;
      const int qq = r & 15;
      hh = qq >> 3;
      i = qq & 7;
    } else {
      const int rr = r - NQ;
      j = rr >> 2;
      kind = 1 + ((rr >> 1) & 1);
      hh = rr & 1;
    }
    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float2 f = __bfloat1622float2(hv[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    const float ssum = stock_sumsq(x, p.norm_lanes);
    if (!act) continue;
    float z[8];
    if (kind != 2) {
      stock_qk(x, ssum, p.eps, p.rope != 0, reinterpret_cast<const float2*>(sct) + j * 32 + 4 * u, z);
      if (kind == 1 && ks != 1.f) {
#pragma unroll
        for (int e = 0; e < 8; e++)
          z[e] = bf16r(__fdiv_rn(z[e], ks));
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; e++)
        z[e] = (vs != 1.f) ? bf16r(__fdiv_rn(x[e], vs)) : x[e];
    }
    uint2 w;
    w.x = pack4_e4m3(z[0], z[1], z[2], z[3]);
    w.y = pack4_e4m3(z[4], z[5], z[6], z[7]);
    if (isq) {
      *reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w;
    } else {
      *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w;
      if (writer) {
        const long long crow = scl[j];
        *reinterpret_cast<uint2*>(
            (kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w;
      }
    }
  }
}

// This CTA's key range [p0, p1) of request b (s cached keys + the block's 8): sliding layers split the window over the
// K*C CTAs (the last one also takes the new keys); full layers split all s + 8 keys in whole tiles.
SGL_DEVICE void key_range(const Params& p, int s, int nparts, int q, int& p0, int& p1, int& ntiles) {
  if (p.window == 0) {
    const int tot = s + L;
    const int per = ((tot + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(q * per, tot);
    p1 = min(p0 + per, tot);
  } else {
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
  }
  ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
}

// ---------------------------------------------------------------- attn8: one consumer warpgroup per KV head
__global__ void __launch_bounds__(NT8, 1) attn8_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int C = cluster_size();
  const Layout ly = layout8(C);
  uint8_t* kring = smem + ly.kring;
  uint8_t* vland = smem + ly.vland;
  uint8_t* vt = smem + ly.vt;
  int* idxr = reinterpret_cast<int*>(smem + ly.idx);
  uint8_t* Q8 = smem + ly.q8;
  float* sct = reinterpret_cast<float*>(smem + ly.sct);
  uint8_t* newkv = smem + ly.newkv;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + ly.bars);
  int* s_flag = reinterpret_cast<int*>(smem + ly.misc);
  int64_t* scl = reinterpret_cast<int64_t*>(smem + ly.misc + 16);
  int64_t* spos = scl + 8;
  uint8_t* gs = smem + ly.gs;
  uint8_t* kvstg = smem + ly.kvstg;
  uint8_t* qstg = vt;
  float* RX = reinterpret_cast<float*>(smem + ly.rx);
  const int nmine_max = (ROWS + C - 1) / C;
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + ST8), rxbar = smem_u32(bars + 2 * ST8);
  if (tid == 0) {
    for (int i = 0; i < ST8; i++) {
      mbar_init(full0 + 8 * i, 128);
      mbar_init(empty0 + 8 * i, 2);
    }
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * (64 * 4 + 8)));
  }
  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int s = __ldg(p.cache_seqlens + b) - L;
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  stage_inputs(p, tid, tok0, grp, rank, C, nmine, qstg, kvstg, scl, spos, gs);
  const int* ptab = p.page_table + (size_t)b * p.pt_stride;
  int p0, p1, ntiles;
  key_range(p, s, nparts, q, p0, p1, ntiles);
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.pt_stride;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  // Gather lanes: an 8-lane phase covers two adjacent tokens of one head, so its 16 B smem writes fill one 128 B
  // bank row (lanes on both heads of one token hit the same banks 4 KB apart). Same tokens per warp as itk.
  const int fc = ((lane >> 3) & 1) * 4 + (lane & 3), ftk = 4 * warp + 2 * (lane >> 4) + ((lane >> 2) & 1);
  const int itk = 4 * warp + (lane >> 3);
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int tk = itk + 16 * (lane & 7);
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * ST8)) * TILE + tk), ptab + (ok ? pos : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const int* idx = idxr + (tl % (2 * ST8)) * TILE;
      const int hoff = (fc >> 2) * KT_BYTES;
      uint8_t* kst = kring + (tl % ST8) * KSTAGE + hoff;
      uint8_t* vst = vland + (tl % NVL) * KSTAGE + hoff;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      int r[4];
#pragma unroll
      for (int k = 0; k < 4; k++)
        r[k] = idx[ftk + 16 * k];
      const bool fast = base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int tk = ftk + 16 * k, pos = base + tk;
        const int so = tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
        const uint32_t kd = smem_u32(kst + so), vd = smem_u32(vst + so);
        if (fast || (pos < p1 && pos < s && pos < maxpos)) {
          const size_t off = (size_t)(uint32_t)r[k] * row_bytes + fc * 16;
          cp_async16(kd, kbase + off, 16);
          cp_async16(vd, vbase + off, 16);
        } else if (pos >= s && pos < s + L && pos < p1) {
          if (!with_new) continue;
          const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
          const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w)
                       : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w)
                       : "memory");
        } else {
          asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" ::"r"(kd), "r"(0) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" ::"r"(vd), "r"(0) : "memory");
        }
      }
    }
  };
  if (wg == 0) {
    for (int tl = 0; tl < 2 * PD8; tl++)
      issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  const bool has_new = p1 > s && p1 > p0;
  const bool writer = p1 == s + L && p1 > p0;
  cp_wait<1>();
  __syncthreads();
  if (wg == 0) {
    cp_wait<0>();
    __syncwarp();
    for (int tl = 0; tl < PD8; tl++) {
      issue_gather(tl, false);
      cp_commit();
    }
  } else {
    if (p.rope) {
      for (int k = tid - 128; k < L * 32; k += NT8 - 128) {
        const int j = k >> 5, i = k & 31;
        const float* row = p.cos_sin + spos[j] * 64;
        sct[2 * k] = __ldg(row + i);
        sct[2 * k + 1] = __ldg(row + 32 + i);
      }
      named_bar(2, NT8 - 128);
    }
    prep_rows(p, tid - 128, has_new, writer, grp, qstg, kvstg, sct, scl, Q8, newkv, ks, vs);
  }
  named_bar(1, NT8);
  fence_async_smem();
  __syncthreads();
  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    if (has_new) {
#pragma unroll 1
      for (int tl = 0; tl < min(ntiles, PD8); tl++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            const int so = (fc >> 2) * KT_BYTES + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
            *reinterpret_cast<uint4*>(kring + (tl % ST8) * KSTAGE + so) =
                reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % NVL) * KSTAGE + so) =
                reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    const uint32_t vland_u = smem_u32(vland), vt_u = smem_u32(vt);
    int vls = 0;
#pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();
      named_bar(1, 128);
      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
#pragma unroll
      for (int hh = 0; hh < 2; hh++)
#pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
          const uint32_t sV = vland_u + vls * KSTAGE + hh * KT_BYTES;
          const uint32_t sVt = vt_u + (it % NVT) * VTS + hh * VT_BYTES;
          const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                       : "r"(sV + sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4)));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
          const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(
                           sVt + n * 64 + ((dc ^ ((n >> 1) & 3)) << 4)),
                       "r"(e0),
                       "r"(o0),
                       "r"(e1),
                       "r"(o1)
                       : "memory");
        }
      fence_async_smem();
      mbar_arrive(full0 + 8 * (it % ST8));
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();
      if (++vls == NVL) vls = 0;
    }
    cp_wait<0>();
  } else {
    const int h = wg - 1;
    const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KT_BYTES));
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; i++)
      o[i] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float sa[32];
    uint32_t pa[2][4];
#pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(full0 + 8 * (it % ST8), (it / ST8) & 1);
      const uint64_t dk = desc_sw64(smem_u32(kring + (it % ST8) * KSTAGE + h * KT_BYTES));
      fence_f(sa);
      wg_fence();
      wgmma_ss_n64(sa, dq, dk, 0);
      wgmma_ss_n64(sa, dq + 2, dk + 2, 1);
      wg_commit();
      wg_wait0();
      fence_f(sa);
      // online softmax of tile it (rows g: hf 0, g + 8: hf 1)
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) sa[4 * i + e] = -INFINITY;
          }
      }
      float alpha[2];
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mx0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), mx1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
#pragma unroll
        for (int i = 2; i < 8; i += 2) {
          mx0 = fmaxf(mx0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          mx1 = fmaxf(mx1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
        }
        float mx = fmaxf(mx0, mx1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m[hf], mx * cs);
        alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);
        m[hf] = mn;
      }
      const float nm0 = (m[0] == -INFINITY) ? 0.f : OFFSET - m[0];
      const float nm1 = (m[1] == -INFINITY) ? 0.f : OFFSET - m[1];
      float e[32], rs0 = 0.f, rs1 = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i++) {
        e[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm1 : nm0));
        if (i & 2)
          rs1 += e[i];
        else
          rs0 += e[i];
      }
      l[0] = fmaf(l[0], alpha[0], rs0);
      l[1] = fmaf(l[1], alpha[1], rs1);
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = e + 16 * kk;
        pa[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
        pa[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
        pa[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
        pa[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          o[4 * i] *= alpha[0];
          o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1];
          o[4 * i + 3] *= alpha[1];
        }
      }
      fence_u4(pa[0]);
      fence_u4(pa[1]);
      fence_f(o);
      wg_fence();
      const uint64_t dv = desc_sw64(smem_u32(vt + (it % NVT) * VTS + h * VT_BYTES));
      wgmma_pv(o, pa[0], dv);
      wgmma_pv(o, pa[1], dv + 2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u4(pa[0]);
      fence_u4(pa[1]);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
    }
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      l[hf] += __shfl_xor_sync(0xffffffffu, l[hf], 1);
      l[hf] += __shfl_xor_sync(0xffffffffu, l[hf], 2);
    }
    // ---- push f32 partial rows (o, m, l) to their owner CTA: row (token 2*warp + hf, head h*8 + g); thread t holds
    // dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g + 8: +2)
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int row = (2 * warp + hf) * 16 + h * 8 + g;
      const int d = row % C, ri = row / C;
      const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR) * 4, d);
      const uint32_t bar = map_rank(rxbar, d);
#pragma unroll
      for (int mm = 0; mm < 4; mm++)
        st_async_v4(
            dst + (16 * mm + 4 * t) * 4,
            make_float4(o[8 * mm + 2 * hf], o[8 * mm + 4 + 2 * hf], o[8 * mm + 1 + 2 * hf], o[8 * mm + 5 + 2 * hf]),
            bar);
      if (t == 0) st_async_v2(dst + 64 * 4, m[hf], l[hf], bar);
    }
  }
  if (wg == 0) cluster_wait();
  // ---- merge this CTA's rows over the cluster; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
#pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows(RX + (act ? ri : 0) * PSTR, (size_t)nmine_max * PSTR, C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {
      float* gp = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR;
      reinterpret_cast<float4*>(gp)[d4] = a.o;
      if (d4 == 0) {
        gp[64] = a.m;
        gp[65] = a.l;
      }
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
#pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* gp0 = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K) * ROWS + row) * PSTR;
    const Part4 a = merge_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
    __syncwarp();
    if (act) zero_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
  }
}

// ---------------------------------------------------------------- attn8w: two consumer warpgroups on alternate tiles
__global__ void __launch_bounds__(NT8, 1) attn8w_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ __align__(1024) uint8_t smem[];
  const int C = cluster_size();
  const Layout ly = layout8(C);
  uint8_t* kring = smem + ly.kring;
  uint8_t* vland = smem + ly.vland;
  uint8_t* vt = smem + ly.vt;
  int* idxr = reinterpret_cast<int*>(smem + ly.idx);
  uint8_t* Q8 = smem + ly.q8;
  float* sct = reinterpret_cast<float*>(smem + ly.sct);
  uint8_t* newkv = smem + ly.newkv;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + ly.bars);
  int* s_flag = reinterpret_cast<int*>(smem + ly.misc);
  int64_t* scl = reinterpret_cast<int64_t*>(smem + ly.misc + 16);
  int64_t* spos = scl + 8;
  uint8_t* gs = smem + ly.gs;
  uint8_t* kvstg = smem + ly.kvstg;
  uint8_t* qstg = vt;
  float* RX = reinterpret_cast<float*>(smem + ly.rx);
  float* xbuf = reinterpret_cast<float*>(kring);  // [72][128] f32: consumer 1's partials (after the main loop)
  const int nmine_max = (ROWS + C - 1) / C;
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t kfull0 = smem_u32(bars), vtfull0 = smem_u32(bars + ST8), empty0 = smem_u32(bars + ST8 + NVT);
  const uint32_t rxbar = smem_u32(bars + 2 * ST8 + NVT);
  if (tid == 0) {
    for (int i = 0; i < ST8; i++) {
      mbar_init(kfull0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, 1);
    }
    for (int i = 0; i < NVT; i++)
      mbar_init(vtfull0 + 8 * i, 4);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * (64 * 4 + 8)));
  }
  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int s = __ldg(p.cache_seqlens + b) - L;
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  stage_inputs(p, tid, tok0, grp, rank, C, nmine, qstg, kvstg, scl, spos, gs);
  const int* ptab = p.page_table + (size_t)b * p.pt_stride;
  int p0, p1, ntiles;
  key_range(p, s, nparts, q, p0, p1, ntiles);
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.pt_stride;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
  // Gather lanes as in attn8_kernel: one 8-lane phase = two adjacent tokens of one head (conflict-free 128 B row).
  const int fc = ((lane >> 3) & 1) * 4 + (lane & 3), ftk = 4 * warp + 2 * (lane >> 4) + ((lane >> 2) & 1);
  const int itk = 4 * warp + (lane >> 3);
  uint32_t so[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int tk = ftk + 16 * k;
    so[k] = (fc >> 2) * KT_BYTES + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
  }
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = itk + 16 * k;
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * ST8)) * TILE + 4 * itk + k), ptab + (ok ? pos : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = kring_u + (tl % ST8) * KSTAGE, vst = vland_u + (tl % NVL) * KSTAGE;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * ST8)) * TILE + 4 * ftk);
      const uint32_t r[4] = {(uint32_t)r4.x, (uint32_t)r4.y, (uint32_t)r4.z, (uint32_t)r4.w};
      if (base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so[k], kb_t + off);
          cp_async16f(vst + so[k], vb_t + off);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w)
                         : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w)
                         : "memory");
          } else {
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" ::"r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" ::"r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };
  if (wg == 0) {
    for (int tl = 0; tl < 2 * PD8; tl++)
      issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  const bool has_new = p1 > s && p1 > p0;
  const bool writer = p1 == s + L && p1 > p0;
  cp_wait<1>();
  __syncthreads();
  if (wg == 0) {
    cp_wait<0>();
    __syncwarp();
    for (int tl = 0; tl < PD8; tl++) {
      issue_gather(tl, false);
      cp_commit();
    }
  } else {
    if (p.rope) {
      for (int k = tid - 128; k < L * 32; k += NT8 - 128) {
        const int j = k >> 5, i = k & 31;
        const float* row = p.cos_sin + spos[j] * 64;
        sct[2 * k] = __ldg(row + i);
        sct[2 * k + 1] = __ldg(row + 32 + i);
      }
      named_bar(2, NT8 - 128);
    }
    prep_rows(p, tid - 128, has_new, writer, grp, qstg, kvstg, sct, scl, Q8, newkv, ks, vs);
  }
  named_bar(1, NT8);
  fence_async_smem();
  __syncthreads();
  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
    if (has_new) {
#pragma unroll 1
      for (int tl = 0; tl < min(ntiles, PD8); tl++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % ST8) * KSTAGE + so[k]) =
                reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % NVL) * KSTAGE + so[k]) =
                reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    uint32_t ldo[2], sto[2];
#pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    int vls = 0;
#pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % ST8));
      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
      const uint32_t sV = vland_u + vls * KSTAGE, sVt = vt_u + (it % NVT) * VTS;
#pragma unroll
      for (int hh = 0; hh < 2; hh++)
#pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                       : "r"(sV + hh * KT_BYTES + ldo[ui]));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
          asm volatile(
              "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(sVt + hh * VT_BYTES + sto[ui]),
              "r"(e0),
              "r"(o0),
              "r"(e1),
              "r"(o1)
              : "memory");
        }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mbar_arrive(vtfull0 + 8 * (it % NVT));
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();
      if (++vls == NVL) vls = 0;
    }
    cp_wait<0>();
    named_bar(14, NT8);
    asm volatile("setmaxnreg.inc.sync.aligned.u32 168;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
    named_arrive(14, NT8);
    const int cw = __shfl_sync(0xffffffffu, wg - 1, 0);
    const uint64_t dqa = desc_sw64(smem_u32(Q8)), dqb = desc_sw64(smem_u32(Q8 + KT_BYTES));
    float oa[32], ob[32];
#pragma unroll
    for (int i = 0; i < 32; i++) {
      oa[i] = 0.f;
      ob[i] = 0.f;
    }
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, l[4] = {0.f, 0.f, 0.f, 0.f};
    float sa[32], sb[32];
    uint32_t pa[2][4], pb[2][4];
    auto issue_qk = [&](int it) {
      if (it < ntiles) mbar_wait_cta(kfull0 + 8 * (it % ST8), (it / ST8) & 1);
      const uint32_t ka = kring_u + (it % ST8) * KSTAGE;
      const uint64_t dka = desc_sw64(ka), dkb = desc_sw64(ka + KT_BYTES);
      fence_f(sa);
      fence_f(sb);
      wg_fence();
      wgmma_ss_n64(sa, dqa, dka, 0);
      wgmma_ss_n64(sa, dqa + 2, dka + 2, 1);
      wgmma_ss_n64(sb, dqb, dkb, 0);
      wgmma_ss_n64(sb, dqb + 2, dkb + 2, 1);
    };
    auto issue_pv = [&](int it) {
      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);
      fence_u4(pa[0]);
      fence_u4(pa[1]);
      fence_u4(pb[0]);
      fence_u4(pb[1]);
      fence_f(oa);
      fence_f(ob);
      wg_fence();
      const uint32_t va = vt_u + (it % NVT) * VTS;
      const uint64_t dva = desc_sw64(va), dvb = desc_sw64(va + VT_BYTES);
      wgmma_pv(oa, pa[0], dva);
      wgmma_pv(oa, pa[1], dva + 2);
      wgmma_pv(ob, pb[0], dvb);
      wgmma_pv(ob, pb[1], dvb + 2);
    };
    issue_qk(cw);
    wg_commit();
    wg_wait0();
#pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {
      fence_f(sa);
      fence_f(sb);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) {
              sa[4 * i + e] = -INFINITY;
              sb[4 * i + e] = -INFINITY;
            }
          }
      }
      float mx[4];
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float a0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), a1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
        float b0 = fmaxf(sb[2 * hf], sb[2 * hf + 1]), b1 = fmaxf(sb[4 + 2 * hf], sb[4 + 2 * hf + 1]);
#pragma unroll
        for (int i = 2; i < 8; i += 2) {
          a0 = fmaxf(a0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          a1 = fmaxf(a1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
          b0 = fmaxf(b0, fmaxf(sb[4 * i + 2 * hf], sb[4 * i + 2 * hf + 1]));
          b1 = fmaxf(b1, fmaxf(sb[4 * i + 4 + 2 * hf], sb[4 * i + 4 + 2 * hf + 1]));
        }
        mx[hf] = fmaxf(a0, a1);
        mx[2 + hf] = fmaxf(b0, b1);
      }
#pragma unroll
      for (int k = 0; k < 4; k++)
        mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 1));
#pragma unroll
      for (int k = 0; k < 4; k++)
        mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 2));
      float alpha[4], nm[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float mn = fmaxf(m[k], mx[k] * cs);
        alpha[k] = (mn == m[k]) ? 1.f : ex2(m[k] - mn);
        m[k] = mn;
        nm[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
      }
      float ea[32], eb[32], rs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 32; i++) {
        ea[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));
        eb[i] = ex2(fmaf(sb[i], cs, (i & 2) ? nm[3] : nm[2]));
        rs[(i & 2) >> 1] += ea[i];
        rs[2 + ((i & 2) >> 1)] += eb[i];
      }
#pragma unroll
      for (int k = 0; k < 4; k++)
        l[k] = fmaf(l[k], alpha[k], rs[k]);
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = ea + 16 * kk;
        pa[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
        pa[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
        pa[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
        pa[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
        const float* f = eb + 16 * kk;
        pb[kk][0] = pack4_e4m3(f[0], f[1], f[4], f[5]);
        pb[kk][1] = pack4_e4m3(f[2], f[3], f[6], f[7]);
        pb[kk][2] = pack4_e4m3(f[8], f[9], f[12], f[13]);
        pb[kk][3] = pack4_e4m3(f[10], f[11], f[14], f[15]);
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f || alpha[2] != 1.f || alpha[3] != 1.f)) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          oa[4 * i] *= alpha[0];
          oa[4 * i + 1] *= alpha[0];
          oa[4 * i + 2] *= alpha[1];
          oa[4 * i + 3] *= alpha[1];
          ob[4 * i] *= alpha[2];
          ob[4 * i + 1] *= alpha[2];
          ob[4 * i + 2] *= alpha[3];
          ob[4 * i + 3] *= alpha[3];
        }
      }
      issue_pv(it);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(oa);
      fence_f(ob);
      fence_f(sa);
      fence_f(sb);
      fence_u4(pa[0]);
      fence_u4(pa[1]);
      fence_u4(pb[0]);
      fence_u4(pb[1]);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
    }
    // ---- merge the two consumer warpgroups' partials in f32 (K ring is free: every gathered tile was consumed)
    named_bar(3, 256);
    if (cw == 1) {
#pragma unroll
      for (int i = 0; i < 32; i++) {
        xbuf[i * 128 + wtid] = oa[i];
        xbuf[(32 + i) * 128 + wtid] = ob[i];
      }
#pragma unroll
      for (int k = 0; k < 4; k++) {
        xbuf[(64 + k) * 128 + wtid] = m[k];
        xbuf[(68 + k) * 128 + wtid] = l[k];
      }
    }
    named_bar(3, 256);
    if (cw == 0) {
      float w0[4], w1[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float m1 = xbuf[(64 + k) * 128 + wtid], l1 = xbuf[(68 + k) * 128 + wtid];
        const float M = fmaxf(m[k], m1);
        w0[k] = (m[k] == -INFINITY) ? 0.f : ex2(m[k] - M);
        w1[k] = (m1 == -INFINITY) ? 0.f : ex2(m1 - M);
        l[k] = l[k] * w0[k] + l1 * w1[k];
        m[k] = M;
      }
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const int ka = (i & 2) >> 1;
        oa[i] = oa[i] * w0[ka] + xbuf[i * 128 + wtid] * w1[ka];
        ob[i] = ob[i] * w0[2 + ka] + xbuf[(32 + i) * 128 + wtid] * w1[2 + ka];
      }
#pragma unroll
      for (int k = 0; k < 4; k++) {
        l[k] += __shfl_xor_sync(0xffffffffu, l[k], 1);
        l[k] += __shfl_xor_sync(0xffffffffu, l[k], 2);
      }
    }
    cluster_wait();
    if (cw == 0) {
      const uint32_t rx_base = smem_u32(RX);
#pragma unroll
      for (int hh = 0; hh < 2; hh++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const float* o = hh ? ob : oa;
          const int row = (2 * warp + hf) * 16 + hh * 8 + g;
          const int d = row % C, ri = row / C;
          const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR) * 4, d);
          const uint32_t bar = map_rank(rxbar, d);
#pragma unroll
          for (int mm = 0; mm < 4; mm++)
            st_async_v4(
                dst + (16 * mm + 4 * t) * 4,
                make_float4(o[8 * mm + 2 * hf], o[8 * mm + 4 + 2 * hf], o[8 * mm + 1 + 2 * hf], o[8 * mm + 5 + 2 * hf]),
                bar);
          if (t == 0) st_async_v2(dst + 64 * 4, m[2 * hh + hf], l[2 * hh + hf], bar);
        }
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 168;\n" ::: "memory");
  }
  if (wg == 0) cluster_wait();
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
#pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows(RX + (act ? ri : 0) * PSTR, (size_t)nmine_max * PSTR, C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {
      float* gp = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR;
      reinterpret_cast<float4*>(gp)[d4] = a.o;
      if (d4 == 0) {
        gp[64] = a.m;
        gp[65] = a.l;
      }
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
#pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* gp0 = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K) * ROWS + row) * PSTR;
    const Part4 a = merge_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
    __syncwarp();
    if (act) zero_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
  }
}

// ---------------------------------------------------------------- lean8s: sliding window (2,048 keys), latency form
// Grid (16, 2 * Hkv * B), cluster 16, 256 threads, ~89 KB smem. Per (request, KV head, query half th = tokens
// 4th..4th+3): 16 CTAs x 128 window keys (the last CTA also the block's 8 new keys); 32 query rows (4 tokens x 8 heads)
// per CTA. Q, K, V are e4m3 values converted exactly to f16 for mma.sync (f32 accumulate); 8 warps = 2 row groups x 4
// key quarters, merged in shared memory (f32), then each row merged over the cluster on its owner CTA (f32 over DSMEM).
constexpr int LV_KS = 144;  // K16 / V16 rows: 128 window keys + 8 new keys + 8 zero rows
constexpr int LV_NT = 256;
constexpr int LV_SMEM = 2 * LV_KS * 128 + 32 * 128 + 16 * 2 * 64 * 4 + 32 * 8 + 2 * 4 * 32 * 36 * 4 + 256 * 8 +
                        8 * 2 * 128 + 2 * 64 * 2 + 8 * 8 + 16;
SGL_DEVICE uint32_t lv_swz(int row, int chunk) {
  return (uint32_t)(row * 128 + ((chunk ^ (row & 7)) << 4));
}
SGL_DEVICE void fp8x4_to_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(x));
}
SGL_DEVICE void hmma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SGL_DEVICE void lv_ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}
SGL_DEVICE void lv_ldsm2(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
SGL_DEVICE void lv_ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}
SGL_DEVICE uint4 lv_ldg128(const void* a) {
  uint4 v;
  asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a));
  return v;
}
SGL_DEVICE void lv_f16chunks(const uint4 x, uint4& c0, uint4& c1) {
  fp8x4_to_f16(x.x, c0.x, c0.y);
  fp8x4_to_f16(x.y, c0.z, c0.w);
  fp8x4_to_f16(x.z, c1.x, c1.y);
  fp8x4_to_f16(x.w, c1.z, c1.w);
}
// Two softmax numerators P = ex2(S * cs + n) in f32 (n = 8 - m*cs, FA3's FP8 form): added unrounded to the row sum,
// then rounded to e4m3 (as FA3 feeds P to its FP8 P.V) and converted exactly to f16 for mma.sync.
SGL_DEVICE uint32_t lv_p2(float s0, float s1, float cs, float n, float& l) {
  const float e0 = ex2(fmaf(s0, cs, n)), e1 = ex2(fmaf(s1, cs, n));
  l += e0;
  l += e1;
  const uint16_t q8 = (uint16_t)e4m3x2(e0, e1);
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h) : "h"(q8));
  return h;
}

__global__ void __launch_bounds__(LV_NT, 1) lean8s_kernel(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* K16 = smem;
  uint8_t* V16 = K16 + LV_KS * 128;
  uint8_t* Q16 = V16 + LV_KS * 128;
  float* RXd = reinterpret_cast<float*>(Q16 + 32 * 128);           // [16 ranks][2 rows][64] f32 partial o
  float2* RXml = reinterpret_cast<float2*>(RXd + 16 * 2 * 64);     // [16][2] (m, l)
  float* MRG = reinterpret_cast<float*>(RXml + 32);                // [2 rg][4 kq][32 lanes][36]: o[32], m, m, l, l
  float2* sct = reinterpret_cast<float2*>(MRG + 2 * 4 * 32 * 36);  // [8 tokens][32] (cos, sin)
  uint8_t* nkv = reinterpret_cast<uint8_t*>(sct + 256);            // [8 tokens][k, v][64] bf16
  __nv_bfloat162* gsb = reinterpret_cast<__nv_bfloat162*>(nkv + 8 * 2 * 128);  // [2 owned rows][32] bf16 gate
  int64_t* scl = reinterpret_cast<int64_t*>(gsb + 64);
  uint64_t* rxbar = reinterpret_cast<uint64_t*>(scl + 8);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int yb = blockIdx.y, th = yb & 1, kh = (yb >> 1) % p.Hkv, b = (yb >> 1) / p.Hkv;
  const bool last = rank == 15;
  const size_t tok0 = (size_t)b * L;
  const __nv_bfloat16* qrow0 = p.qkv + tok0 * p.qkv_stride;
  const int* ptab = p.page_table + (size_t)b * p.pt_stride;
  const int P = __ldg(p.cache_seqlens + b) - L;
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const int qr = tid >> 3, qd = (tid & 7) * 8;
  const int qtok = 4 * th + (qr >> 3);
  int64_t cl = 0;
  if (last && tid < 8) cl = __ldg(p.cache_loc + tok0 + tid);
  const int kbase = P - 2048 + 128 * rank;
  const int gk0 = 16 * warp + (lane >> 2), gc = lane & 3;
  int ent[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int pos = kbase + gk0 + 8 * i;
    ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1;
  }
  {
    const float* row = p.cos_sin + __ldg(p.positions + tok0 + (tid >> 5)) * 64;
    sct[tid] = make_float2(__ldg(row + (tid & 31)), __ldg(row + 32 + (tid & 31)));
  }
  uint4 kr[2], vr[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
    } else {
      kr[i] = make_uint4(0, 0, 0, 0);
      vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const uint4 qv =
      __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)qtok * p.qkv_stride + (kh * 8 + (qr & 7)) * 64 + qd));
  uint4 nv = make_uint4(0, 0, 0, 0);
  if (last && tid < 128)
    nv = __ldg(
        reinterpret_cast<const uint4*>(
            qrow0 + (size_t)(tid >> 4) * p.qkv_stride + p.Hq * 64 + ((tid >> 3) & 1) * p.Hkv * 64 + kh * 64 +
            (tid & 7) * 8));
  uint4 gv = make_uint4(0, 0, 0, 0);
  if (tid < 16) {
    const int R = 2 * rank + (tid >> 3);
    gv = __ldg(
        reinterpret_cast<const uint4*>(
            qrow0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (kh * 8 + (R & 7)) * 64 +
            (tid & 7) * 8));
  }
  if (last && tid < 128) {
    *reinterpret_cast<uint4*>(nkv + tid * 16) = nv;
    if (tid < 8) scl[tid] = cl;
  }
  if (tid < 16) reinterpret_cast<uint4*>(gsb)[tid] = gv;
  if (tid == 0) {
    mbar_init(smem_u32(rxbar), 1);
    mbar_arrive_expect_tx(smem_u32(rxbar), 16u * 2u * (64u * 4u + 8u));
  }
  __syncthreads();
  cluster_arrive();
  {  // queries: the stock FP8 E4M3 query, converted exactly to f16
    float x[8];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&qv);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(h0[i]);
      x[2 * i] = f.x;
      x[2 * i + 1] = f.y;
    }
    const float ssum = stock_sumsq(x, p.norm_lanes);
    float z[8];
    stock_qk(x, ssum, p.eps, p.rope != 0, sct + qtok * 32 + (qd >> 1), z);
    uint4 hc;
    fp8x4_to_f16(pack4_e4m3(z[0], z[1], z[2], z[3]), hc.x, hc.y);
    fp8x4_to_f16(pack4_e4m3(z[4], z[5], z[6], z[7]), hc.z, hc.w);
    *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, qd >> 3)) = hc;
  }
  if (last &&
      tid < 128) {  // the block's new keys / values: stock rounding -> e4m3 -> cache (th 0) and f16 rows 128..135
    const int tk = tid >> 4, kind = (tid >> 3) & 1, ch = tid & 7;
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(nkv + tid * 16);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(hv[i]);
      x[2 * i] = f.x;
      x[2 * i + 1] = f.y;
    }
    const float ssum = stock_sumsq(x, p.norm_lanes);
    float z[8];
    if (kind == 0) {
      stock_qk(x, ssum, p.eps, p.rope != 0, sct + tk * 32 + ch * 4, z);
      if (ks != 1.f) {
#pragma unroll
        for (int e = 0; e < 8; e++)
          z[e] = bf16r(__fdiv_rn(z[e], ks));
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; e++)
        z[e] = (vs != 1.f) ? bf16r(__fdiv_rn(x[e], vs)) : x[e];
    }
    uint2 w;
    w.x = pack4_e4m3(z[0], z[1], z[2], z[3]);
    w.y = pack4_e4m3(z[4], z[5], z[6], z[7]);
    if (th == 0)
      *reinterpret_cast<uint2*>((kind == 0 ? p.k_cache : p.v_cache) + (scl[tk] * p.Hkv + kh) * 64 + ch * 8) = w;
    uint4 hc;
    fp8x4_to_f16(w.x, hc.x, hc.y);
    fp8x4_to_f16(w.y, hc.z, hc.w);
    *reinterpret_cast<uint4*>((kind == 0 ? K16 : V16) + lv_swz(128 + tk, ch)) = hc;
    *reinterpret_cast<uint4*>((tid < 64 ? K16 : V16) + lv_swz(136 + ((tid >> 3) & 7), tid & 7)) =
        make_uint4(0, 0, 0, 0);
  }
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
  const int rg = warp & 1, kq = warp >> 1, kb = 32 * kq;
  const bool xn = last && kq == 3;
  const uint32_t K16u = smem_u32(K16), V16u = smem_u32(V16), Q16u = smem_u32(Q16);
  uint32_t qa[4][4];
#pragma unroll
  for (int c = 0; c < 4; c++)
    lv_ldsm4(
        Q16u + lv_swz(16 * rg + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * c + (lane >> 4)),
        qa[c][0],
        qa[c][1],
        qa[c][2],
        qa[c][3]);
  // S = Q.K^T (raw units) for this warp's 16 rows x 32 keys (+ 8 new keys): two accumulators per n-tile (dims 0-31,
  // 32-63), added at the end
  float sc[5][4];
#pragma unroll
  for (int n = 0; n < 5; n++)
    sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
  {
    float sx[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int n2 = 0; n2 < 2; n2++) {
      const int kr0 = kb + 16 * n2 + (lane & 7) + ((lane >> 4) << 3);
#pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t b0, b1, b2, b3;
        lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
        const bool hi = c >= 2;
        hmma(hi ? sx[2 * n2] : sc[2 * n2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
        hmma(hi ? sx[2 * n2 + 1] : sc[2 * n2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
      }
    }
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int e = 0; e < 4; e++)
        sc[n][e] += sx[n][e];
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
  {  // window / causal / start-of-sequence masks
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
  float mA = fmaxf(
      fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1])),
      fmaxf(fmaxf(sc[2][0], sc[2][1]), fmaxf(sc[3][0], sc[3][1])));
  float mB = fmaxf(
      fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3])),
      fmaxf(fmaxf(sc[2][2], sc[2][3]), fmaxf(sc[3][2], sc[3][3])));
  if (xn) {
    mA = fmaxf(mA, fmaxf(sc[4][0], sc[4][1]));
    mB = fmaxf(mB, fmaxf(sc[4][2], sc[4][3]));
  }
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 1));
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 2));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 1));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 2));
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  const float msA = mA * cs, msB = mB * cs;  // log2 units; -inf stays -inf
  const float nA = (mA == -INFINITY) ? 0.f : OFFSET - msA, nB = (mB == -INFINITY) ? 0.f : OFFSET - msB;
  float o[8][4];
#pragma unroll
  for (int n = 0; n < 8; n++)
    o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float lA = 0.f, lB = 0.f;
#pragma unroll
  for (int c2 = 0; c2 < 3; c2++) {
    if (c2 == 2 && !xn) break;
    uint32_t pa[4];
    pa[0] = lv_p2(sc[2 * c2][0], sc[2 * c2][1], cs, nA, lA);
    pa[1] = lv_p2(sc[2 * c2][2], sc[2 * c2][3], cs, nB, lB);
    if (c2 < 2) {
      pa[2] = lv_p2(sc[2 * c2 + 1][0], sc[2 * c2 + 1][1], cs, nA, lA);
      pa[3] = lv_p2(sc[2 * c2 + 1][2], sc[2 * c2 + 1][3], cs, nB, lB);
    } else {
      pa[2] = 0u;
      pa[3] = 0u;
    }
    const int vr0 = (c2 < 2 ? kb + 16 * c2 : 128) + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
    for (int np = 0; np < 4; np++) {
      uint32_t b0, b1, b2, b3;
      lv_ldsm4t(V16u + lv_swz(vr0, 2 * np + (lane >> 4)), b0, b1, b2, b3);
      hmma(o[2 * np], pa[0], pa[1], pa[2], pa[3], b0, b1);
      hmma(o[2 * np + 1], pa[0], pa[1], pa[2], pa[3], b2, b3);
    }
  }
  lA += __shfl_xor_sync(0xffffffffu, lA, 1);
  lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1);
  lB += __shfl_xor_sync(0xffffffffu, lB, 2);
  {  // merge the 4 key quarters of each row group in f32 (warps kq 0 / 1 take dims 0-31 / 32-63), push to owners
    float* mr = MRG + ((rg * 4 + kq) * 32 + lane) * 36;
#pragma unroll
    for (int n = 0; n < 8; n++)
      *reinterpret_cast<float4*>(mr + 4 * n) = make_float4(o[n][0], o[n][1], o[n][2], o[n][3]);
    *reinterpret_cast<float4*>(mr + 32) = make_float4(msA, msB, lA, lB);
    if (kq >= 2) {
      named_arrive(1 + rg, 128);
    } else {
      named_bar(1 + rg, 128);
      const float* m0 = MRG + (rg * 4 * 32 + lane) * 36;
      float4 ml[4];
#pragma unroll
      for (int k = 0; k < 4; k++)
        ml[k] = *reinterpret_cast<const float4*>(m0 + k * 32 * 36 + 32);
      const float MA = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
      const float MB = fmaxf(fmaxf(ml[0].y, ml[1].y), fmaxf(ml[2].y, ml[3].y));
      float wA[4], wB[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        wA[k] = ml[k].x == -INFINITY ? 0.f : ex2(ml[k].x - MA);
        wB[k] = ml[k].y == -INFINITY ? 0.f : ex2(ml[k].y - MB);
      }
      const float LA = ml[0].z * wA[0] + ml[1].z * wA[1] + ml[2].z * wA[2] + ml[3].z * wA[3];
      const float LB = ml[0].w * wB[0] + ml[1].w * wB[1] + ml[2].w * wB[2] + ml[3].w * wB[3];
      float fA[8], fB[8];  // this thread's 8 dims of rows A (g) and B (g + 8), unnormalized
#pragma unroll
      for (int n2 = 0; n2 < 2; n2++)
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
          float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const float4 v = *reinterpret_cast<const float4*>(m0 + k * 32 * 36 + 4 * (2 * (2 * kq + n2) + h2));
            a0 = fmaf(v.x, wA[k], a0);
            a1 = fmaf(v.y, wA[k], a1);
            b0 = fmaf(v.z, wB[k], b0);
            b1 = fmaf(v.w, wB[k], b1);
          }
          fA[4 * n2 + 2 * h2] = a0;
          fA[4 * n2 + 2 * h2 + 1] = a1;
          fB[4 * n2 + 2 * h2] = b0;
          fB[4 * n2 + 2 * h2 + 1] = b1;
        }
      cluster_wait();
      const uint32_t rxu = smem_u32(RXd), mlu = smem_u32(RXml), baru = smem_u32(rxbar);
      const int lr = g & 1;
#pragma unroll
      for (int ab = 0; ab < 2; ab++) {
        const int own = 8 * rg + 4 * ab + (g >> 1);
        const uint32_t dst = map_rank(rxu + ((rank * 2 + lr) * 64 + t * 16 + kq * 8) * 4, own),
                       bar = map_rank(baru, own);
        const float* f = ab ? fB : fA;
        st_async_v4(dst, make_float4(f[0], f[1], f[2], f[3]), bar);
        st_async_v4(dst + 16, make_float4(f[4], f[5], f[6], f[7]), bar);
        if (kq == 0 && t == 0) st_async_v2(map_rank(mlu + (rank * 2 + lr) * 8, own), ab ? MB : MA, ab ? LB : LA, bar);
      }
    }
  }
  if (kq != 2) return;
  {  // owner: rows R = 2 * rank + lr merged over the 16 CTAs, then the output norm + gate
    const int lr = warp - 4, np_ = lane >> 2, tt = lane & 3;
    mbar_wait(smem_u32(rxbar), 0);
    float M = -INFINITY;
#pragma unroll
    for (int sidx = 0; sidx < 16; sidx++)
      M = fmaxf(M, RXml[sidx * 2 + lr].x);
    float a0 = 0.f, a1 = 0.f, ls = 0.f;
#pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) {
      const float2 ml = RXml[sidx * 2 + lr];
      const float w = ml.x == -INFINITY ? 0.f : ex2(ml.x - M);
      const float2 hv = *reinterpret_cast<const float2*>(RXd + (sidx * 2 + lr) * 64 + tt * 16 + np_ * 2);
      a0 = fmaf(w, hv.x, a0);
      a1 = fmaf(w, hv.y, a1);
      ls = fmaf(w, ml.y, ls);
    }
    const float inv = ls > 0.f ? rcp_approx(ls) * vs : 0.f;
    const float x0 = bf16r(a0 * inv), x1 = bf16r(a1 * inv);
    float ss = fmaf(x1, x1, x0 * x0);
#pragma unroll
    for (int d = 1; d < 32; d <<= 1)
      ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const float2 gg = __bfloat1622float2(gsb[lr * 32 + lane]);
    const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * gg.x)),
                s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * gg.y));
    const int R = 2 * rank + lr;
    const __nv_bfloat162 ov = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(x0, r), s0), __fmul_rn(__fmul_rn(x1, r), s1));
    *reinterpret_cast<__nv_bfloat162*>(p.out + ((tok0 + 4 * th + (R >> 3)) * p.Hq + kh * 8 + (R & 7)) * 64 + 2 * lane) =
        ov;
  }
}

using VerifyAttentionKernel = void (*)(Params);

inline VerifyAttentionKernel verify_attention_kernel(int64_t kernel) {
  return kernel == 0 ? attn8_kernel : kernel == 1 ? attn8w_kernel : lean8s_kernel;
}

inline int verify_attention_smem_bytes(int64_t kernel, int64_t cluster_size) {
  return kernel == 2 ? LV_SMEM : layout8(static_cast<int>(cluster_size)).total;
}

// Once per process: the largest shared-memory layout (one CTA per cluster) and the right to launch clusters of
// 12 and 16 CTAs, which are not portable sizes; the plan only uses sizes the device reports as launchable.
inline bool verify_attention_configure() {
  for (int64_t kernel = 0; kernel < 3; kernel++) {
    const VerifyAttentionKernel fn = verify_attention_kernel(kernel);
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kernel == 2 ? LV_SMEM : layout8(1).total));
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  }
  return true;
}

}  // namespace

/// \brief Clusters of `cluster_size` CTAs of one verify-attention kernel that fit on the current device at once.
/// \param kernel 0 attn8, 1 attn8w, 2 lean8s.
/// \param cluster_size CTAs per cluster.
/// \return 0 when the device cannot launch such a cluster.
inline int64_t muse_spark_verify_attention_max_active_clusters(int64_t kernel, int64_t cluster_size) {
  const VerifyAttentionKernel fn = verify_attention_kernel(kernel);
  const int smem_bytes = verify_attention_smem_bytes(kernel, cluster_size);
  static const bool configured = verify_attention_configure();
  (void)configured;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {static_cast<unsigned>(cluster_size), 1, 1};
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(cluster_size), 1, 1);
  config.blockDim = dim3(kernel == 2 ? LV_NT : NT8, 1, 1);
  config.dynamicSmemBytes = smem_bytes;
  config.attrs = &attr;
  config.numAttrs = 1;
  int num_clusters = 0;
  if (cudaOccupancyMaxActiveClusters(&num_clusters, fn, &config) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return num_clusters;
}

/// \brief One layer's verify attention: QK-norm (+ RoPE), FP8 K/V cache write, attention, output norm and gate.
/// \param qkv [8 B, (2 Hq + 2 Hkv) * 64] bf16: q | k | v | gate of the block's tokens, request-major.
/// \param positions [8 B] int64 token positions (read on RoPE layers).
/// \param cos_sin [max_position, 64] fp32 RoPE table, cos half then sin half; required when `window` is not 0.
/// \param cache_seqlens [B] int32 cached tokens of each request including the block's 8.
/// \param page_table [B, W] int32 cache row of each position (page size 1); read below `cache_seqlens - 8`.
/// \param cache_loc [8 B] int64 cache row of each new token.
/// \param k_cache, v_cache [rows, Hkv * 64] fp8 e4m3; the 8 B new rows are written.
/// \param k_scale, v_scale [1] fp32 cache scales.
/// \param gpart fp32 workspace of at least B * Hkv / 2 * num_clusters * 128 * 68 values; zero at first use.
/// \param counter int32 workspace of at least B * Hkv / 2 * cluster_size values; zero at first use.
/// \param out [8 B, Hq * 64] bf16, every row written.
/// \param kernel 0 attn8, 1 attn8w, 2 lean8s (16-CTA clusters, window 2048 only).
/// \param num_clusters clusters per request and KV head pair (1..16).
/// \param cluster_size CTAs per cluster.
/// \param window keys a query attends to including itself on a sliding (RoPE) layer; 0 on a full layer.
/// \param norm_lanes lanes per row of the QK-norm reduction (32 or 16), the layout of the op this replaces.
/// \param qk_scale softmax scale.
/// \param eps RMS-norm epsilon of the QK norm and the output norm.
inline void muse_spark_verify_attention_forward(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView positions,
    tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin,
    tvm::ffi::TensorView cache_seqlens,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView cache_loc,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView k_scale,
    tvm::ffi::TensorView v_scale,
    tvm::ffi::TensorView gpart,
    tvm::ffi::TensorView counter,
    tvm::ffi::TensorView out,
    int64_t kernel,
    int64_t num_clusters,
    int64_t cluster_size,
    int64_t window,
    int64_t norm_lanes,
    double qk_scale,
    double eps) {
  using namespace host;

  auto num_tokens = SymbolicSize{"num_tokens"};
  auto qkv_width = SymbolicSize{"qkv_width"};
  auto out_width = SymbolicSize{"out_width"};
  auto batch = SymbolicSize{"batch"};
  auto table_width = SymbolicSize{"page_table_width"};
  auto cache_rows = SymbolicSize{"cache_rows"};
  auto kv_width = SymbolicSize{"kv_width"};
  auto gpart_size = SymbolicSize{"gpart_size"};
  auto counter_size = SymbolicSize{"counter_size"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_tokens, qkv_width}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({num_tokens, out_width}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({num_tokens}).with_dtype<int64_t>().with_device(device).verify(positions).verify(cache_loc);
  TensorMatcher({batch}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
  TensorMatcher({batch, table_width}).with_dtype<int32_t>().with_device(device).verify(page_table);
  TensorMatcher({cache_rows, kv_width}).with_dtype<fp8_e4m3_t>().with_device(device).verify(k_cache).verify(v_cache);
  TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(k_scale).verify(v_scale);
  TensorMatcher({gpart_size}).with_dtype<fp32_t>().with_device(device).verify(gpart);
  TensorMatcher({counter_size}).with_dtype<int32_t>().with_device(device).verify(counter);
  if (window != 0) {
    CHECK_HOST(cos_sin.has_value()) << "a sliding (RoPE) layer needs the cos / sin table";
    auto max_position = SymbolicSize{"max_position"};
    TensorMatcher({max_position, 64}).with_dtype<fp32_t>().with_device(device).verify(cos_sin.value());
  }

  const int64_t num_requests = batch.unwrap();
  const int64_t num_kv_heads = kv_width.unwrap() / 64;
  const int64_t num_q_heads = out_width.unwrap() / 64;
  CHECK_HOST(num_tokens.unwrap() == num_requests * L) << "expected " << L << " tokens per request";
  CHECK_HOST(kv_width.unwrap() == num_kv_heads * 64 && num_kv_heads % HG == 0) << "kv width " << kv_width.unwrap();
  CHECK_HOST(num_q_heads == 8 * num_kv_heads && out_width.unwrap() == num_q_heads * 64)
      << "expected 8 query heads of 64 per KV head, got out width " << out_width.unwrap();
  CHECK_HOST(qkv_width.unwrap() == (2 * num_q_heads + 2 * num_kv_heads) * 64) << "qkv width " << qkv_width.unwrap();
  CHECK_HOST(kernel >= 0 && kernel <= 2) << "kernel " << kernel;
  CHECK_HOST(norm_lanes == 16 || norm_lanes == 32) << "norm_lanes " << norm_lanes;
  if (kernel == 2) {
    CHECK_HOST(window == 2048 && num_clusters == 1 && cluster_size == 16)
        << "lean8s takes window 2048 in one cluster of 16, got window " << window;
  }
  // merge_global takes at most 16 clusters per request.
  CHECK_HOST(num_clusters >= 1 && num_clusters <= 16 && cluster_size >= 1)
      << "plan " << num_clusters << " x " << cluster_size;
  const int64_t num_groups = num_kv_heads / HG;
  CHECK_HOST(
      num_clusters == 1 || (gpart_size.unwrap() >= num_requests * num_groups * num_clusters * ROWS * PSTR &&
                            counter_size.unwrap() >= num_requests * num_groups * cluster_size))
      << "workspace too small for " << num_requests << " requests";
  if (num_requests == 0) {
    return;
  }

  Params p;
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.positions = static_cast<const int64_t*>(positions.data_ptr());
  p.cos_sin = window != 0 ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr;
  p.cache_seqlens = static_cast<const int*>(cache_seqlens.data_ptr());
  p.page_table = static_cast<const int*>(page_table.data_ptr());
  p.cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr());
  p.k_cache = static_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = static_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = static_cast<const float*>(k_scale.data_ptr());
  p.v_scale = static_cast<const float*>(v_scale.data_ptr());
  p.gpart = static_cast<float*>(gpart.data_ptr());
  p.counter = static_cast<int*>(counter.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = static_cast<int>(num_requests);
  p.Hq = static_cast<int>(num_q_heads);
  p.Hkv = static_cast<int>(num_kv_heads);
  p.qkv_stride = static_cast<int>(qkv_width.unwrap());
  p.pt_stride = static_cast<int>(table_width.unwrap());
  p.window = static_cast<int>(window);
  p.rope = window != 0 ? 1 : 0;
  p.K = static_cast<int>(num_clusters);
  p.ngrp = static_cast<int>(num_groups);
  p.norm_lanes = static_cast<int>(norm_lanes);
  p.qk_scale = static_cast<float>(qk_scale);
  p.eps = static_cast<float>(eps);

  const VerifyAttentionKernel fn = verify_attention_kernel(kernel);
  const int smem_bytes = verify_attention_smem_bytes(kernel, cluster_size);
  static const bool configured = verify_attention_configure();
  (void)configured;
  const dim3 grid = kernel == 2 ? dim3(16, static_cast<unsigned>(2 * num_kv_heads * num_requests), 1)
                                : dim3(
                                      static_cast<unsigned>(cluster_size),
                                      static_cast<unsigned>(num_clusters * num_groups * num_requests),
                                      1);
  LaunchKernel(grid, dim3(kernel == 2 ? LV_NT : NT8, 1, 1), device.unwrap(), smem_bytes)
      .enable_cluster(dim3(static_cast<unsigned>(cluster_size), 1, 1))(fn, p);
}

}  // namespace sglang
