
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define DEVI __device__ __forceinline__
namespace {
constexpr int QPL = PQ ? 2 : 1;
#define QRS 1
constexpr int HG = 2;
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int NTHR = 128;
constexpr int QSTR = 144;
constexpr int PSTR = 68;
constexpr int PSTR_H = 34;
constexpr int PSTR_H1 = 36;
constexpr int NEWT = 32;
constexpr float OFFSET = 8.0f;
struct Params {
const __nv_bfloat16* qkv;
const float* qkvf;
int qf;
int ltrig;
const int* seq_lens;
const int* page_table;
const int64_t* cache_loc;
uint8_t* k_cache;
uint8_t* v_cache;
const float* k_scale;
const float* v_scale;
const float* inv_freq;
float* gpart;
int* counter;
__nv_bfloat16* out;
int B, Hq, Hkv, qkv_stride, max_pages, page_shift, window, rope, K, ngrp, pt_prefetch;
float qk_scale;
int sortn;
int hsu;
int bshift;
};
#define TOUCH_PARAMS() do { \
asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache), \
"l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.gpart), "l"(p.counter), "l"(p.out)); \
asm volatile("" :: "r"(p.B), "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "r"(p.page_shift), "r"(p.window), \
"r"(p.rope), "r"(p.K), "r"(p.ngrp), "r"(p.pt_prefetch), "f"(p.qk_scale), "r"(p.sortn), "r"(p.bshift), "r"(p.hsu), "r"(chunk)); \
} while (0)
template <int L> struct Cfg {
static constexpr int QR = (L == 1) ? 8 : 64;
static constexpr int ROWS = L * 16;
static constexpr int NQ = L * 16, NKV = L * 4;
static constexpr int PRE = (NQ + NKV + 15) / 16;
};
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_async16f(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI void cp_async16fp(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void cp_async16h(uint32_t dst, const void* src, uint64_t pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void st_l2last_v4(float* dst, float4 v, uint64_t pol) {
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
DEVI void st_l2last_v2(float* dst, float a, float b, uint64_t pol) {
asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;\n" :: "l"(dst), "f"(a), "f"(b), "l"(pol) : "memory");
}
DEVI void qkv_stage(uint32_t dst, const Params& p, size_t off) {
if (p.qf) {
const float4 a = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off));
const float4 b = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off + 4));
__nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
__nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
"r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)), "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
} else {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(p.qkv + off) : "memory");
}
}
DEVI void qkv_stage_sync(uint32_t dst, const Params& p, size_t off) {
if (p.qf) {
const float4 a = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off));
const float4 b = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off + 4));
__nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
__nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
"r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)), "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
} else {
const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p.qkv + off));
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
}
DEVI void cp_async8(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_async4(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_async_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory"); }
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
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
DEVI uint32_t resid4_e4m3(float x0, float x1, float x2, float x3, uint32_t hi) {
uint32_t h01, h23;
fp8x4_to_f16(hi, h01, h23);
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01)), b = __half22float2(*reinterpret_cast<const __half2*>(&h23));
return e4m3x2(x0 - a.x, x1 - a.y) | (e4m3x2(x2 - b.x, x3 - b.y) << 16);
}
DEVI uint32_t movtrans(uint32_t x) {
uint32_t r;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
return r;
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
DEVI float4 ld_dsmem_f4(uint32_t a) {
float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
return v;
}
DEVI float2 ld_dsmem_f2(uint32_t a) {
float2 v;
asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
return v;
}
DEVI void st_dsmem_s32(uint32_t a, int v) { asm volatile("st.shared::cluster.s32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory"); }
DEVI void cluster_sync() {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
DEVI int cluster_rank() { int r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
DEVI int cluster_size() { int r; asm volatile("mov.u32 %0, %%cluster_nctarank;\n" : "=r"(r)); return r; }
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
DEVI void st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
:: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
DEVI uint32_t pack4_e4m3(float x0, float x1, float x2, float x3) {
uint16_t lo, hi;
uint32_t r;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
asm("mov.b32 %0, {%1, %2};\n" : "=r"(r) : "h"(lo), "h"(hi));
return r;
}
#define LLX 1
constexpr float LLMAGIC = 12582912.f;
DEVI uint32_t pack4_ll(float t0, float t1, float t2, float t3) {
const uint32_t a = __byte_perm(__float_as_uint(t0), __float_as_uint(t1), 0x0040);
const uint32_t b = __byte_perm(__float_as_uint(t2), __float_as_uint(t3), 0x4000);
return __byte_perm(a, b, 0x7610);
}
#define PX(sv, n) __uint_as_float((uint32_t)__float_as_uint(fmaf((sv), 16384.f * cs, fmaf(16384.f, (n) + 127.f, LLMAGIC))) * 512u + 0x80000000u)
#define PK4 pack4_e4m3
DEVI void st_async_v2(uint32_t raddr, float a, float b, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
:: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
DEVI int swz(int tok) { return (tok & 6) ^ ((tok & 1) << 2); }
DEVI const uint8_t* krow(const uint8_t* tile, int key, int chunk) { return tile + key * 256 + ((chunk ^ swz(key)) << 4); }
DEVI const uint8_t* vrow(const uint8_t* tile, int key, int chunk) { return tile + key * 256 + 128 + ((chunk ^ swz(key)) << 4); }
struct Acc1 {
float o[4][4];
float m[2], l[2];
};
template <int NM = 2, bool SP1 = false>
DEVI void tile_l1(const uint8_t* tile, int pos0, int v0, int v1, bool need_mask, const uint32_t (&qb)[4][2],
Acc1& A, float cs, int h, int key_off, int g, int t) {
float s[NM][4];
#pragma unroll
for (int mi = 0; mi < NM; mi++) {
const int k0 = key_off + 16 * mi + g, k1 = k0 + 8;
const uint4 x0 = *reinterpret_cast<const uint4*>(krow(tile, k0, 4 * h + t));
const uint4 x1 = *reinterpret_cast<const uint4*>(krow(tile, k1, 4 * h + t));
const uint32_t xa[4] = {x0.x, x0.y, x0.z, x0.w}, xb[4] = {x1.x, x1.y, x1.z, x1.w};
float s2[4] = {0.f, 0.f, 0.f, 0.f};
s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
#pragma unroll
for (int r = 0; r < 4; r++) {
uint32_t a0, a1, a2, a3;
fp8x4_to_f16(xa[r], a0, a2);
fp8x4_to_f16(xb[r], a1, a3);
hmma((!SP1 || r < 2) ? s[mi] : s2, a0, a1, a2, a3, qb[r][0], qb[r][1]);
}
if constexpr (SP1) {
#pragma unroll
for (int e = 0; e < 4; e++) s[mi][e] += s2[e];
}
}
if (need_mask) {
#pragma unroll
for (int mi = 0; mi < NM; mi++)
#pragma unroll
for (int e = 0; e < 4; e++) {
const int kp = pos0 + key_off + 16 * mi + g + ((e >> 1) << 3);
if (kp < v0 || kp >= v1) s[mi][e] = -INFINITY;
}
}
float mn[2];
bool grow = false;
#pragma unroll
for (int c = 0; c < 2; c++) {
float mx = fmaxf(fmaxf(s[0][c], s[0][c + 2]), fmaxf(s[1][c], s[1][c + 2]));
#pragma unroll
for (int mi = 2; mi < NM; mi++) mx = fmaxf(mx, fmaxf(s[mi][c], s[mi][c + 2]));
if constexpr (SP1) {
mn[c] = mx;
grow |= !(mx * cs <= A.m[c] + 6.f);
} else {
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
mn[c] = fmaxf(A.m[c], mx * cs);
grow |= mn[c] > A.m[c];
}
}
if (__any_sync(0xffffffffu, grow)) {
if constexpr (SP1) {
#pragma unroll
for (int c = 0; c < 2; c++) {
float mx = mn[c];
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
mn[c] = fmaxf(A.m[c], mx * cs);
}
}
#pragma unroll
for (int c = 0; c < 2; c++) {
const float alpha = (mn[c] == -INFINITY) ? 1.f : ex2(A.m[c] - mn[c]);
A.l[c] *= alpha;
#pragma unroll
for (int dm = 0; dm < 4; dm++) { A.o[dm][c] *= alpha; A.o[dm][c + 2] *= alpha; }
A.m[c] = mn[c];
}
}
const float nm0 = (A.m[0] == -INFINITY) ? 0.f : OFFSET - A.m[0];
const float nm1 = (A.m[1] == -INFINITY) ? 0.f : OFFSET - A.m[1];
#pragma unroll
for (int mi = 0; mi < NM; mi++) {
const float p0 = ex2(fmaf(s[mi][0], cs, nm0)), p1 = ex2(fmaf(s[mi][1], cs, nm1));
const float p2 = ex2(fmaf(s[mi][2], cs, nm0)), p3 = ex2(fmaf(s[mi][3], cs, nm1));
A.l[0] += p0 + p2;
A.l[1] += p1 + p3;
const uint32_t b0 = movtrans(f16x2(p0, p1)), b1 = movtrans(f16x2(p2, p3));
const int kb = key_off + 16 * mi + 2 * t;
const int ch = 4 * h + (g >> 1), sub = (g & 1) << 3;
const uint2 v0_ = *reinterpret_cast<const uint2*>(vrow(tile, kb, ch) + sub);
const uint2 v1_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 1, ch) + sub);
const uint2 v2_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 8, ch) + sub);
const uint2 v3_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 9, ch) + sub);
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const uint32_t x0 = hf ? v0_.y : v0_.x, x1 = hf ? v1_.y : v1_.x;
const uint32_t x2 = hf ? v2_.y : v2_.x, x3 = hf ? v3_.y : v3_.x;
uint32_t r0, r1, r2, r3;
fp8x4_to_f16(__byte_perm(x0, x1, 0x5140), r0, r1);
fp8x4_to_f16(__byte_perm(x2, x3, 0x5140), r2, r3);
hmma(A.o[2 * hf], r0, r1, r2, r3, b0, b1);
fp8x4_to_f16(__byte_perm(x0, x1, 0x7362), r0, r1);
fp8x4_to_f16(__byte_perm(x2, x3, 0x7362), r2, r3);
hmma(A.o[2 * hf + 1], r0, r1, r2, r3, b0, b1);
}
}
}
struct Acc8 {
float o[2][8][4];
float m[2][2], l[2][2];
};
DEVI void chunk_l8(const uint8_t* tile, int key_off, int pos0, int v0, int v1, bool need_mask, int s, int window,
const uint32_t (&qa)[2][4][4], Acc8& A, float cs, int h, int mt0, int g, int t) {
float sc[2][4][4];
#pragma unroll
for (int nt = 0; nt < 4; nt++) {
const int key = key_off + nt * 8 + g;
const uint4 x = *reinterpret_cast<const uint4*>(krow(tile, key, 4 * h + t));
const uint32_t xr[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
for (int mt = 0; mt < 2; mt++) sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
#pragma unroll
for (int r = 0; r < 4; r++) {
uint32_t b0, b1;
fp8x4_to_f16(xr[r], b0, b1);
#pragma unroll
for (int mt = 0; mt < 2; mt++) hmma(sc[mt][nt], qa[mt][r][0], qa[mt][r][1], qa[mt][r][2], qa[mt][r][3], b0, b1);
}
}
if (need_mask) {
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int nt = 0; nt < 4; nt++)
#pragma unroll
for (int e = 0; e < 4; e++) {
const int kp = pos0 + key_off + nt * 8 + 2 * t + (e & 1);
const int j = 2 * (mt0 + mt) + (e >> 1);
const bool ok = kp >= v0 && kp < v1 && kp <= s + j && (window == 0 || kp > s + j - window);
if (!ok) sc[mt][nt][e] = -INFINITY;
}
}
float mn[2][2];
bool grow = false;
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
float mx = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 4; nt++) mx = fmaxf(mx, fmaxf(sc[mt][nt][2 * hf], sc[mt][nt][2 * hf + 1]));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
mn[mt][hf] = fmaxf(A.m[mt][hf], mx * cs);
grow |= mn[mt][hf] > A.m[mt][hf];
}
if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float alpha = (mn[mt][hf] == -INFINITY) ? 1.f : ex2(A.m[mt][hf] - mn[mt][hf]);
A.l[mt][hf] *= alpha;
#pragma unroll
for (int i = 0; i < 8; i++) { A.o[mt][i][2 * hf] *= alpha; A.o[mt][i][2 * hf + 1] *= alpha; }
A.m[mt][hf] = mn[mt][hf];
}
}
uint32_t pa[2][2][4];
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
const float nm0 = (A.m[mt][0] == -INFINITY) ? 0.f : OFFSET - A.m[mt][0];
const float nm1 = (A.m[mt][1] == -INFINITY) ? 0.f : OFFSET - A.m[mt][1];
#pragma unroll
for (int q = 0; q < 2; q++) {
float p[2][4];
#pragma unroll
for (int k = 0; k < 2; k++) {
p[k][0] = ex2(fmaf(sc[mt][2 * q + k][0], cs, nm0));
p[k][1] = ex2(fmaf(sc[mt][2 * q + k][1], cs, nm0));
p[k][2] = ex2(fmaf(sc[mt][2 * q + k][2], cs, nm1));
p[k][3] = ex2(fmaf(sc[mt][2 * q + k][3], cs, nm1));
A.l[mt][0] += p[k][0] + p[k][1];
A.l[mt][1] += p[k][2] + p[k][3];
}
pa[mt][q][0] = f16x2(p[0][0], p[0][1]);
pa[mt][q][1] = f16x2(p[0][2], p[0][3]);
pa[mt][q][2] = f16x2(p[1][0], p[1][1]);
pa[mt][q][3] = f16x2(p[1][2], p[1][3]);
}
}
#pragma unroll
for (int q = 0; q < 2; q++) {
const int kb = key_off + 16 * q + 2 * t;
const int ch = 4 * h + (g >> 1), sub = (g & 1) << 3;
const uint2 v0_ = *reinterpret_cast<const uint2*>(vrow(tile, kb, ch) + sub);
const uint2 v1_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 1, ch) + sub);
const uint2 v2_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 8, ch) + sub);
const uint2 v3_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 9, ch) + sub);
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const uint32_t x0 = hf ? v0_.y : v0_.x, x1 = hf ? v1_.y : v1_.x;
const uint32_t x2 = hf ? v2_.y : v2_.x, x3 = hf ? v3_.y : v3_.x;
uint32_t b[4][2];
fp8x4_to_f16(__byte_perm(x0, x1, 0x5140), b[0][0], b[1][0]);
fp8x4_to_f16(__byte_perm(x2, x3, 0x5140), b[0][1], b[1][1]);
fp8x4_to_f16(__byte_perm(x0, x1, 0x7362), b[2][0], b[3][0]);
fp8x4_to_f16(__byte_perm(x2, x3, 0x7362), b[2][1], b[3][1]);
#pragma unroll
for (int k = 0; k < 4; k++)
#pragma unroll
for (int mt = 0; mt < 2; mt++)
hmma(A.o[mt][4 * hf + k], pa[mt][q][0], pa[mt][q][1], pa[mt][q][2], pa[mt][q][3], b[k][0], b[k][1]);
}
}
}
DEVI uint64_t desc_sw64(uint32_t saddr) {
return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void fence_f(float (&r)[N]) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "+f"(r[i]) :: "memory");
}
DEVI void fence_u4(uint32_t (&r)[4]) { asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]) :: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void wgmma_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
"{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc), "r"(scale_d));
}
DEVI void wgmma_ss_n64(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
"%32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "l"(da), "l"(db), "r"(scale_d));
}
DEVI void wgmma_n72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
"{%36,%37,%38,%39}, %40, 1, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc));
}
DEVI void wgmma_ss_n64h(uint32_t (&d)[16], uint64_t da, uint64_t db, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
"%16, %17, p, 1, 1;\n}\n"
: "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
: "l"(da), "l"(db), "r"(scale_d));
}
DEVI void fence_u16(uint32_t (&r)[16]) {
asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7]),
"+r"(r[8]), "+r"(r[9]), "+r"(r[10]), "+r"(r[11]), "+r"(r[12]), "+r"(r[13]), "+r"(r[14]), "+r"(r[15]) :: "memory");
}
DEVI uint32_t cvt_e4m3x2_f16x2(uint32_t h2) {
uint16_t r;
asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2));
return (uint32_t)r;
}
DEVI uint32_t cvt_e4m3x4_f16x2(uint32_t lo, uint32_t hi) {
uint32_t r;
asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f16x2 l, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 h, %2;\nmov.b32 %0, {l, h};\n}\n" : "=r"(r) : "r"(lo), "r"(hi));
return r;
}
DEVI void wgmma_rs_n64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t db, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
"{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
: "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db), "r"(scale_d));
}
DEVI uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI void softmax_h(const uint32_t (&sh)[16], float (&R)[2], float cs8, uint32_t a8, uint32_t (&pp)[2][4], float (&alpha)[2]) {
uint32_t a0 = hmax2u(sh[0], sh[2]), a1 = hmax2u(sh[4], sh[6]), a2 = hmax2u(sh[8], sh[10]), a3 = hmax2u(sh[12], sh[14]);
uint32_t b0 = hmax2u(sh[1], sh[3]), b1 = hmax2u(sh[5], sh[7]), b2 = hmax2u(sh[9], sh[11]), b3 = hmax2u(sh[13], sh[15]);
a0 = hmax2u(hmax2u(a0, a1), hmax2u(a2, a3));
b0 = hmax2u(hmax2u(b0, b1), hmax2u(b2, b3));
uint32_t mm = hmax2u(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));
mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
const float2 mf = __half22float2(*reinterpret_cast<const __half2*>(&mm));
const float rn0 = fmaxf(R[0], ceilf(cs8 * mf.x)), rn1 = fmaxf(R[1], ceilf(cs8 * mf.y));
alpha[0] = (rn0 == R[0]) ? 1.f : ex2((R[0] - rn0) * 0.125f);
alpha[1] = (rn1 == R[1]) ? 1.f : ex2((R[1] - rn1) * 0.125f);
R[0] = rn0; R[1] = rn1;
const uint32_t c0 = f16x2(1720.f - rn0, 1720.f - rn0), c1 = f16x2(1720.f - rn1, 1720.f - rn1);
uint32_t t[16];
#pragma unroll
for (int j = 0; j < 8; j++) {
t[2 * j] = hmax2u(hfma2u(sh[2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
t[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
}
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
pp[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
pp[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
pp[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
}
}
DEVI uint64_t desc_mn128(uint32_t saddr) {
return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wgmma_f16_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
"{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc));
}
DEVI uint32_t exp2_e4m3x2(float lo, float hi) {
uint32_t h, e;
uint16_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(h) : "f"(hi), "f"(lo));
asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(e) : "r"(h));
asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(e));
return (uint32_t)r;
}
DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEVI void mbar_wait_cta(uint32_t bar, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
struct Part4 { float m, l; float4 o; };
DEVI void part_add(Part4& a, float m, float l, float4 o) {
const float mm = fmaxf(a.m, m);
if (mm == -INFINITY) return;
const float wa = ex2(a.m - mm), wb = ex2(m - mm);
a.l = a.l * wa + l * wb;
a.o.x = a.o.x * wa + o.x * wb; a.o.y = a.o.y * wa + o.y * wb;
a.o.z = a.o.z * wa + o.z * wb; a.o.w = a.o.w * wa + o.w * wb;
a.m = mm;
}
DEVI float rcp_approx(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
DEVI void finalize_row(const Params& p, const Part4& a, float vs, uint2 gv, size_t tok, int qh, int d4, bool act) {
const float inv = act ? vs * rcp_approx(a.l) : 0.f;
const float x0 = a.o.x * inv, x1 = a.o.y * inv, x2 = a.o.z * inv, x3 = a.o.w * inv;
float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
if (!act) return;
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
const float2 g01 = __bfloat1622float2(gh[0]), g23 = __bfloat1622float2(gh[1]);
const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * g01.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * g01.y));
const float s2 = rcp_approx(1.f + ex2(-1.4426950408889634f * g23.x)), s3 = rcp_approx(1.f + ex2(-1.4426950408889634f * g23.y));
__nv_bfloat162 o01 = __floats2bfloat162_rn(x0 * r * s0, x1 * r * s1);
__nv_bfloat162 o23 = __floats2bfloat162_rn(x2 * r * s2, x3 * r * s3);
uint2 ov;
ov.x = *reinterpret_cast<uint32_t*>(&o01);
ov.y = *reinterpret_cast<uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out + tok * p.Hq * 64 + qh * 64 + 4 * d4) = ov;
}
DEVI void finalize_row_s(const Params& p, const Part4& a, float vs, uint2 gv, size_t tok, int qh, int d4, bool act) {
const float inv = act ? vs * rcp_approx(a.l) : 0.f;
const float x0 = a.o.x * inv, x1 = a.o.y * inv, x2 = a.o.z * inv, x3 = a.o.w * inv;
float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
if (!act) return;
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x)), s23 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
__nv_bfloat162 o01 = __floats2bfloat162_rn(x0 * r * s01.x, x1 * r * s01.y);
__nv_bfloat162 o23 = __floats2bfloat162_rn(x2 * r * s23.x, x3 * r * s23.y);
uint2 ov;
ov.x = *reinterpret_cast<uint32_t*>(&o01);
ov.y = *reinterpret_cast<uint32_t*>(&o23);
*reinterpret_cast<uint2*>(p.out + tok * p.Hq * 64 + qh * 64 + 4 * d4) = ov;
}
DEVI Part4 merge_rows(const float* rows, size_t stride, int n, int d4) {
float M = -INFINITY;
for (int k = 0; k < n; k++) M = fmaxf(M, rows[k * stride + 64]);
Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
if (M == -INFINITY) return a;
#pragma unroll 4
for (int k = 0; k < n; k++) {
const float* r = rows + k * stride;
const float m = r[64];
const float w = (m == -INFINITY) ? 0.f : ex2(m - M);
const float4 o = reinterpret_cast<const float4*>(r)[d4];
a.l = fmaf(w, r[65], a.l);
a.o.x = fmaf(w, o.x, a.o.x); a.o.y = fmaf(w, o.y, a.o.y);
a.o.z = fmaf(w, o.z, a.o.z); a.o.w = fmaf(w, o.w, a.o.w);
}
return a;
}
DEVI Part4 merge_rows_h2(const float* dims, const float* ml2, int ks, int n, int d4) {
float M = -INFINITY;
#pragma unroll 4
for (int k = 0; k < n; k++) M = fmaxf(M, ml2[k * ks * 2]);
Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
if (M == -INFINITY) return a;
#pragma unroll 4
for (int k = 0; k < n; k++) {
const float2 ml = *reinterpret_cast<const float2*>(ml2 + k * ks * 2);
const float w = (ml.x == -INFINITY) ? 0.f : ml.y * ex2(ml.x - M);
const uint2 hv = reinterpret_cast<const uint2*>(dims + k * ks * 32)[d4];
const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
a.l += w;
a.o.x = fmaf(w, o01.x, a.o.x); a.o.y = fmaf(w, o01.y, a.o.y);
a.o.z = fmaf(w, o23.x, a.o.z); a.o.w = fmaf(w, o23.y, a.o.w);
}
return a;
}
DEVI Part4 merge_rows_h(const float* rows, size_t stride, int n, int d4) {
float M = -INFINITY;
#pragma unroll 4
for (int k = 0; k < n; k++) M = fmaxf(M, rows[k * stride + 32]);
Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
if (M == -INFINITY) return a;
#pragma unroll 4
for (int k = 0; k < n; k++) {
const float* r = rows + k * stride;
const float2 ml = *reinterpret_cast<const float2*>(r + 32);
const float w = (ml.x == -INFINITY) ? 0.f : ml.y * ex2(ml.x - M);
const uint2 hv = reinterpret_cast<const uint2*>(r)[d4];
const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
a.l += w;
a.o.x = fmaf(w, o01.x, a.o.x); a.o.y = fmaf(w, o01.y, a.o.y);
a.o.z = fmaf(w, o23.x, a.o.z); a.o.w = fmaf(w, o23.y, a.o.w);
}
return a;
}
DEVI void zero_global(const float* gp0, size_t kstride, int K, int d4) {
for (int k = 0; k < K; k++) {
float* r = const_cast<float*>(gp0) + k * kstride;
reinterpret_cast<float4*>(r)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
if (d4 == 0) { r[64] = 0.f; r[65] = 0.f; }
}
}
DEVI Part4 merge_global(const float* gp0, size_t kstride, int K, int d4) {
float m[16], l[16];
float4 o[16];
#pragma unroll
for (int k = 0; k < 16; k++) {
m[k] = -INFINITY; l[k] = 0.f; o[k] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k < K) {
const float* r = gp0 + k * kstride;
const float2 ml = __ldcg(reinterpret_cast<const float2*>(r + 64));
m[k] = ml.x; l[k] = ml.y;
o[k] = __ldcg(reinterpret_cast<const float4*>(r) + d4);
}
}
float M = m[0];
#pragma unroll
for (int k = 1; k < 16; k++) M = fmaxf(M, m[k]);
Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
if (M == -INFINITY) return a;
#pragma unroll
for (int k = 0; k < 16; k++) {
const float w = (m[k] == -INFINITY) ? 0.f : ex2(m[k] - M);
a.l = fmaf(w, l[k], a.l);
a.o.x = fmaf(w, o[k].x, a.o.x); a.o.y = fmaf(w, o[k].y, a.o.y);
a.o.z = fmaf(w, o[k].z, a.o.z); a.o.w = fmaf(w, o[k].w, a.o.w);
}
return a;
}
template <int KMAX>
DEVI void merge_global8(const float* gp0, size_t kstride, int K, int d8, float& M, float& Lsum, float (&o)[8]) {
float m[KMAX], l[KMAX];
float4 oa[KMAX], ob[KMAX];
#pragma unroll
for (int k = 0; k < KMAX; k++) {
m[k] = -INFINITY; l[k] = 0.f; oa[k] = make_float4(0.f, 0.f, 0.f, 0.f); ob[k] = oa[k];
if (k < K) {
const float* r = gp0 + k * kstride;
const float2 ml = __ldcg(reinterpret_cast<const float2*>(r + 64));
m[k] = ml.x; l[k] = ml.y;
oa[k] = __ldcg(reinterpret_cast<const float4*>(r) + 2 * d8);
ob[k] = __ldcg(reinterpret_cast<const float4*>(r) + 2 * d8 + 1);
}
}
M = m[0];
#pragma unroll
for (int k = 1; k < KMAX; k++) M = fmaxf(M, m[k]);
Lsum = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) o[i] = 0.f;
if (M == -INFINITY) return;
#pragma unroll
for (int k = 0; k < KMAX; k++) {
const float w = (m[k] == -INFINITY) ? 0.f : ex2(m[k] - M);
Lsum = fmaf(w, l[k], Lsum);
o[0] = fmaf(w, oa[k].x, o[0]); o[1] = fmaf(w, oa[k].y, o[1]); o[2] = fmaf(w, oa[k].z, o[2]); o[3] = fmaf(w, oa[k].w, o[3]);
o[4] = fmaf(w, ob[k].x, o[4]); o[5] = fmaf(w, ob[k].y, o[5]); o[6] = fmaf(w, ob[k].z, o[6]); o[7] = fmaf(w, ob[k].w, o[7]);
}
}
DEVI void finalize_row8(const Params& p, float Lsum, const float (&o)[8], float vs, uint4 gv, size_t tok, int qh, int d8, bool act) {
const float inv = act ? vs * rcp_approx(Lsum) : 0.f;
float x[8], ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) { x[i] = o[i] * inv; ss = fmaf(x[i], x[i], ss); }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!act) return;
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
uint32_t ov[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 gg = __bfloat1622float2(gh[i]);
const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * gg.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * gg.y));
__nv_bfloat162 v2 = __floats2bfloat162_rn(x[2 * i] * r * s0, x[2 * i + 1] * r * s1);
ov[i] = *reinterpret_cast<uint32_t*>(&v2);
}
*reinterpret_cast<uint4*>(p.out + tok * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
DEVI void red_add_v4(float* a, float x, float y, float z, float w) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEVI void l2_warm(const void* a, uint32_t bytes) {
const uintptr_t lo = reinterpret_cast<uintptr_t>(a) & ~(uintptr_t)15, hi = (reinterpret_cast<uintptr_t>(a) + bytes + 15) & ~(uintptr_t)15;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(lo), "r"((uint32_t)(hi - lo)) : "memory");
}
DEVI void red_add_v2(float* a, float x, float y) {
asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(a), "f"(x), "f"(y) : "memory");
}
DEVI void red_add_f32(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(a), "f"(x) : "memory"); }
DEVI void finalize_row8s(const Params& p, float Lsum, const float (&o)[8], float vs, uint4 gv, size_t tok, int qh, int d8, bool act) {
const float inv = act && Lsum > 0.f ? vs * rcp_approx(Lsum) : 0.f;
float x[8], ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) { x[i] = o[i] * inv; ss = fmaf(x[i], x[i], ss); }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!act) return;
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
uint32_t ov[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[i]));
__nv_bfloat162 v2 = __floats2bfloat162_rn(x[2 * i] * r * gf.x, x[2 * i + 1] * r * gf.y);
ov[i] = *reinterpret_cast<uint32_t*>(&v2);
}
*reinterpret_cast<uint4*>(p.out + tok * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
DEVI int arrive_last(int* ctr, int K) {
int old;
asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ctr) : "memory");
const int last = old == K - 1;
if (last) *ctr = 0;
return last;
}
DEVI Part4 merge_rows_strided(const float* rows, size_t stride, int n, int k0, int kstep, int d4) {
float M = -INFINITY;
for (int k = k0; k < n; k += kstep) M = fmaxf(M, rows[k * stride + 64]);
Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
if (M == -INFINITY) return a;
for (int k = k0; k < n; k += kstep) {
const float* r = rows + k * stride;
const float m = r[64];
const float w = (m == -INFINITY) ? 0.f : ex2(m - M);
const float4 o = reinterpret_cast<const float4*>(r)[d4];
a.l = fmaf(w, r[65], a.l);
a.o.x = fmaf(w, o.x, a.o.x); a.o.y = fmaf(w, o.y, a.o.y);
a.o.z = fmaf(w, o.z, a.o.z); a.o.w = fmaf(w, o.w, a.o.w);
}
return a;
}
constexpr int HSU = 16;
constexpr int HS_MAXN = 6144;
template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false, int FB = 0>
__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {
if (!p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
TOUCH_PARAMS();
constexpr int QR = Cfg<L>::QR, ROWS = Cfg<L>::ROWS, NQ = Cfg<L>::NQ, NKV = Cfg<L>::NKV;
constexpr int WPR = (L == 1) ? 2 : 1;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* tiles = smem;
int* idxr = reinterpret_cast<int*>(smem + STAGES * TILE * 256);
uint8_t* Qs = reinterpret_cast<uint8_t*>(idxr + 2 * STAGES * TILE);
float* sct = reinterpret_cast<float*>(Qs + HG * QR * QSTR);
uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);
int* s_flag = reinterpret_cast<int*>(newkv + L * 256);
uint64_t* rxbar = reinterpret_cast<uint64_t*>(newkv + L * 256 + 8);
int64_t* scl = reinterpret_cast<int64_t*>(newkv + L * 256 + 16);
float* sinv = reinterpret_cast<float*>(newkv + L * 256 + 80);
uint8_t* gs = newkv + L * 256 + 208;
const int C = (D1S || D1F) ? 16 : (CC ? CC : cluster_size());
const int nmine_max = (ROWS + C - 1) / C;
uint8_t* kvstg = gs + nmine_max * 128;
int* sbuf = reinterpret_cast<int*>(kvstg + NKV * 128);
float* RX = reinterpret_cast<float*>(sbuf + (p.sortn ? p.sortn + (STAGES == 3 ? 1280 : 64) : 0));
uint8_t* qstg = tiles + STAGES * TILE * 256 - NQ * 128;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int rank = cluster_rank();
const int cid = blockIdx.y;
const int Kp = (D1S || FX == 1) ? 1 : (D1F ? 14 : p.K);
const int kc = (D1S || FX == 1) ? 0 : (D1F ? cid % 14 : cid % p.K), rest = (D1S || FX == 1) ? cid : (D1F ? cid / 14 : cid / p.K);
const int hk1 = ONEH ? (D1S ? (rest & 1) : rest % p.Hkv) : 0;
const int grp = ONEH ? (hk1 >> 1) : ((D1F || FX) ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : (FX ? rest : rest / p.ngrp));
const int row_bytes = (D1S || D1F || FX ? 2 : p.Hkv) * 64;
const int psh = (D1S || D1F || FX) ? 0 : p.page_shift;
const int rope = (D1S || FX == 1) ? 1 : ((D1F || FX == 2) ? 0 : p.rope);
const int h = ONEH ? (hk1 & 1) : (warp & 1);
const int nparts = Kp * C, q = kc * C + rank;
constexpr int ROWS1 = ONEH ? 8 : ROWS;
const int nmine = (ROWS1 - rank + C - 1) / C;
auto orow = [&](int r) { return ONEH ? h * 8 + r : r; };
const int NC = C * WPR;
const size_t tok0 = (size_t)b * L;
const int s = __ldg(p.seq_lens + b);
const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
const int* ptab = p.page_table + (size_t)b * p.max_pages;
if constexpr (HS) {
if (tid >= NTHR) {
int* sbuf_ = reinterpret_cast<int*>(kvstg + NKV * 128);
int* hs_all = sbuf_ + p.sortn;
const int st = tid - NTHR, sw = st >> 5;
const int maxpos_ = p.max_pages;
const int p0_ = q * chunk;
const int hsu = p.hsu & 255;
const bool fasts = (p.hsu >> 8) & 1;
int nt = (chunk + TILE - 1) / TILE;
if (fasts && st == 0) {
const int lo = min(p0_ + hsu * TILE, maxpos_), hi = min(p0_ + nt * TILE, maxpos_);
const uintptr_t a0 = reinterpret_cast<uintptr_t>(ptab + lo) & ~(uintptr_t)15, a1 = reinterpret_cast<uintptr_t>(ptab + hi) & ~(uintptr_t)15;
if (a1 > a0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(a0), "r"((uint32_t)(a1 - a0)) : "memory");
}
const int p1_ = min(p0_ + chunk, s + L);
nt = min(nt, (max(0, p1_ - p0_) + TILE - 1) / TILE);
const int vis = min(min(s, maxpos_), p1_) - p0_;
const int ns = max(0, min(nt, vis / TILE)) * TILE, n = nt * TILE;
const int k0 = min(hsu * TILE, ns);
int* hs = hs_all + 256 * sw;
for (int c = lane; c < 256; c += 32) hs[c] = 0;
__syncwarp();
const int bsh = p.bshift;
const int glo = p0_ + k0, ghi = p0_ + ns;
const int mis = (int)((reinterpret_cast<uintptr_t>(ptab) >> 2) & 3);
const int ga = min(ghi, glo + ((4 - ((glo + mis) & 3)) & 3)), gb = max(ga, ghi - ((ghi + mis) & 3));
const int4* p4 = reinterpret_cast<const int4*>(ptab + ga);
const int n4 = (gb - ga) >> 2;
if (fasts) {
for (int g = glo + st; g < ga; g += NTHR) atomicAdd(&hs[__ldg(ptab + g) >> bsh], 1);
for (int g = gb + st; g < ghi; g += NTHR) atomicAdd(&hs[__ldg(ptab + g) >> bsh], 1);
#pragma unroll 1
for (int u0 = st; u0 < n4; u0 += 8 * NTHR) {
int4 v[8];
#pragma unroll
for (int i = 0; i < 8; i++) v[i] = (u0 + i * NTHR < n4) ? __ldg(p4 + u0 + i * NTHR) : make_int4(-1, -1, -1, -1);
#pragma unroll
for (int i = 0; i < 8; i++) {
const bool ok = v[i].x >= 0;
atomicAdd(&hs[ok ? (v[i].x >> bsh) : lane], ok ? 1 : 0); atomicAdd(&hs[ok ? (v[i].y >> bsh) : lane], ok ? 1 : 0);
atomicAdd(&hs[ok ? (v[i].z >> bsh) : lane], ok ? 1 : 0); atomicAdd(&hs[ok ? (v[i].w >> bsh) : lane], ok ? 1 : 0);
}
}
} else {
#pragma unroll 8
for (int kk = k0 + st; kk < ns; kk += NTHR) {
const int pos = p0_ + kk;
atomicAdd(&hs[(pos < maxpos_ ? __ldg(ptab + pos) : 0) >> bsh], 1);
}
}
named_bar(13, NTHR);
#pragma unroll
for (int rep = 0; rep < 2; rep++) {
const int c = st + 128 * rep;
hs_all[1024 + c] = hs_all[c] + hs_all[256 + c] + hs_all[512 + c] + hs_all[768 + c];
}
named_bar(13, NTHR);
if (sw == 0) {
int v[8], sm = 0;
#pragma unroll
for (int e = 0; e < 8; e++) { v[e] = hs_all[1024 + 8 * lane + e]; sm += v[e]; }
int inc = sm;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += o; }
int ex = inc - sm;
#pragma unroll
for (int e = 0; e < 8; e++) { const int t0 = v[e]; hs_all[1024 + 8 * lane + e] = ex; ex += t0; }
}
named_bar(13, NTHR);
#pragma unroll
for (int rep = 0; rep < 2; rep++) {
const int c = st + 128 * rep;
int base = k0 + hs_all[1024 + c];
const int c0 = hs_all[c], c1 = hs_all[256 + c], c2 = hs_all[512 + c];
hs_all[c] = base; base += c0;
hs_all[256 + c] = base; base += c1;
hs_all[512 + c] = base; base += c2;
hs_all[768 + c] = base;
}
named_bar(13, NTHR);
if (fasts) {
for (int g = glo + st; g < ga; g += NTHR) { const int e = __ldg(ptab + g); sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e; }
for (int g = gb + st; g < ghi; g += NTHR) { const int e = __ldg(ptab + g); sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e; }
#pragma unroll 1
for (int u0 = st; u0 < n4; u0 += 8 * NTHR) {
int4 v[8];
#pragma unroll
for (int i = 0; i < 8; i++) v[i] = (u0 + i * NTHR < n4) ? __ldg(p4 + u0 + i * NTHR) : make_int4(-1, -1, -1, -1);
int r[32];
#pragma unroll
for (int i = 0; i < 8; i++) {
const bool ok = v[i].x >= 0;
r[4 * i] = atomicAdd(&hs[ok ? (v[i].x >> bsh) : lane], ok ? 1 : 0); r[4 * i + 1] = atomicAdd(&hs[ok ? (v[i].y >> bsh) : lane], ok ? 1 : 0);
r[4 * i + 2] = atomicAdd(&hs[ok ? (v[i].z >> bsh) : lane], ok ? 1 : 0); r[4 * i + 3] = atomicAdd(&hs[ok ? (v[i].w >> bsh) : lane], ok ? 1 : 0);
}
#pragma unroll
for (int i = 0; i < 8; i++)
if (v[i].x >= 0) { sbuf_[r[4 * i]] = v[i].x; sbuf_[r[4 * i + 1]] = v[i].y; sbuf_[r[4 * i + 2]] = v[i].z; sbuf_[r[4 * i + 3]] = v[i].w; }
}
} else {
#pragma unroll 8
for (int kk = k0 + st; kk < ns; kk += NTHR) {
const int pos = p0_ + kk;
const int e = pos < maxpos_ ? __ldg(ptab + pos) : 0;
sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e;
}
}
for (int kk = max(ns, k0) + st; kk < n; kk += NTHR) {
const int pos = p0_ + kk;
sbuf_[kk] = pos < maxpos_ ? __ldg(ptab + pos) : 0;
}
named_arrive(14, 2 * NTHR);
return;
}
}
auto csync = [&]() { if constexpr (HS) named_bar(15, NTHR); else __syncthreads(); };
if (Kp > 1 && tid == 32 && q == 0) {
l2_warm(p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR, ROWS * PSTR * 4);
l2_warm(p.counter + (b * p.ngrp + grp) * C, (uint32_t)(C * 4));
}
if (D1S || p.pt_prefetch) {
const int nl = (p.max_pages * 4 + 127) / 128;
for (int k = q * NTHR + tid; k < nl; k += nparts * NTHR)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
}
{
static_assert(L == 1 && NTHR == 128, "q_len 1 prologue");
if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
else if (tid >= 40 && tid < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
}
cp_commit();
{
const int kpad = TCM ? ((NC + 15) & ~15) - NC : 0;
for (int k = tid; k < kpad * nmine_max * 8; k += NTHR) {
const int c = k & 7, rest = k >> 3, ri = rest % nmine_max, kk = NC + rest / nmine_max;
*reinterpret_cast<uint4*>(RX + (kk * nmine_max + ri) * PSTR_H1 + 4 * c) = make_uint4(0, 0, 0, 0);
}
}
const int page_mask = (1 << psh) - 1;
int p0, p1 = 0, ntiles;
if (p.window == 0) {
p0 = q * chunk;
ntiles = (chunk + TILE - 1) / TILE;
} else {
const int lo = max(0, s - p.window + 1);
const int N = s + L - lo;
p0 = lo + q * N / nparts;
p1 = lo + (q + 1) * N / nparts;
ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
}
const int maxpos = p.max_pages << psh;
const uint8_t* kbase = p.k_cache + grp * (HG * 64);
const uint8_t* vbase = p.v_cache + grp * (HG * 64);
auto issue_idx = [&](int tl) {
if (tl < ntiles && tid < TILE) {
const int pos = p0 + tl * TILE + tid;
const bool ok = pos < maxpos;
const int e = ONEH ? 2 * (tid & 31) + (tid >> 5) : 4 * (tid & 15) + (tid >> 4);
cp_async4(smem_u32(idxr + (tl % (2 * STAGES)) * TILE + e), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
}
};
const bool srt = (L == 1) && p.window == 0 && p.sortn > 0 && !HS && !D1F;
int* raw = reinterpret_cast<int*>(tiles);
int* hist = sbuf + p.sortn;
const int nraw = ntiles * TILE;
auto fill_idx = [&](int tl) {
if (tl < ntiles && tid < TILE) idxr[(tl % (2 * STAGES)) * TILE + 4 * (tid & 15) + (tid >> 4)] = sbuf[tl * TILE + tid];
};
const uint32_t ptbar = smem_u32(newkv + L * 256 + 72);
bool ptbulk = false;
if constexpr (STAGES == 3 && L == 1) {
if (srt && psh == 0) {
const uintptr_t a = reinterpret_cast<uintptr_t>(ptab + p0), a0 = a & ~(uintptr_t)15;
raw += (int)((a - a0) >> 2);
ptbulk = true;
}
}
const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
uint32_t so1[4];
#pragma unroll
for (int k = 0; k < 4; k++) { const int tk = ftk + 16 * k; so1[k] = tk * 256 + ((fc ^ swz(tk)) << 4); }
const uint8_t* kb_t = kbase + fc * 16;
const uint8_t* vb_t = vbase + fc * 16;
const uint32_t tiles_u = smem_u32(tiles);
const int fc1 = 4 * h + (lane & 3), ftk1 = 8 * warp + (lane >> 2);
auto issue_gather1 = [&](int tl, bool with_new) {
if (tl >= ntiles) return;
const int pos0 = p0 + tl * TILE;
const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * STAGES)) * TILE + 2 * ftk1);
const int pg[2] = {r2.x, r2.y};
uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
#pragma unroll
for (int k = 0; k < 2; k++) {
const int tk = ftk1 + 32 * k, pos = pos0 + tk;
uint8_t* d = dst + tk * 256 + ((fc1 ^ swz(tk)) << 4);
if (pos < s && pos < maxpos && pg[k] >= 0) {
const long long row = ((long long)pg[k] << psh) + (pos & page_mask);
cp_async16(smem_u32(d), kbase + row * row_bytes + fc1 * 16, 16);
cp_async16(smem_u32(d + 128), vbase + row * row_bytes + fc1 * 16, 16);
} else if (pos >= s && pos < s + L && pos < p1) {
if (with_new) {
*reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc1];
*reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc1];
}
} else {
*reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(d + 128) = make_uint4(0, 0, 0, 0);
}
}
};
auto issue_gather = [&](int tl, bool with_new) {
if (ONEH) { issue_gather1(tl, with_new); return; }
if (tl >= ntiles) return;
const int pos0 = p0 + tl * TILE;
const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * STAGES)) * TILE + 4 * ftk);
const int pg[4] = {r4.x, r4.y, r4.z, r4.w};
if (psh == 0 && pos0 + TILE <= min(s, maxpos)) {
const uint32_t dst = tiles_u + (tl % STAGES) * TILE * 256;
#pragma unroll
for (int k = 0; k < 4; k++) {
const uint64_t off = (uint64_t)(uint32_t)pg[k] * (uint32_t)row_bytes;
cp_async16f(dst + so1[k], kb_t + off);
cp_async16f(dst + so1[k] + 128, vb_t + off);
}
return;
}
uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
#pragma unroll
for (int k = 0; k < 4; k++) {
const int tk = ftk + 16 * k, pos = pos0 + tk;
uint8_t* d = dst + so1[k];
if (pos < s && pos < maxpos && pg[k] >= 0) {
const long long row = ((long long)pg[k] << psh) + (pos & page_mask);
cp_async16(smem_u32(d), kbase + row * row_bytes + fc * 16, 16);
cp_async16(smem_u32(d + 128), vbase + row * row_bytes + fc * 16, 16);
} else if (pos >= s && pos < s + L && pos < p1) {
if (with_new) {
*reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
*reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc];
}
} else {
*reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(d + 128) = make_uint4(0, 0, 0, 0);
}
}
};
auto patch_new = [&]() {
#pragma unroll 1
for (int tl = 0; tl < min(ntiles, STAGES - 1); tl++) {
uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
if (ONEH) {
#pragma unroll
for (int k = 0; k < 2; k++) {
const int tk = ftk1 + 32 * k, pos = p0 + tl * TILE + tk;
if (pos >= s && pos < s + L && pos < p1) {
uint8_t* d = dst + tk * 256 + ((fc1 ^ swz(tk)) << 4);
*reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc1];
*reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc1];
}
}
continue;
}
#pragma unroll
for (int k = 0; k < 4; k++) {
const int tk = ftk + 16 * k, pos = p0 + tl * TILE + tk;
if (pos >= s && pos < s + L && pos < p1) {
uint8_t* d = dst + tk * 256 + ((fc ^ swz(tk)) << 4);
*reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
*reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc];
}
}
}
};
if (srt && ptbulk) {
const int nv = max(0, min(nraw, maxpos - p0));
const uintptr_t a = reinterpret_cast<uintptr_t>(ptab + p0), a0 = a & ~(uintptr_t)15;
const uintptr_t a1 = reinterpret_cast<uintptr_t>(ptab + p0 + nv) & ~(uintptr_t)15;
const int kb = a1 > a ? (int)((a1 - a) >> 2) : 0;
if (tid == 0) {
mbar_init(ptbar, 1);
if (kb > 0) {
mbar_arrive_expect_tx(ptbar, (uint32_t)(a1 - a0));
bulk_g2s(smem_u32(reinterpret_cast<int*>(tiles)), reinterpret_cast<const void*>(a0), (uint32_t)(a1 - a0), ptbar);
} else {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(ptbar) : "memory");
}
}
for (int k = kb + tid; k < nraw; k += NTHR) {
const bool ok = k < nv;
cp_async4(smem_u32(raw + k), ptab + (ok ? p0 + k : 0), ok ? 4 : 0);
}
} else if (srt) {
for (int k = tid; k < nraw; k += NTHR) {
const int pos = p0 + k;
const bool ok = pos < maxpos;
cp_async4(smem_u32(raw + k), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
}
} else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);
cp_commit();
const float cs = p.qk_scale * ks * 1.4426950408889634f;
if (p.window == 0) {
p1 = min(p0 + chunk, s + L);
ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
}
const bool has_new = p1 > s;
cp_wait<1>();
csync();
if (rope) {
for (int k = tid; k < L * 32; k += NTHR) {
const int j = k >> 5, i = k & 31;
float sn, cn;
sincosf((float)(s + j) * sinv[i], &sn, &cn);
sct[2 * k] = cn;
sct[2 * k + 1] = sn;
}
}
cp_wait<0>();
csync();
if (ptbulk) {
__syncthreads();
mbar_wait(ptbar, 0);
}
if (STAGES == 3 && srt) {
const int vis = (psh == 0) ? min(min(s, maxpos), p1) - p0 : 0;
const int ns = max(0, min(ntiles, vis / TILE)) * TILE, n = ntiles * TILE;
for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];
int* wh = hist + 256 * warp;
for (int k = lane; k < 256; k += 32) wh[k] = 0;
__syncwarp();
const int bsh = p.bshift;
#pragma unroll 4
for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
__syncthreads();
{
#pragma unroll
for (int rep = 0; rep < 2; rep++) {
const int c = tid + 128 * rep;
const int c0 = hist[c], c1 = hist[256 + c], c2 = hist[512 + c], c3 = hist[768 + c];
hist[1024 + c] = c0 + c1 + c2 + c3;
}
__syncthreads();
if (warp == 0) {
int v[8], sm = 0;
#pragma unroll
for (int e = 0; e < 8; e++) { v[e] = hist[1024 + 8 * lane + e]; sm += v[e]; }
int inc = sm;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += o; }
int ex = inc - sm;
#pragma unroll
for (int e = 0; e < 8; e++) { const int t0 = v[e]; hist[1024 + 8 * lane + e] = ex; ex += t0; }
}
__syncthreads();
#pragma unroll
for (int rep = 0; rep < 2; rep++) {
const int c = tid + 128 * rep;
int base = hist[1024 + c];
const int c0 = hist[c], c1 = hist[256 + c], c2 = hist[512 + c];
hist[c] = base; base += c0;
hist[256 + c] = base; base += c1;
hist[512 + c] = base; base += c2;
hist[768 + c] = base;
}
}
__syncthreads();
#pragma unroll 4
for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&wh[e >> bsh], 1)] = e; }
__syncthreads();
for (int tl = 0; tl < 2 * STAGES - 1; tl++) fill_idx(tl);
__syncthreads();
} else if (srt) {
const int vis = (psh == 0) ? min(min(s, maxpos), p1) - p0 : 0;
const int ns = max(0, min(ntiles, vis / TILE)) * TILE, n = ntiles * TILE;
for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];
if (tid < 64) hist[tid] = 0;
__syncthreads();
for (int k = tid; k < ns; k += NTHR) atomicAdd(&hist[raw[k] >> p.bshift], 1);
__syncthreads();
if (warp == 0) {
const int v0 = hist[2 * lane], v1 = hist[2 * lane + 1];
int sm = v0 + v1;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, sm, d); if (lane >= d) sm += o; }
const int ex = sm - v0 - v1;
hist[2 * lane] = ex;
hist[2 * lane + 1] = ex + v0;
}
__syncthreads();
for (int k = tid; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&hist[e >> p.bshift], 1)] = e; }
__syncthreads();
for (int tl = 0; tl < 2 * STAGES - 1; tl++) fill_idx(tl);
__syncthreads();
}
for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }
if (p.ltrig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
{
const size_t qrow = tok0 * p.qkv_stride;
qkv_stage_sync(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
if (tid < 32) qkv_stage_sync(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
for (int k = tid; k < nmine * 8; k += NTHR)
qkv_stage_sync(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
}
csync();
if (tid == NTHR - 32) {
mbar_init(smem_u32(rxbar), 1);
mbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(nmine * NC * (L == 1 ? 136 : 264)));
}
cluster_arrive();
#pragma unroll 1
for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += NTHR / 4) {
const int r = r0 + (tid >> 2), u = tid & 3;
const bool isq = r < NQ;
int j = 0, kind = 0, hh = 0, i = 0;
if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
const bool act = r < NQ + (has_new ? NKV : 0) && (!ONEH || hh == h);
const uint8_t* srow = isq ? qstg + r * 128 : kvstg + (r - NQ) * 128;
float x[16];
#pragma unroll
for (int hv2 = 0; hv2 < 2; hv2++) {
const uint4 uv = act ? *reinterpret_cast<const uint4*>(srow + u * 32 + hv2 * 16) : make_uint4(0, 0, 0, 0);
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * hv2 + 2 * e] = f.x; x[8 * hv2 + 2 * e + 1] = f.y; }
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 16; e++) ss = fmaf(x[e], x[e], ss);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
if (!act) continue;
if (kind != 2) {
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 16; e++) x[e] *= rn;
if (rope) {
#pragma unroll
for (int e = 0; e < 8; e++) {
const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
const float a = x[2 * e], bb = x[2 * e + 1];
x[2 * e] = a * cn - bb * sn;
x[2 * e + 1] = a * sn + bb * cn;
}
}
}
if (isq) {
uint4* qd = reinterpret_cast<uint4*>(Qs + (hh * QR + j * 8 + i) * QSTR + u * 32);
qd[0] = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
qd[1] = make_uint4(f16x2(x[8], x[9]), f16x2(x[10], x[11]), f16x2(x[12], x[13]), f16x2(x[14], x[15]));
} else {
const float sc = 1.f / (kind == 1 ? ks : vs);
uint4 w;
w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
*reinterpret_cast<uint4*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 16) = w;
if (p1 == s + L) {
const long long crow = scl[j];
*reinterpret_cast<uint4*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 16) = w;
}
}
}
for (int k = tid; k < nmine * 32; k += NTHR) {
const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
}
if constexpr (FB == 2) { for (int tl = 1; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); } }
csync();
if (has_new) patch_new();
Acc1 a1;
Acc8 a8;
uint32_t qb[4][2];
uint32_t qa[2][4][4];
if (L == 1) {
const uint4 w0 = *reinterpret_cast<const uint4*>(Qs + (h * QR + g) * QSTR + t * 32);
const uint4 w1 = *reinterpret_cast<const uint4*>(Qs + (h * QR + g) * QSTR + t * 32 + 16);
qb[0][0] = w0.x; qb[0][1] = w0.y; qb[1][0] = w0.z; qb[1][1] = w0.w;
qb[2][0] = w1.x; qb[2][1] = w1.y; qb[3][0] = w1.z; qb[3][1] = w1.w;
a1.m[0] = a1.m[1] = -INFINITY; a1.l[0] = a1.l[1] = 0.f;
#pragma unroll
for (int dm = 0; dm < 4; dm++) a1.o[dm][0] = a1.o[dm][1] = a1.o[dm][2] = a1.o[dm][3] = 0.f;
} else {
#pragma unroll
for (int mt = 0; mt < 2; mt++) {
const uint8_t* r0 = Qs + (h * QR + 16 * (2 * (warp >> 1) + mt) + g) * QSTR + t * 32;
const uint8_t* r8 = r0 + 8 * QSTR;
const uint4 u0 = *reinterpret_cast<const uint4*>(r0), u1 = *reinterpret_cast<const uint4*>(r0 + 16);
const uint4 v0 = *reinterpret_cast<const uint4*>(r8), v1 = *reinterpret_cast<const uint4*>(r8 + 16);
const uint32_t ga[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
const uint32_t gb[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
for (int r = 0; r < 4; r++) { qa[mt][r][0] = ga[2 * r]; qa[mt][r][1] = gb[2 * r]; qa[mt][r][2] = ga[2 * r + 1]; qa[mt][r][3] = gb[2 * r + 1]; }
a8.m[mt][0] = a8.m[mt][1] = -INFINITY; a8.l[mt][0] = a8.l[mt][1] = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) a8.o[mt][i][0] = a8.o[mt][i][1] = a8.o[mt][i][2] = a8.o[mt][i][3] = 0.f;
}
}
const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
const int safe_hi = min(p1, s + 1);
if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {
cp_wait<0>();
__syncthreads();
const int tl = warp >> 1;
if (tl < ntiles) {
const int pos0 = p0 + tl * TILE;
const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
if (ONEH) tile_l1<2>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp & 1), g, t);
else tile_l1<4>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 0, g, t);
}
} else
#pragma unroll 1
for (int it = 0; it < ntiles; it++) {
cp_wait<STAGES - 2>();
csync();
issue_gather(it + STAGES - 1, true);
if (srt) fill_idx(it + 2 * STAGES - 1);
else if (HS && it + 2 * STAGES - 1 >= (p.hsu & 255)) {
if (it + 2 * STAGES - 1 == (p.hsu & 255) && (p.hsu & 255) < ntiles) named_bar(14, 2 * NTHR);
fill_idx(it + 2 * STAGES - 1);
} else issue_idx(it + 2 * STAGES - 1);
cp_commit();
const uint8_t* tile = tiles + (it % STAGES) * TILE * 256;
const int pos0 = p0 + it * TILE;
const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
if (L == 1) {
if (!ONEH || warp < 2) tile_l1<2, SP1>(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (ONEH ? warp : warp >> 1), g, t);
} else {
#pragma unroll 1
for (int c32 = 0; c32 < TILE / 32; c32++)
chunk_l8(tile, 32 * c32, pos0, p0, p1, need_mask, s, p.window, qa, a8, cs, h, 2 * (warp >> 1), g, t);
}
}
if (ONEH) {
if (!(L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2)) __syncthreads();
float* cb = reinterpret_cast<float*>(tiles + 2 * TILE * 256) + ((warp >> 1) * 32 + lane) * 20;
if (warp & 1) {
#pragma unroll
for (int dm = 0; dm < 4; dm++) *reinterpret_cast<float4*>(cb + 4 * dm) = make_float4(a1.o[dm][0], a1.o[dm][1], a1.o[dm][2], a1.o[dm][3]);
*reinterpret_cast<float4*>(cb + 16) = make_float4(a1.m[0], a1.m[1], a1.l[0], a1.l[1]);
}
named_bar(1 + (warp >> 1), 64);
if (!(warp & 1)) {
const float4 ml = *reinterpret_cast<const float4*>(cb + 16);
const float mb[2] = {ml.x, ml.y}, lb[2] = {ml.z, ml.w};
float wa[2], wb[2];
#pragma unroll
for (int c = 0; c < 2; c++) {
const float mn = fmaxf(a1.m[c], mb[c]);
wa[c] = (a1.m[c] == -INFINITY) ? 0.f : ex2(a1.m[c] - mn);
wb[c] = (mb[c] == -INFINITY) ? 0.f : ex2(mb[c] - mn);
a1.m[c] = mn;
a1.l[c] = a1.l[c] * wa[c] + lb[c] * wb[c];
}
#pragma unroll
for (int dm = 0; dm < 4; dm++) {
const float4 ob = *reinterpret_cast<const float4*>(cb + 4 * dm);
a1.o[dm][0] = a1.o[dm][0] * wa[0] + ob.x * wb[0];
a1.o[dm][1] = a1.o[dm][1] * wa[1] + ob.y * wb[1];
a1.o[dm][2] = a1.o[dm][2] * wa[0] + ob.z * wb[0];
a1.o[dm][3] = a1.o[dm][3] * wa[1] + ob.w * wb[1];
}
}
}
cluster_wait();
const uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);
auto push = [&](int row, int slot, const float* o16, int off, int nf4, float m, float l, bool ml) {
const int d = row % C, ri = row / C;
const uint32_t dst = map_rank(rx_base + ((slot * nmine_max + ri) * PSTR) * 4, d);
const uint32_t bar = map_rank(bar_base, d);
for (int k = 0; k < nf4; k++)
st_async_v4(dst + (off + 4 * k) * 4, make_float4(o16[4 * k], o16[4 * k + 1], o16[4 * k + 2], o16[4 * k + 3]), bar);
if (ml) st_async_v2(dst + 64 * 4, m, l, bar);
};
if (L == 1) {
if (!ONEH || !(warp & 1))
#pragma unroll
for (int c = 0; c < 2; c++) {
float l = a1.l[c];
l += __shfl_xor_sync(0xffffffffu, l, 4);
l += __shfl_xor_sync(0xffffffffu, l, 8);
l += __shfl_xor_sync(0xffffffffu, l, 16);
const float inv = l > 0.f ? rcp_approx(l) : 0.f;
const int row = ONEH ? 2 * t + c : h * 8 + 2 * t + c, d = row % C, ri = row / C;
const uint32_t dst = map_rank(rx_base + (((rank * 2 + (warp >> 1)) * nmine_max + ri) * PSTR_H1) * 4, d);
const uint32_t bar = map_rank(bar_base, d);
const __half2 h0 = __floats2half2_rn(a1.o[0][c] * inv, a1.o[0][c + 2] * inv);
const __half2 h1 = __floats2half2_rn(a1.o[1][c] * inv, a1.o[1][c + 2] * inv);
const __half2 h2 = __floats2half2_rn(a1.o[2][c] * inv, a1.o[2][c + 2] * inv);
const __half2 h3 = __floats2half2_rn(a1.o[3][c] * inv, a1.o[3][c + 2] * inv);
st_async_v4(dst + 16 * g, make_float4(__uint_as_float(*reinterpret_cast<const uint32_t*>(&h0)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&h1)),
__uint_as_float(*reinterpret_cast<const uint32_t*>(&h2)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&h3))), bar);
if (g == 0) st_async_v2(dst + 32 * 4, a1.m[c], l, bar);
}
} else {
#pragma unroll
for (int mt = 0; mt < 2; mt++)
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
float l = a8.l[mt][hf];
l += __shfl_xor_sync(0xffffffffu, l, 1);
l += __shfl_xor_sync(0xffffffffu, l, 2);
const int j = 2 * (2 * (warp >> 1) + mt) + hf;
float o16[16];
#pragma unroll
for (int e = 0; e < 2; e++)
#pragma unroll
for (int i = 0; i < 8; i++) o16[8 * e + i] = a8.o[mt][i][2 * hf + e];
push(j * 16 + h * 8 + g, rank, o16, 16 * t, 4, a8.m[mt][hf], l, t == 0);
}
}
{
const int d4 = lane & 15, k2 = lane >> 4;
const int rstr = nmine_max * PSTR_H1;
auto lean = [&](auto LW) {
constexpr int lw = decltype(LW)::value, WPM = 1 << lw, G = 2 * WPM, NU = 32 / G;
const int ri = warp >> lw, ws = warp & (WPM - 1), cg = 2 * ws + k2;
const bool rowok = ri < nmine;
const int rr = rowok ? ri : 0;
const float* rows = RX + rr * PSTR_H1;
const float* src[NU];
#pragma unroll
for (int u = 0; u < NU; u++) src[u] = rows + min(cg + u * G, NC - 1) * rstr;
const int row = orow(rank + C * rr);
const int j = row >> 4, qh = grp * 16 + (row & 15);
uint2 gv = make_uint2(0, 0);
__nv_bfloat16* op = nullptr;
float* ga = nullptr;
if (Kp == 1) {
gv = *reinterpret_cast<const uint2*>(gs + rr * 128 + d4 * 8);
op = p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 4 * d4;
} else {
ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
}
const int nu = min(NU, 4 * ((NC - 2 * ws + 4 * G - 1) / (4 * G)));
mbar_wait(smem_u32(rxbar), 0);
float2 ml[NU];
uint2 hv[NU];
#pragma unroll
for (int u = 0; u < NU; u++) {
if (u < nu) {
ml[u] = *reinterpret_cast<const float2*>(src[u] + 32);
hv[u] = *reinterpret_cast<const uint2*>(src[u] + 2 * d4);
}
}
float acc[2][5] = {{0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f}};
#pragma unroll
for (int u = 0; u < NU; u++) {
if (u >= nu) break;
const float w = cg + u * G < NC ? ml[u].y * ex2(ml[u].x - OFFSET) : 0.f;
const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv[u].x));
const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv[u].y));
float* ac = acc[u & 1];
ac[0] = fmaf(w, o01.x, ac[0]); ac[1] = fmaf(w, o01.y, ac[1]); ac[2] = fmaf(w, o23.x, ac[2]); ac[3] = fmaf(w, o23.y, ac[3]);
ac[4] += w;
}
float a0 = acc[0][0] + acc[1][0], a1 = acc[0][1] + acc[1][1], a2 = acc[0][2] + acc[1][2], a3 = acc[0][3] + acc[1][3];
float ls = acc[0][4] + acc[1][4];
a0 += __shfl_xor_sync(0xffffffffu, a0, 16); a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
a2 += __shfl_xor_sync(0xffffffffu, a2, 16); a3 += __shfl_xor_sync(0xffffffffu, a3, 16);
ls += __shfl_xor_sync(0xffffffffu, ls, 16);
if (WPM > 1) {
float* red = reinterpret_cast<float*>(tiles) + (warp * 16 + d4) * 8;
if (k2 == 0 && ws > 0) {
*reinterpret_cast<float4*>(red) = make_float4(a0, a1, a2, a3);
red[4] = ls;
}
named_bar(1 + ri, 32 * WPM);
if (ws == 0) {
#pragma unroll
for (int k = 1; k < WPM; k++) {
const float4 v = *reinterpret_cast<const float4*>(red + k * 128);
a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w; ls += red[k * 128 + 4];
}
}
}
if (ws != 0 || !rowok) return;
if (Kp == 1) {
const float inv = vs * rcp_approx(ls);
a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
if (k2) return;
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x)), s23 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
const __nv_bfloat162 o01 = __floats2bfloat162_rn(a0 * r * s01.x, a1 * r * s01.y);
const __nv_bfloat162 o23 = __floats2bfloat162_rn(a2 * r * s23.x, a3 * r * s23.y);
uint2 ov;
ov.x = *reinterpret_cast<const uint32_t*>(&o01);
ov.y = *reinterpret_cast<const uint32_t*>(&o23);
*reinterpret_cast<uint2*>(op) = ov;
} else if (k2 == 0) {
red_add_v4(ga + 4 * d4, a0, a1, a2, a3);
if (d4 == 0) red_add_f32(ga + 64, ls);
}
};
if (nmine == 1) lean(std::integral_constant<int, 2>{});
else {
mbar_wait(smem_u32(rxbar), 0);
#pragma unroll 1
for (int ri = warp; ri < nmine; ri += NTHR / 32) {
const int row = orow(rank + C * ri);
const float* rows = RX + ri * PSTR_H1;
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, ls = 0.f;
#pragma unroll 4
for (int kk = k2; kk < NC; kk += 2) {
const float* r = rows + kk * rstr;
const float2 ml = *reinterpret_cast<const float2*>(r + 32);
const uint2 hv = *reinterpret_cast<const uint2*>(r + 2 * d4);
const float w = ml.y * ex2(ml.x - OFFSET);
const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
a0 = fmaf(w, o01.x, a0); a1 = fmaf(w, o01.y, a1); a2 = fmaf(w, o23.x, a2); a3 = fmaf(w, o23.y, a3);
ls += w;
}
a0 += __shfl_xor_sync(0xffffffffu, a0, 16); a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
a2 += __shfl_xor_sync(0xffffffffu, a2, 16); a3 += __shfl_xor_sync(0xffffffffu, a3, 16);
ls += __shfl_xor_sync(0xffffffffu, ls, 16);
Part4 a;
a.m = 0.f; a.l = ls; a.o = make_float4(a0, a1, a2, a3);
const int j = row >> 4, qh = grp * 16 + (row & 15);
const bool fin = k2 == 0;
if (Kp == 1) {
const uint2 gv = fin ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, fin);
} else if (fin) {
float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
red_add_v4(ga + 4 * d4, a0, a1, a2, a3);
if (d4 == 0) red_add_f32(ga + 64, ls);
}
}
}
}
if (Kp == 1) return;
csync();
if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);
csync();
if (s_flag[0] == 0) return;
#pragma unroll 1
for (int r0 = 0; r0 < nmine; r0 += NTHR / 16) {
const int ri = r0 + (tid >> 4), d4 = tid & 15;
const bool act = ri < nmine;
const int row = rank + C * (act ? ri : 0);
float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
Part4 a;
a.m = 0.f; a.l = 0.f; a.o = make_float4(0.f, 0.f, 0.f, 0.f);
if (act) {
a.o = __ldcg(reinterpret_cast<const float4*>(ga) + d4);
a.l = __ldcg(ga + 64);
reinterpret_cast<float4*>(ga)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
if (d4 == 0) ga[64] = 0.f;
}
const int j = row >> 4, qh = grp * 16 + (row & 15);
const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, act);
}
}
constexpr int NT8 = 384;
constexpr int NVT = 4;
constexpr int PD8 = 5;
constexpr int NVL = PD8 + 1;
constexpr int ST8 = PD8 + NVT;
constexpr int KT_BYTES = 64 * 64;
constexpr int KSTAGE = 2 * KT_BYTES;
constexpr int VT_BYTES = 72 * 64;
constexpr int VTS = 2 * VT_BYTES;
template <bool PIPE>
__global__ void __launch_bounds__(NT8, 1) attn8_kernel(Params p, int chunk) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* kring = smem;
uint8_t* vland = kring + ST8 * KSTAGE;
uint8_t* vt = vland + NVL * KSTAGE;
int* idxr = reinterpret_cast<int*>(vt + NVT * VTS);
uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * ST8 * TILE);
float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);
uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);
uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);
int* s_flag = reinterpret_cast<int*>(bars + 2 * ST8 + 1);
int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * ST8 + 2);
float* sinv = reinterpret_cast<float*>(scl + 8);
uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);
const int C = cluster_size();
const int nmine_max = (ROWS + C - 1) / C;
uint8_t* kvstg = gs + nmine_max * 128;
uint8_t* qstg = vt;
float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);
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
const int s = __ldg(p.seq_lens + b);
const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
if (tid == 0) {
for (int i = 0; i < ST8; i++) { mbar_init(full0 + 8 * i, 128); mbar_init(empty0 + 8 * i, 2); }
mbar_init(rxbar, 1);
mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
}
cluster_arrive();
asm volatile("griddepcontrol.wait;" ::: "memory");
for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {
const int r = k >> 3, c = k & 7;
if (r < NQ) {
const int j = r >> 4, qq = r & 15;
qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8));
} else {
const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + off + c * 8));
}
}
if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
for (int k = tid; k < nmine * 8; k += NT8) {
const int ri = k >> 3, c = k & 7, row = rank + C * ri;
const int j = row >> 4, qh = grp * 16 + (row & 15);
qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8));
}
cp_commit();
const int* ptab = p.page_table + (size_t)b * p.max_pages;
if (p.pt_prefetch) {
const int nl = (p.max_pages * 4 + 127) / 128;
for (int k = q * NT8 + tid; k < nl; k += nparts * NT8)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
}
const int page_mask = (1 << p.page_shift) - 1;
int p0, p1 = 0, ntiles;
if (p.window == 0) {
p0 = q * chunk;
ntiles = (chunk + TILE - 1) / TILE;
} else {
const int lo = max(0, s - p.window + 1);
const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
p0 = min(lo + q * per, s);
p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
}
const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
const int maxpos = p.max_pages << p.page_shift;
const uint8_t* kbase = p.k_cache + grp * (HG * 64);
const uint8_t* vbase = p.v_cache + grp * (HG * 64);
const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
auto issue_idx = [&](int tl) {
if (tl < ntiles && (lane & 7) < 4) {
const int tk = ftk + 16 * (lane & 7);
const int pos = p0 + ptile(tl) * TILE + tk;
const bool ok = pos < maxpos;
cp_async4(smem_u32(idxr + (tl % (2 * ST8)) * TILE + tk), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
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
for (int k = 0; k < 4; k++) r[k] = idx[ftk + 16 * k];
const bool fast = base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
#pragma unroll
for (int k = 0; k < 4; k++) {
const int tk = ftk + 16 * k, pos = base + tk;
const int so = tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
const uint32_t kd = smem_u32(kst + so), vd = smem_u32(vst + so);
if (fast || (pos < p1 && pos < s && pos < maxpos)) {
const size_t off = (size_t)(((uint32_t)r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * row_bytes + fc * 16;
cp_async16(kd, kbase + off, 16);
cp_async16(vd, vbase + off, 16);
} else if (pos >= s && pos < s + L && pos < p1) {
if (!with_new) continue;
const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
} else {
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
}
}
}
};
if (wg == 0) {
for (int tl = 0; tl < 2 * PD8; tl++) issue_idx(tl);
}
cp_commit();
const float cs = p.qk_scale * ks * 1.4426950408889634f;
if (p.window == 0) {
p1 = min(p0 + chunk, s + L);
ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
}
const bool has_new = p1 > s;
cp_wait<1>();
__syncthreads();
if (wg == 0) {
cp_wait<0>();
__syncwarp();
for (int tl = 0; tl < PD8; tl++) { issue_gather(tl, false); cp_commit(); }
} else {
if (p.rope) {
for (int k = tid - 128; k < L * 32; k += NT8 - 128) {
const int j = k >> 5, i = k & 31;
float sn, cn;
sincosf((float)(s + j) * sinv[i], &sn, &cn);
sct[2 * k] = cn;
sct[2 * k + 1] = sn;
}
named_bar(2, NT8 - 128);
}
#pragma unroll 1
for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += (NT8 - 128) / 8) {
const int r = r0 + ((tid - 128) >> 3), u = tid & 7;
const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
int j = 0, kind = 0, hh = 0, i = 0;
if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
: make_uint4(0, 0, 0, 0);
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) ss = fmaf(x[e], x[e], ss);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!act) continue;
if (kind != 2) {
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; e++) x[e] *= rn;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 4; e++) {
const float cn = sct[(j * 32 + 4 * u + e) * 2], sn = sct[(j * 32 + 4 * u + e) * 2 + 1];
const float a = x[2 * e], bb = x[2 * e + 1];
x[2 * e] = a * cn - bb * sn;
x[2 * e + 1] = a * sn + bb * cn;
}
}
}
const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
uint2 w;
w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
if (isq) {
*reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w;
if (PQ) *reinterpret_cast<uint2*>(Q8 + 2 * 64 * 64 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8)
= make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y));
} else {
*reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w;
if (p1 == s + L) {
const long long crow = scl[j];
*reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w;
}
}
}
}
named_bar(1, NT8);
for (int k = tid; k < NVT * 2 * 32; k += NT8)
reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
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
*reinterpret_cast<uint4*>(kring + (tl % ST8) * KSTAGE + so) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
*reinterpret_cast<uint4*>(vland + (tl % NVL) * KSTAGE + so) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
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
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4)));
const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
:: "r"(sVt + n * 64 + ((dc ^ ((n >> 1) & 3)) << 4)), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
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
float o[36];
#pragma unroll
for (int i = 0; i < 36; i++) o[i] = 0.f;
float m[2] = {-INFINITY, -INFINITY};
float sa[32], sb[32];
uint32_t pa[2][4], pb[2][4];
auto issue_qk = [&](int it, float (&sacc)[32]) {
if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % ST8), (it / ST8) & 1);
const uint64_t dk = desc_sw64(smem_u32(kring + (it % ST8) * KSTAGE + h * KT_BYTES));
fence_f(sacc);
wg_fence();
wgmma_ss_n64(sacc, dq, dk, 0);
wgmma_ss_n64(sacc, dq + 2, dk + 2, 1);
if (PQ) {
wgmma_ss_n64(sacc, dq + 512, dk, 1);
wgmma_ss_n64(sacc, dq + 514, dk + 2, 1);
}
};
auto issue_pv = [&](int it, uint32_t (&pp)[2][4]) {
fence_u4(pp[0]);
fence_u4(pp[1]);
fence_f(o);
wg_fence();
const int vtl = it < ntiles ? it : it - 1;
const uint64_t dv = desc_sw64(smem_u32(vt + (vtl % NVT) * VTS + h * VT_BYTES));
wgmma_n72(o, pp[0], dv);
wgmma_n72(o, pp[1], dv + 2);
};
auto softmax = [&](int it, float (&sacc)[32], uint32_t (&pp)[2][4], float (&alpha)[2]) {
fence_f(sacc);
const int pos0 = p0 + ptile(it) * TILE;
if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
#pragma unroll
for (int i = 0; i < 8; i++)
#pragma unroll
for (int e = 0; e < 4; e++) {
const int kp = pos0 + 8 * i + 2 * t + (e & 1);
const int j = 2 * warp + (e >> 1);
const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
if (!ok) sacc[4 * i + e] = -INFINITY;
}
}
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
float mx0 = fmaxf(sacc[2 * hf], sacc[2 * hf + 1]), mx1 = fmaxf(sacc[4 + 2 * hf], sacc[4 + 2 * hf + 1]);
#pragma unroll
for (int i = 2; i < 8; i += 2) {
mx0 = fmaxf(mx0, fmaxf(sacc[4 * i + 2 * hf], sacc[4 * i + 2 * hf + 1]));
mx1 = fmaxf(mx1, fmaxf(sacc[4 * i + 4 + 2 * hf], sacc[4 * i + 4 + 2 * hf + 1]));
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
float e[32];
#pragma unroll
for (int i = 0; i < 32; i++) e[i] = PX(sacc[i], (i & 2) ? nm1 : nm0);
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
const float* d = e + 16 * kk;
pp[kk][0] = PK4(d[0], d[1], d[4], d[5]);
pp[kk][1] = PK4(d[2], d[3], d[6], d[7]);
pp[kk][2] = PK4(d[8], d[9], d[12], d[13]);
pp[kk][3] = PK4(d[10], d[11], d[14], d[15]);
}
};
auto step = [&](int it, float (&snext)[32], float (&sfree)[32], uint32_t (&pcur)[2][4], uint32_t (&pnext)[2][4]) {
issue_pv(it, pcur);
issue_qk(it + 2, sfree);
wg_commit();
float alpha[2] = {1.f, 1.f};
if (it + 1 < ntiles) {
softmax(it + 1, snext, pnext, alpha);
} else {
#pragma unroll
for (int kk = 0; kk < 2; kk++) pnext[kk][0] = pnext[kk][1] = pnext[kk][2] = pnext[kk][3] = 0u;
}
wg_wait0();
fence_f(o);
fence_f(sfree);
fence_u4(pcur[0]);
fence_u4(pcur[1]);
if (wtid == 0 && it < ntiles) mbar_arrive(empty0 + 8 * (it % ST8));
if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
for (int i = 0; i < 9; i++) {
o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
}
}
};
if (PIPE) {
if (ntiles > 0) {
issue_qk(0, sa);
issue_qk(1, sb);
wg_commit();
wg_wait0();
fence_f(sb);
float alpha0[2];
softmax(0, sa, pa, alpha0);
#pragma unroll 1
for (int it = 0; it < ntiles; it += 2) {
step(it, sb, sa, pa, pb);
step(it + 1, sa, sb, pb, pa);
}
}
} else {
#pragma unroll 1
for (int it = 0; it < ntiles; it++) {
issue_qk(it, sa);
wg_commit();
wg_wait0();
float alpha[2];
softmax(it, sa, pa, alpha);
if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
for (int i = 0; i < 9; i++) {
o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
}
}
issue_pv(it, pa);
wg_commit();
wg_wait0();
fence_f(o);
fence_u4(pa[0]);
fence_u4(pa[1]);
if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
}
}
cluster_wait();
const uint32_t rx_base = smem_u32(RX);
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float lt = o[32 + 2 * hf];
const float inv = lt > 0.f ? 1.f / lt : 0.f;
const int row = (2 * warp + hf) * 16 + h * 8 + g;
const int d = row % C, ri = row / C;
const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H) * 4, d);
const uint32_t bar = map_rank(rxbar, d);
#pragma unroll
for (int mm = 0; mm < 4; mm++) {
const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
st_async_v2(dst + (16 * mm + 4 * t) * 2, __uint_as_float(*reinterpret_cast<const uint32_t*>(&a01)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&a23)), bar);
}
if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
}
}
if (wg == 0) cluster_wait();
mbar_wait(rxbar, 0);
const int d4 = tid & 15;
#pragma unroll 1
for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
const int ri = r0 + (tid >> 4);
const bool act = ri < nmine;
const int row = rank + C * (act ? ri : 0);
const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H, C, d4);
const int j = row >> 4, qh = grp * 16 + (row & 15);
if (p.K == 1) {
const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
} else if (act) {
float* gp = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR;
reinterpret_cast<float4*>(gp)[d4] = a.o;
if (d4 == 0) { gp[64] = a.m; gp[65] = a.l; }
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
__global__ void __launch_bounds__(NT8, 1) attn8w_kernel(Params p, int chunk) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* kring = smem;
uint8_t* vland = kring + ST8 * KSTAGE;
uint8_t* vt = vland + NVL * KSTAGE;
int* idxr = reinterpret_cast<int*>(vt + NVT * VTS);
uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * ST8 * TILE);
float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);
uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);
uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);
int* s_flag = reinterpret_cast<int*>(bars + 2 * ST8 + NVT + 1);
int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * ST8 + NVT + 2);
float* sinv = reinterpret_cast<float*>(scl + 8);
uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);
const int C = cluster_size();
const int nmine_max = (ROWS + C - 1) / C;
uint8_t* kvstg = gs + nmine_max * 128;
uint8_t* qstg = vt;
float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);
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
const int s = __ldg(p.seq_lens + b);
const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
if (tid == 0) {
for (int i = 0; i < ST8; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
for (int i = 0; i < NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
mbar_init(rxbar, 1);
mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
}
cluster_arrive();
asm volatile("griddepcontrol.wait;" ::: "memory");
for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {
const int r = k >> 3, c = k & 7;
if (r < NQ) {
const int j = r >> 4, qq = r & 15;
qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8));
} else {
const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + off + c * 8));
}
}
if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
for (int k = tid; k < nmine * 8; k += NT8) {
const int ri = k >> 3, c = k & 7, row = rank + C * ri;
const int j = row >> 4, qh = grp * 16 + (row & 15);
qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8));
}
cp_commit();
const int* ptab = p.page_table + (size_t)b * p.max_pages;
if (p.pt_prefetch) {
const int nl = (p.max_pages * 4 + 127) / 128;
for (int k = q * NT8 + tid; k < nl; k += nparts * NT8)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
}
const int page_mask = (1 << p.page_shift) - 1;
int p0, p1 = 0, ntiles;
if (p.window == 0) {
p0 = q * chunk;
ntiles = (chunk + TILE - 1) / TILE;
} else {
const int lo = max(0, s - p.window + 1);
const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
p0 = min(lo + q * per, s);
p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
}
const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
const int maxpos = p.max_pages << p.page_shift;
const uint8_t* kbase = p.k_cache + grp * (HG * 64);
const uint8_t* vbase = p.v_cache + grp * (HG * 64);
const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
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
const int k = lane & 7, tk = ftk + 16 * k;
const int pos = p0 + ptile(tl) * TILE + tk;
const bool ok = pos < maxpos;
cp_async4(smem_u32(idxr + (tl % (2 * ST8)) * TILE + 4 * ftk + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
}
};
auto issue_gather = [&](int tl, bool with_new) {
if (tl < ntiles) {
const uint32_t kst = kring_u + (tl % ST8) * KSTAGE, vst = vland_u + (tl % NVL) * KSTAGE;
const int ptl = ptile(tl), base = p0 + ptl * TILE;
const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * ST8)) * TILE + 4 * ftk);
const uint32_t r[4] = {(uint32_t)r4.x, (uint32_t)r4.y, (uint32_t)r4.z, (uint32_t)r4.w};
if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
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
const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
cp_async16f(kd, kb_t + off);
cp_async16f(vd, vb_t + off);
} else if (pos >= s && pos < s + L && pos < p1) {
if (!with_new) continue;
const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
} else {
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
}
}
}
}
};
if (wg == 0) {
for (int tl = 0; tl < 2 * PD8; tl++) issue_idx(tl);
}
cp_commit();
const float cs = p.qk_scale * ks * 1.4426950408889634f;
if (p.window == 0) {
p1 = min(p0 + chunk, s + L);
ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
}
const bool has_new = p1 > s;
cp_wait<1>();
__syncthreads();
if (wg == 0) {
cp_wait<0>();
__syncwarp();
for (int tl = 0; tl < PD8; tl++) { issue_gather(tl, false); cp_commit(); }
} else {
if (p.rope) {
for (int k = tid - 128; k < L * 32; k += NT8 - 128) {
const int j = k >> 5, i = k & 31;
float sn, cn;
sincosf((float)(s + j) * sinv[i], &sn, &cn);
sct[2 * k] = cn;
sct[2 * k + 1] = sn;
}
named_bar(2, NT8 - 128);
}
#pragma unroll 1
for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += (NT8 - 128) / 8) {
const int r = r0 + ((tid - 128) >> 3), u = tid & 7;
const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
int j = 0, kind = 0, hh = 0, i = 0;
if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
: make_uint4(0, 0, 0, 0);
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) ss = fmaf(x[e], x[e], ss);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!act) continue;
if (kind != 2) {
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; e++) x[e] *= rn;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 4; e++) {
const float cn = sct[(j * 32 + 4 * u + e) * 2], sn = sct[(j * 32 + 4 * u + e) * 2 + 1];
const float a = x[2 * e], bb = x[2 * e + 1];
x[2 * e] = a * cn - bb * sn;
x[2 * e + 1] = a * sn + bb * cn;
}
}
}
const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
uint2 w;
w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
if (isq) {
*reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w;
if (PQ) *reinterpret_cast<uint2*>(Q8 + 2 * 64 * 64 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8)
= make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y));
} else {
*reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w;
if (p1 == s + L) {
const long long crow = scl[j];
*reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w;
}
}
}
}
named_bar(1, NT8);
for (int k = tid; k < NVT * 2 * 32; k += NT8)
reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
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
*reinterpret_cast<uint4*>(kring + (tl % ST8) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
*reinterpret_cast<uint4*>(vland + (tl % NVL) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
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
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + hh * KT_BYTES + ldo[ui]));
const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
:: "r"(sVt + hh * VT_BYTES + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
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
float oa[36], ob[36];
#pragma unroll
for (int i = 0; i < 36; i++) { oa[i] = 0.f; ob[i] = 0.f; }
float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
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
if (PQ) {
wgmma_ss_n64(sa, dqa + 512, dka, 1);
wgmma_ss_n64(sa, dqa + 514, dka + 2, 1);
wgmma_ss_n64(sb, dqb + 512, dkb, 1);
wgmma_ss_n64(sb, dqb + 514, dkb + 2, 1);
}
};
auto issue_pv = [&](int it) {
mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);
fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
fence_f(oa);
fence_f(ob);
wg_fence();
const uint32_t va = vt_u + (it % NVT) * VTS;
const uint64_t dva = desc_sw64(va), dvb = desc_sw64(va + VT_BYTES);
wgmma_n72(oa, pa[0], dva);
wgmma_n72(oa, pa[1], dva + 2);
wgmma_n72(ob, pb[0], dvb);
wgmma_n72(ob, pb[1], dvb + 2);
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
if (!ok) { sa[4 * i + e] = -INFINITY; sb[4 * i + e] = -INFINITY; }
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
for (int k = 0; k < 4; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 1));
#pragma unroll
for (int k = 0; k < 4; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 2));
float alpha[4], nm[4];
#pragma unroll
for (int k = 0; k < 4; k++) {
const float mn = fmaxf(m[k], mx[k] * cs);
alpha[k] = (mn == m[k]) ? 1.f : ex2(m[k] - mn);
m[k] = mn;
nm[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
}
float ea[32], eb[32];
#pragma unroll
for (int i = 0; i < 32; i++) {
ea[i] = PX(sa[i], (i & 2) ? nm[1] : nm[0]);
eb[i] = PX(sb[i], (i & 2) ? nm[3] : nm[2]);
}
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
const float* d = ea + 16 * kk;
pa[kk][0] = PK4(d[0], d[1], d[4], d[5]);
pa[kk][1] = PK4(d[2], d[3], d[6], d[7]);
pa[kk][2] = PK4(d[8], d[9], d[12], d[13]);
pa[kk][3] = PK4(d[10], d[11], d[14], d[15]);
const float* f = eb + 16 * kk;
pb[kk][0] = PK4(f[0], f[1], f[4], f[5]);
pb[kk][1] = PK4(f[2], f[3], f[6], f[7]);
pb[kk][2] = PK4(f[8], f[9], f[12], f[13]);
pb[kk][3] = PK4(f[10], f[11], f[14], f[15]);
}
if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f || alpha[2] != 1.f || alpha[3] != 1.f)) {
#pragma unroll
for (int i = 0; i < 9; i++) {
oa[4 * i] *= alpha[0]; oa[4 * i + 1] *= alpha[0];
oa[4 * i + 2] *= alpha[1]; oa[4 * i + 3] *= alpha[1];
ob[4 * i] *= alpha[2]; ob[4 * i + 1] *= alpha[2];
ob[4 * i + 2] *= alpha[3]; ob[4 * i + 3] *= alpha[3];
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
fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
}
cluster_wait();
const uint32_t rx_base = smem_u32(RX);
#pragma unroll
for (int hh = 0; hh < 2; hh++)
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float* o = hh ? ob : oa;
const float lt = o[32 + 2 * hf];
const float inv = lt > 0.f ? 1.f / lt : 0.f;
const int row = (2 * warp + hf) * 16 + hh * 8 + g;
const int d = row % C, ri = row / C;
const uint32_t dst = map_rank(rx_base + (((rank * 2 + cw) * nmine_max + ri) * PSTR_H) * 4, d);
const uint32_t bar = map_rank(rxbar, d);
#pragma unroll
for (int mm = 0; mm < 4; mm++) {
const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
st_async_v2(dst + (16 * mm + 4 * t) * 2, __uint_as_float(*reinterpret_cast<const uint32_t*>(&a01)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&a23)), bar);
}
if (t == 0) st_async_v2(dst + 32 * 4, m[2 * hh + hf], lt, bar);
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
const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H, 2 * C, d4);
const int j = row >> 4, qh = grp * 16 + (row & 15);
if (p.K == 1) {
const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
} else if (act) {
float* gp = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR;
reinterpret_cast<float4*>(gp)[d4] = a.o;
if (d4 == 0) { gp[64] = a.m; gp[65] = a.l; }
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
constexpr int NTQ = 640;
constexpr int QS = PQ ? 8 : 9;
constexpr int QPD = 5;
constexpr int QSLOT = 4 * KT_BYTES;
DEVI void st_async_v4u(uint32_t raddr, uint4 v, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
:: "r"(raddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rbar) : "memory");
}
template <int CREG>
__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* ring = smem;
uint8_t* vtp = ring + QS * QSLOT;
int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);
uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * QS * TILE);
float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);
uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);
uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);
int* s_flag = reinterpret_cast<int*>(bars + 2 * QS + 1);
int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * QS + 2);
float* sinv = reinterpret_cast<float*>(scl + 8);
uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);
const int C = cluster_size();
const int nmine_max = (ROWS + C - 1) / C;
uint8_t* kvstg = gs + nmine_max * 128;
uint8_t* qstg = vtp;
float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);
const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const bool is_gather = warp_id >= 16;
const int rank = cluster_rank();
const int cid = blockIdx.y;
const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
const int row_bytes = p.Hkv * 64;
const int nparts = p.K * C, q = kc * C + rank;
const int nmine = (ROWS - rank + C - 1) / C;
const size_t tok0 = (size_t)b * L;
const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + QS), rxbar = smem_u32(bars + 2 * QS);
__shared__ __align__(8) uint64_t idx_bar[2 * QS];
const uint32_t idxb0 = smem_u32(idx_bar);
if (tid == 512) {
for (int i = 0; i < QS; i++) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(2) : "memory");
}
for (int i = 0; i < 2 * QS; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
mbar_init(rxbar, 1);
mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
}
const int s = __ldg(p.seq_lens + b);
const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
cluster_arrive();
if (tid < 512) asm volatile("griddepcontrol.wait;" ::: "memory");
if (tid < 512)
for (int k = tid; k < (NQ + NKV) * 8; k += 512) {
const int r = k >> 3, c = k & 7;
if (r < NQ) {
const int j = r >> 4, qq = r & 15;
qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8));
} else {
const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + off + c * 8));
}
}
if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
if (tid < 512)
for (int k = tid; k < nmine * 8; k += 512) {
const int ri = k >> 3, c = k & 7, row = rank + C * ri;
const int j = row >> 4, qh = grp * 16 + (row & 15);
qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8));
}
cp_commit();
const int* ptab = p.page_table + (size_t)b * p.max_pages;
if (p.K > 1 && tid == 32 && q == 0) {
l2_warm(p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR, ROWS * PSTR * 4);
l2_warm(p.counter + (b * p.ngrp + grp) * C, (uint32_t)(C * 4));
}
if (p.pt_prefetch) {
const int nl = (p.max_pages * 4 + 127) / 128;
for (int k = q * NTQ + tid; k < nl; k += nparts * NTQ)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
}
const int page_mask = (1 << p.page_shift) - 1;
int p0, p1 = 0, ntiles;
if (p.window == 0) {
p0 = q * chunk;
ntiles = (chunk + TILE - 1) / TILE;
} else {
const int lo = max(0, s - p.window + 1);
const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
p0 = min(lo + q * per, s);
p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
}
const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
const int maxpos = p.max_pages << p.page_shift;
const uint8_t* kbase = p.k_cache + grp * (HG * 64);
const uint8_t* vbase = p.v_cache + grp * (HG * 64);
const uint32_t ring_u = smem_u32(ring);
const int gtid = tid - 512, gw = (gtid >> 5) & 3;
const int fc = lane & 7, gbase = 4 * gw + (lane >> 3);
auto so = [&](int k) {
const int tk = gbase + 16 * k;
return (uint32_t)(tk * 128 + ((fc ^ (tk & 7)) << 4));
};
const uint8_t* kb_t = kbase + fc * 16;
const uint8_t* vb_t = vbase + fc * 16;
const uint64_t polf = pol_evict_first();
auto issue_idx = [&](int tl) {
if (tl < ntiles && (lane & 7) < 4) {
const int k = lane & 7, tk = gbase + 16 * k;
const int pos = p0 + ptile(tl) * TILE + tk;
const bool ok = pos < maxpos;
cp_async4(smem_u32(idxr + (tl % (2 * QS)) * TILE + 4 * gbase + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
}
};
auto fast_tile = [&](int tl) {
const int ptl = ptile(tl), base = p0 + ptl * TILE;
return p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
};
auto issue_gather = [&](int tl, bool with_new) {
if (tl < ntiles) {
const uint32_t kst = ring_u + (tl % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
const int ptl = ptile(tl), base = p0 + ptl * TILE;
const int4 ra = *reinterpret_cast<const int4*>(idxr + (tl % (2 * QS)) * TILE + 4 * gbase);
const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
#pragma unroll
for (int k = 0; k < 4; k++) {
const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
cp_async16f(kst + so(k), kb_t + off);
cp_async16f(vst + so(k), vb_t + off);
}
} else {
#pragma unroll
for (int k = 0; k < 4; k++) {
const int tk = gbase + 16 * k, pos = base + tk;
const uint32_t kd = kst + so(k), vd = vst + so(k);
if (pos < p1 && pos < s && pos < maxpos) {
const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
cp_async16f(kd, kb_t + off);
cp_async16f(vd, vb_t + off);
} else if (pos >= s && pos < s + L && pos < p1) {
if (!with_new) continue;
const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
} else {
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
}
}
}
}
};
constexpr int QIDX = 14;
const float cs = p.qk_scale * ks * 1.4426950408889634f;
if (p.window == 0) {
p1 = min(p0 + chunk, s + L);
ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
}
const bool has_new = p1 > s;
if (is_gather) {
if (CREG == 112) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
else asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
asm volatile("bar.sync 4, 128;\n" ::: "memory");
for (int tl = 0; tl < QPD; tl++) issue_idx(tl);
cp_commit();
for (int tl = QPD; tl < QIDX; tl++) issue_idx(tl);
cp_commit();
cp_wait<1>();
__syncwarp();
for (int tl = 0; tl < QPD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));
for (int tl = 0; tl < QPD; tl++) {
issue_gather(tl, false);
cp_commit();
if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % QS));
}
cp_wait<QPD>();
__syncwarp();
for (int tl = QPD; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));
} else {
cp_wait<0>();
named_bar(5, 512);
if (p.rope) {
for (int k = tid; k < L * 32; k += 512) {
const int j = k >> 5, i = k & 31;
float sn, cn;
sincosf((float)(s + j) * sinv[i], &sn, &cn);
sct[2 * k] = cn;
sct[2 * k + 1] = sn;
}
named_bar(6, 512);
}
#pragma unroll 1
for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += 512 / 8) {
const int r = r0 + (tid >> 3), u = tid & 7;
const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
int j = 0, kind = 0, hh = 0, i = 0;
if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
: make_uint4(0, 0, 0, 0);
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) ss = fmaf(x[e], x[e], ss);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (!act) continue;
if (kind != 2) {
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; e++) x[e] *= rn;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 4; e++) {
const float cn = sct[(j * 32 + 4 * u + e) * 2], sn = sct[(j * 32 + 4 * u + e) * 2 + 1];
const float a = x[2 * e], bb = x[2 * e + 1];
x[2 * e] = a * cn - bb * sn;
x[2 * e + 1] = a * sn + bb * cn;
}
}
}
const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
uint2 w2;
w2.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
w2.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
if (isq) {
*reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w2;
if (PQ) *reinterpret_cast<uint2*>(Q8 + 2 * 64 * 64 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8)
= make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w2.x), resid4_e4m3(x[4], x[5], x[6], x[7], w2.y));
} else {
*reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w2;
if (p1 == s + L) {
const long long crow = scl[j];
*reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w2;
}
}
}
}
named_bar(1, NTQ);
for (int k = tid; k < 4 * 32; k += NTQ)
reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
fence_async_smem();
__syncthreads();
const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
const int safe_hi = min(p1, s + 1);
if (is_gather) {
if (has_new) {
#pragma unroll 1
for (int tl = 0; tl < min(ntiles, QPD); tl++) {
#pragma unroll
for (int k = 0; k < 4; k++) {
const int tk = gbase + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
if (pos >= s && pos < s + L && pos < p1) {
*reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
*reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + 2 * KT_BYTES + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
}
}
}
}
{
bool need_sync = false;
for (int tl = 0; tl < min(ntiles, QPD); tl++) need_sync |= !fast_tile(tl);
if (need_sync) {
cp_wait<0>();
for (int tl = 0; tl < min(ntiles, QPD); tl++)
if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % QS));
}
}
{
const int nfast = (p.page_shift == 0 && p.window == 0) ? max(0, min(min(s, maxpos), p1) - p0) / TILE : 0;
uint32_t so4[4];
#pragma unroll
for (int k = 0; k < 4; k++) so4[k] = so(k);
const int ik = lane & 7, idx_tk = gbase + 16 * ik;
const uint32_t idx_u = smem_u32(idxr) + (uint32_t)((4 * gbase + ik) * 4);
int sl = QPD % QS, ph = (QPD / QS) & 1;
int si = QPD % (2 * QS), pi = (QPD / (2 * QS)) & 1;
int tn = QIDX, sn = QIDX % (2 * QS);
#pragma unroll 1
for (int tl = QPD; tl < ntiles; tl++) {
if (tl >= QS) mbar_wait_cta(empty0 + 8 * sl, ph ^ 1);
mbar_wait_cta(idxb0 + 8 * si, pi);
if (tl < nfast) {
const uint32_t kst = ring_u + sl * QSLOT, vst = kst + 2 * KT_BYTES;
const int4 ra = *reinterpret_cast<const int4*>(idxr + si * TILE + 4 * gbase);
const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
#pragma unroll
for (int k = 0; k < 4; k++) {
const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
cp_async16f(kst + so4[k], kb_t + off);
cp_async16f(vst + so4[k], vb_t + off);
}
cp_commit();
cp_async_arrive(full0 + 8 * sl);
} else {
const bool fast = fast_tile(tl);
issue_gather(tl, true);
cp_commit();
if (fast) cp_async_arrive(full0 + 8 * sl);
else { cp_wait<0>(); mbar_arrive(full0 + 8 * sl); }
}
if (tn < ntiles) {
if (ik < 4) {
const int pos = p0 + ptile(tn) * TILE + idx_tk;
const bool ok = pos < maxpos;
cp_async4(idx_u + sn * (TILE * 4), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
}
cp_commit();
cp_async_arrive(idxb0 + 8 * sn);
}
if (++sl == QS) { sl = 0; ph ^= 1; }
if (++si == 2 * QS) { si = 0; pi ^= 1; }
++tn;
if (++sn == 2 * QS) sn = 0;
}
}
cp_wait<0>();
named_bar(14, NTQ);
asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n" ::: "memory");
} else {
if (CREG == 112) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
else asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
named_arrive(14, NTQ);
const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
const int h = w >> 1, par = w & 1, cwp = warp_id & 3;
const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KT_BYTES));
const uint32_t vtw = smem_u32(vtp) + w * VT_BYTES;
const uint64_t dvt = desc_sw64(vtw);
uint32_t ldo0, sto0;
{
const int u = 2 * cwp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
ldo0 = sr * 128 + (((4 * h + sc) ^ (sr & 7)) << 4);
sto0 = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
asm volatile("" : "+r"(ldo0), "+r"(sto0));
}
float o[36];
#pragma unroll
for (int i = 0; i < 36; i++) o[i] = 0.f;
float R[2] = {-320.f, -320.f};
const float cs8 = 8.f * cs;
const uint32_t a8 = f16x2(cs8, cs8);
uint32_t sh[16];
uint32_t pr[2][4];
const uint64_t dk0 = desc_sw128(ring_u + 64 * h);
uint32_t qf[2][4];
{
const uint8_t* qh = Q8 + h * KT_BYTES;
const int r0 = 16 * cwp + g, r1 = r0 + 8;
#pragma unroll
for (int ks = 0; ks < 2; ks++) {
const int c0 = 2 * ks, c1 = 2 * ks + 1;
qf[ks][0] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c0 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
qf[ks][1] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c0 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
qf[ks][2] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c1 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
qf[ks][3] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c1 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
}
}
auto issue_qk = [&](int sl) {
const uint64_t dk = dk0 + (uint64_t)(sl * (QSLOT >> 4));
fence_u16(sh);
fence_u4(qf[0]); fence_u4(qf[1]);
wg_fence();
if (QRS) {
wgmma_rs_n64h(sh, qf[0], dk, 0);
wgmma_rs_n64h(sh, qf[1], dk + 2, 1);
if (PQ) {
wgmma_ss_n64h(sh, dq + 512, dk, 1);
wgmma_ss_n64h(sh, dq + 514, dk + 2, 1);
}
} else {
wgmma_ss_n64h(sh, dq, dk, 0);
wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
if (PQ) {
wgmma_ss_n64h(sh, dq + 512, dk, 1);
wgmma_ss_n64h(sh, dq + 514, dk + 2, 1);
}
}
};
if (par < ntiles) mbar_wait_cta(full0 + 8 * par, 0);
fence_async_smem();
issue_qk(par);
wg_commit();
wg_wait0();
const int lim = safe_hi - p0;
const int it_mask = lim < 0 ? 0 : lim / TILE;
int sl = par;
#pragma unroll 1
for (int it = par; it < ntiles; it += 2) {
const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;
uint32_t tv[2][4];
{
const uint32_t sV = ring_u + sl * QSLOT + 2 * KT_BYTES;
#pragma unroll
for (int ui = 0; ui < 2; ui++)
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 2048 * ui));
}
fence_u16(sh);
const int pos0 = p0 + ptile(it) * TILE;
if (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : it >= it_mask) {
#pragma unroll
for (int i = 0; i < 8; i++)
#pragma unroll
for (int r = 0; r < 2; r++) {
const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (p.window == 0 || kp + 1 > s + j - p.window);
const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
}
}
float alpha[2];
softmax_h(sh, R, cs8, a8, pr, alpha);
if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
for (int i = 0; i < 9; i++) {
o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
}
}
#pragma unroll
for (int ui = 0; ui < 2; ui++) {
const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
:: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
}
if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);
fence_async_smem();
named_bar(8 + w, 128);
if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);
fence_u4(pr[0]); fence_u4(pr[1]);
fence_f(o);
wg_fence();
wgmma_n72(o, pr[0], dvt);
wgmma_n72(o, pr[1], dvt + 2);
issue_qk(sl2);
wg_commit();
wg_wait0();
fence_f(o);
fence_u16(sh);
fence_u4(pr[0]); fence_u4(pr[1]);
sl = sl2;
}
cluster_wait();
const uint32_t rx_base = smem_u32(RX);
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float lt = o[32 + 2 * hf];
const float inv = lt > 0.f ? 1.f / lt : 0.f;
const int row = (2 * cwp + hf) * 16 + h * 8 + g;
const int d = row % C, ri = row / C;
const int slot = (rank * 2 + par) * nmine_max + ri;
const uint32_t dst = map_rank(rx_base + slot * 128, d);
const uint32_t dml = map_rank(rx_base + (2 * C * nmine_max * 32 + slot * 2) * 4, d);
const uint32_t bar = map_rank(rxbar, d);
uint32_t x[4][2];
#pragma unroll
for (int mm = 0; mm < 4; mm++) {
const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
x[mm][0] = *reinterpret_cast<const uint32_t*>(&a01);
x[mm][1] = *reinterpret_cast<const uint32_t*>(&a23);
}
const bool odd = t & 1;
#pragma unroll
for (int kk = 0; kk < 2; kk++) {
const uint32_t g0 = odd ? x[2 * kk][0] : x[2 * kk + 1][0], g1 = odd ? x[2 * kk][1] : x[2 * kk + 1][1];
const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
const uint32_t k0 = odd ? x[2 * kk + 1][0] : x[2 * kk][0], k1 = odd ? x[2 * kk + 1][1] : x[2 * kk][1];
const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
st_async_v4u(dst + (16 * (2 * kk + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
}
if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);
}
asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n" ::: "memory");
}
if (is_gather) cluster_wait();
mbar_wait(rxbar, 0);
const int d4 = tid & 15;
#pragma unroll 1
for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {
const int ri = r0 + (tid >> 4);
const bool act = ri < nmine;
const int row = rank + C * (act ? ri : 0);
const Part4 a = merge_rows_h2(RX + (act ? ri : 0) * 32, RX + 2 * C * nmine_max * 32 + (act ? ri : 0) * 2, nmine_max, 2 * C, d4);
const int j = row >> 4, qh = grp * 16 + (row & 15);
if (p.K == 1) {
const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
} else if (act) {
float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
const float sc = (a.m == -INFINITY) ? 0.f : ex2(a.m);
red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
}
}
if (p.K == 1) return;
__syncthreads();
if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
__syncthreads();
if (s_flag[0] == 0) return;
#pragma unroll 1
for (int r0 = 0; r0 < nmine; r0 += NTQ / 8) {
const int ri = r0 + (tid >> 3), d8 = tid & 7;
const bool act = ri < nmine;
const int row = rank + C * (act ? ri : 0);
float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
float o[8], lt = 0.f;
if (act) {
const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
lt = __ldcg(ga + 64);
o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
if (d8 == 0) ga[64] = 0.f;
} else {
#pragma unroll
for (int e = 0; e < 8; e++) o[e] = 0.f;
}
const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
finalize_row8(p, lt, o, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d8, act);
}
}
constexpr int H_PD = 4;
constexpr int H_NVT = 4;
constexpr int H_NVL = H_PD + 1;
constexpr int H_ST = H_PD + H_NVT;
constexpr int H_KT = 64 * 64;
constexpr int H_VT = 72 * 64;
constexpr int H_NT = 384;
DEVI uint32_t h2u(float a, float b) {
const __half2 h = __floats2half2_rn(a, b);
return *reinterpret_cast<const uint32_t*>(&h);
}
constexpr int NTG = 4 * 128;
template <int PD>
__global__ void __launch_bounds__(NTG, 1) attn8g_kernel(Params p, int chunk) {
if (!(p.ltrig & 4)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int H_EXV = 3;
constexpr int H_PD = PD, H_NVL = PD + 1 + H_EXV, H_ST = PD + H_NVT;
constexpr int OCC = 1;
constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* kring = smem;
uint8_t* vland = kring + H_ST * H_KT;
uint8_t* vt = vland + H_NVL * H_KT;
int* idxr = reinterpret_cast<int*>(vt + H_NVT * H_VT);
uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * H_ST * TILE);
float* sct = reinterpret_cast<float*>(Q8 + QPL * 64 * 64);
uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);
uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 128);
int* s_flag = reinterpret_cast<int*>(bars + 2 * H_ST + H_NVT + 1);
int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * H_ST + H_NVT + 2);
float* sinv = reinterpret_cast<float*>(scl + 8);
uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);
const int C = cluster_size();
const int nmine_max = (ROWS + C - 1) / C;
uint8_t* kvstg = gs + nmine_max * 128;
uint8_t* qstg = vt;
float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);
const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int rank = cluster_rank();
const int cid = blockIdx.y;
const int kc = cid % p.K, rest = cid / p.K, hkv = rest % p.Hkv, b = rest / p.Hkv;
const int row_bytes = p.Hkv * 64;
const int nparts = p.K * C, q = kc * C + rank;
const int nmine = (ROWS - rank + C - 1) / C;
const size_t tok0 = (size_t)b * L;
const uint32_t kfull0 = smem_u32(bars), vtfull0 = smem_u32(bars + H_ST), empty0 = smem_u32(bars + H_ST + H_NVT);
const uint32_t rxbar = smem_u32(bars + 2 * H_ST + H_NVT);
__shared__ __align__(8) uint64_t vlfree_bar[H_NVL];
const uint32_t vlfree0 = smem_u32(vlfree_bar);
const int s = __ldg(p.seq_lens + b);
const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
if (p.K > 1 && tid == 32 && q == 0) {
l2_warm(p.gpart + (size_t)(b * p.Hkv + hkv) * ROWS * PSTR, ROWS * PSTR * 4);
l2_warm(p.counter + (b * p.Hkv + hkv) * C, (uint32_t)(C * 4));
}
if (tid == 0) {
for (int i = 0; i < H_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
for (int i = 0; i < H_NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
for (int i = 0; i < H_NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
mbar_init(rxbar, 1);
mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
}
cluster_arrive();
if (wg > 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig & 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int u = tid - 128;
for (int k = u; k < NQ * 8; k += NTG - 128)
qkv_stage(smem_u32(qstg + k * 16), p, (size_t)((tok0 + (k >> 6)) * p.qkv_stride + hkv * 512 + (k & 63) * 8));
if (u < NKV * 8) {
const int rr = u >> 3, c = u & 7, j = rr >> 1, kind = rr & 1;
qkv_stage(smem_u32(kvstg + u * 16), p, (size_t)((tok0 + j) * p.qkv_stride + p.Hq * 64 + kind * p.Hkv * 64 + hkv * 64 + c * 8));
} else if (u < NKV * 8 + L) {
cp_async8(smem_u32(scl + (u - NKV * 8)), p.cache_loc + tok0 + (u - NKV * 8));
} else if (u >= 160 && u < 168) {
if (p.rope) cp_async16f(smem_u32(sinv + 4 * (u - 160)), p.inv_freq + 4 * (u - 160));
}
for (int k = u; k < nmine * 8; k += NTG - 128) {
const int ri = k >> 3, c = k & 7, row = rank + C * ri;
const int j = row >> 3, i = row & 7;
qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + i) * 64 + c * 8));
}
cp_commit();
}
const int* ptab = p.page_table + (size_t)b * p.max_pages;
if (p.pt_prefetch) {
const int nl = (p.max_pages * 4 + 127) / 128;
for (int k = q * NTG + tid; k < nl; k += nparts * NTG)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
}
const int page_mask = (1 << p.page_shift) - 1;
int p0, p1 = 0, ntiles;
if (p.window == 0) {
p0 = q * chunk;
ntiles = (chunk + TILE - 1) / TILE;
} else {
const int lo = max(0, s - p.window + 1);
const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
p0 = min(lo + q * per, s);
p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
}
const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
const int maxpos = p.max_pages << p.page_shift;
const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
const int fc = wtid & 3, ftk = wtid >> 2;
uint32_t so[2];
#pragma unroll
for (int k = 0; k < 2; k++) { const int tk = ftk + 32 * k; so[k] = tk * 64 + ((fc ^ ((tk >> 1) & 3)) << 4); }
const uint8_t* kb_t = p.k_cache + hkv * 64 + fc * 16;
const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
auto issue_idx = [&](int tl) {
if (tl < ntiles && wtid < TILE) {
const int tk = wtid, pos = p0 + ptile(tl) * TILE + tk;
const bool ok = pos < maxpos;
cp_async4(smem_u32(idxr + (tl % (2 * H_ST)) * TILE + 2 * (tk & 31) + (tk >> 5)), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
}
};
auto issue_gather = [&](int tl, bool with_new) {
if (tl < ntiles) {
const uint32_t kst = kring_u + (tl % H_ST) * H_KT, vst = vland_u + (tl % H_NVL) * H_KT;
const int ptl = ptile(tl), base = p0 + ptl * TILE;
const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * H_ST)) * TILE + 2 * ftk);
const uint32_t r[2] = {(uint32_t)r2.x, (uint32_t)r2.y};
if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
#pragma unroll
for (int k = 0; k < 2; k++) {
const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
cp_async16f(kst + so[k], kb_t + off);
cp_async16f(vst + so[k], vb_t + off);
}
} else {
#pragma unroll
for (int k = 0; k < 2; k++) {
const int tk = ftk + 32 * k, pos = base + tk;
const uint32_t kd = kst + so[k], vd = vst + so[k];
if (pos < p1 && pos < s && pos < maxpos) {
const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
cp_async16f(kd, kb_t + off);
cp_async16f(vd, vb_t + off);
} else if (pos >= s && pos < s + L && pos < p1) {
if (!with_new) continue;
const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
} else {
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
}
}
}
}
};
const float cs = p.qk_scale * ks * 1.4426950408889634f;
if (p.window == 0) {
p1 = min(p0 + chunk, s + L);
ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
}
const bool has_new = p1 > s;
if (wg == 0) {
for (int tl = 0; tl < 2 * H_PD; tl++) issue_idx(tl);
cp_commit();
cp_wait<0>();
__syncwarp();
asm volatile("bar.sync 4, 128;\n" ::: "memory");
for (int tl = 0; tl < H_PD; tl++) { issue_gather(tl, false); cp_commit(); }
} else {
cp_wait<0>();
named_bar(2, NTG - 128);
for (int k = tid - 128; k < nmine * 32; k += NTG - 128) {
const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
}
if (p.rope) {
for (int k = tid - 128; k < L * 32; k += NTG - 128) {
const int j = k >> 5, i = k & 31;
float sn, cn;
sincosf((float)(s + j) * sinv[i], &sn, &cn);
sct[2 * k] = cn;
sct[2 * k + 1] = sn;
}
named_bar(2, NTG - 128);
}
{
const int r = (tid - 128) >> 2, u = tid & 3;
#pragma unroll 1
for (int rr0 = r; rr0 < NQ + (has_new ? NKV : 0); rr0 += (NTG - 128) / 4) {
const bool isq = rr0 < NQ;
int j, kind = 0;
if (isq) { j = rr0 >> 3; } else { j = (rr0 - NQ) >> 1; kind = 1 + ((rr0 - NQ) & 1); }
const uint8_t* srow = isq ? qstg + rr0 * 128 : kvstg + (rr0 - NQ) * 128;
float x[16];
#pragma unroll
for (int hv2 = 0; hv2 < 2; hv2++) {
const uint4 uv = *reinterpret_cast<const uint4*>(srow + u * 32 + hv2 * 16);
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * hv2 + 2 * e] = f.x; x[8 * hv2 + 2 * e + 1] = f.y; }
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 16; e++) ss = fmaf(x[e], x[e], ss);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
if (kind != 2) {
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 16; e++) x[e] *= rn;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 8; e++) {
const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
const float a = x[2 * e], bb = x[2 * e + 1];
x[2 * e] = a * cn - bb * sn;
x[2 * e + 1] = a * sn + bb * cn;
}
}
}
const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
uint4 w;
w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
if (isq) {
*reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
if (PQ) *reinterpret_cast<uint4*>(Q8 + 64 * 64 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4))
= make_uint4(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y),
resid4_e4m3(x[8], x[9], x[10], x[11], w.z), resid4_e4m3(x[12], x[13], x[14], x[15], w.w));
} else {
*reinterpret_cast<uint4*>(newkv + j * 128 + (kind - 1) * 64 + u * 16) = w;
if (p1 == s + L) {
const long long crow = scl[j];
*reinterpret_cast<uint4*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + hkv * 64 + u * 16) = w;
}
}
}
}
}
named_bar(1, NTG);
for (int k = tid; k < H_NVT * 32; k += NTG)
reinterpret_cast<uint4*>(vt + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
fence_async_smem();
__syncthreads();
const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
const int safe_hi = min(p1, s + 1);
if (wg == 0) {
if (has_new) {
#pragma unroll 1
for (int tl = 0; tl < min(ntiles, H_PD); tl++) {
#pragma unroll
for (int k = 0; k < 2; k++) {
const int tk = ftk + 32 * k, pos = p0 + ptile(tl) * TILE + tk;
if (pos >= s && pos < s + L && pos < p1) {
*reinterpret_cast<uint4*>(kring + (tl % H_ST) * H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
*reinterpret_cast<uint4*>(vland + (tl % H_NVL) * H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
}
}
}
}
#pragma unroll 1
for (int it = 0; it < ntiles; it++) {
cp_wait<H_PD - 1>();
fence_async_smem();
named_bar(1, 128);
if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % H_ST));
if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);
if (it >= 1 + H_EXV && it + H_PD < ntiles) mbar_wait_cta(vlfree0 + 8 * ((it - 1 - H_EXV) % H_NVL), ((it - 1 - H_EXV) / H_NVL) & 1);
issue_gather(it + H_PD, true);
issue_idx(it + 2 * H_PD);
cp_commit();
}
cp_wait<0>();
} else if (wg == 1) {
uint32_t ldo[2], sto[2];
#pragma unroll
for (int ui = 0; ui < 2; ui++) {
const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
}
#pragma unroll 1
for (int it = 0; it < ntiles; it++) {
mbar_wait_cta(kfull0 + 8 * (it % H_ST), (it / H_ST) & 1);
if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);
const uint32_t sV = vland_u + (it % H_NVL) * H_KT, sVt = vt_u + (it % H_NVT) * H_VT;
#pragma unroll
for (int ui = 0; ui < 2; ui++) {
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + ldo[ui]));
const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
:: "r"(sVt + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
}
fence_async_smem();
__syncwarp();
if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % H_NVT)); mbar_arrive(vlfree0 + 8 * (it % H_NVL)); }
}
} else {
const int cw = __shfl_sync(0xffffffffu, wg - 2, 0);
const uint64_t dq = desc_sw64(smem_u32(Q8));
float o[36];
#pragma unroll
for (int i = 0; i < 36; i++) o[i] = 0.f;
float R[2] = {-320.f, -320.f};
const float cs8 = 8.f * cs;
const uint32_t a8 = f16x2(cs8, cs8);
uint32_t sh[16];
uint32_t pa[2][4];
auto issue_qk = [&](int it) {
if (it < ntiles) mbar_wait_cta(kfull0 + 8 * (it % H_ST), (it / H_ST) & 1);
const uint64_t dk = desc_sw64(kring_u + (it % H_ST) * H_KT);
fence_u16(sh);
wg_fence();
wgmma_ss_n64h(sh, dq, dk, 0);
wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
if (PQ) {
wgmma_ss_n64h(sh, dq + 256, dk, 1);
wgmma_ss_n64h(sh, dq + 258, dk + 2, 1);
}
};
auto issue_pv = [&](int it) {
mbar_wait_cta(vtfull0 + 8 * (it % H_NVT), (it / H_NVT) & 1);
fence_u4(pa[0]); fence_u4(pa[1]);
fence_f(o);
wg_fence();
const uint64_t dv = desc_sw64(vt_u + (it % H_NVT) * H_VT);
wgmma_n72(o, pa[0], dv);
wgmma_n72(o, pa[1], dv + 2);
};
issue_qk(cw);
wg_commit();
wg_wait0();
#pragma unroll 1
for (int it = cw; it < ntiles; it += 2) {
fence_u16(sh);
const int pos0 = p0 + ptile(it) * TILE;
if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
#pragma unroll
for (int i = 0; i < 8; i++)
#pragma unroll
for (int r = 0; r < 2; r++) {
const int kp = pos0 + 8 * i + 2 * t, j = 2 * warp + r;
const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (p.window == 0 || kp + 1 > s + j - p.window);
const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
}
}
float alpha[2];
softmax_h(sh, R, cs8, a8, pa, alpha);
if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
for (int i = 0; i < 9; i++) {
o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
}
}
issue_pv(it);
issue_qk(it + 2);
wg_commit();
wg_wait0();
fence_f(o);
fence_u16(sh);
fence_u4(pa[0]); fence_u4(pa[1]);
if (wtid == 0) mbar_arrive(empty0 + 8 * (it % H_ST));
}
float m[2] = {R[0] * 0.125f, R[1] * 0.125f};
float* stg = reinterpret_cast<float*>(vland);
if (cw == 1) {
if (ntiles > 0) mbar_wait_cta(vtfull0 + 8 * ((ntiles - 1) % H_NVT), ((ntiles - 1) / H_NVT) & 1);
#pragma unroll
for (int i = 0; i < 36; i++) stg[i * 128 + wtid] = o[i];
stg[36 * 128 + wtid] = m[0];
stg[37 * 128 + wtid] = m[1];
asm volatile("bar.arrive 3, 256;\n" ::: "memory");
} else {
asm volatile("bar.sync 3, 256;\n" ::: "memory");
float w0[2], w1[2];
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float m1 = stg[(36 + hf) * 128 + wtid];
const float mm = fmaxf(m[hf], m1);
w0[hf] = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf] - mm);
w1[hf] = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
m[hf] = mm;
}
#pragma unroll
for (int i = 0; i < 36; i++) o[i] = o[i] * w0[(i >> 1) & 1] + stg[i * 128 + wtid] * w1[(i >> 1) & 1];
cluster_wait();
const uint32_t rx_base = smem_u32(RX);
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float lt = o[32 + 2 * hf];
const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
uint32_t x[4][2];
#pragma unroll
for (int mm = 0; mm < 4; mm++) {
x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
}
const bool odd = t & 1;
const int row = (2 * warp + hf) * 8 + g;
const int d = row % C, ri = row / C;
const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
const uint32_t bar = map_rank(rxbar, d);
#pragma unroll
for (int k = 0; k < 2; k++) {
const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
st_async_v4u(dst + (16 * (2 * k + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
}
if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
}
}
}
if (wg == 0 || wg == 1 || wg == 3) cluster_wait();
mbar_wait(rxbar, 0);
if (C > 4) {
const int d8 = lane & 7, gsub = lane >> 3;
#pragma unroll 1
for (int ri = tid >> 5; ri < nmine; ri += NTG / 32) {
const int row = rank + C * ri;
const float* rows = RX + ri * PSTR_H1;
const size_t rstr = (size_t)nmine_max * PSTR_H1;
float2 ml[4];
uint4 hv[4];
#pragma unroll
for (int u = 0; u < 4; u++) {
const int k = gsub + 4 * u;
if (k < C) {
ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
} else {
ml[u] = make_float2(-INFINITY, 0.f);
hv[u] = make_uint4(0, 0, 0, 0);
}
}
float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
float lsum = 0.f, acc[8];
#pragma unroll
for (int e = 0; e < 8; e++) acc[e] = 0.f;
#pragma unroll
for (int u = 0; u < 4; u++) {
const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
lsum += w;
const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
}
}
#pragma unroll
for (int sh = 8; sh <= 16; sh <<= 1) {
const float M2 = __shfl_xor_sync(0xffffffffu, M, sh), l2 = __shfl_xor_sync(0xffffffffu, lsum, sh);
const float mm = fmaxf(M, M2);
const float wa = (M == -INFINITY) ? 0.f : ex2(M - mm), wb = (M2 == -INFINITY) ? 0.f : ex2(M2 - mm);
lsum = lsum * wa + l2 * wb;
#pragma unroll
for (int e = 0; e < 8; e++) acc[e] = acc[e] * wa + __shfl_xor_sync(0xffffffffu, acc[e], sh) * wb;
M = mm;
}
const int j = row >> 3, qh = hkv * 8 + (row & 7);
if (p.K == 1) {
const float inv = vs * rcp_approx(lsum);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (gsub == 0) {
const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
uint32_t ov[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
const float s0 = gf.x, s1 = gf.y;
__nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
ov[e] = *reinterpret_cast<uint32_t*>(&ob);
}
*reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
} else if (gsub == 0) {
float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;
const float sc = (M == -INFINITY) ? 0.f : ex2(M);
red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
}
}
} else {
{
constexpr int G = 1, LPR = 8, RPR = NTG / LPR;
const int lr = tid & 7, d8 = lr, gsub = 0;
#pragma unroll 1
for (int ri0 = 0; ri0 < nmine; ri0 += RPR) {
const int ri = ri0 + (tid >> 3);
const bool act = ri < nmine;
const int row = rank + C * (act ? ri : 0);
const float* rows = RX + (act ? ri : 0) * PSTR_H1;
const size_t rstr = (size_t)nmine_max * PSTR_H1;
float2 ml[4];
uint4 hv[4];
#pragma unroll
for (int u = 0; u < 4; u++) {
const int k = gsub + G * u;
if (k < C) {
ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
} else {
ml[u] = make_float2(-INFINITY, 0.f);
hv[u] = make_uint4(0, 0, 0, 0);
}
}
float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
float lsum = 0.f, acc[8];
#pragma unroll
for (int e = 0; e < 8; e++) acc[e] = 0.f;
#pragma unroll
for (int u = 0; u < 4; u++) {
const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
lsum += w;
const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
}
}
const int j = row >> 3, qh = hkv * 8 + (row & 7);
if (p.K == 1) {
const float inv = vs * rcp_approx(lsum);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (act && gsub == 0) {
const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
uint32_t ov[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
const float s0 = gf.x, s1 = gf.y;
__nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
ov[e] = *reinterpret_cast<uint32_t*>(&ob);
}
*reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
} else if (act && gsub == 0) {
float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;
const float sc = (M == -INFINITY) ? 0.f : ex2(M);
red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
}
}
}
}
if (p.K == 1) return;
__syncthreads();
if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.Hkv + hkv) * C + rank, p.K);
__syncthreads();
if (s_flag[0] == 0) return;
{
#pragma unroll 1
for (int r0 = 0; r0 < nmine; r0 += NTG / 8) {
const int ri = r0 + (tid >> 3), d8 = tid & 7;
const bool act = ri < nmine;
const int row = rank + C * (act ? ri : 0);
float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;
float o[8], lt = 0.f;
if (act) {
const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
lt = __ldcg(ga + 64);
o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
if (d8 == 0) ga[64] = 0.f;
} else {
#pragma unroll
for (int e = 0; e < 8; e++) o[e] = 0.f;
}
const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
}
}
}
constexpr int G3S = 12;
constexpr int G3PD = 4;
constexpr int G3FL = 4;
constexpr int G3FL_F = 18;
constexpr int G3S_FULL = 20;
constexpr int G3IDX = 12;
constexpr int G3SLOT = 2 * H_KT;
template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0>
__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int window = FULL ? 0 : p.window;
constexpr int GS3 = FULL ? G3S_FULL : G3S;
constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* ring = smem;
uint8_t* vtp = ring + GS3 * G3SLOT;
int* idxr = reinterpret_cast<int*>(vtp + 3 * H_VT);
uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * GS3 * TILE);
float* sct = reinterpret_cast<float*>(Q8 + QPL * 64 * 64);
uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);
uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 128);
int* s_flag = reinterpret_cast<int*>(bars + 2 * GS3 + 1);
int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * GS3 + 2);
float* sinv = reinterpret_cast<float*>(scl + 8);
uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);
const int C = CC ? CC : cluster_size();
const int nmine_max = (ROWS + C - 1) / C;
uint8_t* kvstg = gs + nmine_max * 128;
uint8_t* qstg = vtp;
float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);
__shared__ __align__(8) uint64_t idx_bar[2 * GS3];
const uint32_t idxb0 = smem_u32(idx_bar);
const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const bool is_gather = warp_id >= 12;
const int wtid = tid & 127;
const int rank = cluster_rank();
const int cid = blockIdx.y;
const int Kp = V1S ? 1 : (V1F ? 15 : p.K), Hkvp = (V1S || V1F) ? 2 : p.Hkv, psh = (V1S || V1F) ? 0 : p.page_shift,
rope = V1S ? 1 : (V1F ? 0 : p.rope);
const int kc = V1S ? 0 : (V1F ? cid % 15 : cid % Kp), rest = V1S ? cid : (V1F ? cid / 15 : cid / Kp);
const int hkv = (V1S || V1F) ? (rest & 1) : rest % Hkvp, b = (V1S || V1F) ? (rest >> 1) : rest / Hkvp;
const int row_bytes = Hkvp * 64;
const int nparts = Kp * C, q = kc * C + rank;
const int nmine = (ROWS - rank + C - 1) / C;
const size_t tok0 = (size_t)b * L;
const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + GS3), rxbar = smem_u32(bars + 2 * GS3);
if (tid == 384) {
for (int i = 0; i < GS3; i++) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(1) : "memory");
}
for (int i = 0; i < 2 * GS3; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
mbar_init(rxbar, 1);
mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
}
const int s = __ldg(p.seq_lens + b);
const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
if (Kp > 1 && tid == 32 && q == 0) {
l2_warm(p.gpart + (size_t)(b * Hkvp + hkv) * ROWS * PSTR, ROWS * PSTR * 4);
l2_warm(p.counter + (b * Hkvp + hkv) * C, (uint32_t)(C * 4));
}
cluster_arrive();
if (tid < 384) {
asm volatile("griddepcontrol.wait;" ::: "memory");
const int u = tid;
for (int k = u; k < NQ * 8; k += 384)
qkv_stage(smem_u32(qstg + k * 16), p, (size_t)((tok0 + (k >> 6)) * p.qkv_stride + hkv * 512 + (k & 63) * 8));
if (u < NKV * 8) {
const int rr = u >> 3, c = u & 7, j = rr >> 1, kind = rr & 1;
qkv_stage(smem_u32(kvstg + u * 16), p, (size_t)((tok0 + j) * p.qkv_stride + p.Hq * 64 + kind * Hkvp * 64 + hkv * 64 + c * 8));
} else if (u < NKV * 8 + L) {
cp_async8(smem_u32(scl + (u - NKV * 8)), p.cache_loc + tok0 + (u - NKV * 8));
} else if (u >= 160 && u < 168) {
if (rope) cp_async16f(smem_u32(sinv + 4 * (u - 160)), p.inv_freq + 4 * (u - 160));
}
for (int k = u; k < nmine * 8; k += 384) {
const int ri = k >> 3, c = k & 7, row = rank + C * ri;
const int j = row >> 3, i = row & 7;
qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + i) * 64 + c * 8));
}
cp_commit();
}
const int* ptab = p.page_table + (size_t)b * p.max_pages;
if (p.pt_prefetch) {
const int nl = (p.max_pages * 4 + 127) / 128;
for (int k = q * 512 + tid; k < nl; k += nparts * 512)
asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
}
const int page_mask = (1 << psh) - 1;
int p0, p1 = 0, ntiles;
if (window == 0) {
p0 = q * chunk;
ntiles = (chunk + TILE - 1) / TILE;
} else {
const int lo = max(0, s - window + 1);
const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
p0 = min(lo + q * per, s);
p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
}
const bool reord = window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
const int maxpos = p.max_pages << psh;
const uint32_t ring_u = smem_u32(ring);
const int fc = wtid & 3, ftk = wtid >> 2;
uint32_t so[2];
#pragma unroll
for (int k = 0; k < 2; k++) { const int tk = ftk + 32 * k; so[k] = tk * 64 + ((fc ^ ((tk >> 1) & 3)) << 4); }
const uint8_t* kb_t = p.k_cache + hkv * 64 + fc * 16;
const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
auto issue_idx = [&](int tl) {
if (tl < ntiles && wtid < TILE) {
const int tk = wtid, pos = p0 + ptile(tl) * TILE + tk;
const bool ok = pos < maxpos;
cp_async4(smem_u32(idxr + (tl % (2 * GS3)) * TILE + 2 * (tk & 31) + (tk >> 5)), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
}
};
auto fast_tile = [&](int tl) {
const int ptl = ptile(tl), base = p0 + ptl * TILE;
return psh == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
};
auto issue_gather = [&](int tl, bool with_new) {
if (tl < ntiles) {
const uint32_t kst = ring_u + (tl % GS3) * G3SLOT, vst = kst + H_KT;
const int ptl = ptile(tl), base = p0 + ptl * TILE;
const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * GS3)) * TILE + 2 * ftk);
const uint32_t r[2] = {(uint32_t)r2.x, (uint32_t)r2.y};
if (psh == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
#pragma unroll
for (int k = 0; k < 2; k++) {
const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
cp_async16fp(kst + so[k], kb_t + off);
cp_async16fp(vst + so[k], vb_t + off);
}
} else {
#pragma unroll
for (int k = 0; k < 2; k++) {
const int tk = ftk + 32 * k, pos = base + tk;
const uint32_t kd = kst + so[k], vd = vst + so[k];
if (pos < p1 && pos < s && pos < maxpos) {
const uint64_t off = (uint64_t)((r[k] << psh) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
cp_async16fp(kd, kb_t + off);
cp_async16fp(vd, vb_t + off);
} else if (pos >= s && pos < s + L && pos < p1) {
if (!with_new) continue;
const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
} else {
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
}
}
}
}
};
float cs = 0.f;
bool has_new = false;
auto clip = [&]() {
if (window == 0) {
p1 = min(p0 + chunk, s + L);
ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
}
has_new = p1 > s;
};
if constexpr (!FULL) {
cs = p.qk_scale * ks * 1.4426950408889634f;
clip();
}
if (is_gather) {
asm volatile("bar.sync 4, 128;\n" ::: "memory");
for (int tl = 0; tl < G3PD; tl++) issue_idx(tl);
cp_commit();
for (int tl = G3PD; tl < G3IDX; tl++) issue_idx(tl);
cp_commit();
if constexpr (FULL) clip();
cp_wait<1>();
asm volatile("bar.sync 4, 128;\n" ::: "memory");
for (int tl = 0; tl < G3PD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));
for (int tl = 0; tl < G3PD; tl++) {
issue_gather(tl, false);
cp_commit();
if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GS3));
}
cp_wait<G3PD>();
asm volatile("bar.sync 4, 128;\n" ::: "memory");
for (int tl = G3PD; tl < G3IDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));
} else {
if constexpr (FULL) {
cs = p.qk_scale * ks * 1.4426950408889634f;
clip();
}
cp_wait<0>();
named_bar(5, 384);
for (int k = tid; k < nmine * 32; k += 384) {
const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
}
if (rope) {
for (int k = tid; k < L * 32; k += 384) {
const int j = k >> 5, i = k & 31;
float sn, cn;
sincosf((float)(s + j) * sinv[i], &sn, &cn);
sct[2 * k] = cn;
sct[2 * k + 1] = sn;
}
named_bar(5, 384);
}
{
const int rr0 = tid >> 2, u = tid & 3;
if (rr0 < NQ + (has_new ? NKV : 0)) {
const bool isq = rr0 < NQ;
int j, kind = 0;
if (isq) { j = rr0 >> 3; } else { j = (rr0 - NQ) >> 1; kind = 1 + ((rr0 - NQ) & 1); }
const uint8_t* srow = isq ? qstg + rr0 * 128 : kvstg + (rr0 - NQ) * 128;
float x[16];
#pragma unroll
for (int hv2 = 0; hv2 < 2; hv2++) {
const uint4 uv = *reinterpret_cast<const uint4*>(srow + u * 32 + hv2 * 16);
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * hv2 + 2 * e] = f.x; x[8 * hv2 + 2 * e + 1] = f.y; }
}
float ssq = 0.f;
#pragma unroll
for (int e = 0; e < 16; e++) ssq = fmaf(x[e], x[e], ssq);
ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
if (kind != 2) {
const float rn = rsqrtf(ssq * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 16; e++) x[e] *= rn;
if (rope) {
#pragma unroll
for (int e = 0; e < 8; e++) {
const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
const float a = x[2 * e], bb = x[2 * e + 1];
x[2 * e] = a * cn - bb * sn;
x[2 * e + 1] = a * sn + bb * cn;
}
}
}
const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
uint4 w;
w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
if (isq) {
*reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
if (PQ) *reinterpret_cast<uint4*>(Q8 + 64 * 64 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4))
= make_uint4(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y),
resid4_e4m3(x[8], x[9], x[10], x[11], w.z), resid4_e4m3(x[12], x[13], x[14], x[15], w.w));
} else {
*reinterpret_cast<uint4*>(newkv + j * 128 + (kind - 1) * 64 + u * 16) = w;
if (p1 == s + L) {
const long long crow = scl[j];
*reinterpret_cast<uint4*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + hkv * 64 + u * 16) = w;
}
}
}
}
}
named_bar(1, 512);
for (int k = tid; k < 3 * 32; k += 512)
reinterpret_cast<uint4*>(vtp + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
fence_async_smem();
__syncthreads();
const int safe_lo = window ? (s + L - window) : -2147483647;
const int safe_hi = min(p1, s + 1);
if (is_gather) {
if (has_new) {
#pragma unroll 1
for (int tl = 0; tl < min(ntiles, G3PD); tl++) {
#pragma unroll
for (int k = 0; k < 2; k++) {
const int tk = ftk + 32 * k, pos = p0 + ptile(tl) * TILE + tk;
if (pos >= s && pos < s + L && pos < p1) {
*reinterpret_cast<uint4*>(ring + (tl % GS3) * G3SLOT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
*reinterpret_cast<uint4*>(ring + (tl % GS3) * G3SLOT + H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
}
}
}
}
{
bool need_sync = false;
for (int tl = 0; tl < min(ntiles, G3PD); tl++) need_sync |= !fast_tile(tl);
if (need_sync) {
cp_wait<0>();
for (int tl = 0; tl < min(ntiles, G3PD); tl++)
if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % GS3));
}
}
#pragma unroll 1
for (int tl = G3PD; tl < ntiles; tl++) {
if (tl >= GS3) mbar_wait_cta(empty0 + 8 * ((tl - GS3) % GS3), ((tl - GS3) / GS3) & 1);
constexpr int FLX = FULL ? G3FL_F : G3FL;
if (tl >= FLX) mbar_wait_cta(full0 + 8 * ((tl - FLX) % GS3), ((tl - FLX) / GS3) & 1);
mbar_wait_cta(idxb0 + 8 * (tl % (2 * GS3)), (tl / (2 * GS3)) & 1);
const bool fast = fast_tile(tl);
issue_gather(tl, true);
cp_commit();
if (fast) cp_async_arrive(full0 + 8 * (tl % GS3));
else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % GS3)); }
if (tl + G3IDX - G3PD < ntiles) {
issue_idx(tl + G3IDX - G3PD);
cp_commit();
cp_async_arrive(idxb0 + 8 * ((tl + G3IDX - G3PD) % (2 * GS3)));
}
}
cp_wait<0>();
} else {
const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
const int cwp = warp_id & 3;
const uint64_t dq = desc_sw64(smem_u32(Q8));
const uint32_t vtw = smem_u32(vtp) + w * H_VT;
const uint64_t dvt = desc_sw64(vtw);
uint32_t ldo0, sto0;
{
const int u = 2 * cwp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
ldo0 = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
sto0 = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
asm volatile("" : "+r"(ldo0), "+r"(sto0));
}
float o[36];
#pragma unroll
for (int i = 0; i < 36; i++) o[i] = 0.f;
float R[2] = {-320.f, -320.f};
const float cs8 = 8.f * cs;
const uint32_t a8 = f16x2(cs8, cs8);
uint32_t sh[16];
uint32_t pr[2][4];
auto issue_qk = [&](int it) {
if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % GS3), (it / GS3) & 1);
fence_async_smem();
const uint64_t dk = desc_sw64(ring_u + (it % GS3) * G3SLOT);
fence_u16(sh);
wg_fence();
wgmma_ss_n64h(sh, dq, dk, 0);
wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
if (PQ) {
wgmma_ss_n64h(sh, dq + 256, dk, 1);
wgmma_ss_n64h(sh, dq + 258, dk + 2, 1);
}
};
issue_qk(w);
wg_commit();
wg_wait0();
#pragma unroll 1
for (int it = w; it < ntiles; it += 3) {
uint32_t tv[2][4];
{
const uint32_t sV = ring_u + (it % GS3) * G3SLOT + H_KT;
#pragma unroll
for (int ui = 0; ui < 2; ui++)
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
}
fence_u16(sh);
const int pos0 = p0 + ptile(it) * TILE;
if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
#pragma unroll
for (int i = 0; i < 8; i++)
#pragma unroll
for (int r = 0; r < 2; r++) {
const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (window == 0 || kp > s + j - window);
const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (window == 0 || kp + 1 > s + j - window);
const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
}
}
float alpha[2];
softmax_h(sh, R, cs8, a8, pr, alpha);
if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
for (int i = 0; i < 9; i++) {
o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
}
}
#pragma unroll
for (int ui = 0; ui < 2; ui++) {
const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
:: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
}
fence_async_smem();
named_bar(8 + w, 128);
if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GS3));
fence_u4(pr[0]); fence_u4(pr[1]);
fence_f(o);
wg_fence();
wgmma_n72(o, pr[0], dvt);
wgmma_n72(o, pr[1], dvt + 2);
issue_qk(it + 3);
wg_commit();
wg_wait0();
fence_f(o);
fence_u16(sh);
fence_u4(pr[0]); fence_u4(pr[1]);
}
float m[2] = {R[0] * 0.125f, R[1] * 0.125f};
named_bar(7, 384);
float* stg = reinterpret_cast<float*>(ring);
if (w > 0) {
float* my = stg + (w - 1) * 38 * 128;
#pragma unroll
for (int i = 0; i < 36; i++) my[i * 128 + wtid] = o[i];
my[36 * 128 + wtid] = m[0];
my[37 * 128 + wtid] = m[1];
}
named_bar(7, 384);
if (w == 0) {
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
float mk[3], wk[3];
mk[0] = m[hf];
#pragma unroll
for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];
const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);
#pragma unroll
for (int k = 0; k < 3; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);
m[hf] = mm;
#pragma unroll
for (int i = 0; i < 9; i++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int c = 4 * i + 2 * hf + e;
float v = o[c] * wk[0];
#pragma unroll
for (int k = 1; k < 3; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);
o[c] = v;
}
}
cluster_wait();
const uint32_t rx_base = smem_u32(RX);
#pragma unroll
for (int hf = 0; hf < 2; hf++) {
const float lt = o[32 + 2 * hf];
const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
uint32_t x[4][2];
#pragma unroll
for (int mm = 0; mm < 4; mm++) {
x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
}
const bool odd = t & 1;
const int row = (2 * cwp + hf) * 8 + g;
const int d = row % C, ri = row / C;
const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
const uint32_t bar = map_rank(rxbar, d);
#pragma unroll
for (int k = 0; k < 2; k++) {
const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
st_async_v4u(dst + (16 * (2 * k + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
}
if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
}
}
}
if (!(tid < 128)) cluster_wait();
mbar_wait(rxbar, 0);
if (C > 4) {
const int d8 = lane & 7, gsub = lane >> 3;
#pragma unroll 1
for (int ri = tid >> 5; ri < nmine; ri += 512 / 32) {
const int row = rank + C * ri;
const float* rows = RX + ri * PSTR_H1;
const size_t rstr = (size_t)nmine_max * PSTR_H1;
float2 ml[4];
uint4 hv[4];
#pragma unroll
for (int u = 0; u < 4; u++) {
const int k = gsub + 4 * u;
if (k < C) {
ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
} else {
ml[u] = make_float2(0.f, 0.f);
hv[u] = make_uint4(0, 0, 0, 0);
}
}
float lsum = 0.f, acc[8];
#pragma unroll
for (int e = 0; e < 8; e++) acc[e] = 0.f;
#pragma unroll
for (int u = 0; u < 4; u++) {
const float w = ml[u].y * ex2(ml[u].x - OFFSET);
lsum += w;
const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
}
}
#pragma unroll
for (int sh = 8; sh <= 16; sh <<= 1) {
lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
#pragma unroll
for (int e = 0; e < 8; e++) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], sh);
}
const float M = OFFSET;
const int j = row >> 3, qh = hkv * 8 + (row & 7);
if (Kp == 1) {
const float inv = vs * rcp_approx(lsum);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (gsub == 0) {
const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
uint32_t ov[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
const float s0 = gf.x, s1 = gf.y;
__nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
ov[e] = *reinterpret_cast<uint32_t*>(&ob);
}
*reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
} else if (gsub == 0) {
float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
const float sc = (M == -INFINITY) ? 0.f : ex2(M);
red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
}
}
} else {
{
constexpr int G = 1, LPR = 8, RPR = 512 / LPR;
const int lr = tid & 7, d8 = lr, gsub = 0;
#pragma unroll 1
for (int ri0 = 0; ri0 < nmine; ri0 += RPR) {
const int ri = ri0 + (tid >> 3);
const bool act = ri < nmine;
const int row = rank + C * (act ? ri : 0);
const float* rows = RX + (act ? ri : 0) * PSTR_H1;
const size_t rstr = (size_t)nmine_max * PSTR_H1;
float2 ml[4];
uint4 hv[4];
#pragma unroll
for (int u = 0; u < 4; u++) {
const int k = gsub + G * u;
if (k < C) {
ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
} else {
ml[u] = make_float2(-INFINITY, 0.f);
hv[u] = make_uint4(0, 0, 0, 0);
}
}
float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
float lsum = 0.f, acc[8];
#pragma unroll
for (int e = 0; e < 8; e++) acc[e] = 0.f;
#pragma unroll
for (int u = 0; u < 4; u++) {
const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
lsum += w;
const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
}
}
const int j = row >> 3, qh = hkv * 8 + (row & 7);
if (Kp == 1) {
const float inv = vs * rcp_approx(lsum);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (act && gsub == 0) {
const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
uint32_t ov[4];
#pragma unroll
for (int e = 0; e < 4; e++) {
const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
const float s0 = gf.x, s1 = gf.y;
__nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
ov[e] = *reinterpret_cast<uint32_t*>(&ob);
}
*reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
} else if (act && gsub == 0) {
float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
const float sc = (M == -INFINITY) ? 0.f : ex2(M);
red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
}
}
}
}
if (Kp == 1) return;
__syncthreads();
if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);
__syncthreads();
if (s_flag[0] == 0) return;
{
#pragma unroll 1
for (int r0 = 0; r0 < nmine; r0 += 512 / 8) {
const int ri = r0 + (tid >> 3), d8 = tid & 7;
const bool act = ri < nmine;
const int row = rank + C * (act ? ri : 0);
float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
float o[8], lt = 0.f;
if (act) {
const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
lt = __ldcg(ga + 64);
o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
if (d8 == 0) ga[64] = 0.f;
} else {
#pragma unroll
for (int e = 0; e < 8; e++) o[e] = 0.f;
}
const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
}
}
}
}
void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq, torch::Tensor gpart, torch::Tensor counter, torch::Tensor out,
int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,
int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {
Params p;
p.qf = qkv.scalar_type() == at::kFloat ? 1 : 0;
p.qkv = p.qf ? nullptr : reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.qkvf = p.qf ? qkv.data_ptr<float>() : nullptr;
p.seq_lens = seq_lens.data_ptr<int>();
p.page_table = page_table.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.inv_freq = inv_freq.data_ptr<float>();
p.gpart = gpart.data_ptr<float>();
p.counter = counter.data_ptr<int>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.qkv_stride = qkv.size(-1); p.max_pages = page_table.size(1);
p.page_shift = page_shift; p.window = window; p.rope = rope; p.K = K; p.ngrp = Hkv / HG;
p.qk_scale = (float)qk_scale;
p.pt_prefetch = pt_prefetch;
p.ltrig = (pt_prefetch >> 20) & (L == 1 ? 3 : 7);
{
const int64_t n = (chunk + TILE - 1) / TILE * TILE;
const int l1s = (pt_prefetch & 1024) ? 3 : STAGES;
p.sortn = (L == 1 && window == 0 && (pt_prefetch & 8388608) && n >= 2048 && n <= 12288 && (n + 4) * 4 <= (int64_t)l1s * TILE * 256 - 16 * 128) ? (int)n : 0;
const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? 256 : 32)) sh++; p.bshift = sh;
p.hsu = (((pt_prefetch >> 36) & 15) ? max(8, 4 * (int)((pt_prefetch >> 36) & 15)) : HSU) | (((pt_prefetch >> 44) & 1) ? 256 : 0);
}
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const int qr = (L == 1) ? 8 : 64;
const int rows = L * 16, nmine = (rows + C - 1) / C;
const int wpr = (L == 1) ? 2 : 1;
const int l1st = (pt_prefetch & 1024) ? 3 : STAGES;
const size_t smem = l1st * TILE * 256 + 2 * l1st * TILE * 4 + HG * qr * QSTR + L * 64 * 4 + L * 256 + 208 + nmine * 128 + L * 4 * 128 + (p.sortn ? (size_t)(p.sortn + (l1st == 3 ? 1280 : 64)) * 4 : 0) + (size_t)(((C * wpr) % 16 == 0 || (C * wpr) % 16 >= 14) ? (C * wpr + 15) / 16 * 16 : C * wpr) * nmine * PSTR * 4;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(C, K * p.ngrp * B, 1);
cfg.blockDim = dim3(NTHR, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute at[3];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[1].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = (pt_prefetch & 33554432) ? 1 : 2;
if (L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {
const int nm = (64 + C - 1) / C;
const int gs3 = window == 0 ? G3S_FULL : G3S;
const size_t smem3 = gs3 * G3SLOT + 3 * H_VT + 2 * gs3 * TILE * 4 + QPL * 64 * 64 + 8 * 64 * 4 + 8 * 128 + (2 * gs3 + 3) * 8 + 64 + 128
+ nm * 128 + 16 * 128 + (size_t)C * nm * PSTR_H1 * 4;
cfg.gridDim = dim3(C, K * Hkv * B, 1);
cfg.blockDim = dim3(512, 1, 1);
cfg.dynamicSmemBytes = smem3;
p.pt_prefetch = pt_prefetch & 1;
auto k3 = window == 0 ? attn8g3_kernel<true> : (C == 3 ? attn8g3_kernel<false, false, false, 3> : (C == 2 ? attn8g3_kernel<false, false, false, 2> : attn8g3_kernel<false>));
if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope) k3 = attn8g3_kernel<false, true>;
if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) k3 = attn8g3_kernel<true, false, true>;
cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);
cudaFuncSetAttribute(k3, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, k3, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
return;
}
if (L == 8 && (window != 0 || (pt_prefetch & 32))) {
const int nm = (64 + C - 1) / C;
const int pdh = (pt_prefetch & 2048) ? 12 : H_PD, sth = pdh + H_NVT, nvlh = pdh + 1 + ((pt_prefetch & 64) ? 3 : 0);
const size_t smemh = sth * H_KT + nvlh * H_KT + H_NVT * H_VT + 2 * sth * TILE * 4 + QPL * 64 * 64 + 8 * 64 * 4 + 8 * 128 + (2 * sth + H_NVT + 2) * 8 + 64 + 128
+ nm * 128 + 16 * 128 + (size_t)C * nm * PSTR_H1 * 4;
cfg.gridDim = dim3(C, K * Hkv * B, 1);
cfg.blockDim = dim3(H_NT, 1, 1);
cfg.dynamicSmemBytes = smemh;
TORCH_CHECK(pt_prefetch & 64, "v326: attn8h removed");
auto kh = pdh == 12 ? attn8g_kernel<12> : attn8g_kernel<H_PD>;
cfg.blockDim = dim3(4 * 128, 1, 1);
p.pt_prefetch = pt_prefetch & 1;
cudaFuncSetAttribute(kh, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemh);
cudaFuncSetAttribute(kh, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kh, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
return;
}
if (L == 8) {
const bool wide = window == 0 && chunk >= 32 * TILE;
if (wide && (pt_prefetch & 65536)) {
const size_t smemq = QS * QSLOT + 4 * VT_BYTES + 2 * QS * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QS + 2) * 8 + 64 + 128
+ nmine * 128 + 32 * 128 + (size_t)2 * C * nmine * PSTR_H * 4;
cfg.blockDim = dim3(NTQ, 1, 1);
cfg.dynamicSmemBytes = smemq;
p.pt_prefetch = pt_prefetch & 1;
auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;
cudaFuncSetAttribute(kq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemq);
cudaFuncSetAttribute(kq, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kq, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
return;
}
TORCH_CHECK(!(pt_prefetch & 32768), "v326: attn8v removed");
const size_t smem8 = ST8 * KSTAGE + NVL * KSTAGE + NVT * VTS + 2 * ST8 * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * ST8 + NVT + 2) * 8 + 64 + 128
+ nmine * 128 + 32 * 128 + (size_t)2 * C * nmine * PSTR_H * 4;
cfg.blockDim = dim3(NT8, 1, 1);
cfg.dynamicSmemBytes = smem8;
auto kern = wide ? attn8w_kernel : attn8_kernel<false>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem8);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kern, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
return;
}
const bool tcm = (C * wpr) % 16 == 0 || (C * wpr) % 16 >= 14;
auto kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true> : attn_kernel<1, 3, false>) : (tcm ? attn_kernel<1, STAGES, true> : attn_kernel<1, STAGES, false>);
if (l1st == 3 && p.sortn > 0 && (p.sortn <= HS_MAXN || ((pt_prefetch >> 27) & 1)) && page_shift == 0 && (pt_prefetch & 67108864)) {
kern = ((pt_prefetch >> 57) & 1) ? (tcm ? attn_kernel<1, 3, true, false, true, false, false, 0, 0, false, 2> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, 2> : attn_kernel<1, 3, false, false, true, false, false, 0, 0, false, 2>)) : (tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>));
cfg.blockDim = dim3(2 * NTHR, 1, 1);
}
if (((pt_prefetch >> 46) & 1) && l1st == 3 && window != 0 && tcm && !(pt_prefetch & 4194304) && K == 1 && Hkv == 2 && page_shift == 0 && rope && C == 8)
kern = ((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true>;
p.pt_prefetch = pt_prefetch & 1;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
if ((pt_prefetch >> 48) & 1) { at[cfg.numAttrs].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[cfg.numAttrs].val.sharedMemCarveout = (unsigned)((pt_prefetch >> 49) & 127); cfg.numAttrs++; }
{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kern, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
}
