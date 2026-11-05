// Kernel for small K (the o projection, K = 1024) at 2 <= m <= 32 on 12-bit compressed weights (perm layout): a CTA
// stages all of x in shared memory once (mma B-fragment order), then every warp owns one 16-row strip over the whole
// K range and streams its units through a per-warp cp.async ring. No cross-warp reduction and no cluster: each warp
// stores its own rows. Escapes: the true bf16 replaces the decoded value in the A registers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace okk {
#define DEV __device__ __forceinline__
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// smem: x [KB][NT][32 lanes][32 B] | rings [NW][R][1536] | records [NW][512] ; padded so that one CTA fills an SM
template <int MT, int NW, int R, int KB>
struct Geo {
  static constexpr int NT = MT / 8;
  static constexpr int XSZ = KB * NT * 1024;
  static constexpr int WB = NW * R * 1536;
  static constexpr int SMEM0 = XSZ + WB + NW * 512;
  static constexpr int SMEM = SMEM0 > 120 * 1024 ? SMEM0 : 120 * 1024;   // > half an SM's smem: one CTA per SM
};

template <int MT, int NW, int R, int KB>
__global__ void __launch_bounds__(NW * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
     const uint32_t* __restrict__ esc, int m, int N, uint32_t base4) {
  using GG = Geo<MT, NW, R, KB>;
  constexpr int NT = GG::NT, K = KB * 64;
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t xs = sb, ring0 = sb + GG::XSZ, recs = ring0 + GG::WB;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int strip = blockIdx.x * NW + warp;
  const int g = lane >> 2, cc = lane & 3;
  const uint8_t* wl = w + (size_t)strip * KB * 1536 + lane * 16;
  const uint32_t ring = ring0 + warp * R * 1536;
  auto issue = [&](int n) {
    const uint32_t s = ring + (n % R) * 1536;
    const uint8_t* p = wl + (size_t)n * 1536;
    cp16(s + lane * 16, p); cp16(s + 512 + lane * 16, p + 512); cp16(s + 1024 + lane * 16, p + 1024);
  };
  // group 0: this warp's first unit, its escape records and its share of x (x[8 i + g'][16 cc' ..] per (kb, i, lane'))
  issue(0);
  cp16(recs + warp * 512 + lane * 16, esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
  for (int q = threadIdx.x; q < KB * NT * 32 * 2; q += NW * 32) {
    const int h = q & 1, ln = (q >> 1) & 31, i = (q >> 6) % NT, kb = (q >> 6) / NT;
    const int t = 8 * i + (ln >> 2);
    if (t < m) cp16(xs + (kb * NT + i) * 1024 + ln * 32 + h * 16, x + (size_t)t * K + kb * 64 + (ln & 3) * 16 + h * 8);
  }
  cp_commit();
#pragma unroll
  for (int n = 1; n < R; n++) {
    if (n < KB) issue(n);
    cp_commit();
  }
  cp_wait<R - 1>();
  __syncthreads();                                   // x of every warp is in
  uint32_t rec0 = lds32(recs + warp * 512 + lane * 16), rec1 = lds32(recs + warp * 512 + lane * 16 + 4);
  uint32_t rnext = __shfl_sync(0xffffffffu, rec0, 0);
  int eidx = 0;
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  for (int n = 0; n < KB; n++) {
    if (n > 0) cp_wait<R - 1>();
    __syncwarp();
    const uint32_t s = ring + (n % R) * 1536;
    const uint4 w0 = lds128(s + lane * 16), w1 = lds128(s + 512 + lane * 16), w2 = lds128(s + 1024 + lane * 16);
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], base4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wv << 16)) : ((a[q2] & 0xFFFF0000u) | wv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if (n + R < KB) issue(n + R);                   // the unit is in registers: its slot may refill
    cp_commit();
    const uint32_t xb = xs + (n * NT) * 1024 + lane * 32;
#pragma unroll
    for (int i = 0; i < NT; i++) {
      const uint4 xa = lds128(xb + i * 1024), xc = lds128(xb + i * 1024 + 16);
      const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xc.x, xc.y, xc.z, xc.w};
#pragma unroll
      for (int st = 0; st < 4; st++) mma16816(acc[i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[2 * st], xw[2 * st + 1]);
    }
  }
  // d = (row g (+8), tokens 8 i + 2 cc (+1)): lane pairs exchange so that each lane holds 2 rows x 1 token -> bf16x2
  const int r = strip * 16 + g;
#pragma unroll
  for (int i = 0; i < NT; i++) {
    const int t = 8 * i + 2 * cc;
    if (t < m) { out[(size_t)t * N + r] = __float2bfloat16_rn(acc[i][0]); out[(size_t)t * N + r + 8] = __float2bfloat16_rn(acc[i][2]); }
    if (t + 1 < m) { out[(size_t)(t + 1) * N + r] = __float2bfloat16_rn(acc[i][1]); out[(size_t)(t + 1) * N + r + 8] = __float2bfloat16_rn(acc[i][3]); }
  }
}
}  // namespace okk

// w: perm units [S][KB][1536]; esc: plan_ok records [S / NW][NW][32][4]
void ok_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t NW, int64_t R) {
  const int m = x.size(0), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
#define OKL(mt, nw, rr, kb)                                                                                          \
  if (MT == mt && NW == nw && R == rr && KB == kb) {                                                                 \
    using GG = okk::Geo<mt, nw, rr, kb>;                                                                             \
    auto kf = okk::kern<mt, nw, rr, kb>;                                                                             \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }    \
    kf<<<(int)(S / nw), nw * 32, GG::SMEM, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),  \
        (__nv_bfloat16*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, (uint32_t)base * 0x01010101u);       \
    return;                                                                                                          \
  }
  OKL(8, 4, 8, 16) OKL(16, 4, 8, 16)

  TORCH_CHECK(false, "ok: no instantiation MT=", MT, " NW=", NW, " R=", R, " KB=", KB);
}
