// Router GEMV (m <= 32) on 12-bit compressed hi/lo BF16 units (k-block kb' = 2 kb + part), FP32 out, all SMs.
// CTA c covers RG strips (16 rows each) and a K range of XKB x k-blocks: G = (16 / RG) * S CTAs. Every warp holds
// whole units (no ring: the CTA's 48 KB or so all lands at once); the CTA's x range is copied to shared memory once.
// Warp w handles strip w % RG and x k-blocks w / RG + (16 / RG) i, hi and lo, so each x fragment serves both parts.
// The K ranges of a row group are summed with fp32 red.add straight into the output: the row group's first CTA zeroes
// its output rows at the start and then publishes the call epoch (its own call counter), and
// the other CTAs wait for that epoch before adding (they finish long after it is published). tick holds one call
// counter per CTA (each CTA's counter advances once per call, so they agree without contention); tick and ready must
// not be shared with another grid shape.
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


namespace rt2 {
#ifdef RT2_TL
__device__ long long tl[2048 * 8];
#define RTT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define RTT(k)
#endif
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
DEV void red1(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }

constexpr int NW = 16;
constexpr int K = 8192, XKBT = K / 64;   // x k-blocks in all

template <int MT, int RG, int S>
struct Geo {
  static constexpr int NT = MT / 8;
  static constexpr int XKB = XKBT / S;                 // x k-blocks per CTA
  static constexpr int UPW = RG * XKB * 2 / NW;        // units per warp (hi + lo of UPW / 2 x k-blocks)
  static constexpr int XSL = NT * 1024;                // x k-block in smem: [n-tile][lane][32 B]
  static constexpr int RS = MT + 4;
  static constexpr int WOFF = 0, XOFF = NW * UPW * 1536, ROFF = XOFF + XKB * XSL, SOFF = ROFF + NW * 512;
  static constexpr int SMEM = SOFF + NW * 16 * RS * 4 + 16;
};

template <int MT, int RG, int S>
__global__ void __launch_bounds__(NW * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, const uint32_t* __restrict__ esc,
     unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, uint32_t b4h, uint32_t b4l) {
  using GG = Geo<MT, RG, S>;
  constexpr int NT = GG::NT, XKB = GG::XKB, UPW = GG::UPW, RS = GG::RS;
  constexpr int XSTEP = NW / RG;                       // x k-block stride of a warp
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const int c = blockIdx.x, G = gridDim.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rg = c / S, ks = c % S;
  const int s = warp % RG, j0 = warp / RG;
  const int strip = rg * RG + s;
  const int g = lane >> 2, cc = lane & 3;
  float* slots = (float*)(smem + GG::SOFF);
  unsigned* s_epoch = (unsigned*)(smem + GG::SOFF + NW * 16 * RS * 4);
  RTT(0)
  // ticket first: its reply would queue behind the weight burst otherwise
  unsigned tk0 = 0;
  if (threadIdx.x == 0) tk0 = atomicAdd(tick + c, 1u);   // per-CTA call counter: no contention
  // weight units of this warp (all at once), then its escape records, as one group
  const uint32_t wb = sb + GG::WOFF + warp * UPW * 1536;
  auto load_unit = [&](int u) {
    const int xk = ks * XKB + j0 + XSTEP * (u >> 1);
    const uint8_t* p = w + ((size_t)strip * (2 * XKBT) + 2 * xk + (u & 1)) * 1536 + lane * 16;
    cp16(wb + u * 1536 + lane * 16, p); cp16(wb + u * 1536 + 512 + lane * 16, p + 512); cp16(wb + u * 1536 + 1024 + lane * 16, p + 1024);
  };
  load_unit(0);
  const uint32_t myrec = sb + GG::ROFF + warp * 512;
  cp16(myrec + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
  // x range of the CTA: [XKB][n-tile][lane (g, cc)][32 B] = x[8 i + g][kb * 64 + 16 cc .. + 15]
  for (int q = threadIdx.x; q < XKB * NT * 32 * 2; q += NW * 32) {
    const int h = q & 1, ln = (q >> 1) & 31, i = (q >> 6) % NT, kb = (q >> 6) / NT;
    const int t = 8 * i + (ln >> 2);
    if (t < m) cp16(sb + GG::XOFF + kb * GG::XSL + i * 1024 + ln * 32 + h * 16, x + (size_t)t * K + (ks * XKB + kb) * 64 + (ln & 3) * 16 + h * 8);
  }
  cp_commit();
#pragma unroll
  for (int u = 1; u < UPW; u++) load_unit(u);
  cp_commit();
  // call epoch; the row group's first CTA zeroes its output rows and publishes the epoch
  if (threadIdx.x == 0) *s_epoch = tk0;
  __syncthreads();
  const unsigned epoch = *s_epoch;
  if (ks == 0) {
    for (int q = threadIdx.x; q < m * RG * 16; q += NW * 32) {
      const int t = q / (RG * 16), r = q % (RG * 16);
      out[(size_t)t * 256 + rg * RG * 16 + r] = 0.f;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + rg), "r"(epoch + 1) : "memory");
  }
  cp_wait<1>();
  __syncthreads();
  RTT(1)
  unsigned rdy = 0;
  if (ks != 0 && threadIdx.x == 0) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rdy) : "l"(ready + rg) : "memory");
  float acc2[2][NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc2[0][i][0] = acc2[0][i][1] = acc2[0][i][2] = acc2[0][i][3] = acc2[1][i][0] = acc2[1][i][1] = acc2[1][i][2] = acc2[1][i][3] = 0.f;
  uint32_t rec0 = lds32(myrec + lane * 16), rec1 = lds32(myrec + lane * 16 + 4);
  uint32_t rnext = __shfl_sync(0xffffffffu, rec0, 0);
  int eidx = 0;
#pragma unroll
  for (int u = 0; u < UPW; u++) {
    if (u == 1) cp_wait<0>();                             // this warp's own units: no CTA barrier needed
    float (*acc)[4] = acc2[u & 1];                        // two accumulator sets: independent mma chains
    const int jl = j0 + XSTEP * (u >> 1);                 // local x k-block
    uint32_t xw[NT][8];
    const uint32_t xs = sb + GG::XOFF + jl * GG::XSL + lane * 32;
#pragma unroll
    for (int i = 0; i < NT; i++) {
      const uint4 a = lds128(xs + i * 1024), b = lds128(xs + i * 1024 + 16);
      xw[i][0] = a.x; xw[i][1] = a.y; xw[i][2] = a.z; xw[i][3] = a.w; xw[i][4] = b.x; xw[i][5] = b.y; xw[i][6] = b.z; xw[i][7] = b.w;
    }
    const uint32_t ub = wb + u * 1536;
    const uint4 w0 = lds128(ub + lane * 16), w1 = lds128(ub + 512 + lane * 16), w2 = lds128(ub + 1024 + lane * 16);
    const uint32_t b4 = (u & 1) ? b4l : b4h;
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < NT; i++) mma16816(acc[i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[i][2 * st], xw[i][2 * st + 1]);
    while ((rnext & 0xFFu) == (uint32_t)u) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
      const uint32_t hb = (r0 >> 18) & 0xFFu;
      const uint32_t wv = (hb << 8) | lbv;
      const uint32_t nv = ((((hb & 0x80u) | (b4 & 0x7Fu)) << 8) | lbv) ^ 0x8000u;
      uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++)
          if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
      }
#pragma unroll
      for (int i = 0; i < NT; i++) {
        uint32_t b0 = 0, b1 = 0;
#pragma unroll
        for (int s2 = 0; s2 < 4; s2++)
          if (s2 == sq) { b0 = xw[i][2 * s2]; b1 = xw[i][2 * s2 + 1]; }
        mma16816(acc[i], aw[0], aw[1], aw[2], aw[3], b0, b1);
        mma16816(acc[i], av[0], av[1], av[2], av[3], b0, b1);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
  }
  RTT(2)
  // sum the XSTEP warps of each strip, then add the row group's part into the output
  float* sl = slots + warp * 16 * RS;
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++)
#pragma unroll
    for (int e2 = 0; e2 < 4; e2++) acc[i][e2] = acc2[0][i][e2] + acc2[1][i][e2];
#pragma unroll
  for (int i = 0; i < NT; i++) {
    const int t = 8 * i + 2 * cc;
    sl[g * RS + t] = acc[i][0]; sl[g * RS + t + 1] = acc[i][1];
    sl[(g + 8) * RS + t] = acc[i][2]; sl[(g + 8) * RS + t + 1] = acc[i][3];
  }
  if (ks != 0 && threadIdx.x == 0 && (int)(rdy - (epoch + 1)) < 0) {
    unsigned v;
    long long spins = 0;
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + rg) : "memory");
      if (++spins > (1ll << 24)) __trap();   // the first CTA of the row group never published: give up loudly
    } while ((int)(v - (epoch + 1)) < 0);
  }
  __syncthreads();
  RTT(3)
  for (int q = threadIdx.x; q < m * RG * 16; q += NW * 32) {
    const int t = q / (RG * 16), r = q % (RG * 16), ss = r >> 4, rr = r & 15;
    float v = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < XSTEP; k2++) v += slots[((k2 * RG + ss) * 16 + rr) * RS + t];
    red1(out + (size_t)t * 256 + rg * RG * 16 + r, v);
  }
#ifdef RT2_TL
  __syncthreads();
  RTT(4)
#endif
}
}  // namespace rt2

void rt2_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor tick, torch::Tensor ready,
             int64_t base, int64_t baseb, int64_t MT, int64_t RG, int64_t S) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int m = x.size(0);
  const uint32_t b4h = (uint32_t)base * 0x01010101u, b4l = (uint32_t)baseb * 0x01010101u;
#define RT2(mt, rg, s)                                                                                          \
  if (MT == mt && RG == rg && S == s) {                                                                         \
    using GG = rt2::Geo<mt, rg, s>;                                                                             \
    auto kf = rt2::kern<mt, rg, s>;                                                                             \
    static bool init = false;                                                                                   \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; } \
    kf<<<16 / rg * s, 512, GG::SMEM, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), \
                                          (const uint32_t*)esc.data_ptr(), (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), m, b4h, b4l); \
    { auto e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "rt2 launch: ", cudaGetErrorString(e), " smem ", GG::SMEM); } \
    return;                                                                                                     \
  }
  RT2(8, 4, 32) RT2(16, 4, 32) RT2(32, 4, 32)
  TORCH_CHECK(false, "rt2: no instantiation for MT=", MT, " RG=", RG, " S=", S);
}
