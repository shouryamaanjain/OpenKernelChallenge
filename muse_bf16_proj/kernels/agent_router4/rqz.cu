// rqz (agent_router4): src/rq.cu's zck (register-direct mma.sync on the lossless 13-bit hi / lo units of pack_z13,
// small m) without clusters. zck sums its K split inside 16-CTA clusters (H200 m=8: cluster launch / placement
// ~0.35 us + DSMEM sum ~0.2 us). rqz instead:
//  - plain launch (no cluster attribute), work CTAs = 16 / WR strip groups x S K ranks (+ 4 zeroing CTAs);
//  - each CTA sums its WK warps in shared memory, stages [8 MT tokens][16 WR experts] fp32 and red.adds it into the
//    FP32 output (red.global.add.v4);
//  - the output is zeroed by 4 extra CTAs (blockIdx >= work CTAs) that only zero their 64 columns and publish the call
//    epoch (per-CTA tick counters, rtw's protocol); one extra warp per work CTA polls for it from t = 0.
// OPT bits as zck: 64 / 128 lo zero code (multiply / PRMT-mask decode), 256 hi and lo in one accumulator chain,
// 2048 x loads before the weight loads, 8192 hi zero code; plus 32 W-group-fastest CTA order (the S CTAs sharing an
// x slice spread over consecutive blocks), 1024 (probe) no decode / mma.
#include <cuda_bf16.h>
#include <stdint.h>

namespace rqz {
#define RQDEV __device__ __forceinline__
RQDEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RQDEV uint2 ldw2(const void* p) {
  uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
RQDEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RQDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
RQDEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
RQDEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
RQDEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
RQDEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
RQDEV void add4(float4& v, const float4 u) { v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
RQDEV void red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
RQDEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

template <int ZC>
RQDEV void z13_decode(uint32_t* a, const uint4 p0, const uint4 p1, const uint4 p2, const uint32_t G, const uint32_t B4) {
  const uint32_t L[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  const uint32_t Nn[4] = {p2.x, p2.y, p2.z, p2.w};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint32_t nb = ((i & 1) ? (Nn[i >> 1] >> 4) : Nn[i >> 1]) & 0x0F0F0F0Fu;
    const uint32_t sg = (G << (7 - i)) & 0x80808080u;
    uint32_t hb;
    if constexpr (ZC == 1) hb = nb + (((nb + 0x7F7F7F7Fu) & 0x80808080u) >> 7) * (B4 & 0xFFu) + sg;
    else if constexpr (ZC == 2) hb = ((nb + B4) & prmt(nb + 0x7F7F7F7Fu, 0u, 0xBA98u)) | sg;
    else hb = nb + B4 + sg;
    a[2 * i] = prmt(L[i], hb, 0x5140);
    a[2 * i + 1] = prmt(L[i], hb, 0x7362);
  }
}

template <int MT, int S, int WK, int OPT, int WR>
struct Geo {
  static constexpr int NCW = WR * WK, NC = NCW * 32, NTH = NC + 32;   // compute warps + an epoch warp
  static constexpr int NG = 16 / WR, NWORK = NG * S, NZ = 4;
  static constexpr int NI = WR * MT * 32;                              // float4 fragments of a CTA
  static constexpr int E = 16 * WR, PS = E + 4;                        // experts of a CTA; staging row stride
  static constexpr int SMEM = (WK * NI) * 16 + 8 * MT * PS * 4 + 64;
};

template <int MT, int S, int WK, int OPT, int WR, int MINB>
__global__ void __launch_bounds__((WR * WK + 1) * 32, MINB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                                 float* __restrict__ out, int m, uint32_t b4h, uint32_t b4l,
                                                                 unsigned* __restrict__ tick, unsigned* __restrict__ ready,
                                                                 long long* __restrict__ tl) {
  using GG = Geo<MT, S, WK, OPT, WR>;
  constexpr int K = 8192, N = 256;
  constexpr int KU = 128 / S / WK;     // k-blocks per warp
  constexpr int NU = 2 * KU;           // units per warp
  constexpr int NI = GG::NI, NC = GG::NC, E = GG::E, PS = GG::PS;
  static_assert(KU * S * WK == 128 && (NU == 2 || NU == 4), "shape");
  constexpr int LZC = (OPT & 64) ? 1 : (OPT & 128) ? 2 : 0;
  constexpr int NH = (OPT & 256) ? 1 : 2;
  constexpr bool NOMMA = OPT & 1024, XFIRST = OPT & 2048;
  constexpr int HZC = (OPT & 8192) ? 2 : 0;
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then staging [8 MT][PS], then barriers
  float* P = red + WK * NI * 4;
  uint64_t* rdy = (uint64_t*)(P + 8 * MT * PS);
  unsigned* epsh = (unsigned*)(rdy + 1);
  const int tid = threadIdx.x;
  long long* tlc = tl ? tl + (size_t)blockIdx.x * 16 : nullptr;
  if (tlc && tid == 0) tlc[0] = gtime();
  if ((int)blockIdx.x < GG::NZ) {
    // zeroing CTA z (dispatched first): output columns [64 z, 64 z + 64) of rows < m, then count this call into the
    // groups' ready words (red.release: no epoch round trip here; the work CTAs compare with their own call counter)
    const int z = (int)blockIdx.x;
    for (int q = tid; q < m * 16; q += GG::NTH)
      *(float4*)(out + (size_t)(q >> 4) * N + 64 * z + 4 * (q & 15)) = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      for (int g = 64 * z / E; g < 64 * (z + 1) / E; g++)
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ready + g) : "memory");
      if (tlc) tlc[6] = gtime();
    }
    return;
  }
  const int bw = (int)blockIdx.x - GG::NZ;   // work CTA index
  const int grp = (OPT & 32) ? bw % GG::NG : bw / S;
  const int rank = (OPT & 32) ? bw / GG::NG : bw % S;
  const int blk = grp * S + rank;   // pack_z13 block order [group][rank][wk][strip]
  if (tid == 0) { mbar_init((uint32_t)__cvta_generic_to_shared(rdy), 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  const uint32_t rdy_s = (uint32_t)__cvta_generic_to_shared(rdy);
  if (tid >= NC) {   // epoch warp: poll from t = 0 for the zeroing CTA's epoch of this group
    if (tid == NC) {
      const unsigned ep = atomicAdd(tick + bw, 1u) + 1u;   // this call's number (ready[grp] counts zeroed calls)
      unsigned v;
      long long spins = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + grp) : "memory");
        if (++spins > (1ll << 26)) __trap();   // the zeroing CTA never published: give up loudly
      } while ((int)(v - ep) < 0);
      if (tlc) tlc[6] = gtime();
      mbar_arrive(rdy_s);
    }
    return;
  }
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, cc = lane & 3;
  const int wk = warp / WR, sr = warp % WR;
  const int kbs = (rank * WK + wk) * KU;
  const uint8_t* wb = w + (size_t)((blk * WK + wk) * WR + sr) * (NU * 1664);
  uint4 wv[NU][3];
  uint32_t sg[NU];
  uint4 xv[KU][MT][2];
  auto load_x = [&]() {
#pragma unroll
    for (int j = 0; j < KU; j++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
        xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
      }
  };
  if constexpr (XFIRST) load_x();
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wb + n * 1536 + lane * 16;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
  if constexpr (NU == 2) {
    const uint2 s2 = ldw2(wb + NU * 1536 + lane * 8); sg[0] = s2.x; sg[1] = s2.y;
  } else {
    const uint4 s4 = ldw(wb + NU * 1536 + lane * 16); sg[0] = s4.x; sg[1] = s4.y; sg[2 % NU] = s4.z; sg[3 % NU] = s4.w;
  }
  if constexpr (!XFIRST) load_x();
  float acc[NH][MT][4];
#pragma unroll
  for (int h = 0; h < NH; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
  if constexpr (NOMMA) {
#pragma unroll
    for (int n = 0; n < NU; n++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint32_t v = wv[n][0].x ^ wv[n][0].y ^ wv[n][0].z ^ wv[n][0].w ^ wv[n][1].x ^ wv[n][1].y ^ wv[n][1].z ^ wv[n][1].w ^
                           wv[n][2].x ^ wv[n][2].y ^ wv[n][2].z ^ wv[n][2].w ^ sg[n] ^ xv[n >> 1][i][0].x ^ xv[n >> 1][i][1].w;
        acc[0][i][n & 3] += __uint_as_float(v & 0x3FFFFFFFu);
      }
  } else {
#pragma unroll
    for (int n = 0; n < NU; n++) {
      uint32_t a[16];
      if (n & 1) z13_decode<LZC>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4l);
      else z13_decode<HZC>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4h);
#pragma unroll
      for (int st = 0; st < 4; st++)
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
          const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
          mma16816(acc[NH == 2 ? (n & 1) : 0][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
        }
    }
  }
  if (tlc && tid == 0) tlc[3] = gtime();
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++) {
    float4 v = make_float4(acc[0][i][0], acc[0][i][1], acc[0][i][2], acc[0][i][3]);
    if constexpr (NH == 2) add4(v, make_float4(acc[NH - 1][i][0], acc[NH - 1][i][1], acc[NH - 1][i][2], acc[NH - 1][i][3]));
    r4[wk * NI + (sr * MT + i) * 32 + lane] = v;
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  // sum the WK warps: fragment idx = (strip s_, tile i, lane ln): c0 (expert 16 s_ + ln / 4, token 8 i + 2 (ln % 4)),
  // c1 (same expert, token + 1), c2 / c3 (expert + 8); staged as P[token][expert]
  for (int idx = tid; idx < NI; idx += NC) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
    const int ln = idx & 31, i = (idx >> 5) % MT, s_ = (idx >> 5) / MT;
    const int tok = 8 * i + 2 * (ln & 3), e = 16 * s_ + (ln >> 2);
    P[tok * PS + e] = v.x; P[(tok + 1) * PS + e] = v.y; P[tok * PS + e + 8] = v.z; P[(tok + 1) * PS + e + 8] = v.w;
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  mbar_wait(rdy_s, 0);
  if (tlc && tid == 0) tlc[4] = gtime();
  constexpr int Q = E / 4;
  for (int idx = tid; idx < 8 * MT * Q; idx += NC) {
    const int tok = idx / Q, q = idx % Q;
    if (tok < m) red4(out + (size_t)tok * N + grp * E + 4 * q, *(const float4*)(P + tok * PS + 4 * q));
  }
  if (tlc && tid == 0) tlc[5] = gtime();
}
}  // namespace rqz

// w: pack_z13(hi, lo, S, WK, WR, lo_zero_code, hi_zero_code) units ([16 / WR][S][WK][WR] blocks); m <= 8 MT;
// tick: int32 [>= 16 / WR * S + 4]; ready: int32 [>= 16 / WR]; tl: int64 [grid * 16] or empty
void rqz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
             int64_t MT, int64_t S, int64_t WK, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo) {
  const int m = x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && out.size(1) == 256 && m >= 1 && m <= 8 * MT, "rqz: shape");
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4h = (uint32_t)base_hi * 0x01010101u, b4l = (uint32_t)base_lo * 0x01010101u;
  const int G = (int)(16 / WR * S) + 4;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= 16 / WR, "rqz: tick / ready too small");
  long long* tlp = tl.numel() >= (int64_t)G * 16 ? (long long*)tl.data_ptr() : nullptr;
#define RQZL(mt, s, wk, opt, wr, minb)                                                                               \
  if (MT == mt && S == s && WK == wk && OPT == opt && WR == wr && MINB == minb) {                                    \
    using GG = rqz::Geo<mt, s, wk, opt, wr>;                                                                         \
    auto kf = rqz::kern<mt, s, wk, opt, wr, minb>;                                                                   \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }    \
    kf<<<G, GG::NTH, GG::SMEM, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), \
                                     m, b4h, b4l, (unsigned*)tick.data_ptr(), (unsigned*)ready.data_ptr(), tlp);     \
    cudaError_t e = cudaGetLastError();                                                                              \
    TORCH_CHECK(e == cudaSuccess, "rqz launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
#ifndef RQZ_LIST
#define RQZ_LIST RQZL(1, 16, 8, 128, 1, 3) RQZL(2, 16, 8, 128, 1, 3) RQZL(4, 16, 8, 128, 1, 3)
#endif
  RQZ_LIST
  TORCH_CHECK(false, "rqz: no instantiation MT=", MT, " S=", S, " WK=", WK, " OPT=", OPT, " WR=", WR, " MINB=", MINB);
}
