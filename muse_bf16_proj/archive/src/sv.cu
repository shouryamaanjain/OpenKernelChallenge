// sv: GEMV / skinny GEMM (m <= 16) on 12-bit units, balanced over exactly G CTAs (one per SM) with every byte
// requested at t = 0: each warp cp.asyncs all of its units into shared memory up front (one commit group per unit),
// then decodes them in order behind cp.async.wait_group. No register ring, no refill chain: the H200 streams the
// whole matrix at the all-loads-in-flight rate (probe43b), which rd's one-unit-per-warp chain does not reach.
// Strips: S strips of 16 rows; CTA c < G owns strip c (WK warps x KU contiguous k-blocks each: rd's unit layout,
// [KU][S WK][1536] stream order, and rd's VE records, plan_rd_ve with CS 1). The NE = S - G extra strips are split
// over the CTAs by k-block: extra strip e = c / GE (GE = G / NE), k-blocks kb = c % GE + GE i, one unit for warp i.
// An extra unit is processed first; its warp red.adds the fp32 partial into a global workspace and bumps the strip's
// counter: the KB-th contributor converts the strip to bf16, stores it and zeroes the workspace and the counter again
// (self-resetting across graph replays; the contributions finish early, under the main stream).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sv {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
DEV void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
DEV void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void wait_group() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

// decode one 1536-byte unit (this lane's 48 bytes in u) into the 4 k16 A fragments (D9 layout)
DEV void decode(const uint4 (&u)[3], uint32_t base4, uint32_t (&a)[16]) {
  const uint32_t lg[4] = {u[0].x, u[0].y, u[0].z, u[0].w}, lg8[4] = {u[1].x, u[1].y, u[1].z, u[1].w};
  const uint32_t cw[4] = {u[2].x, u[2].y, u[2].z, u[2].w};
#pragma unroll
  for (int st = 0; st < 4; st++) {
    const uint32_t hg = (cw[st] & 0x87878787u) + base4;
    const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
    a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
    a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
    a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
    a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
  }
}

template <int N_> DEV void wait_upto(int n) {   // wait_group with a runtime count (n <= N_)
  switch (n) {
    case 0: wait_group<0>(); break;  case 1: wait_group<1>(); break;  case 2: wait_group<2>(); break;
    case 3: wait_group<3>(); break;  case 4: wait_group<4>(); break;  case 5: wait_group<5>(); break;
    case 6: wait_group<6>(); break;  case 7: wait_group<7>(); break;  case 8: wait_group<8>(); break;
    case 9: wait_group<9>(); break;  case 10: wait_group<10>(); break; case 11: wait_group<11>(); break;
    case 12: wait_group<12>(); break; case 13: wait_group<13>(); break; case 14: wait_group<14>(); break;
    default: wait_group<15>(); break;
  }
}

// XW extra warps (warp >= WK) process the CTA's extra units (at most XPW each); XS: x (one token, K bf16) is staged in
// shared memory with the first burst and every B fragment / VE gather reads it there (m = 1 only)
template <int MT, int WK, int KU, int XW, int XS>
__global__ void __launch_bounds__((WK + XW) * 32, 1) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                          __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ ve,
                                                          float* __restrict__ ws, int* __restrict__ cnt,
                                                          int m, int N, int K, uint32_t base4, int S, int G, int GE) {
  constexpr int KB = KU * WK, XPW = 3, NT = (WK + XW) * 32;
  static_assert(!XS || MT == 1, "XS: one token tile");
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int c = blockIdx.x;
  const size_t sstride = (size_t)S * WK * 1536;            // one k-block step of the packed units
  const uint32_t sbase = s2u(smem);
  const uint32_t sx = sbase + (WK * KU + XW * XPW) * 1536;   // XS: x row 0
  if constexpr (XS) {
    for (int q = threadIdx.x; q < K / 8; q += NT) cp16(sx + q * 16, x + q * 8);
    commit();
  }
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  auto unit = [&](float (&acc)[MT][4], uint32_t sb, int kb) {
    uint4 u[3];
    u[0] = lds128(sb); u[1] = lds128(sb + 512); u[2] = lds128(sb + 1024);
#ifdef SV_ABL   // stream only: consume the unit, no x / decode / mma
    acc[0][0] += __uint_as_float((u[0].x ^ u[1].y ^ u[2].z) & 0x007FFFFFu);
    return;
#endif
    uint32_t a[16];
    decode(u, base4, a);
    uint32_t b[MT][8];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      uint4 x0, x1;
      if constexpr (XS) {
        const uint32_t q = sx + (kb * 64 + cc * 16) * 2;
        x0 = lds128(q); x1 = lds128(q + 16);
      } else {
        const __nv_bfloat16* q = x + trow[i] + kb * 64 + cc * 16;
        x0 = ldx(q); x1 = ldx(q + 8);
      }
      b[i][0] = x0.x; b[i][1] = x0.y; b[i][2] = x0.z; b[i][3] = x0.w;
      b[i][4] = x1.x; b[i][5] = x1.y; b[i][6] = x1.z; b[i][7] = x1.w;
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) mma16816(acc[i], a + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
  };
  auto xgather = [&](const __nv_bfloat16* xk0, int kbase, int t, uint32_t k) -> unsigned short {   // VE x value
    unsigned short v;
    if constexpr (XS) asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(sx + (uint32_t)(kbase * 64 + (int)k) * 2u) : "memory");
    else asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(xk0 + (size_t)t * K + k));
    return v;
  };
  auto vepass = [&](float (&acc)[MT][4], uint32_t vr, int kbase, auto sel) {   // VE pass, k relative to k-block kbase
    const int ne = __popc(__ballot_sync(0xffffffffu, lane < 16 && vr != 0xFFFFFFFFu));
    const uint32_t b7v = base4 & 0x7Fu;
    const __nv_bfloat16* xk0 = x + (size_t)kbase * 64;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne && sel(ra), vb = j0 + cc + 4 < ne && sel(rb);
      auto pairof = [&](uint32_t r) {
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t ww = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
        return ww | (nv << 16);
      };
      const uint32_t pa = pairof(ra), pb = pairof(rb);
      uint32_t A[4];
      A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
      A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
      A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
      A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
      const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int t = 8 * i + g;
        const unsigned short xa = (va && t < m) ? xgather(xk0, kbase, t, ka) : (unsigned short)0;
        const unsigned short xb = (vb && t < m) ? xgather(xk0, kbase, t, kbb) : (unsigned short)0;
        mma16816(acc[i], A, (uint32_t)xa | ((uint32_t)xa << 16), (uint32_t)xb | ((uint32_t)xb << 16));
      }
    }
  };
  if (warp >= WK) {
    // ---- extra warps: units j = xw + XW jj of extra strip e (k-blocks r + GE j); one contribution per warp ----
    const int xw = warp - WK, e = c / GE, r = c % GE;
    const int nx = (KB - r + GE - 1) / GE;                 // extra units of this CTA (>= XW)
    const uint32_t xs0 = sbase + (WK * KU + xw * XPW) * 1536 + lane * 16;
#pragma unroll
    for (int jj = 0; jj < XPW; jj++) {
      const int j = xw + XW * jj, kb = r + GE * j;
      if (j < nx) {
        const uint8_t* p = w + (size_t)(kb % KU) * sstride + ((size_t)(G + e) * WK + kb / KU) * 1536 + lane * 16;
        const uint32_t d = xs0 + jj * 1536;
        cp16(d, p); cp16(d + 512, p + 512); cp16(d + 1024, p + 1024);
      }
      commit();
    }
    if constexpr (XS) wait_group<XPW>();
    asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");   // x staged by every thread
#ifdef SV_XRET
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
#endif
    float accx[MT][4];
#pragma unroll
    for (int i = 0; i < MT; i++) accx[i][0] = accx[i][1] = accx[i][2] = accx[i][3] = 0.f;
#pragma unroll
    for (int jj = 0; jj < XPW; jj++) {
      const int j = xw + XW * jj, kb = r + GE * j;
      wait_upto<XPW>(XPW - 1 - jj);
      if (j < nx) {
        unit(accx, xs0 + jj * 1536, kb);
        const uint32_t vrx = lane < 16 ? ve[((size_t)(G + e) * WK + kb / KU) * 16 + lane] : 0xFFFFFFFFu;
        const int kin = kb % KU;
        vepass(accx, vrx, (kb / KU) * KU, [&](uint32_t rr) { return (int)(((rr >> 4) & 1023u) >> 6) == kin; });
      }
    }
#ifdef SV_NOPROTO
    if (accx[0][0] == 1.2345f) out[0] = __float2bfloat16_rn(accx[0][1]);
    return;
#endif
    float* we = ws + (size_t)e * 256;   // [16 rows][16 tokens]
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const int t = 8 * i + 2 * cc + (h & 1), row = g + 8 * (h >> 1);
        if (t < m) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(we + row * 16 + t), "f"(accx[i][h]) : "memory");
      }
    __threadfence();
    __syncwarp();   // every lane's red.add is ordered before lane 0's count
    int old = 0;
    if (lane == 0) old = atomicAdd(cnt + e, 1);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == GE * XW - 1) {   // the strip's last contribution: convert, store, re-zero
      __threadfence();
      for (int idx = lane; idx < 16 * m; idx += 32) {
        const int row = idx & 15, t = idx >> 4;
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(we + row * 16 + t) : "memory");
        out[(size_t)t * N + (size_t)(G + e) * 16 + row] = __float2bfloat16_rn(v);
        we[row * 16 + t] = 0.f;
      }
      __threadfence();
      if (lane == 0) cnt[e] = 0;
    }
    return;
  }
  // ---- main warps: strip c, k-blocks [warp KU, (warp + 1) KU), all KU units requested now ----
  const uint32_t slot0 = sbase + warp * KU * 1536 + lane * 16;
  {
    const uint8_t* p = w + ((size_t)c * WK + warp) * 1536 + lane * 16;
#pragma unroll
    for (int n = 0; n < KU; n++) {
      const uint32_t d = slot0 + n * 1536;
      cp16(d, p); cp16(d + 512, p + 512); cp16(d + 1024, p + 1024);
      commit();
      p += sstride;
    }
  }
  const uint32_t vr = lane < 16 ? ve[((size_t)c * WK + warp) * 16 + lane] : 0xFFFFFFFFu;
  if constexpr (XS) wait_group<KU>();
  if (XW > 0) asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
  for (int n = 0; n < KU; n++) {
    wait_upto<KU>(KU - 1 - n);
    unit(acc, slot0 + n * 1536, warp * KU + n);
  }
#ifndef SV_NOVE
  vepass(acc, vr, warp * KU, [](uint32_t) { return true; });
#endif
  // reduce the WK main warps through shared memory (their consumed unit slots)
  float4* r4 = (float4*)smem;
  asm volatile("bar.sync 2, %0;" :: "n"(WK * 32) : "memory");
#pragma unroll
  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  asm volatile("bar.sync 2, %0;" :: "n"(WK * 32) : "memory");
  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = c * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
}
}  // namespace sv

// w: rd units [KU][S WK][1536] (CS 1, WR 1); ve: plan_rd_ve records [S WK][16]; ws / cnt: zeroed fp32 [NE 256] / int [NE]
// G CTAs (main strips), GE = G / NE CTAs per extra strip (0: no extra strips, G = S)
void sv_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ve, torch::Tensor ws, torch::Tensor cnt,
            int64_t KB, int64_t base, int64_t MT, int64_t WK, int64_t G, int64_t GE, int64_t XW, int64_t XS) {
  const int m = x.size(0), K = x.size(1), N = out.size(1), S = N / 16;
  TORCH_CHECK(m <= 8 * MT && GE > 0 && G == GE * (S - G) && (!XS || m == 1), "sv: shape");
  TORCH_CHECK((KB - (GE - 1) + GE - 1) / GE >= XW && (KB + GE - 1) / GE <= 3 * XW, "sv: extra units per CTA vs XW");
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
#define SVL(mt, wk, ku, xw, xs)                                                                                      \
  if (MT == mt && WK == wk && KB == (int64_t)ku * wk && XW == xw && XS == xs) {                                      \
    auto kf = sv::kern<mt, wk, ku, xw, xs>;                                                                          \
    const int smem = (wk * ku + xw * 3) * 1536 + (xs ? K * 2 : 0);                                                   \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }       \
    kf<<<(unsigned)G, (wk + xw) * 32, smem, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), \
        (__nv_bfloat16*)out.data_ptr(), (const uint32_t*)ve.data_ptr(), (float*)ws.data_ptr(), (int*)cnt.data_ptr(), \
        m, N, K, b4, S, (int)G, (int)GE);                                                                           \
    return;                                                                                                          \
  }
#ifndef SV_LIST
#define SV_LIST(X) X(1, 16, 8, 4, 1) X(1, 16, 8, 4, 0) X(2, 16, 8, 4, 0)
#endif
  SV_LIST(SVL)
  TORCH_CHECK(false, "sv: no instantiation MT=", MT, " WK=", WK, " KB=", KB, " XW=", XW, " XS=", XS);
}
