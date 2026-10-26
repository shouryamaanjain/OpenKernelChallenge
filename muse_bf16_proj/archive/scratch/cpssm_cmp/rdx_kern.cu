// Bisect copy of rd::kern (src/rd.cu) with extra switches V (CS = 1 only, no cluster path):
//   V & 1  escape-first: an order point right after the escape-record load, so ptxas issues it before the W / x
//          prologue burst (in rd it lands after the burst and unit 0 waits for it)
//   V & 2  4-byte escape entries in the public CPSSM format (seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7),
//          one LDG.32 per lane, XOR patch of the decoded high byte (rd: 16-byte slots, half-word replace)
//   V & 4  prologue W cp.async of both units before any x load (rd interleaves x / W)
//   V & 8  runtime unit count, outer loop #pragma unroll 1 without the per-slot break (needs nu % ST == 0)
//   KUC    > 0: compile-time unit count, outer loop #pragma unroll 1 (no break); 0 = runtime nu
namespace rdx {
using rd::ldx; using rd::lde; using rd::prmt; using rd::mma16816; using rd::order_point;
DEV uint32_t lde32(const uint32_t* p) {
  uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB, int CP, int V, int KUC>
__global__ void __launch_bounds__(WK * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                int m, int N, int K, int KB, uint32_t base4) {
  static_assert(S == 1 && D9 == 1 && XJ == 0, "bisect copy: S = 1, d9, no XJ");
  constexpr bool EF = V & 1, E4 = V & 2, WFIRST = V & 4;
  extern __shared__ __align__(16) float red[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x * RT;
  const int KBc = KB;
  const int u0 = (warp * KBc) / WK, nu = KUC ? KUC : ((warp + 1) * KBc) / WK - u0;
  uint4 er = make_uint4(0, 0, 0, 0);
  uint32_t e4 = 0xFFFFFFFFu;
  if constexpr (E4) e4 = lde32(esc + ((size_t)blockIdx.x * WK + warp) * 32 + lane);
  else er = lde(esc + (((size_t)blockIdx.x * WK + warp) * 32 + lane) * 4);
  if constexpr (EF) order_point(m);
  const size_t sstride = (size_t)gridDim.x * WK * RT * 1536;
  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * RT * 1536 + lane * 16;
  const __nv_bfloat16* xl = x + (size_t)u0 * 64 + cc * 16;
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  uint4 wv[ST][RT][3];
  uint4 xv[ST][MT][2];
  auto loadx = [&](int slot, int n) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = xl + trow[i] + n * 64;
      xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
    }
  };
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(red) + WK * RT * MT * 32 * 16 + warp * CP * RT * 1536;
  auto issue_w = [&](int n) {
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint8_t* p = wl + (size_t)n * sstride + r * 1536;
      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * 1536 + lane * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
    }
  };
  auto load = [&](int slot, int n) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint8_t* p = wl + (size_t)n * sstride + r * 1536;
        wv[slot][r][0] = rd::ldw(p); wv[slot][r][1] = rd::ldw(p + 512); wv[slot][r][2] = rd::ldw(p + 1024);
      }
    }
    loadx(slot, n);
  };
  if constexpr (CP > 0) {
#pragma unroll
    for (int c = 0; c < CP; c++) {
      if (c < nu) issue_w(c);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if constexpr (WFIRST) order_point(m);
  }
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < nu) load(s, s);
  order_point(m);
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  uint32_t rnext = E4 ? __shfl_sync(0xffffffffu, e4, 0) : __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
  auto step = [&](const int s, const int n) {
    if constexpr (CP > 0) {
      asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint32_t sb = ring + ((n % CP) * RT + r) * 1536 + lane * 16;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][0].x), "=r"(wv[s][r][0].y), "=r"(wv[s][r][0].z), "=r"(wv[s][r][0].w) : "r"(sb) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][1].x), "=r"(wv[s][r][1].y), "=r"(wv[s][r][1].z), "=r"(wv[s][r][1].w) : "r"(sb + 512) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][2].x), "=r"(wv[s][r][2].y), "=r"(wv[s][r][2].z), "=r"(wv[s][r][2].w) : "r"(sb + 1024) : "memory");
      }
    }
    uint32_t a[RT][16];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint32_t lg[4] = {wv[s][r][0].x, wv[s][r][0].y, wv[s][r][0].z, wv[s][r][0].w};
      const uint32_t lg8[4] = {wv[s][r][1].x, wv[s][r][1].y, wv[s][r][1].z, wv[s][r][1].w};
      const uint32_t cw[4] = {wv[s][r][2].x, wv[s][r][2].y, wv[s][r][2].z, wv[s][r][2].w};
#pragma unroll
      for (int st = 0; st < 4; st++) {
        const uint32_t hg = (cw[st] & 0x87878787u) + base4;
        const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        a[r][4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[r][4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[r][4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[r][4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
    }
    uint32_t b[MT][8];
#pragma unroll
    for (int i = 0; i < MT; i++) {
      b[i][0] = xv[s][i][0].x; b[i][1] = xv[s][i][0].y; b[i][2] = xv[s][i][0].z; b[i][3] = xv[s][i][0].w;
      b[i][4] = xv[s][i][1].x; b[i][5] = xv[s][i][1].y; b[i][6] = xv[s][i][1].z; b[i][7] = xv[s][i][1].w;
    }
    if constexpr (CP > 0) {
      if (n + CP < nu) issue_w(n + CP);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if (n + ST < nu) load(s, n + ST);
    order_point(m);
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint32_t useq = (uint32_t)(n * RT + r);
      if constexpr (E4) {
        if ((rnext >> 18) == useq) {
          do {
            if (lane == (int)((rnext >> 13) & 31u)) {
              const uint32_t reg = (rnext >> 8) & 31u, xr = (rnext & 0x7Fu) << (8 + ((rnext >> 7) & 1u) * 16);
#pragma unroll
              for (int q2 = 0; q2 < 16; q2++) if (reg == (uint32_t)q2) a[r][q2] ^= xr;
            }
            ++eidx;
            rnext = eidx < 32 ? __shfl_sync(0xffffffffu, e4, eidx) : 0xFFFFFFFFu;
          } while ((rnext >> 18) == useq);
        }
      } else {
        while ((rnext & 0xFFu) == useq) {
          const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;
          const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
          const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
          if (lane == L) {
#pragma unroll
            for (int q2 = 0; q2 < 16; q2++)
              if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[r][q2] & 0xFFFF0000u) | wvv);
          }
          eidx++;
          rnext = eidx < 32 ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
        }
      }
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int r = 0; r < RT; r++)
#pragma unroll
        for (int i = 0; i < MT; i++) mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
  };
  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC");
#pragma unroll 1
    for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) step(s, n0 + s);
    }
  } else if constexpr ((V & 8) != 0) {
#pragma unroll 1
    for (int n0 = 0; n0 < nu; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) step(s, n0 + s);
    }
  } else {
    for (int n0 = 0; n0 < nu; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) {
        if (n0 + s >= nu) break;
        step(s, n0 + s);
      }
    }
  }
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  float4* r4 = (float4*)red;
  constexpr int NI = RT * MT * 32;
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) r4[warp * NI + (r * MT + i) * 32 + lane] = make_float4(acc[r][i][0], acc[r][i][1], acc[r][i][2], acc[r][i][3]);
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
}
}  // namespace rdx
