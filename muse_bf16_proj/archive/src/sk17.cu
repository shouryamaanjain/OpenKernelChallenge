// Medium-m kernel (m <= 32) on 12-bit compressed BF16 weights (perm k layout).
// CTA = (group of SPC strips, K part); a cluster of CL CTAs covers the K parts of a strip group and reduces over
// distributed shared memory. Warp w owns the K part's k-blocks w, w+NW, ...; for each it streams the SPC units
// (one per strip) and the x fragments of the k-block through its own cp.async rings (each lane copies what it reads).
// The inner loop runs per 16-k step: x fragments of the step (NT n-tiles), then for each strip the step's weights
// are decoded from shared memory and multiplied, so SPC strips' accumulators fit in registers (x reused SPC times).
// Escapes: exact correction mma (+w*x, -v*x) from per-warp records copied with the first group.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sk17 {
#define DEV __device__ __forceinline__
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int MT, int SPC, int R, int XR, int NW>
struct Geo {
  static constexpr int NT = MT / 8;
  static constexpr int XSL = NT * 1024;                   // x slot: [n-tile][lane][32 B]
  static constexpr int WARP = R * SPC * 1536 + XR * XSL + 512;  // per-warp rings (R k-blocks of SPC units) + records
  static constexpr int RS = MT + 4;
  static constexpr int RED = NW * SPC * 16 * RS * 4;      // per-warp partials (aliases the rings after the loop)
  static constexpr int SUMS = SPC * 16 * MT * 4;          // CTA sums (cluster reduction source)
  static constexpr int SMEM = ((NW * WARP > RED) ? NW * WARP : RED) + SUMS;
};

template <int MT, int SPC, int R, int XR, int NW, int CL, bool ROUTER>
__global__ void __launch_bounds__(NW * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out, const uint32_t* __restrict__ esc,
     int m, int kbs, int K, int N, uint32_t base4, uint32_t base4b) {
  using GG = Geo<MT, SPC, R, XR, NW>;
  constexpr int NT = GG::NT;
  extern __shared__ __align__(16) unsigned char smem[];
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int grp = c / CL, kp = c % CL;
  const int KB = 1 << kbs, KBc = KB / CL, kb0 = kp * KBc;
  const int nj = KBc / NW;                    // k-blocks of this warp
  const int nu = nj * SPC;
  const int g = lane >> 2, cc = lane & 3;
  const uint32_t wbase = (uint32_t)__cvta_generic_to_shared(smem) + warp * GG::WARP;
  const uint32_t wring = wbase, xring = wbase + R * SPC * 1536, recs = wbase + R * SPC * 1536 + XR * GG::XSL;
  float* red = (float*)smem;
  float* sums = (float*)(smem + ((NW * GG::WARP > GG::RED) ? NW * GG::WARP : GG::RED));
  const uint8_t* wl = w + ((size_t)(grp * SPC) * KB + kb0 + warp) * 1536 + lane * 16;
  cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
  auto issue = [&](int n) {
    const int j = n / SPC, s = n - j * SPC;
    const uint32_t sb = wring + ((j % R) * SPC + s) * 1536;
    const uint8_t* q = wl + ((size_t)s * KB + NW * j) * 1536;
    cp16(sb + lane * 16, q); cp16(sb + 512 + lane * 16, q + 512); cp16(sb + 1024 + lane * 16, q + 1024);
    if (s == 0) {
      const int kb = kb0 + warp + NW * j;
      const int xk = ROUTER ? (kb >> 1) : kb;
      const uint32_t xs = xring + (j % XR) * GG::XSL + lane * 32;
#pragma unroll
      for (int i = 0; i < NT; i++) {
        const int t = 8 * i + g;
        if (t < m) {
          const __nv_bfloat16* xp = x + (size_t)t * K + xk * 64 + cc * 16;
          cp16(xs + i * 1024, xp); cp16(xs + i * 1024 + 16, xp + 8);
        }
      }
    }
  };
  // groups are committed per k-block (SPC units + x): R counts k-blocks in flight
#pragma unroll
  for (int j = 0; j < R; j++) {
    if (j < nj)
#pragma unroll
      for (int s = 0; s < SPC; s++) issue(j * SPC + s);
    cp_commit();
  }
  float acc[SPC][NT][4];
#pragma unroll
  for (int s = 0; s < SPC; s++)
#pragma unroll
    for (int i = 0; i < NT; i++) acc[s][i][0] = acc[s][i][1] = acc[s][i][2] = acc[s][i][3] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  for (int j = 0; j < nj; j++) {
    cp_wait<R - 1>();
    if (j == 0) {
      rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    uint32_t b4 = base4;
    if (ROUTER) b4 = ((kb0 + warp + NW * j) & 1) ? base4b : base4;
    const uint32_t xs = xring + (j % XR) * GG::XSL + lane * 32;
#pragma unroll
    for (int st = 0; st < 4; st++) {
      uint32_t xb[NT][2];
#pragma unroll
      for (int i = 0; i < NT; i++) { const uint2 v = lds64(xs + i * 1024 + st * 8); xb[i][0] = v.x; xb[i][1] = v.y; }
#pragma unroll
      for (int s = 0; s < SPC; s++) {
        const uint32_t ub = wring + ((j % R) * SPC + s) * 1536 + lane * 16 + st * 4;
        const uint32_t lg = lds32(ub), lg8 = lds32(ub + 512), cw = lds32(ub + 1024);
        const uint32_t hg = (cw & 0x07070707u) + b4 + ((cw & 0x08080808u) << 4);
        const uint32_t hg8 = ((cw >> 4) & 0x07070707u) + b4 + (cw & 0x80808080u);
        const uint32_t a0 = prmt(lg, hg, 0x5140), a1 = prmt(lg8, hg8, 0x5140), a2 = prmt(lg, hg, 0x7362), a3 = prmt(lg8, hg8, 0x7362);
#pragma unroll
        for (int i = 0; i < NT; i++) mma16816(acc[s][i], a0, a1, a2, a3, xb[i][0], xb[i][1]);
        // escapes of (unit j*SPC + s, step st)
        const uint32_t n = (uint32_t)(j * SPC + s);
        while ((rnext & 0xFFu) == n && (((rnext >> 13) & 31) >> 3) == (uint32_t)st) {
          const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
          const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, q = (e >> 1) & 3, h = e & 1;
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
            mma16816(acc[s][i], aw[0], aw[1], aw[2], aw[3], xb[i][0], xb[i][1]);
            mma16816(acc[s][i], av[0], av[1], av[2], av[3], xb[i][0], xb[i][1]);
          }
          eidx++;
          rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
        }
      }
    }
    __syncwarp();
    if (j + R < nj)
#pragma unroll
      for (int s = 0; s < SPC; s++) issue((j + R) * SPC + s);
    cp_commit();
  }
  constexpr int RS = GG::RS;
  __syncthreads();   // red aliases the rings
#pragma unroll
  for (int s = 0; s < SPC; s++) {
    float* rw = red + (warp * SPC + s) * 16 * RS;
#pragma unroll
    for (int i = 0; i < NT; i++) {
      const int t = 8 * i + 2 * cc;
      *(float2*)&rw[g * RS + t] = make_float2(acc[s][i][0], acc[s][i][1]);
      *(float2*)&rw[(g + 8) * RS + t] = make_float2(acc[s][i][2], acc[s][i][3]);
    }
  }
  __syncthreads();
  const int ncol = SPC * 16;
  // CTA sums -> sums[t][col] (all MT tokens) ; CL == 1 writes the output directly
  for (int o = threadIdx.x; o < MT * (ncol / 2); o += NW * 32) {
    const int t = o / (ncol / 2), cp2 = (o - t * (ncol / 2)) * 2;
    const int s = cp2 >> 4, r = cp2 & 15;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) {
      const float* rw = red + (ww * SPC + s) * 16 * RS;
      v0 += rw[r * RS + t]; v1 += rw[(r + 1) * RS + t];
    }
    if (CL == 1) {
      if (t < m) {
        const size_t oi = (size_t)t * N + grp * ncol + cp2;
        if (ROUTER) *(float2*)((float*)out + oi) = make_float2(v0, v1);
        else *(__nv_bfloat162*)((__nv_bfloat16*)out + oi) = __floats2bfloat162_rn(v0, v1);
      }
    } else {
      *(float2*)&sums[t * ncol + cp2] = make_float2(v0, v1);
    }
  }
  if (CL > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (kp == 0) {
      uint32_t rs[CL];
      const uint32_t ls = (uint32_t)__cvta_generic_to_shared(sums);
#pragma unroll
      for (int q = 1; q < CL; q++) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rs[q]) : "r"(ls), "r"(q));
      for (int o = threadIdx.x; o < m * (ncol / 2); o += NW * 32) {
        const int t = o / (ncol / 2), cp2 = (o - t * (ncol / 2)) * 2;
        float2 v = *(const float2*)&sums[t * ncol + cp2];
#pragma unroll
        for (int q = 1; q < CL; q++) {
          float2 u;
          asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(u.x), "=f"(u.y) : "r"(rs[q] + (uint32_t)(t * ncol + cp2) * 4) : "memory");
          v.x += u.x; v.y += u.y;
        }
        const size_t oi = (size_t)t * N + grp * ncol + cp2;
        if (ROUTER) *(float2*)((float*)out + oi) = v;
        else *(__nv_bfloat162*)((__nv_bfloat16*)out + oi) = __floats2bfloat162_rn(v.x, v.y);
      }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}
}  // namespace sk17

void sk17_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t NWa, int64_t CL, int64_t router) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int G = N / 16 / (int)SPC * (int)CL;
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK17(mt, spc, r, xr, nw, cl, ro)                                                                   \
  if (MT == mt && SPC == spc && R == r && NWa == nw && CL == cl && router == ro) {                         \
    using GG = sk17::Geo<mt, spc, r, xr, nw>;                                                              \
    auto kf = sk17::kern<mt, spc, r, xr, nw, cl, ro>;                                                      \
    static bool init = false;                                                                              \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; } \
    cudaLaunchConfig_t lc = {};                                                                            \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(nw * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                             \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                  \
    lc.attrs = at; lc.numAttrs = 1;                                                                        \
    cudaLaunchKernelEx(&lc, kf, wp, xp, out.data_ptr(), ep, m, kbs, K, N, b4, b4b);                         \
    return;                                                                                                \
  }
  // R = k-blocks in flight per warp (each = SPC units + x); XR = x ring slots (>= R)
  SK17(32, 4, 2, 2, 8, 2, false) SK17(32, 2, 3, 3, 8, 2, false) SK17(32, 4, 2, 2, 8, 1, false) SK17(32, 2, 3, 3, 8, 1, false)
  SK17(16, 4, 2, 2, 8, 2, false) SK17(16, 2, 2, 2, 16, 2, false) SK17(16, 4, 3, 3, 8, 2, false) SK17(16, 2, 2, 2, 16, 1, false)
  TORCH_CHECK(false, "sk17: no instantiation MT=", MT, " SPC=", SPC, " R=", R, " NW=", NWa, " CL=", CL, " router=", router);
}
