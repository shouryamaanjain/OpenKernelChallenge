// Skinny kernel (m <= 8) on 12-bit losslessly compressed BF16 weights.
// One CTA per SM, 16 warps. A unit is 16 rows x 64 k (1536 B: low bytes of rows 0-7, rows 8-15, 4-bit codes).
// Warp w of a CTA handles units w, w+16, w+32, ... of the CTA's contiguous unit range, U at a time: it issues
// all loads of a batch, then decodes each unit into mma.sync A fragments and multiplies by x (B fragments
// loaded straight from global memory). Escapes (values outside the 16-octave window) are patched in the
// decoded registers from per-warp records (the true high byte), so the math is exact with no correction pass.
// Per-warp partial sums go to shared-memory slots and are summed once at the end. In SPLIT mode CTAs own
// contiguous unit ranges that may cut strips; cut strips are reduced in an FP32 workspace (red.add), and the
// CTA that completes a strip (by unit count) converts it and re-zeroes the workspace.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sk12 {
__device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

constexpr int NW = 16, RS = 20, SEGF = 8 * RS;

// T: units in the layer (strips << kbs). KB = k-blocks per strip (power of two); ROUTER: k-block kb holds
// hi (even) or lo (odd) of x k-block kb >> 1, with its own exponent base.
template <int U, int MAXSEG, bool SPLIT, bool ROUTER, int CL>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
     const uint32_t* __restrict__ esc, float* __restrict__ ws, int* __restrict__ cnt,
     int m, int T, int kbs, int K, int N, uint32_t base4, uint32_t base4b, long long* dbg) {
  __shared__ float slots[NW][MAXSEG][SEGF];
  __shared__ float sums[MAXSEG][8][16];
  const int G = gridDim.x, c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  int beg, end;
  __shared__ __align__(8) uint64_t cbar;
  __shared__ float recv[CL > 1 ? CL : 1][8][16];
  if (CL > 1) {
    const int KBc = 1 << kbs, part = c % CL, strip = c / CL;
    beg = strip * KBc + part * (KBc / CL);
    end = beg + KBc / CL;
  } else if (SPLIT) {
    beg = (int)(((long long)c * T) / G);
    end = (int)(((long long)(c + 1) * T) / G);
  } else {
    const int S = T >> kbs, q = S / G, R = S % G;
    const int s0 = c * q + min(c, R), ns = q + (c < R);
    beg = s0 << kbs;
    end = (s0 + ns) << kbs;
  }
  const int cntu = end - beg;
  if (CL > 1 && threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(CL - 1));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#define TSTAMP(k) if (dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); dbg[((size_t)c * 16 + warp) * 8 + (k)] = t_; }
  if (lane == 0) TSTAMP(0)
  const uint32_t* er = esc + ((size_t)c * NW + warp) * 64;
  uint32_t rec0, rec1;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(rec0) : "l"(er + lane));
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(rec1) : "l"(er + 32 + lane));
  const int g = lane >> 2, cc = lane & 3;
  const int tok = g < m ? g : m - 1;
  const __nv_bfloat16* xrow = x + (size_t)tok * K + cc * 16;
  const int strip0 = beg >> kbs;
  float* myslot = &slots[warp][0][0];
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  int cur = -1;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  auto flush = [&](int seg) {
    if (cur >= 0) {
      float* sl = myslot + cur * SEGF;
      sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
    }
    for (int z = cur + 1; z < seg; z++) {
      float* sl = myslot + z * SEGF;
      sl[o0] = 0.f; sl[o1] = 0.f; sl[o0 + 8] = 0.f; sl[o1 + 8] = 0.f;
    }
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
    cur = seg;
  };
  uint32_t rnext = 0xFFFFFFFFu;
  int eidx = 0;
  for (int j = 0;; j++) {
    const int ib = warp + NW * U * j;
    if (ib >= cntu) break;
    uint4 wb[U][3], xb[U][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = ib + NW * u;
      if (i < cntu) {
        const uint8_t* p = w + (size_t)(beg + i) * 1536 + lane * 16;
        wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
        const int kb = (beg + i) & (KB - 1);
        const int xk = ROUTER ? (kb >> 1) : kb;
        xb[u][0] = ldg_x(xrow + xk * 64); xb[u][1] = ldg_x(xrow + xk * 64 + 8);
      }
    }
    if (j == 0) {
      if (lane == 0) TSTAMP(1)
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
      if (lane == 0) TSTAMP(2)
      if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = ib + NW * u;
      if (i < cntu) {
        const int seg = ((beg + i) >> kbs) - strip0;
        if (seg != cur) flush(seg);
        uint32_t b4 = base4;
        if (ROUTER) b4 = ((beg + i) & 1) ? base4b : base4;
        uint32_t a[16];
        const uint32_t lg[4] = {wb[u][0].x, wb[u][0].y, wb[u][0].z, wb[u][0].w};
        const uint32_t lg8[4] = {wb[u][1].x, wb[u][1].y, wb[u][1].z, wb[u][1].w};
        const uint32_t cw[4] = {wb[u][2].x, wb[u][2].y, wb[u][2].z, wb[u][2].w};
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
          const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
          a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
          a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
          a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
          a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
        }
        const uint32_t n = (uint32_t)(U * j + u);
        if ((rnext & 0xFFu) == n) {
          do {
            if (lane == (int)((rnext >> 8) & 31)) {
              const int e = (rnext >> 13) & 31;
              const uint32_t hb = rnext >> 18;
              const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
              const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
              for (int q = 0; q < 16; q++)
                if ((e >> 1) == q) a[q] = (a[q] & msk) | val;
            }
            eidx++;
            rnext = __shfl_sync(0xffffffffu, eidx < 32 ? rec0 : rec1, eidx & 31);
          } while ((rnext & 0xFFu) == n);
        }
        const uint32_t xw[8] = {xb[u][0].x, xb[u][0].y, xb[u][0].z, xb[u][0].w, xb[u][1].x, xb[u][1].y, xb[u][1].z, xb[u][1].w};
#pragma unroll
        for (int s = 0; s < 4; s++) mma16816(acc, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
        if (j == 0 && u == 0 && lane == 0) TSTAMP(3)
      }
    }
  }
  if (lane == 0) TSTAMP(4)
  const int nseg = ((end - 1) >> kbs) - strip0 + 1;
  flush(nseg);
  __syncthreads();
  if (lane == 0) TSTAMP(5)
  const int mo = m * 16;
  for (int o = threadIdx.x; o < nseg * mo; o += 512) {
    const int sg = o / mo, rem = o - sg * mo, t = rem >> 4, r = rem & 15;
    float v = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) v += slots[ww][sg][t * RS + r];
    const int strip = strip0 + sg;
    const int lo = max(beg, strip << kbs), hi = min(end, (strip + 1) << kbs);
    if (CL > 1) {
      sums[0][t][r] = v;
    } else if (!SPLIT || hi - lo == KB) {
      if (ROUTER) ((float*)out)[(size_t)t * N + strip * 16 + r] = v;
      else ((__nv_bfloat16*)out)[(size_t)t * N + strip * 16 + r] = __float2bfloat16(v);
    } else {
      sums[sg][t][r] = v;
    }
  }
  if (lane == 0) TSTAMP(6)
  if (CL > 1) {
    const int part = c % CL, strip = c / CL;
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (part != 0) {
      if (warp == 0) {
        const uint32_t lrecv = (uint32_t)__cvta_generic_to_shared(&recv[part][0][0]);
        uint32_t rrecv, rbar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rrecv) : "r"(lrecv), "r"(0));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0));
        for (int o = lane; o < m * 16; o += 32) {
          const float v = sums[0][o >> 4][o & 15];
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rrecv + o * 4), "f"(v) : "memory");
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rbar) : "memory");
      }
    } else {
      if (warp == 0) {
        asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0) : "memory");
        for (int o = lane; o < m * 16; o += 32) {
          const int t = o >> 4, r = o & 15;
          float v = sums[0][t][r];
#pragma unroll
          for (int q = 1; q < CL; q++) v += recv[q][t][r];
          if (ROUTER) ((float*)out)[(size_t)t * N + strip * 16 + r] = v;
          else ((__nv_bfloat16*)out)[(size_t)t * N + strip * 16 + r] = __float2bfloat16(v);
        }
      }
    }
    return;
  }
  if (SPLIT) {
    __syncthreads();
    // warp sg handles cut segment sg (at most the first and the last are cut)
    if (warp < nseg && (warp == 0 || warp == nseg - 1)) {
      const int sg = warp, strip = strip0 + sg;
      const int lo = max(beg, strip << kbs), hi = min(end, (strip + 1) << kbs);
      if (hi - lo < KB) {
        const int t = lane >> 2, r4 = (lane & 3) * 4;
        float* wp = ws + ((size_t)strip * 8 + t) * 16 + r4;
        if (t < m) red_v4(wp, sums[sg][t][r4], sums[sg][t][r4 + 1], sums[sg][t][r4 + 2], sums[sg][t][r4 + 3]);
        __threadfence();
        __syncwarp();
        int last = 0;
        if (lane == 0) last = (atomicAdd(&cnt[strip], hi - lo) + (hi - lo) == KB);
        last = __shfl_sync(0xffffffffu, last, 0);
        if (last) {
          __threadfence();
          if (t < m) {
            const float4 v = __ldcg((const float4*)wp);
            if (ROUTER) {
              *(float4*)((float*)out + (size_t)t * N + strip * 16 + r4) = v;
            } else {
              __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
              uint2 pk = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
              *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + strip * 16 + r4) = pk;
            }
            __stcg((float4*)wp, make_float4(0.f, 0.f, 0.f, 0.f));
          }
          if (lane == 0) { cnt[strip] = 0; }
        }
      }
    }
  }
}
}  // namespace sk12

void sk12_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt,
              int64_t T, int64_t KB, int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t split, int64_t router, int64_t clus, torch::Tensor dbg) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  float* wsp = ws.data_ptr<float>();
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  int* cp = cnt.data_ptr<int>();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK12(u, ms, sp, ro, cl)                                                                                  \
  if (U == u && maxseg == ms && split == sp && router == ro && cl_ == cl) {                                        \
    auto kf = sk12::kern<u, ms, sp, ro, cl>;                                                                     \
    if (cl > 1) {                                                                                                \
      cudaLaunchConfig_t lc = {};                                                                                \
      lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0; lc.stream = st;          \
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                 \
      at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                      \
      lc.attrs = at; lc.numAttrs = 1;                                                                            \
      cudaLaunchKernelEx(&lc, kf, wp, xp, out.data_ptr(), ep, wsp, cp, m, (int)T, kbs, K, N, b4, b4b, dp);       \
    } else {                                                                                                     \
      kf<<<(int)G, 512, 0, st>>>(wp, xp, out.data_ptr(), ep, wsp, cp, m, (int)T, kbs, K, N, b4, b4b, dp);         \
    }                                                                                                            \
    return;                                                                                                      \
  }
  const int cl_ = (int)clus;
  SK12(2, 2, false, false, 0) SK12(4, 2, false, false, 0) SK12(2, 4, false, false, 0) SK12(4, 4, false, false, 0)
  SK12(4, 1, false, false, 0) SK12(2, 1, false, false, 0) SK12(4, 3, false, false, 0)
  SK12(2, 3, true, false, 0) SK12(4, 3, true, false, 0) SK12(2, 2, true, false, 0) SK12(4, 2, true, false, 0)
  SK12(2, 2, true, true, 0) SK12(4, 2, true, true, 0)
  SK12(4, 1, false, true, 4) SK12(2, 1, false, true, 4) SK12(4, 1, false, true, 8) SK12(2, 1, false, true, 8)
  SK12(4, 1, false, true, 2) SK12(4, 1, false, false, 2) SK12(4, 1, false, false, 4)
  TORCH_CHECK(false, "sk12: no instantiation for U=", U, " maxseg=", maxseg, " split=", split, " router=", router);
}
