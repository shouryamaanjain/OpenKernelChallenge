// Skinny kernel (m <= 8) on 12-bit losslessly compressed BF16 weights.
// A unit is 16 rows x 64 k (1536 B: low bytes of rows 0-7, rows 8-15, then 4-bit codes; "perm" k order: lane
// (g, c) holds k 16c..16c+15 of rows g and g+8). One CTA (16 warps) per SM. Warp w of a CTA handles units
// w, w+16, w+32, ... of the CTA's contiguous unit range, U at a time: it issues the batch's x and weight loads,
// then decodes each unit into mma.sync A fragments (x is the B operand, read straight from global memory).
// Escapes (values outside the 16-octave window of the 4-bit code) get their true high byte patched into the
// decoded registers from per-warp records, so the products use the exact weights.
// WHOLE mode: CTA c owns strips [c*spc, (c+1)*spc). Per-warp partial sums go to shared-memory slots and are
// summed once at the end. CLUSTER mode (router): a cluster of CL CTAs splits one strip's k-blocks; ranks push
// their sums into rank 0's shared memory (DSMEM) and rank 0 writes the strip.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sk14 {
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
__device__ __forceinline__ uint32_t ldg_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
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

constexpr int NW = 16, RS = 20, SEGF = 8 * RS;

// KB = k-blocks per strip (power of two, 1 << kbs). spc: strips per CTA (WHOLE). ROUTER: k-block kb holds hi (even)
// or lo (odd) of x k-block kb >> 1, each with its own exponent base.
template <int U, int MAXSEG, bool ROUTER, int CL, bool SEGB, int ABL = 0>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
     const uint32_t* __restrict__ esc, int m, int spc, int kbs, int K, int N, uint32_t base4, uint32_t base4b,
     long long* dbg) {
  // Requirements (checked on the host): units per CTA = nb * 16 * U; SEGB: KB == 16 and spc == U (one batch, unit u of
  // a warp is in segment u); otherwise 16 * U divides KB, so a batch never straddles two strips.
  __shared__ __align__(16) float slots[NW][MAXSEG][SEGF];
  __shared__ __align__(16) float sums[8][MAXSEG * 16];
  __shared__ float recv[CL > 1 ? CL : 1][8][16];
  __shared__ __align__(8) uint64_t cbar;
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int beg = CL > 1 ? (c / CL) * KB + (c % CL) * (KB / CL) : (c * spc) << kbs;
  const int cntu = CL > 1 ? KB / CL : spc << kbs;
  const uint32_t* er = esc + ((size_t)c * NW + warp) * 64;
  const uint32_t rec0 = ldg_u32(er + lane), rec1 = ldg_u32(er + 32 + lane);  // record word0 / word1 (low byte)
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xrow = x + (size_t)(g < m ? g : m - 1) * K + cc * 16;
  const uint8_t* wl = w + (size_t)(beg + warp) * 1536 + lane * 16;
  const int kb0 = (beg + warp) & (KB - 1);
  long long tsv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define TSTAMP(k) if (dbg) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tsv[k])); }
  TSTAMP(0)
  const int strip0 = beg >> kbs;
  float* myslot = &slots[warp][0][0];
  float acc[SEGB ? U : 1][4];
#pragma unroll
  for (int u = 0; u < (SEGB ? U : 1); u++) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
  int cur = 0;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  uint32_t rnext = 0xFFFFFFFFu;
  int eidx = 0;
  const int nb = cntu / (NW * U);
  for (int j = 0; j < nb; j++) {
    uint4 wb[U][3], xb[U][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int kb = (kb0 + NW * (U * j + u)) & (KB - 1);
      const __nv_bfloat16* xp = xrow + (ROUTER ? (kb >> 1) : kb) * 64;
      if (ABL & 2) { xb[u][0] = make_uint4(kb, 0, 0, 0); xb[u][1] = make_uint4(0, kb, 0, 0); }
      else { xb[u][0] = ldg_x(xp); xb[u][1] = ldg_x(xp + 8); }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint8_t* p = wl + (size_t)(NW * (U * j + u)) * 1536;
      wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
    }
    if (j == 0) {
      TSTAMP(1)
      if (CL > 1 && threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(CL - 1));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    if (!SEGB && MAXSEG > 1) {
      const int seg = (warp + NW * U * j) >> kbs;
      if (seg != cur) {
        float* sl = myslot + cur * SEGF;
        sl[o0] = acc[0][0]; sl[o1] = acc[0][1]; sl[o0 + 8] = acc[0][2]; sl[o1 + 8] = acc[0][3];
        acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
        cur = seg;
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      uint32_t b4 = base4;
      if (ROUTER) b4 = ((kb0 + NW * (U * j + u)) & 1) ? base4b : base4;
      uint32_t a[16];
      const uint32_t lg[4] = {wb[u][0].x, wb[u][0].y, wb[u][0].z, wb[u][0].w};
      const uint32_t lg8[4] = {wb[u][1].x, wb[u][1].y, wb[u][1].z, wb[u][1].w};
      const uint32_t cw[4] = {wb[u][2].x, wb[u][2].y, wb[u][2].z, wb[u][2].w};
#pragma unroll
      for (int s = 0; s < 4; s++) {
        if (ABL & 4) { a[4 * s] = lg[s]; a[4 * s + 1] = lg8[s]; a[4 * s + 2] = cw[s]; a[4 * s + 3] = lg[s] ^ cw[s]; continue; }
        const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
        const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
        a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
      const uint32_t xw[8] = {xb[u][0].x, xb[u][0].y, xb[u][0].z, xb[u][0].w, xb[u][1].x, xb[u][1].y, xb[u][1].z, xb[u][1].w};
      float* ac = acc[SEGB ? u : 0];
#pragma unroll
      for (int s = 0; s < 4; s++) mma16816(ac, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
      if (j == 0 && u == 0) TSTAMP(2)
    }
    // escapes in this batch: exact corrections acc += w*x - v*x (two mma with one nonzero A element)
    if (!(ABL & 1)) {
      while ((rnext & 0xFFu) < (uint32_t)(U * (j + 1))) {
        const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx);
        const int uu = (int)(r0 & 0xFFu) - U * j;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
        const uint32_t hb = (r0 >> 18) & 0xFFu;
        uint32_t bb4 = base4;
        if (ROUTER) bb4 = ((kb0 + NW * (U * j + uu)) & 1) ? base4b : base4;
        const uint32_t wv = (hb << 8) | (lbv & 0xFFu);
        const uint32_t nv = ((((hb & 0x80u) | (bb4 & 0x7Fu)) << 8) | (lbv & 0xFFu)) ^ 0x8000u;
        uint32_t b0 = 0, b1 = 0;
#pragma unroll
        for (int u2 = 0; u2 < U; u2++) {
          const uint32_t xw2[8] = {xb[u2][0].x, xb[u2][0].y, xb[u2][0].z, xb[u2][0].w, xb[u2][1].x, xb[u2][1].y, xb[u2][1].z, xb[u2][1].w};
#pragma unroll
          for (int s2 = 0; s2 < 4; s2++)
            if (u2 == uu && s2 == sq) { b0 = xw2[2 * s2]; b1 = xw2[2 * s2 + 1]; }
        }
        uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 4; q2++)
            if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
        }
        float tmp[4] = {0.f, 0.f, 0.f, 0.f};
        mma16816(tmp, aw[0], aw[1], aw[2], aw[3], b0, b1);
        mma16816(tmp, av[0], av[1], av[2], av[3], b0, b1);
#pragma unroll
        for (int u2 = 0; u2 < (SEGB ? U : 1); u2++)
          if (!SEGB || u2 == uu) { acc[u2][0] += tmp[0]; acc[u2][1] += tmp[1]; acc[u2][2] += tmp[2]; acc[u2][3] += tmp[3]; }
        eidx++;
        rnext = __shfl_sync(0xffffffffu, rec0, eidx & 31);
        if (eidx >= 32) rnext = 0xFFFFFFFFu;
      }
    }
  }
  TSTAMP(3)
  if (ABL & 8) {
    if (warp == 0) ((float*)slots)[lane] = acc[0][0] + acc[0][1] + acc[0][2] + acc[0][3];
    __syncthreads();
    if (threadIdx.x < 8) ((__nv_bfloat16*)out)[strip0 * 16 + threadIdx.x] = __float2bfloat16(((float*)slots)[threadIdx.x]);
    return;
  }
  const int nseg = CL > 1 ? 1 : spc;
#pragma unroll
  for (int u = 0; u < (SEGB ? U : 1); u++) {
    float* sl = myslot + (SEGB ? u : cur) * SEGF;
    sl[o0] = acc[u][0]; sl[o1] = acc[u][1]; sl[o0 + 8] = acc[u][2]; sl[o1 + 8] = acc[u][3];
  }
  __syncthreads();
  TSTAMP(4)
  // thread handles 4 consecutive rows (seg, t, r0..r0+3): 16 LDS.128 over the warp slots, then writes them out
  const int mo4 = m * 4, nout4 = nseg * mo4;
  for (int ob = threadIdx.x; ob < nout4; ob += 512) {
    const int sg = ob / mo4, rem = ob - sg * mo4, t = rem >> 2, r0 = (rem & 3) * 4;
    float4 v = *(const float4*)&slots[0][sg][t * RS + r0];
#pragma unroll
    for (int ww = 1; ww < NW; ww++) {
      const float4 v2 = *(const float4*)&slots[ww][sg][t * RS + r0];
      v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w;
    }
    if (CL > 1) {
      *(float4*)&sums[t][r0] = v;
    } else if (ROUTER) {
      *(float4*)((float*)out + (size_t)t * N + (strip0 + sg) * 16 + r0) = v;
    } else {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + (strip0 + sg) * 16 + r0) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
    }
  }
  TSTAMP(5)
  if (CL > 1) {
    const int part = c % CL, mo = m * 16;
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp == 0) {
      if (part != 0) {
        const uint32_t lrecv = (uint32_t)__cvta_generic_to_shared(&recv[part][0][0]);
        uint32_t rrecv, rbar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rrecv) : "r"(lrecv), "r"(0));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0));
        for (int o = lane; o < mo; o += 32)
          asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rrecv + o * 4), "f"(sums[o >> 4][o & 15]) : "memory");
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rbar) : "memory");
      } else {
        asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0) : "memory");
        for (int o = lane; o < mo; o += 32) {
          const int t = o >> 4, r = o & 15;
          float v = sums[t][r];
#pragma unroll
          for (int q = 1; q < CL; q++) v += recv[q][t][r];
          if (ROUTER) ((float*)out)[(size_t)t * N + strip0 * 16 + r] = v;
          else ((__nv_bfloat16*)out)[(size_t)t * N + strip0 * 16 + r] = __float2bfloat16(v);
        }
      }
      TSTAMP(6)
    }
  }
  if (dbg && lane == 0) {
#pragma unroll
    for (int k = 0; k < 8; k++) dbg[((size_t)c * 16 + warp) * 8 + k] = tsv[k];
  }
}
}  // namespace sk14

void sk14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
              int64_t base, int64_t baseb, int64_t G, int64_t U, int64_t maxseg, int64_t router, int64_t clus, torch::Tensor dbg, int64_t abl) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
  const int sp = (int)spc;
#define SK14A(u, ms, ro, cl, sb, ab)                                                                                    \
  if (U == u && maxseg == ms && router == ro && clus == cl && segb == sb && abl == ab) {                                                  \
    auto kf = sk14::kern<u, ms, ro, cl, sb, ab>;                                                                       \
    if (cl > 1) {                                                                                              \
      cudaLaunchConfig_t lc = {};                                                                              \
      lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0; lc.stream = st;        \
      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                               \
      at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                    \
      lc.attrs = at; lc.numAttrs = 1;                                                                          \
      cudaLaunchKernelEx(&lc, kf, wp, xp, out.data_ptr(), ep, m, sp, kbs, K, N, b4, b4b, dp);                  \
    } else {                                                                                                   \
      kf<<<(int)G, 512, 0, st>>>(wp, xp, out.data_ptr(), ep, m, sp, kbs, K, N, b4, b4b, dp);                     \
    }                                                                                                          \
    return;                                                                                                    \
  }
  const int segb = (KB == 16) ? 1 : 0;
#define SK14(u, ms, ro, cl, sb) SK14A(u, ms, ro, cl, sb, 0)
#ifdef SK_ABL
  SK14A(4, 1, false, 0, 0, 1) SK14A(4, 1, false, 0, 0, 2) SK14A(4, 1, false, 0, 0, 4) SK14A(4, 1, false, 0, 0, 8) SK14A(4, 1, false, 0, 0, 15) SK14A(4, 1, false, 0, 0, 16) SK14A(4, 1, false, 0, 0, 24)
  SK14A(4, 2, false, 0, 0, 1) SK14A(4, 2, false, 0, 0, 2) SK14A(4, 2, false, 0, 0, 4) SK14A(4, 2, false, 0, 0, 8) SK14A(4, 2, false, 0, 0, 15) SK14A(4, 2, false, 0, 0, 16) SK14A(4, 2, false, 0, 0, 24)
#endif
  SK14(4, 1, false, 0, 0) SK14(4, 2, false, 0, 0) SK14(2, 2, false, 0, 0) SK14(4, 4, false, 0, 1) SK14(2, 2, false, 0, 1)
  SK14(4, 1, true, 4, 0) SK14(4, 1, true, 8, 0) SK14(4, 1, true, 2, 0) SK14(2, 1, true, 4, 0) SK14(2, 1, true, 8, 0)
  SK14(2, 1, false, 0, 0) SK14(2, 1, false, 2, 0) SK14(4, 1, false, 2, 0)
  TORCH_CHECK(false, "sk14: no instantiation for U=", U, " maxseg=", maxseg, " router=", router, " cluster=", clus);
}

// Router for m <= 8 in FP32 (weights as given): CTA = 4 rows x half of K; a cluster pair covers both halves and
// reduces over distributed shared memory. Warp w covers k in [h*K/2 + w*256, +256); lane covers 8 consecutive k
// of all 4 rows (two 16-B loads per row) and the matching x of every token.
namespace rt14 {
__device__ __forceinline__ float4 ldg_f4(const float* p) {
  float4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
template <int M>
__global__ void __launch_bounds__(512, 1) kern(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int K) {
  __shared__ float part[16][4 * M];
  __shared__ float recv[4 * M];
  __shared__ __align__(8) uint64_t cbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rank = blockIdx.x & 1, r0 = (blockIdx.x >> 1) * 4;
  const int k0 = rank * (K / 2) + warp * 256 + lane * 8;
  float4 wv[4][2];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const float* wp = w + (size_t)(r0 + r) * K + k0;
    wv[r][0] = ldg_f4(wp); wv[r][1] = ldg_f4(wp + 4);
  }
  uint4 xv[M];
#pragma unroll
  for (int t = 0; t < M; t++) xv[t] = ldg_u4(x + (size_t)t * K + k0);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(1));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[4 * M];
#pragma unroll
  for (int t = 0; t < M; t++) {
    const float xf[8] = {__uint_as_float(xv[t].x << 16), __uint_as_float(xv[t].x & 0xffff0000u),
                         __uint_as_float(xv[t].y << 16), __uint_as_float(xv[t].y & 0xffff0000u),
                         __uint_as_float(xv[t].z << 16), __uint_as_float(xv[t].z & 0xffff0000u),
                         __uint_as_float(xv[t].w << 16), __uint_as_float(xv[t].w & 0xffff0000u)};
#pragma unroll
    for (int r = 0; r < 4; r++) {
      float a = xf[0] * wv[r][0].x;
      a = fmaf(xf[1], wv[r][0].y, a); a = fmaf(xf[2], wv[r][0].z, a); a = fmaf(xf[3], wv[r][0].w, a);
      a = fmaf(xf[4], wv[r][1].x, a); a = fmaf(xf[5], wv[r][1].y, a); a = fmaf(xf[6], wv[r][1].z, a); a = fmaf(xf[7], wv[r][1].w, a);
      acc[t * 4 + r] = a;
    }
  }
  // warp reduction of 4M values over 32 lanes
#pragma unroll
  for (int i = 0; i < 4 * M; i++) {
    float v = acc[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    acc[i] = v;
  }
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < 4 * M; i++) part[warp][i] = acc[i];
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (threadIdx.x < 4 * M) {
    float v = 0.f;
#pragma unroll
    for (int ww = 0; ww < 16; ww++) v += part[ww][threadIdx.x];
    if (rank == 1) {
      uint32_t rrecv, rbar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rrecv) : "r"((uint32_t)__cvta_generic_to_shared(&recv[threadIdx.x])), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rrecv), "f"(v) : "memory");
      asm volatile("bar.sync 1, %0;" :: "r"(((4 * M + 31) / 32) * 32) : "memory");
      if (threadIdx.x == 0) {
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0));
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rbar) : "memory");
      }
    } else {
      asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }"
                   :: "r"((uint32_t)__cvta_generic_to_shared(&cbar)), "r"(0) : "memory");
      v += recv[threadIdx.x];
      const int t = threadIdx.x >> 2, r = threadIdx.x & 3;
      out[(size_t)t * 256 + r0 + r] = v;
    }
  }
}
}  // namespace rt14

void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  const int m = x.size(0), K = x.size(1), N = w.size(0);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)(N / 4 * 2)); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0; lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  const float* wp = w.data_ptr<float>();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  float* op = out.data_ptr<float>();
  switch (m) {
    case 1: cudaLaunchKernelEx(&lc, rt14::kern<1>, wp, xp, op, K); break;
    case 2: cudaLaunchKernelEx(&lc, rt14::kern<2>, wp, xp, op, K); break;
    case 3: cudaLaunchKernelEx(&lc, rt14::kern<3>, wp, xp, op, K); break;
    case 4: cudaLaunchKernelEx(&lc, rt14::kern<4>, wp, xp, op, K); break;
    case 5: cudaLaunchKernelEx(&lc, rt14::kern<5>, wp, xp, op, K); break;
    case 6: cudaLaunchKernelEx(&lc, rt14::kern<6>, wp, xp, op, K); break;
    case 7: cudaLaunchKernelEx(&lc, rt14::kern<7>, wp, xp, op, K); break;
    default: cudaLaunchKernelEx(&lc, rt14::kern<8>, wp, xp, op, K); break;
  }
}
