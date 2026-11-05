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

namespace sk13 {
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
  __shared__ float slots[NW][MAXSEG][SEGF];
  __shared__ __align__(16) float sums[8][MAXSEG * 16];
  __shared__ float recv[CL > 1 ? CL : 1][8][16];
  __shared__ __align__(8) uint64_t cbar;
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int beg = CL > 1 ? (c / CL) * KB + (c % CL) * (KB / CL) : (c * spc) << kbs;
  const int cntu = CL > 1 ? KB / CL : spc << kbs;
  const uint32_t* er = esc + ((size_t)c * NW + warp) * 64;
  const uint32_t rec0 = ldg_u32(er + lane), rec1 = ldg_u32(er + 32 + lane);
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
      if (!(ABL & 1)) rnext = __shfl_sync(0xffffffffu, rec0, 0);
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
      const uint32_t n = (uint32_t)(U * j + u);
      if (!(ABL & 17) && (rnext & 0xFFu) == n) {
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
      float* ac = acc[SEGB ? u : 0];
#pragma unroll
      for (int s = 0; s < 4; s++) mma16816(ac, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
      if (j == 0 && u == 0) TSTAMP(2)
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
  // each output (seg, t, r) is summed by a quad: lane q of the quad adds slots q, q+4, q+8, q+12
  const int mo = m * 16, nout = nseg * mo;
  const int q4 = threadIdx.x & 3;
  for (int ob = threadIdx.x >> 2; ob < nout; ob += 128) {
    const int sg = ob / mo, rem = ob - sg * mo, t = rem >> 4, r = rem & 15;
    float v = slots[q4][sg][t * RS + r] + slots[q4 + 4][sg][t * RS + r] + slots[q4 + 8][sg][t * RS + r] + slots[q4 + 12][sg][t * RS + r];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if (q4 == 0) sums[t][sg * 16 + r] = v;
  }
  TSTAMP(6)
  __syncthreads();
  TSTAMP(7)
  if (CL <= 1) {
    // vector stores: a token's outputs are nseg*16 contiguous columns starting at strip0*16
    const int cpt = nseg * 16 / (ROUTER ? 4 : 8);      // 16-B chunks per token
    for (int o = threadIdx.x; o < m * cpt; o += 512) {
      const int t = o / cpt, ch = o - t * cpt;
      if (ROUTER) {
        *(float4*)((float*)out + (size_t)t * N + strip0 * 16 + ch * 4) = *(const float4*)&sums[t][ch * 4];
      } else {
        const float* sv = &sums[t][ch * 8];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(sv[0], sv[1]), p1 = __floats2bfloat162_rn(sv[2], sv[3]);
        __nv_bfloat162 p2 = __floats2bfloat162_rn(sv[4], sv[5]), p3 = __floats2bfloat162_rn(sv[6], sv[7]);
        uint4 pk = make_uint4(*(uint32_t*)&p0, *(uint32_t*)&p1, *(uint32_t*)&p2, *(uint32_t*)&p3);
        *(uint4*)((__nv_bfloat16*)out + (size_t)t * N + strip0 * 16 + ch * 8) = pk;
      }
    }
  }
  TSTAMP(5)
  if (CL > 1) {
    const int part = c % CL;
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
}  // namespace sk13

void sk13_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc,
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
#define SK13A(u, ms, ro, cl, sb, ab)                                                                                    \
  if (U == u && maxseg == ms && router == ro && clus == cl && segb == sb && abl == ab) {                                                  \
    auto kf = sk13::kern<u, ms, ro, cl, sb, ab>;                                                                       \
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
#define SK13(u, ms, ro, cl, sb) SK13A(u, ms, ro, cl, sb, 0)
#ifdef SK_ABL
  SK13A(4, 1, false, 0, 0, 1) SK13A(4, 1, false, 0, 0, 2) SK13A(4, 1, false, 0, 0, 4) SK13A(4, 1, false, 0, 0, 8) SK13A(4, 1, false, 0, 0, 15) SK13A(4, 1, false, 0, 0, 16) SK13A(4, 1, false, 0, 0, 24)
  SK13A(4, 2, false, 0, 0, 1) SK13A(4, 2, false, 0, 0, 2) SK13A(4, 2, false, 0, 0, 4) SK13A(4, 2, false, 0, 0, 8) SK13A(4, 2, false, 0, 0, 15) SK13A(4, 2, false, 0, 0, 16) SK13A(4, 2, false, 0, 0, 24)
#endif
  SK13(4, 1, false, 0, 0) SK13(4, 2, false, 0, 0) SK13(2, 2, false, 0, 0) SK13(4, 4, false, 0, 1) SK13(2, 2, false, 0, 1)
  SK13(4, 1, true, 4, 0) SK13(4, 1, true, 8, 0) SK13(4, 1, true, 2, 0) SK13(2, 1, true, 4, 0) SK13(2, 1, true, 8, 0)
  SK13(2, 1, false, 0, 0) SK13(2, 1, false, 2, 0) SK13(4, 1, false, 2, 0)
  TORCH_CHECK(false, "sk13: no instantiation for U=", U, " maxseg=", maxseg, " router=", router, " cluster=", clus);
}
