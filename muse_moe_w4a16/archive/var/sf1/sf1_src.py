"""SF1: slice-fused kernel for one token (decode bs 1).

Every CTA owns a contiguous range of 32-wide inter chunks of the concatenated local experts (E x 128 chunks, split as
evenly as the grid allows). For each chunk it streams the W13 rows of the chunk's 32 inter dims (4 A-path m-tiles,
8 gate + 8 up rows each, full K), reduces them to h in shared memory, then streams W2's matching 32 K columns for all
4096 output rows (a K-slice: no other CTA's h is needed, so there is no global W13 -> W2 handoff) and adds its partial
y rows into an fp32 accumulator in global memory with bulk reductions. The last CTA to finish runs the norm and the
weighted sum and clears the accumulator.

W2 K-slice format (prepare): per expert [128 chunks][256 m-tiles][288 B]: codes [lane 32][k-step t 2][4 B], then scales
[16-k block 2][g 8][rows g, g + 8]. Lane (g, c), step t holds K = 32 ch + 16 (c >> 1) + 8 (c & 1) + 4 t + 0..3 of rows
g and g + 8 in the A path's bit placement, so a lane's two words share one scale pair (block c >> 1)."""

SF1_CUDA = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace sf1 {
constexpr int NCW = 8;                    // consumer warps
constexpr int RED_WARP = NCW;             // reducer warp (W13 epilogue)
constexpr int PROD_WARP = NCW + 1;        // producer warp (bulk copies)
constexpr int NTHR = (NCW + 2) * 32;
constexpr int NCT = NCW * 32;             // consumer threads
constexpr int NRT = NCT + 32;             // consumers + reducer
constexpr int GRAN = 1152, UNIT = 32 * GRAN;   // A-path m-tile: 32 granules of 128 K
constexpr int CHB = 288;                  // W2 chunk bytes per m-tile
constexpr int RG_MT = 32;                 // W2 stage: 32 m-tiles (512 rows) x up to 4 chunks
#ifndef SF1_NSLOT
#define SF1_NSLOT 5
#endif
constexpr int NSLOT = SF1_NSLOT;
constexpr int STAGE = UNIT;               // ring slot bytes (36,864)
constexpr int MAXSEG = 2;                 // a CTA's chunk range spans at most two experts
constexpr int MAXCH = 8;                  // chunks per CTA (E <= 8 for one token on >= 128 CTAs)
constexpr int HD = 4096;
constexpr unsigned FULL = 0xffffffffu;

struct Params {
  const int* topk_ids; const float* topk_w; const __nv_bfloat16* x;
  const unsigned char* w1; const unsigned char* w2s;
  const float* gs1; const float* gs2; const float* postw;
  float* yacc;        // [8 routes][4096] fp32, zero between calls
  int* done;          // arrival counter, zero between calls
  __nv_bfloat16* out; // [1][4096]
  int local_start;
  unsigned long long* trace;  // SF1_TRACE: [grid][8] globaltimer stamps
};

struct Smem {
  unsigned long long full[NSLOT], empty[NSLOT];
  int ne;                       // local experts of the token
  int ex[8];                    // their local expert index, route order
  float wt[8];                  // their routing weights
  int nseg, seg_e[MAXSEG], seg_p[MAXSEG], seg_c0[MAXSEG], seg_c1[MAXSEG];  // (expert, route slot, chunk range)
  float red[2][NCW][16];        // W13 partials per unit (rows 0-15 of each warp)
  float ssr[8][NCW];            // final pass: sums of squares
  __align__(16) __nv_bfloat16 h[MAXCH * 32];   // h of this CTA's chunks
  __align__(128) float yst[NCW][2][64];       // W2 partial y staging per warp (its 4 m-tiles), double buffered
  int last;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned long long* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n));
}
__device__ __forceinline__ void mbar_expect_tx(unsigned long long* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned long long* b, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nSF1W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra SF1W;\n}\n"
               ::"r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, unsigned long long* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_red_add(float* dst, const void* src, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
               ::"l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
// one lane's 8 codes of a k-step -> its 4 A registers, scaled (rows g / g + 8 by the low / high half of Sp)
__device__ __forceinline__ void dequant_p(uint32_t q, uint32_t Sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = bmul2l(q & 0x81C081C0u, Sp);
  a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
  a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
  a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t;
}
#ifdef SF1_TRACE
#define TR(i) do { p.trace[blockIdx.x * 8 + (i)] = gtime(); } while (0)
#else
#define TR(i) do {} while (0)
#endif

__global__ void __launch_bounds__(NTHR, 1) sf1_kernel(Params p) {
  extern __shared__ __align__(1024) unsigned char dyn[];
  Smem& S = *reinterpret_cast<Smem*>(dyn);
  unsigned char* ring = dyn + ((sizeof(Smem) + 1023) / 1024) * 1024;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, c = lane & 3;
  if (tid == 0) TR(0);

  // ---- routing (warp 0): the token's local experts in route order, then this CTA's segments
  if (warp == 0) {
    const int id = lane < 8 ? __ldg(p.topk_ids + lane) - p.local_start : -1;
    const float w = lane < 8 ? __ldg(p.topk_w + lane) : 0.f;
    const bool loc = id >= 0 && id < 32;
    const unsigned m = __ballot_sync(FULL, loc);
    if (loc) {
      const int r = __popc(m & ((1u << lane) - 1));
      S.ex[r] = id; S.wt[r] = w;
    }
    if (lane == 0) {
      const int ne = __popc(m);
      S.ne = ne;
      const int tot = ne * 128, G = gridDim.x, b = blockIdx.x;
      const int c0 = (int)(((long long)tot * b) / G), c1 = (int)(((long long)tot * (b + 1)) / G);
      int ns = 0;
      for (int cc = c0; cc < c1;) {
        const int pe = cc >> 7, ce = min(c1, (pe + 1) << 7);
        S.seg_p[ns] = pe; S.seg_c0[ns] = cc & 127; S.seg_c1[ns] = ce - (pe << 7); ns++;
        cc = ce;
      }
      S.nseg = ns;
      for (int i = 0; i < NSLOT; i++) { mbar_init(&S.full[i], 1); mbar_init(&S.empty[i], NCW); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    if (lane < S.nseg) S.seg_e[lane] = S.ex[S.seg_p[lane]];
  }
  __syncthreads();
  const int nseg = S.nseg;
  if (tid == 0) TR(1);

  if (warp == PROD_WARP) {
    // ---- producer: W13 units of every segment, then the W2 stages of every segment
    if (lane == 0) {
      int n = 0;
      for (int sg = 0; sg < nseg; sg++) {
        const unsigned char* w1e = p.w1 + (size_t)S.seg_e[sg] * 512 * UNIT;
        for (int mt = S.seg_c0[sg] * 4; mt < S.seg_c1[sg] * 4; mt++, n++) {
          const int s = n % NSLOT;
          if (n >= NSLOT) mbar_wait(&S.empty[s], ((n / NSLOT) - 1) & 1);
          mbar_expect_tx(&S.full[s], UNIT);
          bulk_g2s(ring + s * STAGE, w1e + (size_t)mt * UNIT, UNIT, &S.full[s]);
        }
      }
      for (int sg = 0; sg < nseg; sg++) {
        const unsigned char* w2e = p.w2s + (size_t)S.seg_e[sg] * 128 * 256 * CHB;
        for (int cg = S.seg_c0[sg]; cg < S.seg_c1[sg]; cg += 4) {
          const int nch = min(4, S.seg_c1[sg] - cg);
          for (int rg = 0; rg < 8; rg++, n++) {
            const int s = n % NSLOT;
            if (n >= NSLOT) mbar_wait(&S.empty[s], ((n / NSLOT) - 1) & 1);
            mbar_expect_tx(&S.full[s], (uint32_t)(nch * RG_MT * CHB));
            for (int k = 0; k < nch; k++)
              bulk_g2s(ring + s * STAGE + k * RG_MT * CHB, w2e + ((size_t)(cg + k) * 256 + rg * RG_MT) * CHB,
                       RG_MT * CHB, &S.full[s]);
          }
        }
      }
    }
    return;
  }

  if (warp == RED_WARP) {
    // ---- reducer: per W13 unit, the 8 warps' partials -> 8 h values (gate rows 0-7, up rows 8-15).
    // Named barriers alternate by unit parity (1 / 5: partials ready, 2 / 4: partials read) so that no barrier ever
    // has two phases outstanding.
    int u = 0, hd = 0;
    for (int sg = 0; sg < nseg; sg++) {
      const float gs = p.gs1[S.seg_e[sg]];
      for (int mt = S.seg_c0[sg] * 4; mt < S.seg_c1[sg] * 4; mt++, u++, hd += 8) {
        named_sync((u & 1) ? 5 : 1, NRT);
        float gt = 0.f, up = 0.f;
        if (lane < 8) {
#pragma unroll
          for (int w = 0; w < NCW; w++) { gt += S.red[u & 1][w][lane]; up += S.red[u & 1][w][lane + 8]; }
        }
        named_arrive((u & 1) ? 4 : 2, NRT);
        if (lane < 8) S.h[hd + lane] = __float2bfloat16(silu(gt * gs) * (up * gs));
      }
    }
    // the last h values are visible to the consumers after this barrier
    named_arrive(6, NRT);
    return;
  }

  // ---- consumers
  // x B fragments (the token in column 0): warp's K slice [512 w, 512 w + 512), k0 = 512 w + 64 j + 16 c + 4 s
  uint32_t bx[8][4][2];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int s = 0; s < 4; s++) {
      uint2 v = make_uint2(0u, 0u);
      if (g == 0) v = *reinterpret_cast<const uint2*>(p.x + 512 * warp + 64 * j + 16 * c + 4 * s);
      bx[j][s][0] = v.x; bx[j][s][1] = v.y;
    }
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // opaque 16 (keeps the scale multiply an IMAD)
  int n = 0, u = 0;
  for (int sg = 0; sg < nseg; sg++)
    for (int mt = S.seg_c0[sg] * 4; mt < S.seg_c1[sg] * 4; mt++, n++, u++) {
      const int s = n % NSLOT;
      mbar_wait(&S.full[s], (n / NSLOT) & 1);
      if (n == 0 && tid == 0) TR(2);
      const unsigned char* piece = ring + s * STAGE + warp * 4 * GRAN;
      float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int G = 0; G < 4; G++) {
        const unsigned char* gr = piece + G * GRAN;
        const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const int j = 2 * G + jj;
          const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
          const uint32_t Sp = __byte_perm(sw, 0, 0x4040u | (jj * 2) | ((jj * 2 + 1) << 8)) * k16 + 0x70007000u;
          uint32_t a0, a1, a2, a3;
          dequant_p(q4.x, Sp, a0, a1, a2, a3); mma16816(acc, a0, a1, a2, a3, bx[j][0][0], bx[j][0][1]);
          dequant_p(q4.y, Sp, a0, a1, a2, a3); mma16816(acc2, a0, a1, a2, a3, bx[j][1][0], bx[j][1][1]);
          dequant_p(q4.z, Sp, a0, a1, a2, a3); mma16816(acc, a0, a1, a2, a3, bx[j][2][0], bx[j][2][1]);
          dequant_p(q4.w, Sp, a0, a1, a2, a3); mma16816(acc2, a0, a1, a2, a3, bx[j][3][0], bx[j][3][1]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.empty[s]);
      if (u >= 2) named_sync((u & 1) ? 4 : 2, NRT);  // the reducer has read S.red[u & 1] (unit u - 2)
      if (c == 0) {  // column 0 = the token: D0 row g, D2 row g + 8
        S.red[u & 1][warp][g] = acc[0] + acc2[0];
        S.red[u & 1][warp][g + 8] = acc[2] + acc2[2];
      }
      named_arrive((u & 1) ? 5 : 1, NRT);
    }
  // drain the reducer's 'read' arrivals of the last two units, then wait for its last h store
  for (int k = (u >= 2 ? u - 2 : 0); k < u; k++) named_sync((k & 1) ? 4 : 2, NRT);
  named_sync(6, NRT);
  if (tid == 0) TR(3);
  // ---- W2: per segment, groups of <= 4 chunks, 8 row groups of 32 m-tiles; warp w: m-tiles 4 w .. 4 w + 3
  int hoff = 0, ybuf = 0, nred = 0;
  for (int sg = 0; sg < nseg; sg++) {
    float* ydst = p.yacc + (size_t)S.seg_p[sg] * HD;
    for (int cg = S.seg_c0[sg]; cg < S.seg_c1[sg]; cg += 4) {
      const int nch = min(4, S.seg_c1[sg] - cg);
      // B fragments of h: chunk k, step t: K = 32 k + 16 (c >> 1) + 8 (c & 1) + 4 t inside the group
      uint32_t hb[4][2][2];
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int t = 0; t < 2; t++) {
          uint2 v = make_uint2(0u, 0u);
          if (g == 0 && k < nch)
            v = *reinterpret_cast<const uint2*>(&S.h[hoff + (cg - S.seg_c0[sg] + k) * 32 + 16 * (c >> 1) + 8 * (c & 1) + 4 * t]);
          hb[k][t][0] = v.x; hb[k][t][1] = v.y;
        }
      for (int rg = 0; rg < 8; rg++, n++) {
        const int s = n % NSLOT;
        // this warp's staging buffer: the bulk reduction that read it two groups ago is done
        if (nred >= 2 && lane == 0) bulk_wait_read1();
        __syncwarp();
        mbar_wait(&S.full[s], (n / NSLOT) & 1);
        const unsigned char* st = ring + s * STAGE;
        float* yw = &S.yst[warp][ybuf][0];
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
          const int mt = warp * 4 + mi;
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int k = 0; k < 4; k++) {
            if (k < nch) {
              const unsigned char* cb = st + k * RG_MT * CHB + mt * CHB;
              const uint2 qq = *reinterpret_cast<const uint2*>(cb + lane * 8);
              const uint32_t sp2 = *reinterpret_cast<const uint16_t*>(cb + 256 + (c >> 1) * 16 + g * 2);
              const uint32_t Sp = __byte_perm(sp2, 0, 0x4140u) * k16 + 0x70007000u;
              uint32_t a0, a1, a2, a3;
              dequant_p(qq.x, Sp, a0, a1, a2, a3);
              mma16816(acc, a0, a1, a2, a3, hb[k][0][0], hb[k][0][1]);
              dequant_p(qq.y, Sp, a0, a1, a2, a3);
              mma16816(acc, a0, a1, a2, a3, hb[k][1][0], hb[k][1][1]);
            }
          }
          if (c == 0) { yw[mi * 16 + g] = acc[0]; yw[mi * 16 + g + 8] = acc[2]; }
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(&S.empty[s]);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#ifndef SF1_NORED
          bulk_red_add(ydst + (rg * RG_MT + warp * 4) * 16, yw, 64 * 4);
          bulk_commit();
#endif
        }
        ybuf ^= 1; nred++;
      }
    }
    hoff += (S.seg_c1[sg] - S.seg_c0[sg]) * 32;
  }
  // ---- arrival; the last CTA runs the norm + weighted sum, then clears the accumulators and the counter
  if (tid == 0) TR(4);
  if (lane == 0) {
    bulk_wait_all();
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  named_sync(3, NCT);
  if (tid == 0) {
    TR(5);
    __threadfence();
    const int prev = atomicAdd(p.done, 1);
    S.last = (prev == (int)gridDim.x - 1);
  }
  named_sync(3, NCT);
  if (!S.last) return;
  __threadfence();
  if (tid == 0) TR(6);
  const int ne = S.ne;
  float* yv = reinterpret_cast<float*>(ring);   // [ne][4096] raw sums (ring is idle now)
  // thread: float4 columns 4 (tid + 256 i), i = 0..3
  float4 pw[4];
#pragma unroll
  for (int i = 0; i < 4; i++) pw[i] = __ldg(reinterpret_cast<const float4*>(p.postw) + tid + NCT * i);
  for (int e0 = 0; e0 < ne; e0 += 2) {
    float4 v[2][4];
#pragma unroll
    for (int ee = 0; ee < 2; ee++)
#pragma unroll
      for (int i = 0; i < 4; i++)
        v[ee][i] = (e0 + ee < ne) ? __ldcg(reinterpret_cast<const float4*>(p.yacc + (size_t)(e0 + ee) * HD) + tid + NCT * i)
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int ee = 0; ee < 2; ee++) {
      if (e0 + ee >= ne) break;
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        reinterpret_cast<float4*>(yv + (size_t)(e0 + ee) * HD)[tid + NCT * i] = v[ee][i];
        const float a0 = v[ee][i].x * pw[i].x, a1 = v[ee][i].y * pw[i].y, a2 = v[ee][i].z * pw[i].z, a3 = v[ee][i].w * pw[i].w;
        s2 += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(FULL, s2, o);
      if (lane == 0) S.ssr[e0 + ee][warp] = s2;
      // clear the accumulator for the next call
#pragma unroll
      for (int i = 0; i < 4; i++)
        reinterpret_cast<float4*>(p.yacc + (size_t)(e0 + ee) * HD)[tid + NCT * i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  named_sync(3, NCT);
  float f[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    f[e] = 0.f;
    if (e < ne) {
      float s2 = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) s2 += S.ssr[e][w];
      const float gs = p.gs2[S.ex[e]];
      f[e] = S.wt[e] * gs * rsqrtf(s2 * gs * gs * (1.f / HD) + 1e-8f);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int e = 0; e < 8; e++)
      if (e < ne) {
        const float4 y = reinterpret_cast<const float4*>(yv + (size_t)e * HD)[tid + NCT * i];
        o.x += f[e] * y.x; o.y += f[e] * y.y; o.z += f[e] * y.z; o.w += f[e] * y.w;
      }
    __nv_bfloat162 lo = __floats2bfloat162_rn(o.x * pw[i].x, o.y * pw[i].y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(o.z * pw[i].z, o.w * pw[i].w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo); pk.y = *reinterpret_cast<uint32_t*>(&hi);
    reinterpret_cast<uint2*>(p.out)[tid + NCT * i] = pk;
  }
  if (tid == 0) { *p.done = 0; TR(7); }
}
}  // namespace sf1

void sf1_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2s, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor yacc,
                 torch::Tensor done, torch::Tensor out, int64_t grid, torch::Tensor trace) {
  sf1::Params p;
  p.trace = reinterpret_cast<unsigned long long*>(trace.data_ptr());
  p.topk_ids = ids.data_ptr<int>(); p.topk_w = tw.data_ptr<float>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.w1 = w1.data_ptr<uint8_t>(); p.w2s = w2s.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>(); p.postw = postw.data_ptr<float>();
  p.yacc = yacc.data_ptr<float>(); p.done = done.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.local_start = (int)local_start;
  const size_t smem = ((sizeof(sf1::Smem) + 1023) / 1024) * 1024 + (size_t)sf1::NSLOT * sf1::STAGE;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(sf1::sf1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  sf1::sf1_kernel<<<(int)grid, sf1::NTHR, smem, at::cuda::getCurrentCUDAStream()>>>(p);
}
"""
SF1_CPP = """
void sf1_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2s, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor yacc,
                 torch::Tensor done, torch::Tensor out, int64_t grid, torch::Tensor trace);
"""


def repack_w2s(w2, sf2, e5m3, place):
    """One expert's W2 (uint8 [4096, 2048], e4m3 [4096, 256]) -> uint8 [128 chunks, 256 m-tiles, 288] (K-slice format)."""
    import torch
    dev = w2.device
    R, K = 4096, 4096
    codes = torch.stack([w2 & 0x0F, w2 >> 4], dim=-1).view(R, K).to(torch.int64)
    sfv = sf2.float()
    codes = torch.where((sfv < 0).repeat_interleave(16, dim=1), codes ^ 8, codes)
    codes = torch.where((sfv == 0).repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
    sbytes = e5m3(sfv.abs()).to(torch.int64)                      # [4096, 256]
    lane = torch.arange(32, device=dev)
    g, c = lane // 4, lane % 4
    ch = torch.arange(128, device=dev).view(128, 1, 1, 1)
    mt = torch.arange(256, device=dev).view(1, 256, 1, 1)
    t = torch.arange(2, device=dev).view(1, 1, 1, 2)
    k0 = 32 * ch + 16 * (c.view(1, 1, 32, 1) // 2) + 8 * (c.view(1, 1, 32, 1) % 2) + 4 * t   # [128, 1, 32, 2]
    rg = 16 * mt + g.view(1, 1, 32, 1)                              # [1, 256, 32, 1]
    rh = rg + 8
    word = (place(codes[rg, k0], 6, 7, 8, 15) | place(codes[rg, k0 + 1], 22, 23, 24, 31)
            | place(codes[rh, k0], 28, 29, 30, 5) | place(codes[rh, k0 + 1], 12, 13, 14, 21)
            | place(codes[rg, k0 + 2], 25, 26, 27, 2) | place(codes[rg, k0 + 3], 9, 10, 11, 18)
            | place(codes[rh, k0 + 2], 4, 0, 1, 3) | place(codes[rh, k0 + 3], 20, 16, 17, 19))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)    # [128, 256, 32, 2]
    code_bytes = word.contiguous().view(torch.uint8).view(128, 256, 256)
    # scales [block 2][g 8][rows g, g + 8] of 16-k block 2 ch + blk
    blk = (2 * torch.arange(128, device=dev).view(128, 1, 1, 1, 1) + torch.arange(2, device=dev).view(1, 1, 2, 1, 1))
    srow = (16 * torch.arange(256, device=dev).view(1, 256, 1, 1, 1) + torch.arange(8, device=dev).view(1, 1, 1, 8, 1)
            + 8 * torch.arange(2, device=dev).view(1, 1, 1, 1, 2))
    sc = sbytes[srow, blk].to(torch.uint8).view(128, 256, 32)
    return torch.cat([code_bytes, sc], dim=-1).contiguous()
