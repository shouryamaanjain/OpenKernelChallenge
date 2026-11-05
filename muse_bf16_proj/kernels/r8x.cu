// r8x (agent_router4): src/r8.cu + OB bit 7 (128, XF): the x loads go out before the weight units (they used to
// be requested after the units, so a warp's x landed behind its own W stream and every mma waited for the last byte).
// r8: skinny GEMV (m <= 8) on 8-row strips, so that small layers get one CTA per strip over the whole K with no
// cross-CTA reduction (the unpooler slice: 1024 rows = 128 strips, every CTA a whole row range).
// mma.sync m16n8k16 with the operands swapped: A = x (rows = tokens 0..7, rows 8..15 zero), B = W^T (n = the strip's
// 8 rows). Units are the 12-bit units of the other kernels (1536 B: low bytes plane 0 / plane 1, code plane 2) with
// the two "row halves" g / g + 8 replaced by two consecutive k-blocks of the same row, so the decoder is unchanged:
// lane (g, c) holds W[row g][kb * 64 + 16 c .. 16 c + 15] of k-block kb = 2 u (planes 0 + low code nibbles) and
// kb = 2 u + 1 (plane 1 + high nibbles). The k order inside a k-block is permuted (A and B alike) so that lane c's
// x data is x[token g][kb * 64 + 16 c .. + 15]: k16 step s uses positions 4 s .. 4 s + 3 of that run.
// CTA = NW warps on one strip; warp w handles units [w KU, (w + 1) KU), all loaded at t = 0. Escapes: the true high
// byte replaces the decoded one (per-warp records, seq = local unit index). The NW partial sums meet in shared memory.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif
#ifndef R8_ESR
#define R8_ESR 16       // escape-record slots per warp
#endif

namespace r8 {
#define DEV __device__ __forceinline__
#ifdef R8_TL
// per-CTA globaltimer stamps (thread 0 = warp 0 lane 0): 0 start, 1 loads issued, 2 first unit decoded (its data has
// landed), 3 mma loop done, 4 VE done, 5 after the CTA barrier (slowest warp), 6 end; 7 = SM id
__device__ long long r8_tl[4096 * 8];
#define R8T(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); r8_tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define R8T(k)
#endif
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
// d += A (x: a0 = rows 0..7, a2 = rows 0..7 at k + 8; rows 8..15 zero) * B (w: b0, b1)
DEV void mma(float* d, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}

// w: units [S8][KB / 2][1536]; x: bf16 [m][K]; out: bf16 [m][N]; esc: [S8 * NW][R8_ESR] word0 records
// OB bit 3 (VE): escapes corrected after the loop by one mma per 8 records (records row | k << 4 | hb << 14 | low << 22,
// k within the warp's range; B = the (w, -v) bf16 pairs of the decoded and true weights at the record's row, A = x[token][k]
// in both k slots), so the unit loop carries no escape code
// OB bit 4 (RS, with VE): each warp's records arrive by one 64-byte TMA bulk copy (own mbarrier) and are read only after
// the loop: a register load of the scattered record words (which DRAM serves late) can share a scoreboard with the
// unit / x loads and hold up the first mma
// OB bit 5 (RI, with VE): records inline: w = [S8][NW][KU 1536 + 64] (each warp's units, then its 16 VE record words),
// loaded right after the units from the same DRAM span (a separate record array is a scattered side read that the
// stream's row hits starve; rd's VEI showed this on the H200)
// OB bit 6 (AC2): two accumulator chains (k-block 2u / 2u + 1 halves of every unit), summed before the CTA reduction: all
// of a warp's data lands at once, so the whole dependent mma chain sits after the last byte (16 mma at KU = 2)
template <int NW, int KU, int OB>
__global__ void __launch_bounds__(NW * 32, OB & 7) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                   __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                   int m, int N, int K, uint32_t base4) {
  constexpr bool VE = (OB >> 3) & 1;
  constexpr bool RS = VE && ((OB >> 4) & 1);
  constexpr bool RI = VE && ((OB >> 5) & 1);
  constexpr bool AC2 = (OB >> 6) & 1;
  static_assert(!(RS && RI), "r8: RS or RI");
  static_assert(!RS || R8_ESR == 16, "r8 RS: 16 records per warp (one 64-byte copy)");
  __shared__ __align__(16) float2 red[NW][32];
  __shared__ __align__(16) uint32_t rsrec[RS ? NW : 1][16];
  __shared__ __align__(8) uint64_t rsbar[RS ? NW : 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int strip = blockIdx.x;
  R8T(0)
#ifdef R8_TL
  if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); r8_tl[blockIdx.x * 8 + 7] = sm_; }
#endif
  const int KH = K / 128;                                     // units (k-block pairs) per strip
  const uint8_t* wb = RI ? w + ((size_t)strip * NW + warp) * (KU * 1536 + 64) : w + ((size_t)strip * KH + warp * KU) * 1536;
  const uint8_t* wl = wb + lane * 16;
  // escape records first (one word per lane), then every unit and its x at t = 0
  uint32_t er = 0xFFFFFFFFu;
  if constexpr (RS) {
    if (lane == 0) {
      const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&rsbar[warp]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], 64;" :: "r"(bar) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 64, [%2];"
                   :: "r"((uint32_t)__cvta_generic_to_shared(&rsrec[warp][0])), "l"(esc + ((size_t)strip * NW + warp) * R8_ESR), "r"(bar) : "memory");
    }
  } else if constexpr (!RI) {
    if (lane < R8_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(esc + ((size_t)strip * NW + warp) * R8_ESR + lane));
  }
  constexpr bool XF = (OB >> 7) & 1;
  uint4 xv[KU][4];
  const bool xt = g < m;
  const __nv_bfloat16* xl = x + (size_t)(xt ? g : 0) * K + (size_t)warp * KU * 128 + c * 16;
  auto load_x = [&]() {
#pragma unroll
    for (int u = 0; u < KU; u++) {
      if (xt) {
        const __nv_bfloat16* q = xl + u * 128;
        xv[u][0] = ldx(q); xv[u][1] = ldx(q + 8); xv[u][2] = ldx(q + 64); xv[u][3] = ldx(q + 72);
      } else {
        xv[u][0] = xv[u][1] = xv[u][2] = xv[u][3] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  if constexpr (XF) load_x();
  uint4 wv[KU][3];
#pragma unroll
  for (int u = 0; u < KU; u++) {
    const uint8_t* p = wl + (size_t)u * 1536;
    wv[u][0] = ldw(p); wv[u][1] = ldw(p + 512); wv[u][2] = ldw(p + 1024);
  }
  if constexpr (RI) { static_assert(R8_ESR == 16, "r8 RI: 16 records per warp"); if (lane < 16) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(wb + KU * 1536 + lane * 4)); }
  if constexpr (!XF) load_x();
  R8T(1)
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t rnext = __shfl_sync(0xffffffffu, er, 0);
  int eidx = 0;
#pragma unroll
  for (int u = 0; u < KU; u++) {
    const uint32_t lg[4] = {wv[u][0].x, wv[u][0].y, wv[u][0].z, wv[u][0].w};
    const uint32_t lg8[4] = {wv[u][1].x, wv[u][1].y, wv[u][1].z, wv[u][1].w};
    const uint32_t cw[4] = {wv[u][2].x, wv[u][2].y, wv[u][2].z, wv[u][2].w};
    uint32_t b[16];   // b[4 s + 0/2]: k-block 2u step s (b0, b1); b[4 s + 1/3]: k-block 2u + 1 step s
#pragma unroll
    for (int s = 0; s < 4; s++) {
      HG2(cw[s], base4, hg, hg8)
      b[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      b[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      b[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      b[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
#ifdef R8_TL
    if (u == 0) { asm volatile("" :: "r"(b[0]), "r"(b[15])); R8T(2) }
#endif
    while (!VE && (rnext & 0xFFu) == (uint32_t)u) {    // this unit's escapes: lane L, element e (register e >> 1, half e & 1)
      const int L = (rnext >> 8) & 31, e = (rnext >> 13) & 31;
      const uint32_t hbv = (rnext >> 18) & 0xFFu;
      if (lane == L) {
#pragma unroll
        for (int q = 0; q < 16; q++)
          if (q == (e >> 1)) b[q] = (e & 1) ? ((b[q] & 0x00FFFFFFu) | (hbv << 24)) : ((b[q] & 0xFFFF00FFu) | (hbv << 8));
      }
      eidx++;
      rnext = eidx < R8_ESR ? __shfl_sync(0xffffffffu, er, eidx & 31) : 0xFFFFFFFFu;
    }
    // x: xv[u][0..1] = x[g][kb0 64 + 16 c .. + 15], xv[u][2..3] = k-block kb0 + 1; step s: positions 4 s .. 4 s + 3
    const uint32_t xa[8] = {xv[u][0].x, xv[u][0].y, xv[u][0].z, xv[u][0].w, xv[u][1].x, xv[u][1].y, xv[u][1].z, xv[u][1].w};
    const uint32_t xb[8] = {xv[u][2].x, xv[u][2].y, xv[u][2].z, xv[u][2].w, xv[u][3].x, xv[u][3].y, xv[u][3].z, xv[u][3].w};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      mma(acc, xa[2 * s], xa[2 * s + 1], b[4 * s + 0], b[4 * s + 2]);
      mma(AC2 ? acc2 : acc, xb[2 * s], xb[2 * s + 1], b[4 * s + 1], b[4 * s + 3]);
    }
  }
  R8T(3)
  if constexpr (VE) {
    if constexpr (RS) {
      __syncwarp();
      const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&rsbar[warp]);
      asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(bar) : "memory");
      er = lane < 16 ? rsrec[warp][lane] : 0xFFFFFFFFu;
    }
    const int ne = __popc(__ballot_sync(0xffffffffu, lane < R8_ESR && er != 0xFFFFFFFFu));
    const uint32_t b7v = base4 & 0x7Fu;
    const __nv_bfloat16* xw = x + (size_t)g * K + (size_t)warp * KU * 128;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, er, (j0 + c) & 31), rb = __shfl_sync(0xffffffffu, er, (j0 + c + 4) & 31);
      const bool va = j0 + c < ne, vb = j0 + c + 4 < ne;
      auto pairof = [&](uint32_t r) {   // (w, -v) as bf16x2: k slots 2 j, 2 j + 1
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t ww = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
        return ww | (nv << 16);
      };
      const uint32_t b0 = (va && (int)(ra & 7u) == g) ? pairof(ra) : 0u;
      const uint32_t b1 = (vb && (int)(rb & 7u) == g) ? pairof(rb) : 0u;
      unsigned short xa = 0, xb = 0;
      if (va && g < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xw + ((ra >> 4) & 1023u)));
      if (vb && g < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xw + ((rb >> 4) & 1023u)));
      mma(acc, (uint32_t)xa | ((uint32_t)xa << 16), (uint32_t)xb | ((uint32_t)xb << 16), b0, b1);
    }
  }
  // acc[0] = D[token g][row 2 c], acc[1] = D[g][2 c + 1] (acc[2..3]: tokens 8..15, zero)
  if constexpr (AC2) { acc[0] += acc2[0]; acc[1] += acc2[1]; }
#ifdef R8_TL
  asm volatile("" :: "f"(acc[0]), "f"(acc[1]));
#endif
  R8T(4)
  red[warp][lane] = make_float2(acc[0], acc[1]);
  __syncthreads();
  R8T(5)
  if (warp == 0) {
    float2 v = red[0][lane];
#pragma unroll
    for (int q = 1; q < NW; q++) { const float2 t = red[q][lane]; v.x += t.x; v.y += t.y; }
    if (g < m) {
      const __nv_bfloat162 o = __floats2bfloat162_rn(v.x, v.y);
      *(__nv_bfloat162*)(out + (size_t)g * N + strip * 8 + 2 * c) = o;
    }
  }
  R8T(6)
}
}  // namespace r8

#ifndef R8_LIST
#define R8_LIST(X) X(16, 2, 129) X(32, 1, 129) X(16, 2, 137) X(32, 1, 137) X(16, 2, 169) X(32, 1, 169) X(16, 2, 201) X(32, 1, 201) X(32, 1, 233) X(8, 4, 1) X(16, 2, 1) X(32, 1, 1) X(8, 4, 2) X(8, 4, 9) X(16, 2, 9) X(32, 1, 9) X(16, 2, 25) X(32, 1, 25) X(16, 2, 41) X(32, 1, 41) X(8, 4, 41) X(16, 2, 73) X(32, 1, 73) X(8, 4, 73) X(16, 2, 105) X(32, 1, 105)
#endif

#ifdef R8_TL
torch::Tensor r8_tl_get(int64_t n) {
  auto t = torch::empty({n * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  void* p_; cudaGetSymbolAddress(&p_, r8::r8_tl);
  cudaMemcpy(t.data_ptr(), p_, n * 8 * sizeof(long long), cudaMemcpyDeviceToDevice);
  return t;
}
#endif
void r8_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t NW, int64_t OB) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m <= 8 && N % 8 == 0 && K % 128 == 0, "r8: shape");
  const int KH = K / 128;
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
#define R8X(nw, ku, ob)                                                                                              \
  if (NW == nw && KH == nw * ku && OB == ob) {                                                                       \
    r8::kern<nw, ku, ob><<<N / 8, nw * 32, 0, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), \
        (__nv_bfloat16*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, K, b4);                               \
    return;                                                                                                          \
  }
  R8_LIST(R8X)
  TORCH_CHECK(false, "r8: no instantiation NW=", NW, " K=", K, " OB=", OB);
}
