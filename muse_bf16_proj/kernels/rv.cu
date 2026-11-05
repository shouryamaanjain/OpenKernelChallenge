// rv: register-direct GEMV / skinny GEMM (m <= 16) on VL weights (scratch/vl/vlenc.py) or 12-bit d9 units (FMT 1, no
// escapes: timing reference). CTA = SPC strips x WK warps; warp (sp, wk) streams units n = 0..KU-1 (k-block wk KU + n)
// of strip blockIdx.x SPC + sp straight into registers (ST units in flight), x fragments with L1-cached loads,
// mma.sync m16n8k16 (A = decoded weights, B = x, MT n8 token tiles); the WK partial sums are added in shared memory.
// VL: one bulk copy brings the 8192-entry code table and the CTA's E region into shared memory at the start; lane l
// decodes its 8 tuples per unit from its own bit stream (word i at E[offs_w + 32 i + l]).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rv {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t ldw1(const void* p) {
  uint32_t v; asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t lds(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

constexpr int LUTW = 8192;   // code table entries (13-bit index)

template <int FMT, int MT, int WK, int KU, int ST, int SPC>
__global__ void __launch_bounds__(WK * SPC * 32, (WK * SPC <= 16) ? 2 : 1) kern(const uint8_t* __restrict__ w, const uint32_t* __restrict__ ereg,
                                                       const uint32_t* __restrict__ lutg, const __nv_bfloat16* __restrict__ x,
                                                       __nv_bfloat16* __restrict__ out, int m, int N, int K, int EBw, uint32_t base4) {
  constexpr int UB = FMT == 0 ? 1152 : 1536;
  extern __shared__ __align__(16) uint32_t sm[];
  __shared__ __align__(8) uint64_t bar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int sp = warp / WK, wk = warp % WK;
  const int strip = blockIdx.x * SPC + sp;
  const int G = (N >> 4) * WK, gw = strip * WK + wk;
  const int kb0 = wk * KU;
  const uint32_t sm_s = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bar_s = (uint32_t)__cvta_generic_to_shared(&bar);
  const uint32_t lut_s = sm_s, e_s = sm_s + (FMT == 0 ? LUTW * 4 : 0);
  float4* red = (float4*)(sm + (FMT == 0 ? LUTW + SPC * EBw : 0));
  if (FMT == 0 && threadIdx.x == 0) {
    mbar_init(bar_s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    const uint32_t eb = (uint32_t)SPC * EBw * 4;
    mbar_expect_tx(bar_s, LUTW * 4 + eb);
    bulk_g2s(e_s, ereg + (size_t)blockIdx.x * SPC * EBw, eb, bar_s);
    bulk_g2s(lut_s, lutg, LUTW * 4, bar_s);
  }
  const uint8_t* wl = w + (size_t)gw * UB + lane * 16;
  const size_t sstride = (size_t)G * UB;
  uint4 wv[ST][3];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int n) {
    const uint8_t* p = wl + (size_t)n * sstride;
    wv[slot][0] = ldw(p); wv[slot][1] = ldw(p + 512);
    if constexpr (FMT == 0) wv[slot][2].x = ldw1(p - lane * 12 + 1024);
    else wv[slot][2] = ldw(p + 1024);
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kb0 + n) * 64 + cc * 16;
      xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
    }
  };
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < KU) load(s, s);
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t bp = 0, ecol = 0;
  if constexpr (FMT == 0) {
    __syncthreads();   // barrier initialized before anyone waits on it
    mbar_wait(bar_s, 0);
    const uint32_t reg_s = e_s + (uint32_t)sp * EBw * 4;
    ecol = reg_s + (lds(reg_s + wk * 4) + lane) * 4;
  }
  auto unit = [&](const int slot, const int n) {
    // copy the unit and its x fragments, then refill the slot before decoding (next-early)
    const uint32_t lg[4] = {wv[slot][0].x, wv[slot][0].y, wv[slot][0].z, wv[slot][0].w};
    const uint32_t lg8[4] = {wv[slot][1].x, wv[slot][1].y, wv[slot][1].z, wv[slot][1].w};
    const uint32_t cw[4] = {wv[slot][2].x, wv[slot][2].y, wv[slot][2].z, wv[slot][2].w};
    uint4 xc[MT][2];
#pragma unroll
    for (int i = 0; i < MT; i++) { xc[i][0] = xv[slot][i][0]; xc[i][1] = xv[slot][i][1]; }
    if (n + ST < KU) load(slot, n + ST);
    uint32_t hb[8];
    if constexpr (FMT == 0) {
      const uint32_t sg = cw[0], bp0 = bp;
      uint32_t flag = 0;
#pragma unroll
      for (int half = 0; half < 2; half++) {   // fast path, branch-free: <= 4 x 13 bits of a 64-bit window per half
        const uint32_t wa = ecol + (bp >> 5) * 128, sh = bp & 31;
        const uint32_t w0 = lds(wa), w1 = lds(wa + 128), w2 = lds(wa + 256);
        uint32_t hi = __funnelshift_l(w1, w0, sh), lo = __funnelshift_l(w2, w1, sh);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int t = 4 * half + q;
          const uint32_t ent = lds(lut_s + (hi >> 19) * 4);
          const uint32_t len = ent >> 28;
          flag |= ent;
          hb[t] = (ent & 0x0F0F0F0Fu) | ((sg << (7 - t)) & 0x80808080u) | 0x30303030u;
          hi = __funnelshift_l(lo, hi, len); lo <<= len;
          bp += len;
        }
      }
      if (__any_sync(0xffffffffu, flag & 0x100000u)) {   // rare: a lane met an escape tuple; it redoes the unit
        if (flag & 0x100000u) {
          bp = bp0;
#pragma unroll 1
          for (int t = 0; t < 8; t++) {
            const uint32_t wa = ecol + (bp >> 5) * 128, sh = bp & 31;
            const uint32_t hi = __funnelshift_l(lds(wa + 128), lds(wa), sh), lo = __funnelshift_l(lds(wa + 256), lds(wa + 128), sh);
            const uint32_t ent = lds(lut_s + (hi >> 19) * 4);
            const uint32_t len = ent >> 28;
            uint32_t h4;
            if (ent & 0x100000u) {
              const uint32_t v = __funnelshift_l(lo, hi, len) >> 4;
              h4 = ((v >> 21) & 0x7Fu) | (((v >> 14) & 0x7Fu) << 8) | (((v >> 7) & 0x7Fu) << 16) | ((v & 0x7Fu) << 24);
              bp += len + 28;
            } else {
              h4 = (ent & 0x0F0F0F0Fu) | 0x30303030u;
              bp += len;
            }
            h4 |= (sg << (7 - t)) & 0x80808080u;
#pragma unroll
            for (int q = 0; q < 8; q++) if (q == t) hb[q] = h4;
          }
        }
      }
    } else {
#pragma unroll
      for (int st = 0; st < 4; st++) {
        hb[2 * st] = (cw[st] & 0x87878787u) + base4;
        hb[2 * st + 1] = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
      }
    }
#pragma unroll
    for (int st = 0; st < 4; st++) {
      uint32_t a[4];
      a[0] = prmt(lg[st], hb[2 * st], 0x5140); a[1] = prmt(lg8[st], hb[2 * st + 1], 0x5140);
      a[2] = prmt(lg[st], hb[2 * st], 0x7362); a[3] = prmt(lg8[st], hb[2 * st + 1], 0x7362);
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint32_t xb[8] = {xc[i][0].x, xc[i][0].y, xc[i][0].z, xc[i][0].w, xc[i][1].x, xc[i][1].y, xc[i][1].z, xc[i][1].w};
        mma16816(acc[i], a, xb[2 * st], xb[2 * st + 1]);
      }
    }
  };
#pragma unroll 1
  for (int n0 = 0; n0 < KU; n0 += ST)
#pragma unroll
    for (int s = 0; s < ST; s++) if (n0 + s < KU) unit(s, n0 + s);
#pragma unroll
  for (int i = 0; i < MT; i++) red[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  __syncthreads();
  for (int idx = threadIdx.x; idx < SPC * MT * 32; idx += WK * SPC * 32) {
    const int s2 = idx / (MT * 32), r = idx % (MT * 32);
    float4 v = red[(s2 * WK * MT) * 32 + r];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = red[((s2 * WK + q) * MT) * 32 + r]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const int ln = r & 31, i = r >> 5, tok = 8 * i + 2 * (ln & 3), row = (blockIdx.x * SPC + s2) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
}

template <int FMT, int MT, int WK, int KU, int ST, int SPC>
void launch(const torch::Tensor& w, const torch::Tensor& ereg, const torch::Tensor& lut, const torch::Tensor& x,
            torch::Tensor& out, int EBw, uint32_t base4) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto kf = kern<FMT, MT, WK, KU, ST, SPC>;
  const int smem = (FMT == 0 ? (LUTW + SPC * EBw) * 4 : 0) + WK * SPC * MT * 32 * 16;
  cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  kf<<<N / 16 / SPC, WK * SPC * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      w.data_ptr<uint8_t>(), FMT == 0 ? (const uint32_t*)ereg.data_ptr<int>() : nullptr,
      FMT == 0 ? (const uint32_t*)lut.data_ptr<int>() : nullptr, (const __nv_bfloat16*)x.data_ptr<at::BFloat16>(),
      (__nv_bfloat16*)out.data_ptr<at::BFloat16>(), m, N, K, EBw, base4);
}
}  // namespace rv

void rv_run(int fmt, int mt, int wk, int ku, int st, int spc, torch::Tensor w, torch::Tensor ereg, torch::Tensor lut,
            torch::Tensor x, torch::Tensor out, int EBw, int64_t base4) {
#define RVL(f, a, b, c, d, e) if (fmt == f && mt == a && wk == b && ku == c && st == d && spc == e) { rv::launch<f, a, b, c, d, e>(w, ereg, lut, x, out, EBw, (uint32_t)base4); return; }
#define RVL2(a, b, c, d, e) RVL(0, a, b, c, d, e) RVL(1, a, b, c, d, e)
  RVL2(1, 16, 8, 1, 1) RVL2(1, 16, 8, 2, 1) RVL2(1, 16, 8, 1, 2)
  RVL2(1, 8, 16, 1, 2) RVL2(1, 8, 16, 2, 2) RVL2(1, 8, 16, 3, 2) RVL2(1, 8, 16, 2, 1)
  RVL2(2, 16, 8, 1, 1) RVL2(2, 8, 16, 2, 2)
  TORCH_CHECK(false, "rv: no instance");
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mdl) { mdl.def("rv_run", &rv_run); }
