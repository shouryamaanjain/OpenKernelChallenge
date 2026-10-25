// Build-up from the fast minimal kernel (F) toward production features, each behind a flag.
// FL bit 1: 8-token slots (all lanes write 4 values; final sum over (seg, tok, row) for tok < m)
// FL bit 2: zero slots at start (own slot, no barrier)
// FL bit 4: dynamic batches (smem atomic), strided units like F
// FL bit 8: escapes: warp 0 loads its CTA's escape records (lane-parallel) at start, x values after
//           the first batch, applies them into its slot at the end (smem atomics)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace b3 {
__device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
__device__ __forceinline__ float bf16bits(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ void mma_unit(float* acc, const uint4* w0, uint4 x0, uint4 x1, uint32_t base4) {
  const uint32_t lg[4] = {w0[0].x, w0[0].y, w0[0].z, w0[0].w}, lg8[4] = {w0[1].x, w0[1].y, w0[1].z, w0[1].w}, cw[4] = {w0[2].x, w0[2].y, w0[2].z, w0[2].w};
  const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t hg = (cw[s] & 0x07070707u) + base4 + ((cw[s] & 0x08080808u) << 4);
    const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + base4 + (cw[s] & 0x80808080u);
    uint32_t a[4] = {prmt(lg[s], hg, 0x5140), prmt(lg8[s], hg8, 0x5140), prmt(lg[s], hg, 0x7362), prmt(lg8[s], hg8, 0x7362)};
    mma16816(acc, a, xw[2 * s], xw[2 * s + 1]);
  }
}
constexpr int NW = 16, RS = 20, SEGF = 8 * RS, MAXSEG = 4;
template <int U, int FL>
__global__ void __launch_bounds__(512, 1) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* out,
                                              const uint2* __restrict__ esc, int emax, int m, int S, int KB, int kbs, int K, int N, uint32_t base4) {
  __shared__ float slots[NW][MAXSEG][SEGF];
  __shared__ int next_batch;
  const int G = gridDim.x, c = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int q = S / G, R = S % G;
  const int s0 = c * q + min(c, R), ns = q + (c < R);
  const int beg = s0 << kbs, cnt = ns << kbs;
  const int g = lane >> 2, cc = lane & 3;
  const int tok = g < m ? g : m - 1;
  const __nv_bfloat16* xrow = x + (size_t)tok * K + cc * 16;
  float* myslot = &slots[warp][0][0];
  float acc[4] = {0, 0, 0, 0};
  int cur = -1;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  auto flush = [&](int seg) {
    if (FL & 1) {
      if (cur >= 0) { float* sl = myslot + cur * SEGF; sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3]; }
      for (int z = cur + 1; z < seg; z++) { float* sl = myslot + z * SEGF; sl[o0] = 0.f; sl[o1] = 0.f; sl[o0 + 8] = 0.f; sl[o1 + 8] = 0.f; }
    } else {
      if (cur >= 0 && cc == 0) { myslot[cur * SEGF + g] = acc[0]; myslot[cur * SEGF + g + 8] = acc[2]; }
      for (int z = cur + 1; z < seg; z++) if (cc == 0) { myslot[z * SEGF + g] = 0.f; myslot[z * SEGF + g + 8] = 0.f; }
    }
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
    cur = seg;
  };
  // escapes (warp 0): records lane-parallel
  uint2 er = make_uint2(0xffffffffu, 0u);
  if ((FL & 8) && warp == 0 && lane < emax) er = esc[(size_t)c * emax + lane];
  float exv[8];
  bool exl = false;
  const int nbatch = (cnt + U * NW - 1) / (U * NW) * NW;  // strided batches like F
  int b = warp;
  if ((FL & 2)) { for (int i = lane; i < MAXSEG * SEGF; i += 32) myslot[i] = 0.f; }
  if ((FL & 4) && threadIdx.x == 0) next_batch = NW;
  if (FL & 4) __syncthreads();
  while (b < nbatch) {
    const int i0 = (b / NW) * NW * U + (b % NW);
    uint4 wb[U][3], xb[U][2];
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = i0 + u * NW;
      if (i < cnt) {
        const uint8_t* p = w + (size_t)(beg + i) * 1536 + lane * 16;
        wb[u][0] = ldg_w(p); wb[u][1] = ldg_w(p + 512); wb[u][2] = ldg_w(p + 1024);
        int kb = (beg + i) & (KB - 1);
        xb[u][0] = ldg_x(xrow + kb * 64); xb[u][1] = ldg_x(xrow + kb * 64 + 8);
      }
    }
    int nb;
    if (FL & 4) { if (lane == 0) nb = atomicAdd(&next_batch, 1); nb = __shfl_sync(0xffffffffu, nb, 0); }
    else nb = b + NW;
#pragma unroll
    for (int u = 0; u < U; u++) {
      int i = i0 + u * NW;
      if (i < cnt) {
        int seg = i >> kbs;
        if (seg != cur) flush(seg);
        mma_unit(acc, wb[u], xb[u][0], xb[u][1], base4);
      }
    }
    if ((FL & 8) && !exl) {
      const int col = int(er.x >> 16);
#pragma unroll
      for (int t = 0; t < 8; t++) exv[t] = (er.x != 0xffffffffu && t < m) ? __bfloat162float(x[(size_t)t * K + col]) : 0.f;
      exl = true;
    }
    b = nb;
  }
  int nseg = cnt >> kbs;
  flush(nseg);
  if (FL & 8) {
    if (!exl) {
      const int col = int(er.x >> 16);
#pragma unroll
      for (int t = 0; t < 8; t++) exv[t] = (er.x != 0xffffffffu && t < m) ? __bfloat162float(x[(size_t)t * K + col]) : 0.f;
    }
    if (er.x != 0xffffffffu) {
      const int row = int(er.x & 0xFF), sg = int((er.x >> 8) & 0xFF);
      const float wv = bf16bits(er.y & 0xFFFF), vv = bf16bits(er.y >> 16);
#pragma unroll
      for (int t = 0; t < 8; t++) if (t < m) atomicAdd(&myslot[sg * SEGF + t * RS + row], exv[t] * wv - exv[t] * vv);
    }
  }
  __syncthreads();
  const int nout = nseg * m * 16;
  for (int o = threadIdx.x; o < nout; o += 512) {
    int sg = o / (m * 16), rem = o - sg * m * 16, t = rem >> 4, r = rem & 15;
    float v = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) v += slots[ww][sg][((FL & 1) ? t * RS : 0) + r];
    out[(size_t)t * N + ((beg >> kbs) + sg) * 16 + r] = __float2bfloat16(v);
  }
}
}  // namespace b3
void build3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t emax, int64_t S, int64_t KB, int64_t base, int64_t U, int64_t fl) {
  auto st = at::cuda::getCurrentCUDAStream();
  int kbs = 31 - __builtin_clz((int)KB);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  const uint2* ep = (const uint2*)esc.data_ptr();
  uint32_t b4 = (uint32_t)base * 0x01010101u;
  int m = x.size(0), K = KB * 64, N = out.size(1);
#define B3(u, f) if (U == u && fl == f) { b3::kern<u, f><<<132, 512, 0, st>>>(wp, xp, op, ep, (int)emax, m, S, KB, kbs, K, N, b4); return; }
  B3(2, 0) B3(2, 1) B3(2, 3) B3(2, 7) B3(2, 15) B3(2, 9) B3(4, 0) B3(4, 1) B3(4, 9) B3(4, 15)
  TORCH_CHECK(false, "bad build3 config");
}
