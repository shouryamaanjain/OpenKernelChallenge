// mq (prototype v0): m <= 32 GEMM on 12-bit d9 units, mma.sync m16n8k16 per warp (A = decoded W, B = x).
// CTA = NRG row groups x 32 rows over the whole K (no split): 1 producer warp (TMA: W bulk copy + x tiles per slot),
// C = NRG * P consumer warps; warp (g, p) owns row group g and every P-th k-block (K phase p). A slot = P k-blocks:
// W [P][NRG][2 strips][1536] + x [P][8 MT tokens][128 B] (128B swizzle). Consumers copy their k-block into registers,
// release the slot, then decode + mma; the next slot's loads are issued before the current block's math.
// Epilogue: the P phase partials of each row group are summed through shared memory, one BF16 rounding.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace mq {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Params {
  const uint8_t* w;        // [G][NSL][P][NRG][2][1536] (ILV: [NSL][G][...])
  __nv_bfloat16* out;      // [m, N]
  long long* dbg;
  int m, N, KB, G;
  uint32_t base4;
};

template <int MT, int NRG, int P, int NS, int ILV, int ABL>
struct Cfg {
  static constexpr int C = NRG * P, THREADS = (C + 1) * 32;
  static constexpr int WSLOT = P * NRG * 2 * 1536;          // W bytes per slot
  static constexpr int XT = 8 * MT * 128;                    // x tile per k-block
  static constexpr int XSLOT = P * XT;
  static constexpr int SLOT = WSLOT + XSLOT;                 // multiple of 1024 when XT is
  static constexpr int OFF_BAR = NS * SLOT;
  static constexpr int SMEM = 1024 + OFF_BAR + 2 * NS * 8;
  static constexpr int RED = C * 32 * 2 * MT * 4 * 4;        // epilogue partials (reuses the ring)
  static_assert(RED <= OFF_BAR, "epilogue buffer");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int MT, int NRG, int P, int NS, int ILV, int ABL>
__global__ void __launch_bounds__(Cfg<MT, NRG, P, NS, ILV, ABL>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p) {
  using CF = Cfg<MT, NRG, P, NS, ILV, ABL>;
  extern __shared__ uint8_t smraw[];
  const uint32_t sb = (s2u(smraw) + 1023) & ~1023u;
  uint8_t* smp = smraw + (sb - s2u(smraw));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cta = blockIdx.x;
  const int NSL = p.KB / P;
  const uint32_t bar_full = sb + CF::OFF_BAR, bar_empty = bar_full + NS * 8;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(bar_full + i * 8, 1); mbar_init(bar_empty + i * 8, CF::C); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == CF::C) {   // producer
    if (lane == 0) {
      uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wbase = ILV ? p.w + (size_t)cta * CF::WSLOT : p.w + (size_t)cta * NSL * CF::WSLOT;
      const size_t wstride = ILV ? (size_t)p.G * CF::WSLOT : (size_t)CF::WSLOT;
      for (int s = 0; s < NSL; s++) {
        const int slot = s % NS;
        if (s >= NS) mbar_wait(bar_empty + slot * 8, ((s / NS) - 1) & 1);
        const uint32_t dst = sb + slot * CF::SLOT;
        mbar_expect_tx(bar_full + slot * 8, (ABL & 8) ? CF::XSLOT : CF::SLOT);
        if (!(ABL & 8)) bulk_g2s(dst, wbase + (size_t)s * wstride, CF::WSLOT, bar_full + slot * 8, pol);
#pragma unroll 1
        for (int q = 0; q < P; q++) tma_2d(dst + CF::WSLOT + q * CF::XT, &xmap, (s * P + q) * 64, 0, bar_full + slot * 8);
      }
    }
    return;
  }
  // consumer warp (g, ph)
  const int g = warp / P, ph = warp % P;
  const int g8 = lane >> 2, t = lane & 3;
  float acc[2][MT][4];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  const uint32_t woff = ((ph * NRG + g) * 2) * 1536 + lane * 16;
  uint32_t xoff[MT][2];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) xoff[i][j] = CF::WSLOT + ph * CF::XT + (8 * i + g8) * 128 + (((2 * t + j) ^ g8) << 4);
  uint4 wv[2][2][3], xv[2][MT][2];
  auto load = [&](int s, int b) {
    const int slot = s % NS;
    mbar_wait(bar_full + slot * 8, (s / NS) & 1);
    const uint32_t base = sb + slot * CF::SLOT;
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int q = 0; q < 3; q++) wv[b][r][q] = lds128(base + woff + r * 1536 + q * 512);
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) xv[b][i][j] = lds128(base + xoff[i][j]);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_empty + slot * 8);
  };
  auto math = [&](int b) {
#pragma unroll
    for (int st = 0; st < 4; st++) {
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const uint32_t lg = (&wv[b][r][0].x)[st], lg8 = (&wv[b][r][1].x)[st], cw = (&wv[b][r][2].x)[st];
        const uint32_t hg = (cw & 0x87878787u) + p.base4;
        const uint32_t hg8 = (__funnelshift_r(cw, cw, 4) & 0x87878787u) + p.base4;
        uint32_t a[4];
        a[0] = prmt(lg, hg, 0x5140); a[1] = prmt(lg8, hg8, 0x5140);
        a[2] = prmt(lg, hg, 0x7362); a[3] = prmt(lg8, hg8, 0x7362);
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint32_t b0 = (&xv[b][i][st >> 1].x)[2 * (st & 1)], b1 = (&xv[b][i][st >> 1].x)[2 * (st & 1) + 1];
          if (ABL & 1) acc[r][i][0] += __int_as_float((a[0] ^ a[3] ^ b0 ^ b1) & 0x3f00ffffu);
          else mma16816(acc[r][i], a, b0, b1);
        }
      }
    }
  };
  long long t0 = clock64();
  load(0, 0);
  int s = 0;
  for (; s + 2 <= NSL; s += 2) {
    load(s + 1, 1);
    math(0);
    if (s + 2 < NSL) load(s + 2, 0);
    math(1);
  }
  if (s < NSL) math(0);
  long long t1 = clock64();
  // epilogue: partials -> smem [g][ph][elem][lane], sum over ph
  asm volatile("bar.sync 1, %0;" :: "n"(CF::C * 32));   // consumers only (the producer warp exited); all slots consumed
  float* red = (float*)smp;
  constexpr int E = 2 * MT * 4;
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int q = 0; q < 4; q++) red[((g * P + ph) * E + (r * MT + i) * 4 + q) * 32 + lane] = acc[r][i][q];
  asm volatile("bar.sync 2, %0;" :: "n"(CF::C * 32));
  // warp (g, ph) finalizes elements e = ph, ph + P, ...
  for (int e = ph; e < E; e += P) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < P; q++) v += red[((g * P + q) * E + e) * 32 + lane];
    const int r = e / (MT * 4), i = (e / 4) % MT, qq = e & 3;
    const int row = cta * (NRG * 32) + g * 32 + r * 16 + g8 + ((qq & 2) ? 8 : 0);
    const int tok = 8 * i + 2 * t + (qq & 1);
    if (tok < p.m) p.out[(size_t)tok * p.N + row] = __float2bfloat16_rn(v);
  }
  if (p.dbg && lane == 0) { p.dbg[(cta * CF::C + warp) * 2] = t0; p.dbg[(cta * CF::C + warp) * 2 + 1] = t1; }
}
}  // namespace mq

static PFN_cuTensorMapEncodeTiled_v12000 mq_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

#define MQ_LIST(X) \
  X(4, 2, 4, 5, 0, 0) X(4, 2, 4, 5, 1, 0) X(4, 1, 8, 4, 0, 0) X(4, 1, 8, 4, 1, 0) X(4, 2, 6, 3, 1, 0) X(4, 1, 12, 2, 1, 0) \
  X(2, 2, 4, 6, 1, 0) X(2, 1, 8, 5, 1, 0) X(2, 2, 6, 4, 1, 0) X(4, 2, 4, 5, 1, 1) X(4, 2, 4, 5, 1, 8) X(4, 1, 8, 4, 1, 1) X(4, 1, 8, 4, 1, 8) \
  X(4, 2, 2, 8, 1, 0) X(2, 2, 2, 10, 1, 0) X(4, 2, 8, 2, 1, 0)

void mq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t MT, int64_t NRG,
            int64_t P, int64_t NS, int64_t ILV, int64_t abl, torch::Tensor dbg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 8 * MT && K == KB * 64 && KB % P == 0, "mq: shape");
  TORCH_CHECK(N % (NRG * 32) == 0, "mq: N");
  mq::Params p;
  p.w = (const uint8_t*)w.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.G = N / (NRG * 32);
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(8 * MT)};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = mq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "mq: x tensor map failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
#define MQL(mt, nrg, pp, ns, ilv, ab)                                                                   \
  if (MT == mt && NRG == nrg && P == pp && NS == ns && ILV == ilv && abl == ab) {                       \
    using CF = mq::Cfg<mt, nrg, pp, ns, ilv, ab>;                                                       \
    auto kf = mq::kern<mt, nrg, pp, ns, ilv, ab>;                                                       \
    static bool init = false;                                                                           \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, CF::SMEM); init = true; } \
    kf<<<p.G, CF::THREADS, CF::SMEM, st>>>(xmap, p);                                                    \
    return;                                                                                             \
  }
  MQ_LIST(MQL)
  TORCH_CHECK(false, "mq: no instantiation");
}
