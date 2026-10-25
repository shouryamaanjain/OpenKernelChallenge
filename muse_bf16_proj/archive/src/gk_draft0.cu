// Generic tensor-core kernel (m >= 9) on 12-bit compressed BF16 weights ("natural" k order inside a unit, so each
// lane's decoded registers are exactly its wgmma A fragment). D[64 rows x NT tokens] per warpgroup on
// wgmma.m64nNTk16 (A = decoded weights in registers, B = x tile in shared memory, K-major, 128B swizzle, by TMA).
// CTA = NWG consumer warpgroups (64 rows each) + 1 producer warp. A CTA work item is (row group of NWG*64 rows,
// K range of KR k-blocks); x tiles are shared by all warpgroups. Stage = SQ k-blocks: one TMA box of x per x
// k-block and one bulk copy of SQ units per strip. Split K: partials red.add into an FP32 workspace [row][token];
// the CTA that completes a row group (by k-block count) converts it to the output and re-zeroes the workspace.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace gk {
#define DEV __device__ __forceinline__
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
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
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV void red_v2(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(a), "f"(b) : "memory");
}
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

@@WGMMA@@

// smem: [STAGES][ x: XPS tiles of NT*128 B | w: NWG*4 strips * SQ * 1536 B ], then barriers.
template <int NT, int NWG, int SQ, int XDIV, int STAGES>
struct Geo {
  static constexpr int XPS = SQ / XDIV;                       // x tiles per stage
  static constexpr int XT = ((NT * 128 + 1023) / 1024) * 1024;  // one x tile (1024-aligned)
  static constexpr int WB = NWG * 4 * SQ * 1536;
  static constexpr int STG = ((XPS * XT + WB + 1023) / 1024) * 1024;
  static constexpr int SMEM = STAGES * STG + 1024 + 256;
};

struct Params {
  const uint8_t* w;         // units [S][KB][1536]
  const uint32_t* esc;      // [G][NWG*4][64]
  void* out;                // [m][N] bf16 (or fp32)
  float* ws;                // [N][NT] fp32, zero
  int* cnt;                 // [rowgroups]
  int m, N, KB, KR, S;      // S = number of K splits; KR = k-blocks per split (multiple of SQ)
  int rgroups;              // row groups
  int TT;                   // token tiles of NT
  uint32_t base4, base4b;
};

template <int NT, int NWG, int SQ, int XDIV, int STAGES, bool F32OUT>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p) {
  using GG = Geo<NT, NWG, SQ, XDIV, STAGES>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint64_t* full = (uint64_t*)(smem + STAGES * GG::STG);
  uint64_t* empty = full + STAGES;
  int* s_last = (int*)(empty + STAGES);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int NCW = NWG * 4;                       // consumer warps
  const int item = blockIdx.x;
  const int rg = item / (p.TT * p.S), tt = (item / p.S) % p.TT, ks = item % p.S;
  const int cidx = rg * p.TT + tt;               // reduction counter
  const int kb0 = ks * p.KR;
  const int nst = p.KR / SQ;
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
  }
  __syncthreads();
  const uint32_t sbase = smem_u32(smem);
  if (warp == NCW) {
    // producer
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wrow = p.w + ((size_t)rg * NCW * p.KB + kb0) * 1536;
      for (int it = 0; it < nst; it++) {
        const int slot = it % STAGES;
        if (it >= STAGES) mbar_wait(smem_u32(&empty[slot]), ((it / STAGES) - 1) & 1);
        const uint32_t bar = smem_u32(&full[slot]);
        const uint32_t sb = sbase + slot * GG::STG;
        mbar_expect_tx(bar, GG::XPS * NT * 128 + GG::WB);
#pragma unroll
        for (int q = 0; q < GG::XPS; q++) tma_2d(sb + q * GG::XT, &xmap, ((kb0 + it * SQ) / XDIV + q) * 64, tt * NT, bar);
        for (int sr = 0; sr < NCW; sr++)
          bulk_g2s(sb + GG::XPS * GG::XT + sr * SQ * 1536, wrow + ((size_t)sr * p.KB + it * SQ) * 1536, SQ * 1536, bar, pol);
      }
    }
    return;
  }
  // consumers
  const int wg = warp >> 2;            // warpgroup
  const uint32_t* er = p.esc + ((size_t)item * NCW + warp) * 64;
  const uint32_t rec0 = er[lane], rec1 = er[32 + lane];
  uint32_t rnext = __shfl_sync(0xffffffffu, rec0, 0);
  int eidx = 0;
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
  for (int it = 0; it < nst; it++) {
    const int slot = it % STAGES;
    mbar_wait(smem_u32(&full[slot]), (it / STAGES) & 1);
    const uint32_t sb = sbase + slot * GG::STG;
#pragma unroll
    for (int q = 0; q < SQ; q++) {
      const int kbl = it * SQ + q;   // local k-block
      const uint32_t ua = sb + GG::XPS * GG::XT + (warp * SQ + q) * 1536 + lane * 16;
      const uint4 w0 = lds128(ua), w1 = lds128(ua + 512), w2 = lds128(ua + 1024);
      uint32_t b4 = p.base4;
      if (XDIV == 2) b4 = (q & 1) ? p.base4b : p.base4;
      uint32_t a[16];
      const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
        const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
        a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
      if ((rnext & 0xFFu) == (uint32_t)kbl) {
        do {
          if (lane == (int)((rnext >> 8) & 31)) {
            const int e = (rnext >> 13) & 31;
            const uint32_t hb = rnext >> 18;
            const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
            const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
            for (int qq = 0; qq < 16; qq++)
              if ((e >> 1) == qq) a[qq] = (a[qq] & msk) | val;
          }
          eidx++;
          rnext = __shfl_sync(0xffffffffu, eidx < 32 ? rec0 : rec1, eidx & 31);
        } while ((rnext & 0xFFu) == (uint32_t)kbl);
      }
      const uint64_t d0 = make_desc(sb + (q / XDIV) * GG::XT);
      wg_fence();
#pragma unroll
      for (int s = 0; s < 4; s++) wgmma_nt<NT>(acc, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], d0 + 2 * s);
      wg_commit();
    }
    wg_wait<0>();
    if ((tid & 127) == 0) mbar_arrive(smem_u32(&empty[slot]));
  }
  // epilogue. acc[4i + {0,1,2,3}] = D[row g (+8 for 2,3)][token 8i + 2c (+1 for odd)]
  const int g = lane >> 2, c = lane & 3;
  const int row0 = rg * NCW * 16 + warp * 16;   // this warp's strip
  if (p.S == 1) {
    // direct: out[t][row]
#pragma unroll
    for (int i = 0; i < NT / 8; i++) {
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const int t = tt * NT + 8 * i + 2 * c + (h & 1), r = row0 + g + 8 * (h >> 1);
        if (t < p.m) {
          if (F32OUT) ((float*)p.out)[(size_t)t * p.N + r] = acc[4 * i + h];
          else ((__nv_bfloat16*)p.out)[(size_t)t * p.N + r] = __float2bfloat16(acc[4 * i + h]);
        }
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < NT / 8; i++) {
    const int t = tt * NT + 8 * i + 2 * c;
    const int WST = p.TT * NT;
    if (t < p.m) {
      red_v2(p.ws + (size_t)(row0 + g) * WST + t, acc[4 * i + 0], acc[4 * i + 1]);
      red_v2(p.ws + (size_t)(row0 + g + 8) * WST + t, acc[4 * i + 2], acc[4 * i + 3]);
    }
  }
  __threadfence();
  named_sync(1, NWG * 128);
  if (tid == 0) *s_last = (atomicAdd(&p.cnt[cidx], 1) + 1 == p.S);
  named_sync(1, NWG * 128);
  if (*s_last) {
    __threadfence();
    const int R = NCW * 16, WST = p.TT * NT;
    const int mt = min(NT, p.m - tt * NT);
    float* wsr = p.ws + (size_t)rg * R * WST + tt * NT;
    for (int o = tid; o < R * mt; o += NWG * 128) {
      const int t = o / R, r = o - t * R;
      const float v = __ldcg(wsr + (size_t)r * WST + t);
      if (F32OUT) ((float*)p.out)[(size_t)(tt * NT + t) * p.N + rg * R + r] = v;
      else ((__nv_bfloat16*)p.out)[(size_t)(tt * NT + t) * p.N + rg * R + r] = __float2bfloat16(v);
    }
    named_sync(1, NWG * 128);
    for (int o = tid; o < R * NT / 4; o += NWG * 128) {
      const int r = o / (NT / 4), q4 = o - r * (NT / 4);
      __stcg((float4*)(wsr + (size_t)r * WST) + q4, make_float4(0.f, 0.f, 0.f, 0.f));
    }
    if (tid == 0) p.cnt[cidx] = 0;
  }
}
}  // namespace gk

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

template <int NT, int NWG, int SQ, int XDIV, int STAGES, bool F32OUT>
static void launch(const CUtensorMap& map, const gk::Params& p, int G, cudaStream_t st) {
  using GG = gk::Geo<NT, NWG, SQ, XDIV, STAGES>;
  auto k = gk::kern<NT, NWG, SQ, XDIV, STAGES, F32OUT>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }
  k<<<G, NWG * 128 + 32, GG::SMEM, st>>>(map, p);
}

void gk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt,
            int64_t KB, int64_t KR, int64_t S, int64_t base, int64_t baseb, int64_t cfg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  gk::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = out.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.m = m; p.N = N; p.KB = (int)KB; p.KR = (int)KR; p.S = (int)S;
  p.base4 = (uint32_t)base * 0x01010101u; p.base4b = (uint32_t)baseb * 0x01010101u;
  // cfg = NT*1000 + NWG*100 + SQ*10 + XDIV
  const int NT = (int)(cfg / 1000), NWG = (int)(cfg / 100 % 10), SQ = (int)(cfg / 10 % 10), XDIV = (int)(cfg % 10);
  p.rgroups = N / (NWG * 64);
  p.TT = (m + NT - 1) / NT;
  const int G = p.rgroups * p.TT * (int)S;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)NT};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
  const bool f32 = out.scalar_type() == torch::kFloat32;
#define GKL(nt, nwg, sq, xd, stg)                                                     \
  if (NT == nt && NWG == nwg && SQ == sq && XDIV == xd) {                             \
    if (f32) launch<nt, nwg, sq, xd, stg, true>(map, p, G, st);                       \
    else launch<nt, nwg, sq, xd, stg, false>(map, p, G, st);                          \
    return;                                                                           \
  }
  @@GK_CONFIGS@@
  TORCH_CHECK(false, "gk: no instantiation for cfg ", cfg);
}
