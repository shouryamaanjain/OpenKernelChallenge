
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace ms {
constexpr int HD = 4096;
constexpr int GRAN = 1152;
constexpr int NGR = 32;                    // granules (128-K blocks) per m-tile
constexpr int MT1 = 512, MT2 = 256;        // m-tiles per expert (W13: 8192 rows, W2: 4096 rows)
constexpr int WB = 16 * GRAN;              // 18432 weight bytes per stage
constexpr int BMAX = 64 * 256;             // 16 KB: the B tile of a stage (Np x stage-K x 2 B)
constexpr int STAGE = WB + BMAX;           // 34816
constexpr int NS = 5;                      // ring stages (174 KB)
constexpr int NTHREADS = 384;              // warps 0-7 consumers, 8 producer, 9 scout, 10-11 gather helpers
constexpr int NEXP = 32;
constexpr int MAXVE = 64;
constexpr int MAXU = 4096;
constexpr int QN = 32;                     // unit queue depth
// sched buffer (int32): header, VE table, unit list, route tables
constexpr int SH_NV = 0, SH_NU13 = 1, SH_NU2S = 2, SH_NUP = 3, SH_ROWS = 4, SH_T = 5;
constexpr int SH_VE = 16;                  // 8 ints per ve: e, row0, Np, nreal, nU13, rclass, mt1 (m-tiles per W13 unit), nU2
constexpr int SH_UL = 1024;                // unit list [MAXU]
constexpr int SH_TR = SH_UL + MAXU;        // tokrows [256][8]: packed row of token t's local route k (or -1)
constexpr int SH_RT = SH_TR + 2048;        // rt[row]: token of the packed row (or -1 for padding)
constexpr int SH_RV = SH_RT + 2560;        // rv[row]: virtual expert of the packed row
constexpr int SH_SIZE = SH_RV + 2560;
// ctrl buffer (int32, zeroed by the prep kernel): cnt13[ve], rows-ready[ve], pool claim counter
constexpr int C_CNT13 = 0, C_ROWS = 64, C_POOL = 128, C_SIZE = 160;
// tensor maps in a device buffer: 0-2 W1 (rclass 0,1,2), 3-5 W2, 6+ B maps: (buffer x 8 Np classes): 6 + 16*b + npc
constexpr int TM_W1 = 0, TM_W2 = 3, TM_B = 6;   // B maps: TM_B + 8 * buffer (0 xp, 1 h1) + Np / 8 - 1

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0; }
__device__ __forceinline__ void mbar_arrive_pred(uint32_t bar, int lane, bool pred) {
  asm volatile("{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
               "@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane), "r"((int)pred) : "memory"); }
__device__ __forceinline__ uint64_t l2_evict_first() { uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory"); }
__device__ __forceinline__ void tma3_ef(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
               ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ void tmap_prefetch(const CUtensorMap* tm) { asm volatile("prefetch.tensormap [%0];" ::"l"(tm) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgmma_n8(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n24(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n40(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n56(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 8) wgmma_n8(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 24) wgmma_n24(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 40) wgmma_n40(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 56) wgmma_n56(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 64) wgmma_n64(d, a0, a1, a2, a3, desc);
}
// B smem tile: [chunks of 64 K][Np rows][128 B], 128B-swizzled (TMA SWIZZLE_128B); K-major descriptor: SBO 1024 (8 rows),
// layout type 1 (128B swizzle); per k16 step the start address advances 32 B inside the 128-B swizzle atom.
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// the sibling's scale bytes: e5m3 of sf * 2^7 -> bf16x2 (s, s) with the exponent offset folded (0x7000)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// packed K order inside every 64-wide chunk: logical k-step s, index i -> physical 16 * ((i % 8) / 2) + 4 s + 2 (i / 8) + i % 2
__device__ __forceinline__ int kperm(int o) {   // o in [0, 64): packed position -> physical offset
  const int s = o >> 4, i = o & 15;
  return 16 * ((i & 7) >> 1) + 4 * s + 2 * (i >> 3) + (i & 1);
}
__device__ __forceinline__ int kperm_inv(int ph) {   // physical offset -> packed position
  const int c = ph >> 4, r = ph & 15, s = r >> 2, hi = (r >> 1) & 1, lo = r & 1;
  return 16 * s + 2 * c + 8 * hi + lo;
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

struct Params {
  const uint8_t* w1; const uint8_t* w2;
  const __nv_bfloat16* pn;       // [T][4096] normalized pooled rows
  const int* ids; const float* wts; const int* ls_ptr;
  const float* gs1; const float* gs2; const float* postw;
  __nv_bfloat16* xp;             // [RMAX][4096] packed, K-permuted token rows (W13 B)
  __nv_bfloat16* h1;             // [RMAX][4096] packed inter rows (W2 B)
  __nv_bfloat16* z;              // [RMAX][4096] per-row W2 outputs (x postw x gs2)
  float* ss;                     // [RMAX] per-row sums of squares (zero at rest)
  int* sched; int* ctrl;
  const CUtensorMap* tmaps;
  __nv_bfloat16* out;            // [T][4096]
  int T;
};

__device__ __forceinline__ int unit_ve(int u) { return u & 63; }
__device__ __forceinline__ int unit_kind(int u) { return (u >> 6) & 1; }
__device__ __forceinline__ int unit_mt0(int u) { return (u >> 7) & 511; }
__device__ __forceinline__ int unit_rc(int u) { return (u >> 16) & 3; }
__device__ __forceinline__ int make_unit(int ve, int kind, int mt0, int rc) { return ve | (kind << 6) | (mt0 << 7) | (rc << 16); }

// ------------------------------------------------------------------ prep: counts, virtual experts, units, route tables
__global__ void __launch_bounds__(1024) prep_kernel(const Params p) {
  __shared__ int cnt[NEXP], fill[NEXP], vemap[NEXP][4], nve_s;
  __shared__ int ve_e[MAXVE], ve_np[MAXVE], ve_nr[MAXVE], ve_row0[MAXVE], ve_rc[MAXVE], ve_u13[MAXVE], ve_u2[MAXVE], ve_g[MAXVE];
  __shared__ int pre13[MAXVE + 1], pre2[MAXVE + 1];
  const int tid = threadIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int T = p.T, ls = *p.ls_ptr;
  if (tid < NEXP) { cnt[tid] = 0; fill[tid] = 0; }
  if (tid < C_SIZE) p.ctrl[tid] = 0;
  for (int i = tid; i < 2048; i += 1024) p.sched[SH_TR + i] = -1;
  __syncthreads();
  for (int r = tid; r < T * 8; r += 1024) {
    const int e = ((p.ids[r] - ls) % 256 + 256) % 256;
    if (e < NEXP) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int nve = 0;
    for (int e = 0; e < NEXP; e++) {
      const int c = cnt[e];
      for (int g = 0; g * 64 < c; g++) {
        const int nr = min(64, c - 64 * g);
        ve_e[nve] = e; ve_nr[nve] = nr; ve_np[nve] = (nr + 7) & ~7; ve_g[nve] = g;
        nve++;
      }
    }
    // hottest first (stable insertion sort on Np, then nreal)
    for (int i = 1; i < nve; i++) {
      const int ke = ve_e[i], knr = ve_nr[i], knp = ve_np[i], kg = ve_g[i];
      int j = i - 1;
      while (j >= 0 && (ve_np[j] < knp || (ve_np[j] == knp && ve_nr[j] < knr))) {
        ve_e[j + 1] = ve_e[j]; ve_nr[j + 1] = ve_nr[j]; ve_np[j + 1] = ve_np[j]; ve_g[j + 1] = ve_g[j]; j--;
      }
      ve_e[j + 1] = ke; ve_nr[j + 1] = knr; ve_np[j + 1] = knp; ve_g[j + 1] = kg;
    }
    int row = 0;
    pre13[0] = 0; pre2[0] = 0;
    for (int v = 0; v < nve; v++) {
      const int np = ve_np[v];
      const int rc = np >= 24 ? 2 : (np == 16 ? 1 : 0);
      ve_rc[v] = rc; ve_row0[v] = row; row += np;
      ve_u13[v] = MT1 >> (2 + rc);     // 128 / 64 / 32 units
      ve_u2[v] = MT2 >> (2 + rc);      // 64 / 32 / 16
      pre13[v + 1] = pre13[v] + ve_u13[v];
      pre2[v + 1] = pre2[v] + ve_u2[v];
      vemap[ve_e[v]][ve_g[v]] = v;
      int* vt = p.sched + SH_VE + 8 * v;
      vt[0] = ve_e[v]; vt[1] = ve_row0[v]; vt[2] = np; vt[3] = ve_nr[v]; vt[4] = ve_u13[v]; vt[5] = rc; vt[6] = 4 << rc; vt[7] = ve_u2[v];
    }
    nve_s = nve;
    const int nu13 = pre13[nve], nu2 = pre2[nve];
    int npool = (nu13 + nu2) / 5;          // the last 20% of all units (cold W2 units) are claimed dynamically
    if (npool > nu2) npool = nu2;
    p.sched[SH_NV] = nve; p.sched[SH_NU13] = nu13; p.sched[SH_NU2S] = nu2 - npool; p.sched[SH_NUP] = npool;
    p.sched[SH_ROWS] = row; p.sched[SH_T] = T;
  }
  __syncthreads();
  const int nve = nve_s;
  const int nu13 = pre13[nve], nu2 = pre2[nve];
  // unit list: W13 units (ve-major, hottest first), then W2 units (same order)
  for (int i = tid; i < nu13 + nu2; i += 1024) {
    int v = 0, u, kind;
    if (i < nu13) { kind = 0; while (pre13[v + 1] <= i) v++; u = i - pre13[v]; }
    else { kind = 1; const int j = i - nu13; while (pre2[v + 1] <= j) v++; u = j - pre2[v]; }
    const int rc = ve_rc[v];
    p.sched[SH_UL + i] = make_unit(v, kind, u * (4 << rc), rc);
  }
  // padding rows of every ve: rt = -1, rv = ve
  for (int v = 0; v < nve; v++)
    for (int r = tid; r < ve_np[v]; r += 1024) { p.sched[SH_RT + ve_row0[v] + r] = -1; p.sched[SH_RV + ve_row0[v] + r] = v; }
  __syncthreads();
  // route -> packed row (deterministic per route order is not needed: any order within an expert is fine)
  for (int r = tid; r < T * 8; r += 1024) {
    const int e = ((p.ids[r] - ls) % 256 + 256) % 256;
    if (e < NEXP) {
      const int pos = atomicAdd(&fill[e], 1);
      const int v = vemap[e][pos >> 6];
      const int row = ve_row0[v] + (pos & 63);
      p.sched[SH_RT + row] = r >> 3;
      p.sched[SH_TR + r] = row;
    }
  }
}

// ------------------------------------------------------------------ main kernel
struct __align__(16) Shared {
  unsigned long long full[NS], empty[NS];
  int sdesc[NS];               // per slot: unit | (stage index << 20) | (last stage << 31)
  int ve_e[MAXVE], ve_row0[MAXVE], ve_np[MAXVE], ve_nr[MAXVE], ve_u13[MAXVE], ve_rc[MAXVE];
  int ready[MAXVE];            // bit 0: token rows packed, bit 1: W13 complete
  int queue[QN];               // unit codes (-1: end)
  int qhead, qtail, next_i;    // producer consumes at qhead, scout fills at qtail; next static snake row
  int nv, nu13, nu2s, nup, rows, T;
  float ssum[64];              // per-unit sum of squares per token column (W2 epilogue)
  float red[128 * 4];          // rclass 0 (Np 8): warpgroup 1's partial accumulator
  float gs1[NEXP], gs2[NEXP];
};

// consumer: one stage of one unit for this warp. TM m64 tiles; the warp's granules at gidx(t, gi); k-steps over GI granules.
template <int N, int TM, int GI>
__device__ __forceinline__ void stage_mma(const uint8_t* stg, uint32_t stg_s, int np, float (*acc)[N / 2], int gbase, int gstride, int bchunk0, int wi, int lane) {
  // gbase + t * gstride + gi: granule index of tile t, granule gi within the stage; B chunk = bchunk0 + 2 * gi + jj
  const uint64_t d0 = bdesc(stg_s + WB);
  const uint32_t bstride = (uint32_t)np * 128;   // bytes per 64-K chunk of the B tile
#pragma unroll
  for (int gi = 0; gi < GI; gi++) {
    uint4 q0[TM], q1[TM];
    uint32_t sw[TM];
#pragma unroll
    for (int t = 0; t < TM; t++) {
      const uint8_t* mt = stg + (gbase + t * gstride + gi) * GRAN;
      q0[t] = *reinterpret_cast<const uint4*>(mt + lane * 16);
      q1[t] = *reinterpret_cast<const uint4*>(mt + 512 + lane * 16);
      sw[t] = *reinterpret_cast<const uint32_t*>(mt + 1024 + lane * 4);
    }
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      uint32_t Sg[TM], Sh[TM];
#pragma unroll
      for (int t = 0; t < TM; t++) { Sg[t] = scale2(sw[t], 2 * jj); Sh[t] = scale2(sw[t], 2 * jj + 1); }
      uint32_t A[4][TM][4];
#pragma unroll
      for (int s = 0; s < 4; s++)
#pragma unroll
        for (int t = 0; t < TM; t++) dequant(sel4(jj == 0 ? q0[t] : q1[t], s), Sg[t], Sh[t], A[s][t][0], A[s][t][1], A[s][t][2], A[s][t][3]);
      wg_fence();
      const uint32_t boff = (uint32_t)(bchunk0 + 2 * gi + jj) * bstride;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + ((boff + 32 * s) >> 4));
#pragma unroll
        for (int t = 0; t < TM; t++) wgmma<N>(acc[t], A[s][t][0], A[s][t][1], A[s][t][2], A[s][t][3], desc);
      }
      wg_commit();
      wg_wait<1>();
    }
  }
}

template <int N>
__device__ void consumer(const Params& p, Shared& S, uint8_t* ring, uint32_t ring_s, int& c, int unit, int wg, int wi, int lane) {
  const int ve = unit_ve(unit), kind = unit_kind(unit), mt0 = unit_mt0(unit), rc = unit_rc(unit);
  const int np = S.ve_np[ve], nreal = S.ve_nr[ve], row0 = S.ve_row0[ve], e = S.ve_e[ve];
  const int nst = rc == 2 ? 32 : (rc == 1 ? 16 : 8);   // stages per unit (K 4096 / stage K)
  float acc[2][N / 2];
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[t][i] = 0.f;
  const uint32_t full = smem_u32(&S.full[0]), empty = smem_u32(&S.empty[0]);
  for (int g = 0; g < nst; g++, c++) {
    const int s = c % NS;
    mbar_wait(full + s * 8, (c / NS) & 1);
    const uint8_t* stg = ring + s * STAGE;
    const uint32_t stg_s = ring_s + s * STAGE;
    if (rc == 2) stage_mma<N, 2, 1>(stg, stg_s, np, acc, 4 * (2 * wg) + wi, 4, 0, wi, lane);            // 16 granules: tile t -> granule 4(2wg+t)+wi
    else if (rc == 1) stage_mma<N, 1, 2>(stg, stg_s, np, acc, (4 * wg + wi) * 2, 0, 0, wi, lane);       // 8 m-tiles x 2 granules: m-tile 4wg+wi
    else stage_mma<N, 1, 2>(stg, stg_s, np, acc, wi * 4 + 2 * wg, 0, 4 * wg, wi, lane);                 // 4 m-tiles x 4 granules: K half wg
    __syncwarp();
    mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, g > 0);   // the previous stage's wgmmas are complete (wait<1>)
  }
  wg_wait<0>();
  __syncwarp();
  mbar_arrive_pred(empty + ((c + NS - 1) % NS) * 8, lane, true);
  const int g_ = lane >> 2, cc = lane & 3;
  bool store = true;
  if (rc == 0) {   // K split over the two warpgroups: wg 1 hands its partial to wg 0 (N == 8 here)
    if (wg == 1) {
#pragma unroll
      for (int i = 0; i < N / 2; i++) S.red[(wi * 32 + lane) * 4 + (i & 3)] = acc[0][i];
    }
    named_bar(1, 256);
    if (wg == 0) {
#pragma unroll
      for (int i = 0; i < N / 2; i++) acc[0][i] += S.red[(wi * 32 + lane) * 4 + (i & 3)];
    } else store = false;
  }
  const int ntile = rc == 2 ? 2 : 1;
  if (kind == 0) {   // W13: features 8 mt + g (gate rows g, up rows g + 8), tokens 8 j + 2 cc + h
    const float gsc = S.gs1[e];
    if (store) {
      for (int t = 0; t < ntile; t++) {
        const int mt = mt0 + (rc == 2 ? 4 * (2 * wg + t) + wi : (rc == 1 ? 4 * wg + wi : wi));
        const int f = 8 * mt + g_;
        const int col = (f >> 6) * 64 + kperm_inv(f & 63);
        __nv_bfloat16* dst = p.h1 + col;
#pragma unroll
        for (int j = 0; j < N / 8; j++) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int n = 8 * j + 2 * cc + h;
            const float ga = acc[t][4 * j + h] * gsc, ua = acc[t][4 * j + 2 + h] * gsc;
            if (n < nreal) dst[(size_t)(row0 + n) * HD] = __float2bfloat16(silu(ga) * ua);
          }
        }
      }
    }
    __threadfence();
    fence_proxy_async();
    named_bar(1, 256);
    if (wg == 0 && wi == 0 && lane == 0) red_release_add(p.ctrl + C_CNT13 + ve, 1);
  } else {   // W2: output rows 16 mt + g / + 8, z = y * postw * gs2 (bf16), sum of squares per token row
    const float gsc = S.gs2[e];
    float ssq[N / 4];
#pragma unroll
    for (int i = 0; i < N / 4; i++) ssq[i] = 0.f;
    if (store) {
      for (int t = 0; t < ntile; t++) {
        const int mt = mt0 + (rc == 2 ? 4 * (2 * wg + t) + wi : (rc == 1 ? 4 * wg + wi : wi));
        const int f0 = 16 * mt + g_, f1 = f0 + 8;
        const float w0 = __ldg(p.postw + f0) * gsc, w1 = __ldg(p.postw + f1) * gsc;
#pragma unroll
        for (int j = 0; j < N / 8; j++) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int n = 8 * j + 2 * cc + h;
            const float z0 = acc[t][4 * j + h] * w0, z1 = acc[t][4 * j + 2 + h] * w1;
            const __nv_bfloat16 b0 = __float2bfloat16(z0), b1 = __float2bfloat16(z1);
            const float r0 = __bfloat162float(b0), r1 = __bfloat162float(b1);
            ssq[2 * j + h] += r0 * r0 + r1 * r1;
            if (n < nreal) {
              __nv_bfloat16* zr = p.z + (size_t)(row0 + n) * HD;
              zr[f0] = b0; zr[f1] = b1;
            }
          }
        }
      }
    }
    // reduce over the 8 lanes sharing cc (g = 0..7), then over warps / tiles through shared memory
#pragma unroll
    for (int i = 0; i < N / 4; i++) {
      float v = ssq[i];
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      ssq[i] = v;
    }
    if (g_ == 0 && store) {
#pragma unroll
      for (int i = 0; i < N / 4; i++) atomicAdd(&S.ssum[8 * (i >> 1) + 2 * cc + (i & 1)], ssq[i]);
    }
    named_bar(1, 256);
    if (wg == 0 && wi == 0) {
      for (int n = lane; n < np; n += 32) {
        const float v = S.ssum[n];
        S.ssum[n] = 0.f;
        if (n < nreal) atomicAdd(p.ss + row0 + n, v);
      }
    }
  }
}

__device__ __forceinline__ void pack_row(const Params& p, int row, int lane) {
  // one warp: packed row <- token row, the 64-chunk K permutation (4-byte pairs), then the row's ve readiness count
  const int t = p.sched[SH_RT + row];
  if (t >= 0) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(p.pn + (size_t)t * HD);
    uint32_t* dst = reinterpret_cast<uint32_t*>(p.xp + (size_t)row * HD);
    // lane = packed pair index inside a chunk: s = lane / 8, hi = (lane / 4) & 1, cc = lane & 3 -> source pair 8 cc + 2 s + hi
    const int s = lane >> 3, hi = (lane >> 2) & 1, cc = lane & 3;
    const int sp = 8 * cc + 2 * s + hi;
#pragma unroll 8
    for (int ch = 0; ch < 64; ch++) dst[ch * 32 + lane] = __ldg(src + ch * 32 + sp);
    __threadfence();
    fence_proxy_async();
  }
  __syncwarp();
  if (lane == 0) red_release_add(p.ctrl + C_ROWS + p.sched[SH_RV + row], 1);
}

__device__ __forceinline__ int snake_pos(int i, int G, int b) { return (i & 1) ? i * G + (G - 1 - b) : i * G + b; }

__global__ void __launch_bounds__(NTHREADS, 1) moes_kernel(const Params p) {
  extern __shared__ __align__(1024) unsigned char smem[];
  uint8_t* ring = smem;
  Shared& S = *reinterpret_cast<Shared*>(smem + NS * STAGE);
  const uint32_t ring_s = smem_u32(ring);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  if (tid == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(smem_u32(&S.full[i]), 1); mbar_init(smem_u32(&S.empty[i]), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    S.qhead = 0; S.qtail = 0;
  }
  if (tid < 64) S.ssum[tid] = 0.f;
  if (tid < NEXP) { S.gs1[tid] = __ldg(p.gs1 + tid); S.gs2[tid] = __ldg(p.gs2 + tid); }
  if (warp == 8 && lane < 22) tmap_prefetch(p.tmaps + lane);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (warp == 9) {   // schedule header + VE table + the first queued units
    if (lane == 0) { S.nv = p.sched[SH_NV]; S.nu13 = p.sched[SH_NU13]; S.nu2s = p.sched[SH_NU2S]; S.nup = p.sched[SH_NUP]; S.rows = p.sched[SH_ROWS]; S.T = p.sched[SH_T]; }
    __syncwarp();
    const int nv = S.nv;
    for (int v = lane; v < nv; v += 32) {
      const int* vt = p.sched + SH_VE + 8 * v;
      S.ve_e[v] = vt[0]; S.ve_row0[v] = vt[1]; S.ve_np[v] = vt[2]; S.ve_nr[v] = vt[3]; S.ve_u13[v] = vt[4]; S.ve_rc[v] = vt[5];
      S.ready[v] = 0;
    }
    __syncwarp();
    if (lane == 0) {
      const int nstat = S.nu13 + S.nu2s;
      int n = 0, i = 0;
      for (; n < QN - 1 && i * G < nstat; i++) {
        const int pos = snake_pos(i, G, b);
        if (pos < nstat) S.queue[n++] = p.sched[SH_UL + pos];
      }
      S.qtail = n;
      S.next_i = i;
    }
  }
  __syncthreads();
  const int nu13 = S.nu13, nu2s = S.nu2s, nup = S.nup, rows = S.rows;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8) {
      // ---------------- producer (lane 0)
      if (lane == 0) {
        const uint64_t pol = l2_evict_first();
        const uint32_t full = smem_u32(&S.full[0]), empty = smem_u32(&S.empty[0]);
        int c = 0, qi = 0;
        for (;;) {
          while (qi >= *reinterpret_cast<volatile int*>(&S.qtail)) __nanosleep(64);
          const int unit = *reinterpret_cast<volatile int*>(&S.queue[qi % QN]);
          qi++;
          *reinterpret_cast<volatile int*>(&S.qhead) = qi;
          if (unit < 0) break;
          const int ve = unit_ve(unit), kind = unit_kind(unit), mt0 = unit_mt0(unit), rc = unit_rc(unit);
          const int np = S.ve_np[ve], row0 = S.ve_row0[ve], e = S.ve_e[ve];
          const int nst = rc == 2 ? 32 : (rc == 1 ? 16 : 8), gpm = 1 << (2 - rc), nchunk = 2 << (2 - rc);
          const CUtensorMap* tw = p.tmaps + (kind == 0 ? TM_W1 : TM_W2) + rc;
          const CUtensorMap* tb = p.tmaps + TM_B + 8 * kind + (np / 8 - 1);
          const int mtbase = e * (kind == 0 ? MT1 : MT2) + mt0;
          const int need = kind == 0 ? 1 : 3;
          for (int g = 0; g < nst; g++, c++) {
            const int s = c % NS;
            if (c >= NS) mbar_wait(empty + s * 8, ((c / NS) - 1) & 1);
            const uint32_t dst = ring_s + s * STAGE, bar = full + s * 8;
            *reinterpret_cast<volatile int*>(&S.sdesc[s]) = unit | (g << 20);
            mbar_expect_tx(bar, WB + np * (nchunk * 128));
            tma3_ef(dst, tw, 0, g * gpm, mtbase, bar, pol);
            // the B tile needs the rows (W13: packed; W2: packed + the expert's inter rows complete)
            while ((*reinterpret_cast<volatile int*>(&S.ready[ve]) & need) != need) __nanosleep(32);
            tma3(dst + WB, tb, 0, row0, g * nchunk, bar);
          }
        }
        // end marker: one more phase of the next slot with sdesc -1 (no tx)
        const int s = c % NS;
        if (c >= NS) mbar_wait(empty + s * 8, ((c / NS) - 1) & 1);
        *reinterpret_cast<volatile int*>(&S.sdesc[s]) = -1;
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(full + s * 8) : "memory");
      }
    } else if (warp == 9) {
      // ---------------- scout: token rows, readiness polls, queue refills, pool claims, the end marker
      for (int r = 3 * b; r < rows; r += 3 * G) pack_row(p, r, lane);
      bool static_done = false, ended = false;
      const int nstat = nu13 + nu2s;
      while (!ended) {
        const int qh = *reinterpret_cast<volatile int*>(&S.qhead), qt = *reinterpret_cast<volatile int*>(&S.qtail);
        // readiness of queued units (lane-parallel over the queue); qh - 1 = the unit the producer is issuing
        for (int q = (qh > 0 ? qh - 1 : 0) + lane; q < qt; q += 32) {
          const int unit = S.queue[q % QN];
          if (unit >= 0) {
            const int ve = unit_ve(unit);
            const int rd = *reinterpret_cast<volatile int*>(&S.ready[ve]);
            int nrd = rd;
            if (!(rd & 1) && ld_acquire(p.ctrl + C_ROWS + ve) >= S.ve_np[ve]) nrd |= 1;
            if (unit_kind(unit) == 1 && !(rd & 2) && ld_acquire(p.ctrl + C_CNT13 + ve) >= S.ve_u13[ve]) nrd |= 2;
            if (nrd != rd) *reinterpret_cast<volatile int*>(&S.ready[ve]) = nrd;
          }
        }
        __syncwarp();
        if (lane == 0) {
          int qt2 = S.qtail;
          while (qt2 - *reinterpret_cast<volatile int*>(&S.qhead) < QN - 1 && !ended) {
            int unit = -1;
            if (!static_done) {
              const int i = S.next_i++;
              if (i * G >= nstat) { static_done = true; continue; }
              const int pos = snake_pos(i, G, b);
              if (pos >= nstat) continue;
              unit = p.sched[SH_UL + pos];
            } else {
              const int k = atomicAdd(p.ctrl + C_POOL, 1);
              if (k < nup) unit = p.sched[SH_UL + nstat + k];
              else ended = true;
            }
            S.queue[qt2 % QN] = unit;
            __threadfence_block();
            qt2++;
            *reinterpret_cast<volatile int*>(&S.qtail) = qt2;
          }
        }
        ended = __shfl_sync(0xffffffffu, ended ? 1 : 0, 0) != 0;
        __nanosleep(100);
      }
      // keep polling readiness until the producer has consumed the end marker (W2 units may still wait on W13 counters)
      for (;;) {
        const int qh = *reinterpret_cast<volatile int*>(&S.qhead), qt = *reinterpret_cast<volatile int*>(&S.qtail);
        if (qh >= qt) break;
        for (int q = (qh > 0 ? qh - 1 : 0) + lane; q < qt; q += 32) {
          const int unit = S.queue[q % QN];
          if (unit >= 0) {
            const int ve = unit_ve(unit);
            const int rd = *reinterpret_cast<volatile int*>(&S.ready[ve]);
            int nrd = rd;
            if (!(rd & 1) && ld_acquire(p.ctrl + C_ROWS + ve) >= S.ve_np[ve]) nrd |= 1;
            if (unit_kind(unit) == 1 && !(rd & 2) && ld_acquire(p.ctrl + C_CNT13 + ve) >= S.ve_u13[ve]) nrd |= 2;
            if (nrd != rd) *reinterpret_cast<volatile int*>(&S.ready[ve]) = nrd;
          }
        }
        __syncwarp();
        __nanosleep(100);
      }
    } else {
      // warps 10, 11: token row packing helpers, then idle
      for (int r = 3 * b + (warp - 9); r < rows; r += 3 * G) pack_row(p, r, lane);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    const int wg = warp >> 2, wi = warp & 3;
    int c = 0;
    const uint32_t full = smem_u32(&S.full[0]);
    for (;;) {
      const int s = c % NS;
      mbar_wait(full + s * 8, (c / NS) & 1);
      const int d = *reinterpret_cast<volatile int*>(&S.sdesc[s]);
      if (d < 0) break;
      const int unit = d & 0xFFFFF;
      switch (S.ve_np[unit_ve(unit)]) {
        case 8: consumer<8>(p, S, ring, ring_s, c, unit, wg, wi, lane); break;
        case 16: consumer<16>(p, S, ring, ring_s, c, unit, wg, wi, lane); break;
        case 24: consumer<24>(p, S, ring, ring_s, c, unit, wg, wi, lane); break;
        case 32: consumer<32>(p, S, ring, ring_s, c, unit, wg, wi, lane); break;
        case 40: consumer<40>(p, S, ring, ring_s, c, unit, wg, wi, lane); break;
        case 48: consumer<48>(p, S, ring, ring_s, c, unit, wg, wi, lane); break;
        case 56: consumer<56>(p, S, ring, ring_s, c, unit, wg, wi, lane); break;
        default: consumer<64>(p, S, ring, ring_s, c, unit, wg, wi, lane); break;
      }
    }
  }
}

// ------------------------------------------------------------------ combine: out[t] = sum_k w_k z_k rsqrt(ss_k / HD + 1e-8)
__global__ void __launch_bounds__(256) combine_kernel(const Params p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int t = blockIdx.x, tid = threadIdx.x;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; i++) acc[i] = 0.f;
  const int* tr = p.sched + SH_TR + 8 * t;
  for (int k = 0; k < 8; k++) {
    const int row = tr[k];
    if (row < 0) continue;
    const float coef = __ldg(p.wts + 8 * t + k) * rsqrtf(__ldcg(p.ss + row) * (1.f / HD) + 1e-8f);
    const uint4* zr = reinterpret_cast<const uint4*>(p.z + (size_t)row * HD + 16 * tid);
    const uint4 v0 = __ldcg(zr), v1 = __ldcg(zr + 1);
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(h0[q]); acc[2 * q] += coef * a.x; acc[2 * q + 1] += coef * a.y; }
#pragma unroll
    for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(h1[q]); acc[8 + 2 * q] += coef * a.x; acc[8 + 2 * q + 1] += coef * a.y; }
    if (tid == 0) p.ss[row] = 0.f;   // zero at rest for the next call (each packed row belongs to one token)
  }
  uint4 o[2];
  __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(o);
#pragma unroll
  for (int q = 0; q < 8; q++) oh[q] = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
  uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + 16 * tid);
  dst[0] = o[0]; dst[1] = o[1];
}

}  // namespace ms
using namespace ms;
// ------------------------------------------------------------------ host
static void encode_maps(CUtensorMap* maps, const torch::Tensor& w1, const torch::Tensor& w2, const torch::Tensor& xp, const torch::Tensor& h1) {
  PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  cudaDriverEntryPointQueryResult q;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
  TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
  for (int b = 0; b < 2; b++) {
    const torch::Tensor& w = b == 0 ? w1 : w2;
    const cuuint64_t mts = (cuuint64_t)(w.numel() / (NGR * GRAN));
    cuuint64_t dims[3] = {GRAN / 8, NGR, mts};
    cuuint64_t strides[2] = {GRAN, NGR * GRAN};
    cuuint32_t es[3] = {1, 1, 1};
    for (int rc = 0; rc < 3; rc++) {
      cuuint32_t box[3] = {GRAN / 8, (cuuint32_t)(1 << (2 - rc)), (cuuint32_t)(4 << rc)};
      CUresult r = enc(maps + (b == 0 ? TM_W1 : TM_W2) + rc, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (w) failed ", (int)r);
    }
  }
  for (int b = 0; b < 2; b++) {
    const torch::Tensor& x = b == 0 ? xp : h1;
    const cuuint64_t rows = (cuuint64_t)x.size(0);
    cuuint64_t dims[3] = {64, rows, 64};
    cuuint64_t strides[2] = {(cuuint64_t)HD * 2, 128};
    cuuint32_t es[3] = {1, 1, 1};
    for (int npc = 0; npc < 8; npc++) {
      const int np = 8 * (npc + 1);
      const int rc = np >= 24 ? 2 : (np == 16 ? 1 : 0);
      cuuint32_t box[3] = {64, (cuuint32_t)np, (cuuint32_t)(2 << (2 - rc))};
      CUresult r = enc(maps + TM_B + 8 * b + npc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (b) failed ", (int)r);
    }
  }
}

constexpr int SMEM = NS * STAGE + (int)sizeof(Shared);

void moes_maps(torch::Tensor tmaps, torch::Tensor w1, torch::Tensor w2, torch::Tensor xp, torch::Tensor h1) {
  // tmaps: uint8 [22 * 128] device buffer
  TORCH_CHECK(tmaps.numel() >= 22 * 128, "tmaps too small");
  CUtensorMap host[22];
  encode_maps(host, w1, w2, xp, h1);
  cudaMemcpyAsync(tmaps.data_ptr(), host, sizeof(host), cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream());
  cudaStreamSynchronize(at::cuda::getCurrentCUDAStream());
}

void moes_forward(torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2,
                  torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor xp, torch::Tensor h1, torch::Tensor z,
                  torch::Tensor ss, torch::Tensor sched, torch::Tensor ctrl, torch::Tensor tmaps, torch::Tensor out, int64_t grid, int64_t flags) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moes_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    init = true;
  }
  Params p;
  p.w1 = (const uint8_t*)w1.data_ptr(); p.w2 = (const uint8_t*)w2.data_ptr();
  p.pn = (const __nv_bfloat16*)pn.data_ptr();
  p.ids = ids.data_ptr<int>(); p.wts = wts.data_ptr<float>(); p.ls_ptr = ls.data_ptr<int>();
  p.gs1 = gs1.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>(); p.postw = postw.data_ptr<float>();
  p.xp = (__nv_bfloat16*)xp.data_ptr(); p.h1 = (__nv_bfloat16*)h1.data_ptr(); p.z = (__nv_bfloat16*)z.data_ptr();
  p.ss = ss.data_ptr<float>(); p.sched = sched.data_ptr<int>(); p.ctrl = ctrl.data_ptr<int>();
  p.tmaps = (const CUtensorMap*)tmaps.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.T = (int)pn.size(0);
  TORCH_CHECK(p.T <= 256 && sched.numel() >= SH_SIZE && ctrl.numel() >= C_SIZE, "moes: sizes");
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(1); cfg.blockDim = dim3(1024); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
    cfg.attrs = attr; cfg.numAttrs = (flags & 1) ? 1 : 0;
    cudaError_t e = cudaLaunchKernelEx(&cfg, prep_kernel, p);
    TORCH_CHECK(e == cudaSuccess, "moes prep launch: ", cudaGetErrorString(e));
  }
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = SMEM; cfg.stream = stream;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, moes_kernel, p);
    TORCH_CHECK(e == cudaSuccess, "moes launch: ", cudaGetErrorString(e));
  }
  {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(p.T); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, combine_kernel, p);
    TORCH_CHECK(e == cudaSuccess, "moes combine launch: ", cudaGetErrorString(e));
  }
}
