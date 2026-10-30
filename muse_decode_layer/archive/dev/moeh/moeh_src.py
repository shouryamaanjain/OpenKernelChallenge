MOEH_SRC = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace mh {
constexpr int HD = 4096, GRAN = 1152, NEXP = 32, TOPK = 8;
constexpr int NMT1 = 512, NMT2 = 256, RBM = 8;            // m-tiles per unit (128 rows)
constexpr int NU1 = NMT1 / RBM, NU2 = NMT2 / RBM;         // 64 W13 / 32 W2 units per group
constexpr int WBYTES = RBM * GRAN;                         // 9216 weight bytes per stage
constexpr int TPE = 256;                                   // token slots per expert
constexpr int SLAB = TPE * 256;                            // 64 KB per (expert, granule) token slab
constexpr int MAXG = 64;                                   // groups (expert passes)
#ifdef MH_ASYNC
#ifndef MH_STG
#define MH_STG
#endif
#ifndef MH_RING
#define MH_RING (144 * 1024)
#endif
constexpr int NCW = 8, W_PROD = 8, W_HELP = 9, W_CLAIM = 10, W_STORE = 11, NTHREADS = 384;
#else
constexpr int NCW = 8, W_PROD = 8, W_HELP = 9, W_CLAIM = 10, NTHREADS = 352;
#endif
#ifdef MH_STG
#ifndef MH_RING
#define MH_RING (160 * 1024)
#endif
constexpr int STGB = 32 * 1024;   // epilogue staging tile (after the ring); half units' K-half sums alias it
#else
#ifndef MH_RING
#define MH_RING (176 * 1024)
#endif
constexpr int STGB = 16 * 1024;   // half units' K-half sums [2][4][32][16] floats
#endif
constexpr int RING = MH_RING;
constexpr int NDESC = 64;
#ifdef MH_WSIG
constexpr int SIGW = NCW;   // per-warp counter increments (no CTA barrier at unit ends)
#else
constexpr int SIGW = 1;
#endif
// control counters (int32, zero at rest; the last CTA to exit clears them)
constexpr int C_CLAIM = 0, C_PACK = 1, C_EXIT = 2, C_CNT1 = 16, C_CNT2 = 16 + MAXG, C_N = 16 + 2 * MAXG;

struct Params {
  const uint8_t* w1;
  const uint8_t* w2;
  const __nv_bfloat16* x;   // pn [T][4096]
  const int* ids;           // [T][8] global expert ids
  const float* wts;         // [T][8]
  const int* ls_ptr;
  const float* gs1;         // [32] (x 128)
  const float* gs2;
  const float* postw;       // [4096] 1 + post_expert_norm
  uint8_t* xp;              // [32][32][SLAB] W13 token slabs
  uint8_t* ip;              // [32][32][SLAB] W2 token slabs (inter)
  __nv_bfloat16* y;         // [T * 8][4096] post-weighted expert outputs (bf16)
  __nv_bfloat16* out;       // [T][4096]
  int* ctrl;
  int T;
};

struct Shared {
  int sids[TPE * TOPK];           // this call's routing ids (one 16-byte-load pass)
  unsigned int mask[NEXP][8];     // tokens routed to each local expert (bit t)
  unsigned short sroute[NEXP][TPE];
  int cnt[NEXP];
  int egrp[NEXP][2];              // group of each pass of expert e
  int enp[NEXP];                  // passes of expert e
  int pre[NEXP + 1];              // exclusive prefix of cnt (local routes, expert-major)
  int gexp[MAXG], gpass[MAXG], gntok[MAXG], gnpad[MAXG];
  int ngroups;
  int dsc_off[NDESC];
  int dsc_unit[NDESC];
  int dsc_end[NDESC];
  float red[NCW][TOPK];
  int trn;
  int qpub;                       // stages published by the producer (-(n + 1): finished after n stages)
  int pk_e[16], pk_s[16], pk_t[16];  // this CTA's packing routes (expert, slot, token)
  int ghalf[MAXG];                // 64-row units for this group
  int gu13[MAXG + 1], gu2[MAXG + 1];  // unit prefixes of the W13 / W2 sections
  int cq[4];                      // claimed units (claimer -> producer FIFO); nunits = no more
  int cq_head, cq_tail;           // producer pops at head, claimer pushes at tail (monotonic counters)
  int packed;                     // this CTA's packing done (the producer starts its weight copies after it, so the
                                  // packing's loads do not queue behind ~170 KB of in-flight weights)
  float coef[TOPK];
  unsigned long long full[NDESC];
  unsigned long long empty[NDESC];
  unsigned long long obar_f, obar_e;  // MH_ASYNC: staging tile full (consumers -> storer) / empty (storer -> consumers)
  int ob_ph, ob_e, ob_pass, ob_rb, ob_ntok, ob_n, ob_grp;
};

#ifdef MH_TRACE
__device__ unsigned long long g_mhtr[132 * 256];
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define MHT(slot, k) do { g_mhtr[blockIdx.x * 256 + (slot)] = (gtime() & ~15ull) | (unsigned long long)(k); } while (0)
#else
#define MHT(slot, k) do {} while (0)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_pred(uint32_t bar, int lane, bool pred) {
  asm volatile(
      "{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
      "@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(lane), "r"((int)pred)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive2_pred(uint32_t bar, int lane, bool pred) {
  asm volatile(
      "{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
      "@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0], 2;\n}\n" ::"r"(bar),
      "r"(lane), "r"((int)pred)
      : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_load3_ef(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar,
                                             uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], "
      "[%5], %6;" ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory");
}
__device__ __forceinline__ void wgmma_n8(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n24(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n112(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%56,%57,%58,%59}, %60, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}

template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 8) wgmma_n8(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 24) wgmma_n24(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 64) wgmma_n64(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 112) wgmma_n112(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 128) wgmma_n128(d, a0, a1, a2, a3, desc);
}
// token tile descriptor: K-major, no swizzle, core matrices 8 tokens x 16 B; LBO (K halves) 128 B, SBO (8-token groups) 2048 B
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(2048 >> 4) << 32);
}
// E5M3 scale byte -> bf16x2 (see the moe session's repack)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
#ifndef MH_MSMAX
#define MH_MSMAX 16
#endif
#ifndef MH_GPS
#define MH_GPS 4
#endif
// granules (128 K) per stage: small-N (mma.sync) units take MH_GPS per stage (one 3-D box of 8 m-tiles x MH_GPS
// granules + MH_GPS token tiles), so the single-thread producer / loader handle 32 / MH_GPS stages per unit
#ifndef MH_GPS8
#define MH_GPS8 MH_GPS
#endif
#ifndef MH_HALF
#define MH_HALF 0   // groups with npad <= MH_HALF use 64-row units (warps 0-3 / 4-7 split K, smem reduction)
#endif
static_assert(MH_HALF <= MH_MSMAX && MH_HALF <= 32, "half units are mma.sync units (N <= 32)");
// npad 8 may take MH_GPS8 (a multiple of MH_GPS: issued as MH_GPS8 / MH_GPS boxes of MH_GPS granules)
__host__ __device__ constexpr int gps_of(int npad) { return npad <= 8 ? MH_GPS8 : npad <= MH_MSMAX ? MH_GPS : 1; }
constexpr int GBOX = MH_GPS;   // granules per 3-D box of a multi-granule stage
// byte offset of (token slot s, K index k within a 128-K granule) in a token slab
__device__ __forceinline__ int toff(int s, int k) {
  const int ks = 4 * (k >> 6) + (k >> 2 & 3);
  return (s >> 3) * 2048 + ks * 256 + (k >> 1 & 1) * 128 + (s & 7) * 16 + ((k >> 4 & 3) * 2 + (k & 1)) * 2;
}
__device__ __forceinline__ int npad_of(int n) {
#if defined(MH_NV) && MH_NV == 1
  return n <= 8 ? 8 : n <= 16 ? 16 : n <= 24 ? 24 : n <= 32 ? 32 : n <= 48 ? 48 : n <= 64 ? 64 : n <= 112 ? 112 : 128;
#else
  return n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : n <= 64 ? 64 : 128;
#endif
}

// unit u -> group, phase, row block (128 rows, or 64 for half groups): binary search of the section prefixes
__device__ __forceinline__ void unit_of(const int* gu13, const int* gu2, int u, int ng, int& grp, int& ph, int& rb) {
  const int* pre = gu13;
  int v = u;
  ph = 0;
  if (u >= gu13[ng]) { pre = gu2; v = u - gu13[ng]; ph = 1; }
  int lo = 0, hi = ng - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (pre[mid] <= v) lo = mid; else hi = mid - 1;
  }
  grp = lo;
  rb = v - pre[lo];
}
// packed unit info in a stage descriptor: grp << 16 | ph << 15 | rb (-1: terminal)
__device__ __forceinline__ int pack_unit(int grp, int ph, int rb) { return (grp << 16) | (ph << 15) | rb; }
__device__ __forceinline__ void unpack_unit(int v, int& grp, int& ph, int& rb) { grp = v >> 16; ph = (v >> 15) & 1; rb = v & 0x7FFF; }

// ---------------------------------------------------------------- consumer: one unit, 32 stages
template <int N>
__device__ __forceinline__ int run_unit(const Params& p, Shared& S, const unsigned char* ring, uint32_t ring_s,
                                        uint32_t bars_full, uint32_t bars_empty, int c0, int grp, int ph, int rb,
                                        int warp, int lane, int ku) {
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  if constexpr (N <= MH_MSMAX) {
    // small N: mma.sync m16n8k16 per warp (its own m-tile; no warpgroup fences / commit / wait latency), the same
    // decoded A fragments; B fragments straight from the token tile (thread (g, c): token g, K pairs 2c and 2c + 8 of
    // the k-step = bytes 4c of the token's 16-byte rows in K halves 0 / 1). Two accumulator chains (even / odd k-step).
    // A stage holds GPS granules: weights [m-tile 8][granule GPS][1152 B], then GPS token tiles of N x 256 B.
    constexpr int GPS = gps_of(N);
    const int gq = lane >> 2, cq = lane & 3;
    float a2c[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; i++) a2c[i] = 0.f;
#pragma unroll 1
    for (int st = 0; st < 32 / GPS; st++) {
      const int c = c0 + st, d = c % NDESC;
      mbar_wait(bars_full + d * 8, (c / NDESC) & 1);
      const int off = S.dsc_off[d];
#pragma unroll
      for (int j = 0; j < GPS; j++) {
        const unsigned char* wb = ring + off + (j / GBOX) * (RBM * GBOX * GRAN) + (warp * GBOX + (j % GBOX)) * GRAN;
        const uint4 q0 = *reinterpret_cast<const uint4*>(wb + lane * 16);
        const uint4 q1 = *reinterpret_cast<const uint4*>(wb + 512 + lane * 16);
        const uint32_t sw = *reinterpret_cast<const uint32_t*>(wb + 1024 + lane * 4);
        uint32_t bf[8][N / 8][2];
#ifdef MH_LDSM
        // ldmatrix: lane l addresses row (token) l % 8 of matrix l / 8 = (n-tile, K half): one instruction fetches both
        // K halves of one (n8) or two (n16) token groups; thread (g, c) gets token g, K pair 2c of each matrix
        {
          const int mi = lane >> 3, rr = lane & 7;
          const uint32_t ba = ring_s + off + GPS * WBYTES + j * N * 256 + (mi & 1) * 128 + (mi >> 1) * 2048 + rr * 16;
#pragma unroll
          for (int ks = 0; ks < 8; ks++) {
#pragma unroll
            for (int np = 0; np < N / 16; np++)
              ldsm_x4(ba + ks * 256 + np * 4096, bf[ks][2 * np][0], bf[ks][2 * np][1], bf[ks][2 * np + 1][0], bf[ks][2 * np + 1][1]);
            if constexpr (N % 16 == 8)   // odd n-tile count: the last token group with x2 (lanes 0-15 address it)
              ldsm_x2(ba + ks * 256 + (N / 16) * 4096, bf[ks][N / 8 - 1][0], bf[ks][N / 8 - 1][1]);
          }
        }
#else
        const unsigned char* bt = ring + off + GPS * WBYTES + j * N * 256 + gq * 16 + cq * 4;
#pragma unroll
        for (int ks = 0; ks < 8; ks++)
#pragma unroll
          for (int nt = 0; nt < N / 8; nt++) {
            bf[ks][nt][0] = *reinterpret_cast<const uint32_t*>(bt + nt * 2048 + ks * 256);
            bf[ks][nt][1] = *reinterpret_cast<const uint32_t*>(bt + nt * 2048 + ks * 256 + 128);
          }
#endif
        // every smem read of this stage is in registers after the last granule's loads: release it then
        if (j == GPS - 1) mbar_arrive_pred(bars_empty + d * 8, lane, true);
#ifdef MH_NOCOMP
        acc[0] += __uint_as_float(q0.x ^ q1.y ^ sw ^ bf[0][0][0] ^ bf[7][0][1]) * 1e-30f;
        if (false)
#endif
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sg = scale2(sw, 2 * jj), Sh = scale2(sw, 2 * jj + 1);
          const uint4 q = jj == 0 ? q0 : q1;
#pragma unroll
          for (int s0 = 0; s0 < 4; s0++) {
            uint32_t a0, a1, a2, a3;
            dequant(sel4(q, s0), Sg, Sh, a0, a1, a2, a3);
#pragma unroll
            for (int nt = 0; nt < N / 8; nt++)
              mma16816((s0 & 1) ? &a2c[4 * nt] : &acc[4 * nt], a0, a1, a2, a3, bf[4 * jj + s0][nt][0], bf[4 * jj + s0][nt][1]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[i] += a2c[i];
  } else {
  constexpr int GS = N >= 64 ? 2 : 4;
#pragma unroll 1
  for (int g = 0; g < 32; g++) {
    const int c = c0 + g, d = c % NDESC;
    mbar_wait(bars_full + d * 8, (c / NDESC) & 1);
    const int off = S.dsc_off[d];
    const unsigned char* wb = ring + off + warp * GRAN;
    const uint4 q0 = *reinterpret_cast<const uint4*>(wb + lane * 16);
    const uint4 q1 = *reinterpret_cast<const uint4*>(wb + 512 + lane * 16);
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(wb + 1024 + lane * 4);
    const uint32_t bbase = ring_s + off + WBYTES;
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sg = scale2(sw, 2 * jj), Sh = scale2(sw, 2 * jj + 1);
      const uint4 q = jj == 0 ? q0 : q1;
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][4];
#pragma unroll
        for (int u = 0; u < GS; u++) dequant(sel4(q, s0 + u), Sg, Sh, A[u][0], A[u][1], A[u][2], A[u][3]);
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) wgmma<N>(acc, A[u][0], A[u][1], A[u][2], A[u][3], bdesc(bbase + (4 * jj + s0 + u) * 256));
        wg_commit();
        wg_wait<1>();
        // the previous stage's last group is complete once this stage's first group is committed and waited to 1
        if (jj == 0 && s0 == 0) mbar_arrive_pred(bars_empty + ((c + NDESC - 1) % NDESC) * 8, lane, g > 0);
      }
    }
  }
  wg_wait<0>();
  mbar_arrive_pred(bars_empty + ((c0 + 31) % NDESC) * 8, lane, true);
  }
#ifdef MH_TRACE
  if (warp == 0 && lane == 0 && S.trn < 80) MHT(17 + 3 * S.trn, 0);
  if (warp == 0 && lane == 0) S.trn++;
#endif
  // ---- epilogue
  const int e = S.gexp[grp], pass = S.gpass[grp], ntok = S.gntok[grp];
  const int gq = lane >> 2, cq = lane & 3;
#ifdef MH_STG
  // staged: values into the shared staging tile, then 16-byte stores of whole rows
  unsigned char* stg = const_cast<unsigned char*>(ring) + RING;   // STGB bytes after the ring (kernel smem layout)
  const int tid = warp * 32 + lane;
#ifdef MH_ASYNC
  // the staging tile is free once the storer copied the previous unit out (its ku - 1-th release)
  if (ku > 0) mbar_wait(smem_u32(&S.obar_e), (ku - 1) & 1);
#endif
  if (ph == 0) {
    // W13 unit = features [64 rb, 64 rb + 64) = half (rb & 1) of W2 granule rb >> 1: per 8-token group one contiguous
    // 1 KB block (k-steps 4 (rb & 1) .. + 3) of the slab; stage [group][k-step 4][K half 2][token 8][16 B]
    const float gsc = __ldg(p.gs1 + e);
    const int k = 8 * warp + gq;   // feature within the unit (k >> 6 = 0 here; slab k = 64 (rb & 1) + k)
    const int so = ((k >> 2) & 3) * 256 + ((k >> 1) & 1) * 128 + (((k >> 4) & 3) * 2 + (k & 1)) * 2;
#pragma unroll
    for (int j = 0; j < N / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * cq + h;
        const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
        *reinterpret_cast<__nv_bfloat16*>(stg + j * 1024 + so + (2 * cq + h) * 16) = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
      }
    }
#ifndef MH_ASYNC
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    uint8_t* slab = p.ip + ((size_t)e * 32 + (rb >> 1)) * SLAB + (size_t)(128 * pass / 8) * 2048 + (rb & 1) * 1024;
    for (int i = tid; i < N * 8; i += NCW * 32) {   // N / 8 groups x 64 chunks of 16 B
      const int gi = i >> 6, ci = i & 63;
      *reinterpret_cast<uint4*>(slab + gi * 2048 + ci * 16) = *reinterpret_cast<const uint4*>(stg + gi * 1024 + ci * 16);
    }
#endif
  } else {
    // W2 unit = output features [128 rb, 128 rb + 128): per token one contiguous 256 B row slice of y; stage [token][128]
    const float gsc = __ldg(p.gs2 + e);
    const int fl = 16 * warp + gq, f = 128 * rb + fl;
    const float w0 = __ldg(p.postw + f) * gsc, w1 = __ldg(p.postw + f + 8) * gsc;
#pragma unroll
    for (int j = 0; j < N / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * cq + h;
        __nv_bfloat16* sr = reinterpret_cast<__nv_bfloat16*>(stg + col * 256);
        sr[fl] = __float2bfloat16(acc[4 * j + h] * w0);
        sr[fl + 8] = __float2bfloat16(acc[4 * j + 2 + h] * w1);
      }
    }
#ifndef MH_ASYNC
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    for (int i = tid; i < ntok * 16; i += NCW * 32) {   // tokens x 16 chunks of 16 B
      const int col = i >> 4, ci = i & 15;
      *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.y + (size_t)S.sroute[e][128 * pass + col] * HD + 128 * rb) + ci * 16) =
          *reinterpret_cast<const uint4*>(stg + col * 256 + ci * 16);
    }
#endif
  }
#ifdef MH_ASYNC
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  if (tid == 0) {
    S.ob_ph = ph; S.ob_e = e; S.ob_pass = pass; S.ob_rb = rb; S.ob_ntok = ntok; S.ob_n = N; S.ob_grp = grp;
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_u32(&S.obar_f)) : "memory");
  }
  return c0 + 32 / gps_of(N);
#endif
#else
  if (ph == 0) {
    const float gsc = __ldg(p.gs1 + e);
    const int mt = rb * RBM + warp, f = 8 * mt + gq, k = f & 127;
    uint8_t* slab = p.ip + ((size_t)e * 32 + (f >> 7)) * SLAB;
#pragma unroll
    for (int j = 0; j < N / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * cq + h;
        if (col < ntok) {
          const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
          *reinterpret_cast<__nv_bfloat16*>(slab + toff(128 * pass + col, k)) = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
        }
      }
    }
  } else {
    const float gsc = __ldg(p.gs2 + e);
    const int mt = rb * RBM + warp, f = 16 * mt + gq;
    const float w0 = __ldg(p.postw + f) * gsc, w1 = __ldg(p.postw + f + 8) * gsc;
#pragma unroll
    for (int j = 0; j < N / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * cq + h;
        if (col < ntok) {
          __nv_bfloat16* yr = p.y + (size_t)S.sroute[e][128 * pass + col] * HD;
          yr[f] = __float2bfloat16(acc[4 * j + h] * w0);
          yr[f + 8] = __float2bfloat16(acc[4 * j + 2 + h] * w1);
        }
      }
    }
  }
#endif
#if defined(MH_WSIG) && !defined(MH_STG)
  // each warp publishes its own rows: the warp barrier orders its lanes' stores before lane 0's fence and increment
  __syncwarp();
  if (lane == 0) { __threadfence(); atomicAdd(p.ctrl + (ph == 0 ? C_CNT1 : C_CNT2) + grp, 1); }
#else
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  // the barrier orders every consumer thread's stores before thread 0's fence (cumulative) and counter increment
  if (warp == 0 && lane == 0) { __threadfence(); atomicAdd(p.ctrl + (ph == 0 ? C_CNT1 : C_CNT2) + grp, SIGW); }
#endif
  return c0 + 32 / gps_of(N);
}

// ---------------------------------------------------------------- half units (64 rows, mma.sync)
// direct-store epilogue of one 16-row m-tile (global m-tile index mt)
template <int N>
__device__ __forceinline__ void epi_direct(const Params& p, const Shared& S, const float* acc, int grp, int ph, int mt, int lane) {
  const int e = S.gexp[grp], pass = S.gpass[grp], ntok = S.gntok[grp];
  const int gq = lane >> 2, cq = lane & 3;
  if (ph == 0) {
    const float gsc = __ldg(p.gs1 + e);
    const int f = 8 * mt + gq, k = f & 127;
    uint8_t* slab = p.ip + ((size_t)e * 32 + (f >> 7)) * SLAB;
#pragma unroll
    for (int j = 0; j < N / 8; j++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * cq + h;
        if (col < ntok) {
          const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
          *reinterpret_cast<__nv_bfloat16*>(slab + toff(128 * pass + col, k)) = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
        }
      }
  } else {
    const float gsc = __ldg(p.gs2 + e);
    const int f = 16 * mt + gq;
    const float w0 = __ldg(p.postw + f) * gsc, w1 = __ldg(p.postw + f + 8) * gsc;
#pragma unroll
    for (int j = 0; j < N / 8; j++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * cq + h;
        if (col < ntok) {
          __nv_bfloat16* yr = p.y + (size_t)S.sroute[e][128 * pass + col] * HD;
          yr[f] = __float2bfloat16(acc[4 * j + h] * w0);
          yr[f + 8] = __float2bfloat16(acc[4 * j + 2 + h] * w1);
        }
      }
  }
}

// a 64-row unit: m-tiles 4 rb .. 4 rb + 3; stages alternate K halves (stage 2 i + kh = granules 16 kh + GPS i ..), so
// warps 0-3 (kh 0) and 4-7 (kh 1) stream at once; each stage [m-tile 4][granule GPS][1152 B] + GPS token tiles,
// released by its 4 warps (arrive count 2). kh 1 hands its sums to kh 0 through shared memory.
template <int N>
__device__ __forceinline__ int run_unit_half(const Params& p, Shared& S, const unsigned char* ring, uint32_t ring_s,
                                             uint32_t bars_full, uint32_t bars_empty, int c0, int grp, int ph, int rb,
                                             int warp, int lane, int ku) {
  constexpr int GPS = gps_of(N);
  constexpr int HW = 4 * GRAN;   // weight bytes per granule of a half stage
  const int kh = warp >> 2, ml = warp & 3;
  const int gq = lane >> 2, cq = lane & 3;
  float acc[N / 2], a2c[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) { acc[i] = 0.f; a2c[i] = 0.f; }
#pragma unroll 1
  for (int it = 0; it < 16 / GPS; it++) {
    const int c = c0 + 2 * it + kh, d = c % NDESC;
    mbar_wait(bars_full + d * 8, (c / NDESC) & 1);
    const int off = S.dsc_off[d];
#pragma unroll
    for (int j = 0; j < GPS; j++) {
      const unsigned char* wb = ring + off + (j / GBOX) * (4 * GBOX * GRAN) + (ml * GBOX + (j % GBOX)) * GRAN;
      const uint4 q0 = *reinterpret_cast<const uint4*>(wb + lane * 16);
      const uint4 q1 = *reinterpret_cast<const uint4*>(wb + 512 + lane * 16);
      const uint32_t sw = *reinterpret_cast<const uint32_t*>(wb + 1024 + lane * 4);
      uint32_t bf[8][N / 8][2];
#ifdef MH_LDSM
      {
        const int mi = lane >> 3, rr = lane & 7;
        const uint32_t ba = ring_s + off + GPS * HW + j * N * 256 + (mi & 1) * 128 + (mi >> 1) * 2048 + rr * 16;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
#pragma unroll
          for (int np = 0; np < N / 16; np++)
            ldsm_x4(ba + ks * 256 + np * 4096, bf[ks][2 * np][0], bf[ks][2 * np][1], bf[ks][2 * np + 1][0], bf[ks][2 * np + 1][1]);
          if constexpr (N % 16 == 8)
            ldsm_x2(ba + ks * 256 + (N / 16) * 4096, bf[ks][N / 8 - 1][0], bf[ks][N / 8 - 1][1]);
        }
      }
#else
      const unsigned char* bt = ring + off + GPS * HW + j * N * 256 + gq * 16 + cq * 4;
#pragma unroll
      for (int ks = 0; ks < 8; ks++)
#pragma unroll
        for (int nt = 0; nt < N / 8; nt++) {
          bf[ks][nt][0] = *reinterpret_cast<const uint32_t*>(bt + nt * 2048 + ks * 256);
          bf[ks][nt][1] = *reinterpret_cast<const uint32_t*>(bt + nt * 2048 + ks * 256 + 128);
        }
#endif
      if (j == GPS - 1) mbar_arrive2_pred(bars_empty + d * 8, lane, true);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sg = scale2(sw, 2 * jj), Sh = scale2(sw, 2 * jj + 1);
        const uint4 q = jj == 0 ? q0 : q1;
#pragma unroll
        for (int s0 = 0; s0 < 4; s0++) {
          uint32_t a0, a1, a2, a3;
          dequant(sel4(q, s0), Sg, Sh, a0, a1, a2, a3);
#pragma unroll
          for (int nt = 0; nt < N / 8; nt++)
            mma16816((s0 & 1) ? &a2c[4 * nt] : &acc[4 * nt], a0, a1, a2, a3, bf[4 * jj + s0][nt][0], bf[4 * jj + s0][nt][1]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] += a2c[i];
#ifdef MH_TRACE
  if (warp == 0 && lane == 0 && S.trn < 80) MHT(17 + 3 * S.trn, 0);
  if (warp == 0 && lane == 0) S.trn++;
#endif
  // K-half 1 sums [unit parity][m-tile][lane][16] in the staging area after the ring (aliases MH_STG's tile: a CTA's
  // units run one after another and each user is done with it before the next unit's epilogue)
  float* hr = reinterpret_cast<float*>(const_cast<unsigned char*>(ring) + RING) + (((ku & 1) * 4 + ml) * 32 + lane) * 16;
  if (kh == 1) {
#pragma unroll
    for (int i = 0; i < N / 2; i++) hr[i] = acc[i];
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  if (kh == 0) {
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[i] += hr[i];
    epi_direct<N>(p, S, acc, grp, ph, rb * 4 + ml, lane);
    asm volatile("bar.sync 3, %0;" ::"n"(4 * 32) : "memory");
    if (warp == 0 && lane == 0) { __threadfence(); atomicAdd(p.ctrl + (ph == 0 ? C_CNT1 : C_CNT2) + grp, 1); }
  }
  return c0 + 32 / GPS;
}

// ---------------------------------------------------------------- producer (one thread): weights + ring
// The producer never polls global memory: it allocates ring space, sets each stage's full barrier to expect weights
// + token tile, issues the weight copy and publishes the stage (S.qpub); the loader thread issues the token copies
// once their data is ready (packing / the group's W13 units), so a not-yet-ready W2 group never stalls weight issue.
__device__ void producer(const Params& p, Shared& S, uint32_t ring_s, uint32_t bars_full, uint32_t bars_empty,
                         const CUtensorMap* tm1, const CUtensorMap* tm2, const CUtensorMap* tm1g, const CUtensorMap* tm2g,
                         const CUtensorMap* tm1h, const CUtensorMap* tm2h) {
  const int ng = S.ngroups, nunits = S.gu13[ng] + S.gu2[ng];
  const uint64_t pol = l2_evict_first();
  const int G = gridDim.x;
  int head = 0, qlo = 0, qhi = 0;   // ring allocation pointer; in-flight stages [qlo, qhi)
  // first unit static (unit blockIdx.x: no round trip before the first weights); later units come from the claimer
  // warp through a shared FIFO: a global atomic on this thread would stall its next release-arrive behind the stream
  int u = blockIdx.x < nunits ? (int)blockIdx.x : nunits;
  int head_c = 0;
  auto pop_claim = [&]() -> int {
    int t;
    while (true) {
      asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(t) : "r"(smem_u32(&S.cq_tail)) : "memory");
      if (t > head_c) break;
      __nanosleep(32);
    }
    const int v = S.cq[head_c & 3];
    head_c++;
    asm volatile("st.relaxed.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(&S.cq_head)), "r"(head_c) : "memory");
    return v;
  };
  auto release = [&]() {   // wait for the oldest in-flight stage's release
    mbar_wait(bars_empty + (qlo % NDESC) * 8, (qlo / NDESC) & 1);
    qlo++;
  };
#ifndef MH_EARLYW
  for (int pk = 0; pk == 0;) {
    asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(pk) : "r"(smem_u32(&S.packed)) : "memory");
    if (pk == 0) __nanosleep(32);
  }
#endif
  while (u < nunits) {
    int grp, ph, rb;
    unit_of(S.gu13, S.gu2, u, ng, grp, ph, rb);
    const int e = S.gexp[grp], np = S.gnpad[grp], half = S.ghalf[grp];
    const int gps = gps_of(np);
    const int wbs = gps * (half ? 4 * GRAN : WBYTES);   // weight bytes per stage
    const int bytes = wbs + gps * np * 256;
    for (int k = 0; k < 32 / gps; k++) {
      // half units alternate K halves (stage 2 i + kh: granules 16 kh + gps i ..); full units go in order
      const int g = half ? 16 * (k & 1) + gps * (k >> 1) : gps * k;
      // allocate [a, a + bytes) in the byte ring
      int a;
      while (true) {
        if (qhi - qlo >= NDESC) { release(); continue; }
        if (qlo == qhi) { head = 0; a = 0; break; }
        const int tail = S.dsc_off[qlo % NDESC];
        if (head > tail) {
          if (head + bytes <= RING) { a = head; break; }
          if (bytes <= tail) { a = 0; break; }
        } else if (head < tail) {
          if (head + bytes <= tail) { a = head; break; }
        }
        release();   // full (head == tail with stages in flight) or no room: free the oldest
      }
      const int st = qhi, d = st % NDESC;
      S.dsc_off[d] = a;
      S.dsc_unit[d] = pack_unit(grp, ph, rb);
      S.dsc_end[d] = (g << 16) | (half << 8) | gps;
      head = a + bytes;
      if (st == 0) MHT(7, 0);
#ifdef MH_NOW
      // diagnostic: no weight copy (the consumers decode whatever the slot holds): consumer-bound unit time
      mbar_expect_tx(bars_full + d * 8, bytes - gps * WBYTES);
      if (false)
#else
      mbar_expect_tx(bars_full + d * 8, bytes);
#endif
#ifdef MH_CONT
      // contiguous repack: [expert][row block][granule][8 m-tiles][1152 B] -> one 9216 B stage, 295 KB per unit
      tma_load_ef(ring_s + a, (ph == 0 ? p.w1 : p.w2) + (((size_t)e * (ph == 0 ? NU1 : NU2) + rb) * 32 + g) * WBYTES, WBYTES,
                  bars_full + d * 8, pol);
#else
      // box: 8 (half: 4) m-tiles x GBOX granules -> smem [m-tile][granule][1152 B]; gps > GBOX: boxes back to back
      if (half)
        for (int bx = 0; bx < gps / GBOX; bx++)
          tma_load3_ef(ring_s + a + bx * (4 * GBOX * GRAN), ph == 0 ? tm1h : tm2h, 0, g + bx * GBOX, e * (ph == 0 ? NMT1 : NMT2) + rb * 4,
                       bars_full + d * 8, pol);
      else if (gps == 1)
        tma_load3_ef(ring_s + a, ph == 0 ? tm1 : tm2, 0, g, e * (ph == 0 ? NMT1 : NMT2) + rb * RBM, bars_full + d * 8, pol);
      else
        for (int bx = 0; bx < gps / GBOX; bx++)
          tma_load3_ef(ring_s + a + bx * (RBM * GBOX * GRAN), ph == 0 ? tm1g : tm2g, 0, g + bx * GBOX, e * (ph == 0 ? NMT1 : NMT2) + rb * RBM,
                       bars_full + d * 8, pol);
#endif
      qhi++;
      asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(&S.qpub)), "r"(qhi) : "memory");
    }
    u = pop_claim();
  }
  // terminal descriptor: wait for a free descriptor slot, then a plain arrive with unit -1
  while (qhi - qlo >= NDESC) release();
  const int d = qhi % NDESC;
  S.dsc_unit[d] = -1;
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(&S.qpub)), "r"(-qhi - 1) : "memory");
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bars_full + d * 8) : "memory");
}

// ---------------------------------------------------------------- loader (one thread): token tiles
#ifdef MH_ASYNC
// storer warp: copies each unit's staged results out (16-byte stores), then publishes the unit's counter
__device__ void storer(const Params& p, Shared& S, const unsigned char* stg, int lane) {
  for (int k = 0;; k++) {
    mbar_wait(smem_u32(&S.obar_f), k & 1);
    const int ph = S.ob_ph;
    if (ph < 0) return;
    const int e = S.ob_e, pass = S.ob_pass, rb = S.ob_rb, ntok = S.ob_ntok, N = S.ob_n, grp = S.ob_grp;
    if (ph == 0) {
      uint8_t* slab = p.ip + ((size_t)e * 32 + (rb >> 1)) * SLAB + (size_t)(128 * pass / 8) * 2048 + (rb & 1) * 1024;
      for (int i = lane; i < N * 8; i += 32) {
        const int gi = i >> 6, ci = i & 63;
        *reinterpret_cast<uint4*>(slab + gi * 2048 + ci * 16) = *reinterpret_cast<const uint4*>(stg + gi * 1024 + ci * 16);
      }
    } else {
      for (int i = lane; i < ntok * 16; i += 32) {
        const int col = i >> 4, ci = i & 15;
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.y + (size_t)S.sroute[e][128 * pass + col] * HD + 128 * rb) + ci * 16) =
            *reinterpret_cast<const uint4*>(stg + col * 256 + ci * 16);
      }
    }
    __syncwarp();
    if (lane == 0) {
      __threadfence();
      atomicAdd(p.ctrl + (ph == 0 ? C_CNT1 : C_CNT2) + grp, 1);
      asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_u32(&S.obar_e)) : "memory");
    }
    __syncwarp();
  }
}
#endif

__device__ void loader(const Params& p, Shared& S, uint32_t ring_s, uint32_t bars_full) {
  const int ng = S.ngroups, G = gridDim.x;
  bool pack_ok = false;
  int ready_grp = -1;
  for (int st = 0;; st++) {
    int q;
    while (true) {   // wait until the producer published stage st (or finished before it)
      asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(q) : "r"(smem_u32(&S.qpub)) : "memory");
      if (q >= 0) { if (q > st) break; }
      else { if (st < -q - 1) break; return; }
      __nanosleep(64);
    }
    const int d = st % NDESC, uu = S.dsc_unit[d];
    int grp, ph, rb;
    unpack_unit(uu, grp, ph, rb);
    if (ph == 0) {
      if (!pack_ok) {
        while (ld_acquire(p.ctrl + C_PACK) < G) __nanosleep(128);
        fence_proxy_async_global();
        pack_ok = true;
      }
    } else if (ready_grp != grp) {
      while (ld_acquire(p.ctrl + C_CNT1 + grp) < (NU1 << S.ghalf[grp]) * SIGW) __nanosleep(128);
      fence_proxy_async_global();
      ready_grp = grp;
    }
    const int e = S.gexp[grp], pass = S.gpass[grp], np = S.gnpad[grp];
    const int g = S.dsc_end[d] >> 16, gps = S.dsc_end[d] & 0xFF, half = (S.dsc_end[d] >> 8) & 1;
    const int wbs = gps * (half ? 4 * GRAN : WBYTES);
    for (int j = 0; j < gps; j++) {
      const uint8_t* src = (ph == 0 ? p.xp : p.ip) + ((size_t)e * 32 + g + j) * SLAB + (size_t)pass * 128 * 256;
      tma_load(ring_s + S.dsc_off[d] + wbs + j * np * 256, src, np * 256, bars_full + d * 8);
    }
  }
}

// ---------------------------------------------------------------- kernel
__global__ void __launch_bounds__(NTHREADS, 1) moeh_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
                                                           const __grid_constant__ CUtensorMap tm2,
                                                           const __grid_constant__ CUtensorMap tm1g,
                                                           const __grid_constant__ CUtensorMap tm2g,
                                                           const __grid_constant__ CUtensorMap tm1h,
                                                           const __grid_constant__ CUtensorMap tm2h) {
  extern __shared__ __align__(1024) unsigned char smem[];
  unsigned char* ring = smem;
  Shared& S = *reinterpret_cast<Shared*>(smem + RING + STGB);
  const uint32_t ring_s = smem_u32(ring);
  const uint32_t bars_full = smem_u32(&S.full[0]), bars_empty = smem_u32(&S.empty[0]);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int T = p.T, G = gridDim.x;
  if (tid == 0) MHT(0, 0);
  if (tid == 0) {
    for (int i = 0; i < NDESC; i++) {
      mbar_init(bars_full + i * 8, 1);
      mbar_init(bars_empty + i * 8, NCW);
    }
#ifdef MH_ASYNC
    mbar_init(smem_u32(&S.obar_f), 1);
    mbar_init(smem_u32(&S.obar_e), 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < NEXP * 8; i += NTHREADS) (&S.mask[0][0])[i] = 0u;
  if (tid == 0) { S.trn = 0; S.qpub = 0; S.packed = 0; S.cq_head = 0; S.cq_tail = 0; }
  const int ls = __ldg(p.ls_ptr);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) MHT(1, 0);
  __syncthreads();
  // ---- routing: ids into shared memory (16-byte loads), token masks per local expert
  const int npairs = T * TOPK;
  for (int i = tid; i < npairs / 4; i += NTHREADS)
    reinterpret_cast<int4*>(S.sids)[i] = __ldg(reinterpret_cast<const int4*>(p.ids) + i);
  __syncthreads();
  for (int i = tid; i < npairs; i += NTHREADS) {
    const int e = (S.sids[i] - ls) & 255;
    if (e < NEXP) atomicOr(&S.mask[e][(i >> 3) >> 5], 1u << ((i >> 3) & 31));
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) c += __popc(S.mask[lane][w]);
    S.cnt[lane] = c;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    S.pre[lane] = incl - c;
    if (lane == 31) S.pre[NEXP] = incl;
  }
  __syncthreads();
  // slots: rank of the token among the expert's tokens; route index t * 8 + k
  for (int i = tid; i < npairs; i += NTHREADS) {
    const int e = (S.sids[i] - ls) & 255;
    if (e < NEXP) {
      const int t = i >> 3, w = t >> 5;
      int s = __popc(S.mask[e][w] & ((1u << (t & 31)) - 1u));
      for (int ww = 0; ww < w; ww++) s += __popc(S.mask[e][ww]);
      S.sroute[e][s] = (unsigned short)i;
    }
  }
  // groups: (expert, pass) sorted by padded token count (desc), pass 0 before pass 1, then expert id; warp 0, one
  // ballot per token variant (lane = expert)
  if (warp == 0) {
    const int c = S.cnt[lane];
    S.enp[lane] = (c + 127) / 128;
    const int np0 = c > 0 ? npad_of(min(c, 128)) : 0, np1 = c > 128 ? npad_of(c - 128) : 0;
    const unsigned lt = (1u << lane) - 1u;
    constexpr int NSV[] = {128, 112, 64, 48, 32, 24, 16, 8};
    int ng = 0;
#pragma unroll
    for (int vi = 0; vi < (int)(sizeof(NSV) / sizeof(int)); vi++) {
      const int v = NSV[vi];
      const unsigned m0 = __ballot_sync(0xffffffffu, np0 == v), m1 = __ballot_sync(0xffffffffu, np1 == v);
      if (np0 == v) {
        const int r = ng + __popc(m0 & lt);
        S.gexp[r] = lane; S.gpass[r] = 0; S.gntok[r] = min(c, 128); S.gnpad[r] = v; S.egrp[lane][0] = r;
      }
      ng += __popc(m0);
      if (np1 == v) {
        const int r = ng + __popc(m1 & lt);
        S.gexp[r] = lane; S.gpass[r] = 1; S.gntok[r] = c - 128; S.gnpad[r] = v; S.egrp[lane][1] = r;
      }
      ng += __popc(m1);
    }
    if (lane == 0) {
      S.ngroups = ng;
      int a = 0, b = 0;
      for (int g = 0; g < ng; g++) {
        const int h = S.gnpad[g] <= MH_HALF ? 1 : 0;
        S.ghalf[g] = h; S.gu13[g] = a; S.gu2[g] = b;
        a += NU1 << h; b += NU2 << h;
      }
      S.gu13[ng] = a; S.gu2[ng] = b;
    }
  }
  __syncthreads();
  if (tid == 0) MHT(2, 0);
#ifdef MH_ASYNC
  if (warp == W_STORE) {
    storer(p, S, smem + RING, lane);
  } else
#endif
  if (warp == W_CLAIM) {
    if (lane == 0) {
      const int nunits = S.gu13[S.ngroups] + S.gu2[S.ngroups];
      int tail = 0;
      if ((int)blockIdx.x < nunits) {
        while (true) {
          int hd;
          asm volatile("ld.relaxed.cta.shared::cta.s32 %0, [%1];" : "=r"(hd) : "r"(smem_u32(&S.cq_head)) : "memory");
          if (tail - hd >= 3) { __nanosleep(256); continue; }
          int v = G + atomicAdd(p.ctrl + C_CLAIM, 1);
          if (v > nunits) v = nunits;
          S.cq[tail & 3] = v;
          tail++;
          asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(&S.cq_tail)), "r"(tail) : "memory");
          if (v >= nunits) break;
        }
      }
    }
  } else if (warp == W_PROD) {
    if (lane == 0) producer(p, S, ring_s, bars_full, bars_empty, &tm1, &tm2, &tm1g, &tm2g, &tm1h, &tm2h);
  } else {
    // ---- pack this CTA's share of the routes into the W13 token slabs (consumers + helper warp)
    {
      const int pt = warp < NCW ? tid : tid - 32;   // 0 .. 287
      constexpr int NPK = (NCW + 1) * 32;   // consumers + helper (producer and claimer warps do not pack)
      // local routes expert-major (expert e's slots at pre[e] ..): this CTA takes routes blockIdx.x, + G, ...; items =
      // (route, 16-byte slab chunk) flattened so all of the CTA's loads are in flight together. A chunk (k-step ks,
      // K half kh) of granule g holds the bf16 pairs at K = base, base + 16, + 32, + 48 (base = 2 kh + 4 (ks & 3) +
      // 64 (ks >> 2)): four 4-byte loads (one 128 B line), one 16-byte store
      const int L = S.pre[NEXP];
      const int nmine = min(16, L > (int)blockIdx.x ? (L - (int)blockIdx.x + G - 1) / G : 0);
      if (pt < nmine) {   // this CTA's routes: expert, slot, token (one lane each)
        const int r = (int)blockIdx.x + pt * G;
        int e = 0;
        while (S.pre[e + 1] <= r) e++;
        S.pk_e[pt] = e; S.pk_s[pt] = r - S.pre[e]; S.pk_t[pt] = S.sroute[e][r - S.pre[e]] >> 3;
      }
      asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
      // item = (route, 128-byte line li of its token row = K [64 li, 64 li + 64) = granule li / 2, k-steps 4 (li & 1) ..
      // + 3): eight 16-byte loads, then its eight slab chunks (k-step, K half) = pairs kh + 2 ks + {0, 8, 16, 24}
      for (int it = pt; it < nmine * 64; it += NPK) {
        const int ri = it >> 6, li = it & 63;
        const int e = S.pk_e[ri], s = S.pk_s[ri], t = S.pk_t[ri];
        const uint4* xr = reinterpret_cast<const uint4*>(p.x + (size_t)t * HD) + li * 8;
        uint4 L[8];
#pragma unroll
        for (int q = 0; q < 8; q++) L[q] = __ldg(xr + q);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(L);
        uint8_t* dst = p.xp + ((size_t)e * 32 + (li >> 1)) * SLAB + (s >> 3) * 2048 + (s & 7) * 16 + (li & 1) * 4 * 256;
#pragma unroll
        for (int ks = 0; ks < 4; ks++)
#pragma unroll
          for (int kh = 0; kh < 2; kh++) {
            const int p0 = kh + 2 * ks;
            *reinterpret_cast<uint4*>(dst + ks * 256 + kh * 128) = make_uint4(w[p0], w[p0 + 8], w[p0 + 16], w[p0 + 24]);
          }
      }
      asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
      if (tid == 0) {
        __threadfence();
        atomicAdd(p.ctrl + C_PACK, 1);
        asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(&S.packed)), "r"(1) : "memory");
        MHT(3, 0);
      }
    }
    if (warp == W_HELP && lane == 0) loader(p, S, ring_s, bars_full);
    if (warp < NCW) {
      // ---- consumer loop
      int c = 0, ku = 0;
      const int ng = S.ngroups;
#ifdef MH_TRACE
      int nu_tr = 0;
#endif
      while (true) {
        const int d = c % NDESC;
        mbar_wait(bars_full + d * 8, (c / NDESC) & 1);
        const int uu = S.dsc_unit[d];
        if (uu < 0) {
#ifdef MH_ASYNC
          // tell the storer to finish once it has copied the last unit out
          if (tid == 0) {
            if (ku > 0) mbar_wait(smem_u32(&S.obar_e), (ku - 1) & 1);
            S.ob_ph = -1;
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_u32(&S.obar_f)) : "memory");
          }
#endif
          break;
        }
        int grp, ph, rb;
        unpack_unit(uu, grp, ph, rb);
#ifdef MH_TRACE
        if (tid == 0 && nu_tr < 80) MHT(16 + 3 * nu_tr, (S.gnpad[grp] >= 128 ? 4 : S.gnpad[grp] >= 64 ? 3 : S.gnpad[grp] >= 32 ? 2 : S.gnpad[grp] >= 16 ? 1 : 0) | (ph << 3));
#endif
        if (S.ghalf[grp]) {
          switch (S.gnpad[grp]) {
          case 8: c = run_unit_half<8>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 16: c = run_unit_half<16>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 24: c = run_unit_half<24>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 32: c = run_unit_half<32>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          default: break;
          }
        } else {
          switch (S.gnpad[grp]) {
          case 8: c = run_unit<8>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 16: c = run_unit<16>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 24: c = run_unit<24>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 32: c = run_unit<32>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 48: c = run_unit<48>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 64: c = run_unit<64>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          case 112: c = run_unit<112>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          default: c = run_unit<128>(p, S, ring, ring_s, bars_full, bars_empty, c, grp, ph, rb, warp, lane, ku); break;
          }
        }
        ku++;
#ifdef MH_TRACE
        if (tid == 0 && nu_tr < 80) MHT(18 + 3 * nu_tr, 0);
        nu_tr++;
#endif
      }
      // ---- combine: tokens blockIdx.x, + G, ...; 256 threads x 16 features
#ifdef MH_TRACE
      if (tid == 0) { MHT(4, 0); g_mhtr[blockIdx.x * 256 + 5] = (unsigned long long)nu_tr; }
#endif
      const int f0 = tid * 16;
      for (int t = blockIdx.x; t < T; t += G) {
        // wait for every local expert of the token
        float o[16];
#pragma unroll
        for (int q = 0; q < 16; q++) o[q] = 0.f;
        int ek[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
          const int e = (__ldg(p.ids + t * TOPK + k) - ls) & 255;
          ek[k] = e < NEXP ? e : -1;
        }
        if (warp == 0 && lane < TOPK) {   // lane k waits for route k's expert (all its passes)
          const int e = (__ldg(p.ids + t * TOPK + lane) - ls) & 255;
          if (e < NEXP)
            for (int ps = 0; ps < S.enp[e]; ps++)
              while (ld_acquire(p.ctrl + C_CNT2 + S.egrp[e][ps]) < (NU2 << S.ghalf[S.egrp[e][ps]]) * SIGW) __nanosleep(128);
        }
        asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
        uint4 yv[TOPK][2];
        float ssp[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
          ssp[k] = 0.f;
          if (ek[k] >= 0) {
            const uint4* yr = reinterpret_cast<const uint4*>(p.y + (size_t)(t * TOPK + k) * HD + f0);
            yv[k][0] = __ldcg(yr);
            yv[k][1] = __ldcg(yr + 1);
            const __nv_bfloat162* z = reinterpret_cast<const __nv_bfloat162*>(&yv[k][0]);
#pragma unroll
            for (int q = 0; q < 8; q++) { const float2 a = __bfloat1622float2(z[q]); ssp[k] += a.x * a.x + a.y * a.y; }
          }
        }
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
#pragma unroll
          for (int o2 = 16; o2 > 0; o2 >>= 1) ssp[k] += __shfl_xor_sync(0xffffffffu, ssp[k], o2);
          if (lane == 0) S.red[warp][k] = ssp[k];
        }
        asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
        if (tid < TOPK) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < NCW; w++) tot += S.red[w][tid];
          S.coef[tid] = __ldg(p.wts + t * TOPK + tid) * rsqrtf(tot * (1.f / HD) + 1e-8f);
        }
        asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
          if (ek[k] >= 0) {
            const float cf = S.coef[k];
            const __nv_bfloat162* z = reinterpret_cast<const __nv_bfloat162*>(&yv[k][0]);
#pragma unroll
            for (int q = 0; q < 8; q++) { const float2 a = __bfloat1622float2(z[q]); o[2 * q] += cf * a.x; o[2 * q + 1] += cf * a.y; }
          }
        }
        uint4 ov[2];
        __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
        for (int q = 0; q < 8; q++) oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
        uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f0);
        op[0] = ov[0];
        op[1] = ov[1];
        asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
      }
      if (tid == 0) MHT(6, 0);
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(p.ctrl + C_EXIT, 1) == G - 1) {
      __threadfence();
      for (int i = 0; i < C_N; i++) p.ctrl[i] = 0;
      __threadfence();
    }
  }
}
}  // namespace mh

#ifdef MH_TRACE
void moeh_trace(torch::Tensor out) {
  cudaMemcpyFromSymbol(out.data_ptr(), mh::g_mhtr, sizeof(unsigned long long) * 132 * 256);
  static unsigned long long zeros[132 * 256];
  cudaMemcpyToSymbol(mh::g_mhtr, zeros, sizeof(zeros));
}
#endif
void moeh_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1,
                  torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor xp,
                  torch::Tensor ip, torch::Tensor y, torch::Tensor out, torch::Tensor ctrl, int64_t grid) {
  using namespace mh;
  constexpr int SMEM = RING + STGB + (int)sizeof(Shared);
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moeh_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    init = true;
  }
  static CUtensorMap tm1, tm2, tm1g, tm2g, tm1h, tm2h;
  static const void* tm_src[2] = {nullptr, nullptr};
  if (tm_src[0] != w1.data_ptr() || tm_src[1] != w2.data_ptr()) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
    for (int b = 0; b < 2; b++) {
      const torch::Tensor& w = b == 0 ? w1 : w2;
      const cuuint64_t rows = (cuuint64_t)(w.numel() / (32 * GRAN));
      cuuint64_t dims[3] = {GRAN / 8, 32, rows};
      cuuint64_t strides[2] = {GRAN, 32 * GRAN};
      cuuint32_t box[3] = {GRAN / 8, 1, RBM};
      cuuint32_t es[3] = {1, 1, 1};
      CUresult r = enc(b == 0 ? &tm1 : &tm2, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
      cuuint32_t boxg[3] = {GRAN / 8, MH_GPS, RBM};
      r = enc(b == 0 ? &tm1g : &tm2g, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, boxg, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (gps) failed ", (int)r);
      cuuint32_t boxh[3] = {GRAN / 8, MH_GPS, 4};
      r = enc(b == 0 ? &tm1h : &tm2h, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, boxh, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (half) failed ", (int)r);
    }
    tm_src[0] = w1.data_ptr();
    tm_src[1] = w2.data_ptr();
  }
  Params p;
  p.w1 = (const uint8_t*)w1.data_ptr();
  p.w2 = (const uint8_t*)w2.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.ids = ids.data_ptr<int>();
  p.wts = wts.data_ptr<float>();
  p.ls_ptr = ls.data_ptr<int>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.xp = (uint8_t*)xp.data_ptr();
  p.ip = (uint8_t*)ip.data_ptr();
  p.y = (__nv_bfloat16*)y.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.ctrl = ctrl.data_ptr<int>();
  p.T = (int)x.size(0);
  TORCH_CHECK(p.T <= TPE, "moeh: T <= 256");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((int)grid);
  cfg.blockDim = dim3(NTHREADS);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, moeh_kernel, p, tm1, tm2, tm1g, tm2g, tm1h, tm2h);
  TORCH_CHECK(e == cudaSuccess, "moeh launch: ", cudaGetErrorString(e));
}
'''

MOEH_CPP = 'void moeh_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor xp, torch::Tensor ip, torch::Tensor y, torch::Tensor out, torch::Tensor ctrl, int64_t grid);'
