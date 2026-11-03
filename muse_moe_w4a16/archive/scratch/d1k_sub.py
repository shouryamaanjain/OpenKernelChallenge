"""D1K: a dedicated kernel for one token (decode bs 1).

One token routes to E <= 8 local experts. Every CTA owns a static, balanced share of every expert: its phase-0 units are
W13 m-tiles b, b + G, b + 2G, ... of the expert-major list (so expert k's W13 completes at ~(k + 1) / E of phase 0 on
all CTAs alike), its phase-1 units W2 m-tiles of the same kind of list (offset so that unit totals per CTA differ by at
most one). Weights are the A path's repacked units (36 KB: one m-tile x full K), streamed by a producer warp through a
NSLOT-slot ring with at most DEPTH stages in flight.

Phase 0's B operand is x[0] for every unit: the consumer warps load their fragments once, at kernel entry, before the
routing is known. Phase 1's B operand (an expert's inter row, 8 KB) is fetched by an aux warp as soon as this CTA's
own share of that expert's W13 is done (sentinel-checked, re-polled), into a shared buffer per expert: a consumer warp
switching experts reads it from shared memory, never from global memory behind the weight stream.

Cross-warp reduction: the last of the 8 consumer warps to post a unit's partial sums reduces them and runs the
epilogue (SwiGLU into inter, or y * (1 + w) * gs into z). One CTA (G - 1, one of the CTAs with the fewest units)
combines: z rows polled until complete, per-route RMS, weighted sum, out.

inter / z rows hold 0xFFFF until written. Two copies alternate by call (parity = exits so far / G); each call restores
the other copy (written by the previous call) to the sentinel."""

D1K_CUDA = r"""
#include <cuda_bf16.h>
#include <stdint.h>

namespace d1k {

constexpr int HD = 4096;
#ifdef D1_NCW16
constexpr int NCW = 16;  // D1_NCW16: 16 consumer warps (4 per SM sub-partition), 256 K each
#else
constexpr int NCW = 8;
#endif
constexpr int W_PROD = NCW;
constexpr int W_AUX = NCW + 1;
constexpr int W_RED = NCW + 2;
#ifndef D1_NRED
#define D1_NRED 1  // reducer warps (warps W_RED .. W_RED + NRED - 1): one per SM sub-partition, unit n -> reducer n % NRED
#endif
constexpr int NRED = D1_NRED;
#ifdef D1_CSC
// D1_CSC: units arrive with compressed scales (4-bit nibbles + exceptions, the A path's CSC layout: 32 KB of codes,
// 2 KB of nibble words, 256 B of exceptions = 35072 B); one expander warp rebuilds each unit's 4 KB of scale bytes in
// place and releases it to the consumers through a per-slot "expanded" barrier
constexpr int W_EXP = NCW + 2 + NRED;
constexpr int NTHREADS = (NCW + 3 + NRED) * 32;
constexpr int GSTRIDE = 35072;  // a unit's bytes in global memory
#else
constexpr int NTHREADS = (NCW + 2 + NRED) * 32;
constexpr int GSTRIDE = 32 * 1152;
#endif
constexpr int GRAN = 1152;
constexpr int GPW = 32 / NCW;  // granules (128 K) per consumer warp
constexpr int STAGE = 32 * GRAN;
#if defined(D1_TMACUT) || defined(D1_CSC)
constexpr int TMA_B = 35072;  // D1_CSC: the compressed unit; D1_TMACUT: TIMING ONLY (wrong results, never submit)
#else
constexpr int TMA_B = STAGE;
#endif
#ifndef D1_NSLOT
#define D1_NSLOT 4
#endif
#ifndef D1_DEPTH
#define D1_DEPTH 2
#endif
constexpr int NSLOT = D1_NSLOT;
constexpr int DEPTH = D1_DEPTH;
constexpr int NPART = 8;
#ifndef D1_MAXE
#define D1_MAXE 8
#endif
constexpr int MAXE = D1_MAXE;  // (experiments only: below 8 a token with more local routes is computed wrong)
constexpr int MAXU1 = 16;  // phase-1 units per CTA: ceil(256 * 8 / 132)
constexpr int KPW = HD / NCW;
constexpr int JPW = 2 * GPW;  // 64-K B groups per consumer warp
constexpr unsigned FULL = 0xffffffffu;

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* topw;
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;  // [2][8][HD]
  __nv_bfloat16* zbuf;   // [2][8][HD]
  float* ssp;            // [2][8][256]: per W2 m-tile, sum over its 16 rows of (z (1 + w))^2
  __nv_bfloat16* out;    // [HD]
  int* ctrl;             // [0]: CTA exits so far
  unsigned long long* trace;
  int local_start;
};

struct Misc {
  int E, par, routed, progress, bwait, cdone, pwok, dq;
  int ek[MAXE];
  int slot[MAXE];
  float tw[MAXE];
  float g1[MAXE];
  float g2[MAXE];
  int bflag[2 * MAXE];
  int wt[NCW], wc[NCW];  // per consumer warp: the expert of its latest B switch (target; copied into registers)
  int pq[NPART];  // the unit (queue index; -1 = end) whose partial sums sit in partial buffer b
  int desc[NSLOT];
  float cred[NCW][MAXE];
};

constexpr int RING_OFF = 0;
constexpr int BBUF_OFF = RING_OFF + NSLOT * STAGE;
#ifndef D1_AUXNS
#define D1_AUXNS 64  // the aux warp's trigger poll interval (ns)
#endif
#ifndef D1_NBB
#define D1_NBB 3  // phase-1 B buffers (8 KB, one expert each), a ring: expert k in buffer k % NBB
#endif
constexpr int NBB = D1_NBB;
constexpr int PART_OFF = BBUF_OFF + NBB * HD * 2;
constexpr int BAR_OFF = PART_OFF + NPART * NCW * 16 * 4;
#ifdef D1_CSC
constexpr int MISC_OFF = BAR_OFF + 3 * NSLOT * 8 + 2 * NPART * 8;  // (+ the expanded barriers after the partial ones)
#else
#ifdef D1_SUB4
#if defined(D1_NCW16) || defined(D1_CSC) || defined(D1_EARLY) || defined(D1_TMACUT)
#error "D1_SUB4: NCW 8 only, not with D1_CSC / D1_EARLY / D1_TMACUT"
#endif
// D1_SUB4: sub-transfer barriers 0..2 of each slot (3 is the slot's full barrier), after the partial-sum barriers
constexpr int SUB_OFF = 2 * NSLOT * 8 + 2 * NPART * 8;
constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8 + 3 * NSLOT * 8;
#else
constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8;
#endif
#endif
constexpr int PW_OFF = (MISC_OFF + (int)sizeof(Misc) + 15) & ~15;
constexpr int SMEM_BYTES = PW_OFF + HD * 2;  // the post-norm weight w (bf16, exact: (1 + w) - 1); 1 + w formed in fp32

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_rel(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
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
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAITS_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "@!p bra WAITS_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity), "n"(1000000)
      : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#ifdef D1_WATCHDOG
#define WD_DECL long long wd_t0 = clock64();
#define WD_CHECK(tag) do { if (clock64() - wd_t0 > 4000000000ll) { printf("D1K WATCHDOG %s cta %d warp %d\n", tag, blockIdx.x, threadIdx.x >> 5); asm volatile("trap;"); } } while (0)
#else
#define WD_DECL
#define WD_CHECK(tag) do { } while (0)
#endif
#ifdef D1_TRACE
#define TR(i) do { p.trace[blockIdx.x * 32 + (i)] = gtime(); } while (0)
#else
#define TR(i) do { } while (0)
#endif

__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
constexpr uint32_t SENT2 = 0xFFFFFFFFu;
__device__ __forceinline__ bool has_sent(uint32_t w) { return (w & 0xFFFFu) == 0xFFFFu || (w >> 16) == 0xFFFFu; }
__device__ __forceinline__ bool has_sent4(const uint4& v) {
  return has_sent(v.x) | has_sent(v.y) | has_sent(v.z) | has_sent(v.w);
}
__device__ __forceinline__ __nv_bfloat16 to_bf16(float f) {
  __nv_bfloat16 h = __float2bfloat16(f);
  if (__bfloat16_as_ushort(h) == 0xFFFFu) h = __ushort_as_bfloat16(0x7FFFu);
  return h;
}
// E5M3 scale bytes of rows g / g + 8 -> bf16x2 (row g low, row g + 8 high) of sf * 2^119
__device__ __forceinline__ uint32_t scale2p(uint32_t word, int byte, uint32_t k16) {
  return __byte_perm(word, 0, 0x4040u | byte | ((byte + 1) << 8)) * k16 + 0x70007000u;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dequant_p(uint32_t q, uint32_t Sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = bmul2l(q & 0x81C081C0u, Sp);
  a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
  a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
  a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// one 36 KB unit: this warp's 4 granules (512 K) of the m-tile's 16 rows against its B fragments
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2],
                                          float (&acc)[4]) {
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
#ifdef D1_CSC
    // D1_CSC: codes of granule 4 w + G at its 1 KB block, its scale words after the 32 KB of codes (expanded in place)
    const unsigned char* gr = st_smem + (warp * GPW + G) * 1024;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(st_smem + 32768 + (warp * GPW + G) * 128 + lane * 4);
#else
    const unsigned char* gr = st_smem + warp * GPW * GRAN + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#endif
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sp = scale2p(sw, jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}

#ifdef D1_SUB4
// D1_SUB4: this warp's granule G is 16 (warp >> 2) + 4 G + (warp & 3); it landed with sub-transfer G (sub-transfer 0
// was waited for by the caller; 1, 2 on the slot's sub-barriers, 3 on its full barrier)
__device__ __forceinline__ void stage_mma_sub(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2],
                                              float (&acc)[4], uint32_t bsub, uint32_t bfull_slot, uint32_t par) {
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    if (G > 0) mbar_wait(G < 3 ? bsub + G * 8 : bfull_slot, par);
    const unsigned char* gr = st_smem + (16 * (warp >> 2) + 4 * G + (warp & 3)) * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sp = scale2p(sw, jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}
#endif

#ifdef D1_EARLY
// D1_EARLY: the same MMA loop from this warp's piece of the stage, copied into registers first (the slot is released
// before the math: one more stage of weights in flight)
__device__ __forceinline__ void stage_load(const unsigned char* st_smem, int warp, int lane, uint32_t (&sw)[GPW],
                                           uint4 (&q4)[GPW][2]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* gr = piece + G * GRAN;
    sw[G] = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
    q4[G][0] = *reinterpret_cast<const uint4*>(gr + lane * 16);
    q4[G][1] = *reinterpret_cast<const uint4*>(gr + 512 + lane * 16);
  }
}
__device__ __forceinline__ void stage_mma_reg(const uint32_t (&sw)[GPW], const uint4 (&q4)[GPW][2], int warp,
                                              const uint4 (&bq)[JPW][2], float (&acc)[4]) {
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint32_t Sp = scale2p(sw[G], jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(q4[G][jj], s), Sp, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}
#endif

#if defined(D1_CSC) && defined(D1_EARLY)
#error "D1_CSC: the D1_EARLY register copy reads the uncompressed granule layout"
#endif
#ifdef D1_CSC
// one unit's compressed scales -> its 4 KB of scale bytes ([granule][lane][4 B]) at st (= slot + 32 KB), in place: all
// compressed bytes are read into registers before the first store. Lane L serves consumer warp w = L / 4, lanes
// c0 = 8 (L % 4) .. c0 + 7: one 64-B load of their nibble words, two 16-B stores per granule of w; then the exception
// entries (bytes outside the nibble window), 4 per lane from lane 2 on (lanes 0-1 hold the header)
__device__ __forceinline__ void d1k_csc_expand(unsigned char* st, int lane) {
  const uint4* src = reinterpret_cast<const uint4*>(st + lane * 64);
  const uint4 q0 = src[0], q1 = src[1], q2 = src[2], q3 = src[3];
  const uint2 ex = *reinterpret_cast<const uint2*>(st + 2048 + lane * 8);
  const int cnt = __shfl_sync(FULL, (int)(ex.x & 0xFFFFu), 0);
  __syncwarp();
  const uint32_t A[8] = {q0.x, q0.z, q1.x, q1.z, q2.x, q2.z, q3.x, q3.z};
  const uint32_t B[8] = {q0.y, q0.w, q1.y, q1.w, q2.y, q2.w, q3.y, q3.w};
  const int w = lane >> 2, c0 = (lane & 3) * 8;
  uint4* dst = reinterpret_cast<uint4*>(st);
  auto lo = [](uint32_t v) { return (v & 0x0F0F0F0Fu) | 0xE0E0E0E0u; };
  auto hi = [](uint32_t v) { return ((v >> 4) & 0x0F0F0F0Fu) | 0xE0E0E0E0u; };
  dst[((4 * w + 0) * 32 + c0) / 4] = make_uint4(lo(A[0]), lo(A[1]), lo(A[2]), lo(A[3]));
  dst[((4 * w + 0) * 32 + c0) / 4 + 1] = make_uint4(lo(A[4]), lo(A[5]), lo(A[6]), lo(A[7]));
  dst[((4 * w + 1) * 32 + c0) / 4] = make_uint4(hi(A[0]), hi(A[1]), hi(A[2]), hi(A[3]));
  dst[((4 * w + 1) * 32 + c0) / 4 + 1] = make_uint4(hi(A[4]), hi(A[5]), hi(A[6]), hi(A[7]));
  dst[((4 * w + 2) * 32 + c0) / 4] = make_uint4(lo(B[0]), lo(B[1]), lo(B[2]), lo(B[3]));
  dst[((4 * w + 2) * 32 + c0) / 4 + 1] = make_uint4(lo(B[4]), lo(B[5]), lo(B[6]), lo(B[7]));
  dst[((4 * w + 3) * 32 + c0) / 4] = make_uint4(hi(B[0]), hi(B[1]), hi(B[2]), hi(B[3]));
  dst[((4 * w + 3) * 32 + c0) / 4 + 1] = make_uint4(hi(B[4]), hi(B[5]), hi(B[6]), hi(B[7]));
  __syncwarp();
  if (lane >= 2) {
    const uint32_t e4[4] = {ex.x & 0xFFFFu, ex.x >> 16, ex.y & 0xFFFFu, ex.y >> 16};
    unsigned char old[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) old[k] = (4 * lane - 8 + k < cnt) ? st[e4[k] & 4095u] : 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (4 * lane - 8 + k < cnt) st[e4[k] & 4095u] = (unsigned char)(0xC0u + ((e4[k] >> 12) << 3) + (old[k] & 7u));
  }
  __syncwarp();
}
#endif

// the unit queue of one call: q < 512 E = W13 m-tile (q & 511) of expert q >> 9, then W2 m-tile (j & 255) of expert
// j >> 8, j = q - 512 E. Each CTA takes units b and b + G first (static), then claims q = 2 G + atomicAdd(claim, 1)
// in order: every CTA's sequence is ascending (expert-major, W13 before W2) and the end balances to about a unit.
#ifndef D1_PERM
#define D1_PERM 37  // odd multiplier: the m-tile order inside each 256-tile half (1 = in order)
#endif
#ifdef D1_CONTIG
// (experiment, with D1_STATIC: index i = c + G t of an expert's n m-tiles -> CTA c's t-th tile of a contiguous run)
__device__ __forceinline__ int contig_mt(int i, int n) {
  const int G = gridDim.x, c = i % G, t = i / G, r = n - (n / G) * G, w = n / G;  // CTAs c < r have w + 1 tiles
  return (c < r ? c * (w + 1) : r * (w + 1) + (c - r) * w) + t;
}
#endif
__device__ __forceinline__ void unit_dec(int q, int E, int& kind, int& k, int& mt) {
#ifdef D1_CONTIG
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = contig_mt(q & 511, 512); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = contig_mt(j & 255, 256); }
#else
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * D1_PERM) & 255); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = (j * D1_PERM) & 255; }
#endif
}


// out = sum_k tw_k rsqrt(ss_k / HD + eps) z_k (1 + w) for features [32 b, 32 b + 32): once every route's z values of
// them and every W2 m-tile's partial sum of squares are written (sentinel-polled). It runs once per call, after the
// judge's L2 flush: the aux warp runs it dry (dry = true: no polling, no store) right after the routing so that the
// real pass by consumer warp 0, at the very end, finds its instructions in the SM's caches. Arguments by value only
// (a reference to the kernel's parameter block costs a stack frame).
#ifdef D1_PPOLL
template <int V> struct PPI { static constexpr int value = V; };
#endif
__device__ __noinline__ void d1k_combine(const __nv_bfloat16* zbuf, const float* ssp, __nv_bfloat16* out,
                                          const int* slots, const float* tws, const __nv_bfloat16* pws, int E, int par,
                                          bool dry, int cb, unsigned long long* egp = nullptr,
                                          const int* cnt = nullptr) {
  const int lane = threadIdx.x & 31;
#ifdef D1_EGPROF
  // D1_EGPROF (diagnostics): first poll issue, poll-loop exit (every input seen) and poll count -> egp[0..2]
  unsigned long long eg_t0 = gtime(), eg_t1 = 0;
  int eg_n = 0;
#endif
  const int f = 32 * cb + lane;
  const float pwf = 1.f + __bfloat162float(pws[f]);
  float zf[MAXE], sq[MAXE];
#ifdef D1_PPOLL
  if (!dry && E <= 4) {
    // D1_PPOLL: pipelined polls for E <= 4 (91% of bs-1 routings): two load sets alternate, the next one is issued
    // before the previous one is checked, so a completed set is seen about one L2 round trip after its data (the
    // serial loop took up to two round trips plus its backoff). Volatile loads keep the issue order.
    size_t rows[4];
#pragma unroll
    for (int k = 0; k < 4; k++) rows[k] = (size_t)(par * 8 + slots[k < E ? k : 0]);
    unsigned zv[2][4];
    uint4 s0v[2][4], s1v[2][4];
    auto issue = [&](auto hc) {
      constexpr int h = decltype(hc)::value;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        if (k < E) {
          const unsigned short* zp = reinterpret_cast<const unsigned short*>(zbuf + rows[k] * HD + f);
          const uint4* sp = reinterpret_cast<const uint4*>(ssp + rows[k] * 256) + 2 * lane;
          unsigned short zz;
          asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(zz) : "l"(zp) : "memory");
          zv[h][k] = zz;
          asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(s0v[h][k].x), "=r"(s0v[h][k].y), "=r"(s0v[h][k].z), "=r"(s0v[h][k].w) : "l"(sp) : "memory");
          asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(s1v[h][k].x), "=r"(s1v[h][k].y), "=r"(s1v[h][k].z), "=r"(s1v[h][k].w) : "l"(sp + 1) : "memory");
        }
      }
    };
    auto ready = [&](auto hc) {
      constexpr int h = decltype(hc)::value;
      bool st = false;
#pragma unroll
      for (int k = 0; k < 4; k++)
        if (k < E)
          st |= (zv[h][k] == 0xFFFFu) | (s0v[h][k].x == SENT2) | (s0v[h][k].y == SENT2) | (s0v[h][k].z == SENT2) |
                (s0v[h][k].w == SENT2) | (s1v[h][k].x == SENT2) | (s1v[h][k].y == SENT2) | (s1v[h][k].z == SENT2) |
                (s1v[h][k].w == SENT2);
      return !__any_sync(FULL, st);
    };
    auto take = [&](auto hc) {
      constexpr int h = decltype(hc)::value;
#pragma unroll
      for (int k = 0; k < MAXE; k++) {
        zf[k] = 0.f;
        sq[k] = 0.f;
        if (k < 4 && k < E) {
          const int kk = k < 4 ? k : 0;
          zf[k] = __bfloat162float(__ushort_as_bfloat16((unsigned short)zv[h][kk]));
          sq[k] = __uint_as_float(s0v[h][kk].x) + __uint_as_float(s0v[h][kk].y) + __uint_as_float(s0v[h][kk].z) +
                  __uint_as_float(s0v[h][kk].w) + __uint_as_float(s1v[h][kk].x) + __uint_as_float(s1v[h][kk].y) +
                  __uint_as_float(s1v[h][kk].z) + __uint_as_float(s1v[h][kk].w);
        }
      }
    };
    issue(PPI<0>{});
#pragma unroll 1
    for (;;) {
      __nanosleep(D1_PPOLL);
      issue(PPI<1>{});
      if (ready(PPI<0>{})) { take(PPI<0>{}); break; }
      __nanosleep(D1_PPOLL);
      issue(PPI<0>{});
      if (ready(PPI<1>{})) { take(PPI<1>{}); break; }
    }
  } else
#endif
#ifdef D1_IPOLL
  if (!dry) {
    // D1_IPOLL: incremental polls. A lane re-reads only what it has not yet seen written (z: one value, ssp: two quads
    // of four partials per route) and adds a completed quad into sq once: values are final once they replace the
    // sentinel. The full re-read of every route's 256 partials by 128 warps was ~1-3 TB/s of L2 traffic in the end
    // phase, next to the last units' weight stream. D1_IPOLL = the longest backoff (ns).
    uint32_t pz = 0, ps0 = 0, ps1 = 0;  // pending, bit k = route k: z value, ssp quad 0, ssp quad 1
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      zf[k] = 0.f;
      sq[k] = 0.f;
      if (k < E) { pz |= 1u << k; ps0 |= 1u << k; ps1 |= 1u << k; }
    }
#pragma unroll 1
    for (int ns = 32;; ns = min(ns * 2, D1_IPOLL)) {
      // every pending load first (independent, all in flight together), then the checks
      unsigned short zl[MAXE];
      uint4 sl0[MAXE], sl1[MAXE];
#pragma unroll
      for (int k = 0; k < MAXE; k++) {
        zl[k] = 0xFFFFu;
        sl0[k] = make_uint4(SENT2, 0u, 0u, 0u);
        sl1[k] = make_uint4(SENT2, 0u, 0u, 0u);
        if (k < E) {
          const size_t row = (size_t)(par * 8 + slots[k]);
          if ((pz >> k) & 1u) zl[k] = __ldcg(reinterpret_cast<const unsigned short*>(zbuf + row * HD + f));
          if ((ps0 >> k) & 1u) sl0[k] = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane);
          if ((ps1 >> k) & 1u) sl1[k] = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane + 1);
        }
      }
#pragma unroll
      for (int k = 0; k < MAXE; k++) {
        if (k < E) {
          if (((pz >> k) & 1u) && zl[k] != 0xFFFFu) { zf[k] = __bfloat162float(__ushort_as_bfloat16(zl[k])); pz &= ~(1u << k); }
          const uint4 a0 = sl0[k], a1 = sl1[k];
          if (((ps0 >> k) & 1u) && !((a0.x == SENT2) | (a0.y == SENT2) | (a0.z == SENT2) | (a0.w == SENT2))) {
            sq[k] += __uint_as_float(a0.x) + __uint_as_float(a0.y) + __uint_as_float(a0.z) + __uint_as_float(a0.w);
            ps0 &= ~(1u << k);
          }
          if (((ps1 >> k) & 1u) && !((a1.x == SENT2) | (a1.y == SENT2) | (a1.z == SENT2) | (a1.w == SENT2))) {
            sq[k] += __uint_as_float(a1.x) + __uint_as_float(a1.y) + __uint_as_float(a1.z) + __uint_as_float(a1.w);
            ps1 &= ~(1u << k);
          }
        }
      }
      if (!__any_sync(FULL, (pz | ps0 | ps1) != 0u)) break;
      __nanosleep(ns);
    }
  } else
#endif
#ifndef D1_PMAX
#define D1_PMAX 128  // the combine's longest poll backoff (ns)
#endif
#ifdef D1_CHOIST
  // D1_CHOIST: the routes' rows once, before the poll loop (re-read per poll they cost a shared-window base
  // computation and an LDS per route on every iteration of the call's critical tail)
  int rowk[MAXE];
#pragma unroll
  for (int k = 0; k < MAXE; k++) rowk[k] = k < E ? par * 8 + slots[k] : 0;
#endif
#ifdef D1_CWARM2
  // D1_CWARM2: the post-poll section (route reductions, coefficients, weighted sum) runs twice through the same
  // instructions: a warm pass on zeros before the polls (its code fetched while the inputs are not there yet: the end
  // of the call reads it cold otherwise), then the polls and the real pass
#ifdef D1_PPOLL
#error "D1_CWARM2 and D1_PPOLL are exclusive"
#endif
  float o = 0.f;
#pragma unroll
  for (int k = 0; k < MAXE; k++) { zf[k] = 0.f; sq[k] = 0.f; }
#pragma unroll 1
  for (int pass = dry ? 1 : 0; pass < 2; pass++) {
  if (pass == 1) {
#endif
#ifdef D1_CNTHINT
  // D1_CNTHINT: first wait until every route's per-expert reduction count (relaxed red.add by the W2 reducers, after
  // their z / ssp stores) reached 256: one 4-B poll per lane instead of the z + 1 KB ssp polls of every route; the
  // sentinel-checked loop below then normally completes on its first pass (a count seen before its data retries there)
  if (cnt != nullptr && !dry) {
#pragma unroll 1
    for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
      const bool ok = lane >= E || ld_relaxed_gpu(cnt + lane) >= 256;
      if (__all_sync(FULL, ok)) break;
      __nanosleep(ns);
    }
  }
#endif
#ifdef D1_CPOLL2
  // D1_CPOLL2 (E <= 4, 91% of bs-1 routings): every route's z / ssp loads are issued before any of them is checked
  // (rows of routes >= E repeat route 0's: harmless duplicates, no branches), so a poll costs one L2 round trip for
  // all routes; the per-route form below waited for each route's loads before issuing the next route's
  bool cp2 = false;
  if (!dry && E <= 4) {
    cp2 = true;
#ifndef D1_CHOIST
#error "D1_CPOLL2 needs D1_CHOIST"
#endif
#pragma unroll
    for (int k = 4; k < MAXE; k++) { zf[k] = 0.f; sq[k] = 0.f; }
#pragma unroll 1
    for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
#ifdef D1_EGPROF
      eg_n++;
#endif
      unsigned short zb[4];
      uint4 s0[4], s1[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
#ifdef D1_CPOLL3
        // D1_CPOLL3: only the real routes' loads (predicated on the uniform E, consumed in the loop below)
        zb[k] = 0;
        s0[k] = make_uint4(0u, 0u, 0u, 0u);
        s1[k] = s0[k];
        if (k < E) {
          const size_t row = (size_t)rowk[k];
#else
        {
          const size_t row = (size_t)(k < E ? rowk[k] : rowk[0]);
#endif
          zb[k] = __ldcg(reinterpret_cast<const unsigned short*>(zbuf + row * HD + f));
          s0[k] = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane);
          s1[k] = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane + 1);
        }
      }
      bool st = false;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const bool v = k < E;
        st |= v & ((zb[k] == 0xFFFFu) | (s0[k].x == SENT2) | (s0[k].y == SENT2) | (s0[k].z == SENT2) |
                   (s0[k].w == SENT2) | (s1[k].x == SENT2) | (s1[k].y == SENT2) | (s1[k].z == SENT2) |
                   (s1[k].w == SENT2));
        zf[k] = v ? __bfloat162float(__ushort_as_bfloat16(zb[k])) : 0.f;
        sq[k] = v ? __uint_as_float(s0[k].x) + __uint_as_float(s0[k].y) + __uint_as_float(s0[k].z) +
                    __uint_as_float(s0[k].w) + __uint_as_float(s1[k].x) + __uint_as_float(s1[k].y) +
                    __uint_as_float(s1[k].z) + __uint_as_float(s1[k].w)
                  : 0.f;
      }
#ifdef D1_NOWAITC
      break;  // TIMING ONLY (wrong results, never submit)
#endif
      if (!__any_sync(FULL, st)) break;
      __nanosleep(ns);
    }
  }
  if (!cp2)
#endif
#pragma unroll 1
  for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
    bool st = false;
#ifdef D1_EGPROF
    eg_n++;
#endif
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      zf[k] = 0.f;
      sq[k] = 0.f;
      if (k < E && !dry) {
#ifdef D1_CHOIST
        const size_t row = (size_t)rowk[k];
#else
        const size_t row = (size_t)(par * 8 + slots[k]);
#endif
        const unsigned short zb = __ldcg(reinterpret_cast<const unsigned short*>(zbuf + row * HD + f));
        const uint4 s0 = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane);
        const uint4 s1 = __ldcg(reinterpret_cast<const uint4*>(ssp + row * 256) + 2 * lane + 1);
        st |= (zb == 0xFFFFu) | (s0.x == SENT2) | (s0.y == SENT2) | (s0.z == SENT2) | (s0.w == SENT2) |
              (s1.x == SENT2) | (s1.y == SENT2) | (s1.z == SENT2) | (s1.w == SENT2);
        zf[k] = __bfloat162float(__ushort_as_bfloat16(zb));
        sq[k] = __uint_as_float(s0.x) + __uint_as_float(s0.y) + __uint_as_float(s0.z) + __uint_as_float(s0.w) +
                __uint_as_float(s1.x) + __uint_as_float(s1.y) + __uint_as_float(s1.z) + __uint_as_float(s1.w);
      }
    }
#ifdef D1_NOWAITC
    break;  // TIMING ONLY (wrong results, never submit): the combine does not wait for its inputs (tail bound)
#endif
    if (!__any_sync(FULL, st)) break;
    __nanosleep(ns);
  }
#ifdef D1_EGPROF
  eg_t1 = gtime();
#endif
#ifdef D1_CWARM2
  }  // (pass 1: the polls)
  o = 0.f;
#else
  float o = 0.f;
#endif
#ifdef D1_CRED
  // D1_CRED: the routes' warp sums in lockstep (one 5-step butterfly for all routes: their shuffles are independent),
  // 4 routes when E <= 4 (91% of bs-1 routings), else 8; the per-route form ran 8 dependent 5-shuffle chains in
  // series (~1500 cycles on the call's critical tail)
  {
    float a[MAXE];
    float tw[MAXE];
#pragma unroll
    for (int k = 0; k < MAXE; k++) { a[k] = sq[k]; tw[k] = k < E ? tws[k] : 0.f; }
    if (E <= 4) {
#pragma unroll
      for (int x = 16; x > 0; x >>= 1) {
#pragma unroll
        for (int k = 0; k < 4; k++) a[k] += __shfl_xor_sync(FULL, a[k], x);
      }
    } else {
#pragma unroll
      for (int x = 16; x > 0; x >>= 1) {
#pragma unroll
        for (int k = 0; k < MAXE; k++) a[k] += __shfl_xor_sync(FULL, a[k], x);
      }
    }
#pragma unroll
    for (int k = 0; k < MAXE; k++) o += tw[k] * rsqrtf(a[k] * (1.f / HD) + 1e-8f) * zf[k];
  }
#else
#pragma unroll
  for (int k = 0; k < MAXE; k++) {
    float a = sq[k];
#pragma unroll
    for (int x = 16; x > 0; x >>= 1) a += __shfl_xor_sync(FULL, a, x);
    if (k < E) o += tws[k] * rsqrtf(a * (1.f / HD) + 1e-8f) * zf[k];
  }
#endif
#ifdef D1_CWARM2
  }  // passes
#endif
  if (!dry) out[f] = __float2bfloat16(o * pwf);
#ifdef D1_EGPROF
  if (egp && !dry && lane == 0) { egp[0] = eg_t0; egp[1] = eg_t1; egp[2] = (unsigned long long)eg_n; }
#endif
}

#ifdef D1_COMB1
// D1_COMB1: the last CTA's NCW consumer warps finalize all HD features once each is past its last unit (thread t:
// features [16 t, 16 t + 16)). Every route's 32-B z slice is in flight at once and sentinel-polled; the routes' sums
// of squares of z (1 + w) come from these z values (the reducers write no per-m-tile sums), reduced over the warps
// through shared memory: one L2 round trip after the last z lands, no per-m-tile ssp stores / polls.
__device__ __noinline__ void d1k_comb1(const __nv_bfloat16* zbuf, __nv_bfloat16* out, const int* slots,
                                       const float* tws, const __nv_bfloat16* pws, int E, int par, bool dry,
                                       float (*cred)[MAXE]) {
  const int t = threadIdx.x & (NCW * 32 - 1), lane = t & 31, warp = t >> 5;
  const int f0 = 16 * t;
  float pw[16];
  {
    const uint4* pp = reinterpret_cast<const uint4*>(pws + f0);
    const uint4 a = pp[0], c = pp[1];
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&a);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 v = __bfloat1622float2(h[i]); pw[2 * i] = 1.f + v.x; pw[2 * i + 1] = 1.f + v.y; }
    h = reinterpret_cast<const __nv_bfloat162*>(&c);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 v = __bfloat1622float2(h[i]); pw[8 + 2 * i] = 1.f + v.x; pw[9 + 2 * i] = 1.f + v.y; }
  }
  uint4 z[MAXE][2];
#pragma unroll
  for (int k = 0; k < MAXE; k++) { z[k][0] = make_uint4(0u, 0u, 0u, 0u); z[k][1] = z[k][0]; }
#ifdef D1_COMB1P
  // D1_COMB1P: a thread re-reads only its slices still holding a sentinel (the last poll is the last units' rows)
  unsigned pend = dry ? 0u : (1u << E) - 1u;
#pragma unroll 1
  for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      if ((pend >> k) & 1u) {
        const uint4* zp = reinterpret_cast<const uint4*>(zbuf + (size_t)(par * 8 + slots[k]) * HD + f0);
        z[k][0] = __ldcg(zp);
        z[k][1] = __ldcg(zp + 1);
      }
    }
#pragma unroll
    for (int k = 0; k < MAXE; k++)
      if (((pend >> k) & 1u) && !(has_sent4(z[k][0]) | has_sent4(z[k][1]))) pend &= ~(1u << k);
    if (!__any_sync(FULL, pend != 0u)) break;
    __nanosleep(ns);
  }
#else
#pragma unroll 1
  for (int ns = 32;; ns = min(ns * 2, D1_PMAX)) {
    bool st = false;
#pragma unroll
    for (int k = 0; k < MAXE; k++) {
      if (k < E && !dry) {
        const uint4* zp = reinterpret_cast<const uint4*>(zbuf + (size_t)(par * 8 + slots[k]) * HD + f0);
        z[k][0] = __ldcg(zp);
        z[k][1] = __ldcg(zp + 1);
        st |= has_sent4(z[k][0]) | has_sent4(z[k][1]);
      }
    }
    if (!__any_sync(FULL, st)) break;
    __nanosleep(ns);
  }
#endif
#pragma unroll
  for (int k = 0; k < MAXE; k++) {
    float s = 0.f;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&z[k][hh]);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 v = __bfloat1622float2(h[i]);
        const float a = v.x * pw[8 * hh + 2 * i], b = v.y * pw[8 * hh + 2 * i + 1];
        s += a * a + b * b;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    if (lane == 0 && !dry && k < E) cred[warp][k] = s;
  }
  if (!dry) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  float coef[MAXE];
#pragma unroll
  for (int k = 0; k < MAXE; k++) {
    coef[k] = 0.f;
    if (k < E && !dry) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) tot += cred[w][k];
      coef[k] = tws[k] * rsqrtf(tot * (1.f / HD) + 1e-8f);
    }
  }
  uint4 o[2];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o[hh]);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int k = 0; k < MAXE; k++) {
        const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&z[k][hh])[i]);
        a0 += coef[k] * v.x;
        a1 += coef[k] * v.y;
      }
      const __nv_bfloat162 r = __floats2bfloat162_rn(a0 * pw[8 * hh + 2 * i], a1 * pw[8 * hh + 2 * i + 1]);
      ow[i] = *reinterpret_cast<const uint32_t*>(&r);
    }
  }
  if (!dry) {
    reinterpret_cast<uint4*>(out + f0)[0] = o[0];
    reinterpret_cast<uint4*>(out + f0)[1] = o[1];
  }
}
#endif

#ifndef D1_MINB
#define D1_MINB 1
#endif
__global__ void __launch_bounds__(NTHREADS, D1_MINB) d1k_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  Misc& M = *reinterpret_cast<Misc*>(smem + MISC_OFF);
  const uint32_t ring_s = smem_u32(smem + RING_OFF), bars = smem_u32(smem + BAR_OFF);
  const uint32_t bfull = bars, bempty = bars + NSLOT * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  // every first load in flight before the set-up barrier: routing ids, weights, global scales and the call
  // generation (producer warp), phase 0's B fragments = x[0] (consumer warps, lanes of token column 0)
  int id = -1, gen = 0;
  float twv = 0.f, g1v = 0.f, g2v = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const int kbase = warp * KPW + 16 * c;
  uint4 bq[JPW][2];
  if (warp == W_PROD) {
    id = lane < 8 ? __ldg(p.ids + lane) : -1;
    twv = lane < 8 ? __ldg(p.topw + lane) : 0.f;
    g1v = __ldg(p.gs1 + lane);
    g2v = __ldg(p.gs2 + lane);
    gen = lane == 0 ? ld_relaxed_gpu(p.ctrl) : 0;
  } else if (warp < NCW) {
#ifdef D1_SUB4
    // granule G of this warp: 16 (warp >> 2) + 4 G + (warp & 3); 64-K group j = 2 G + jj (uint4 = 8 features)
    const uint4* src = reinterpret_cast<const uint4*>(p.x) + 2 * c;
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      const int o = (16 * (warp >> 2) + 4 * (j >> 1) + (warp & 3)) * 16 + (j & 1) * 8;
      bq[j][0] = g == 0 ? __ldg(src + o) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = g == 0 ? __ldg(src + o + 1) : make_uint4(0u, 0u, 0u, 0u);
    }
#else
    const uint4* src = reinterpret_cast<const uint4*>(p.x + kbase);
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = g == 0 ? __ldg(src + j * 8) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = g == 0 ? __ldg(src + j * 8 + 1) : make_uint4(0u, 0u, 0u, 0u);
    }
#endif
  }
  if (tid == 0) {
    TR(0);
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bfull + s * 8, 1);
      mbar_init(bempty + s * 8, NCW);
#ifdef D1_SUB4
      for (int h = 0; h < 3; h++) mbar_init(bars + SUB_OFF + (s * 3 + h) * 8, 1);
#endif
    }
    for (int s = 0; s < NPART; s++) {
      mbar_init(bars + (2 * NSLOT + s) * 8, NCW);     // partial sums of a unit posted (every consumer warp)
      mbar_init(bars + (2 * NSLOT + NPART + s) * 8, 1);  // read by the reducer
    }
#ifdef D1_CSC
    for (int s = 0; s < NSLOT; s++) mbar_init(bars + (2 * NSLOT + 2 * NPART + s) * 8, 32);  // expanded (every expander lane)
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    M.routed = 0;
    M.progress = -1;
    M.bwait = 0;
    M.cdone = 0;
    M.pwok = 0;
    M.dq = -1;
  }
  if (tid < 2 * MAXE) M.bflag[tid] = 0;
  if (tid < NCW) { M.wt[tid] = -1; M.wc[tid] = -1; }
  __syncthreads();

  if (warp == W_PROD) {
    const int le = id - p.local_start;
    const bool loc = lane < 8 && (unsigned)le < 32u;
    const unsigned m = __ballot_sync(FULL, loc);
    const int E = min(__popc(m), MAXE);
    const int rk = __popc(m & ((1u << lane) - 1u));
    const float g1e = __shfl_sync(FULL, g1v, loc ? le : 0), g2e = __shfl_sync(FULL, g2v, loc ? le : 0);
    if (loc && rk < MAXE) {
      M.ek[rk] = le; M.slot[rk] = lane; M.tw[rk] = twv; M.g1[rk] = g1e; M.g2[rk] = g2e;
    }
    const int par = (int)(((unsigned)gen / (unsigned)G) & 1u);
    if (lane == 0) { M.E = E; M.par = par; }
    __syncwarp();
    if (lane == 0) {
      st_release_cta(&M.routed, 1);
      int* claim = p.ctrl + 8 + par;
      if (b == 0) p.ctrl[8 + (par ^ 1)] = 0;  // the next call's counter (the previous call used it)
#ifdef D1_CNTHINT
      if (b == 0)
        for (int k = 0; k < 8; k++) p.ctrl[16 + (par ^ 1) * 8 + k] = 0;  // the next call's per-expert counts
#endif
      const int U = 768 * E;
#ifndef D1_NCLAIM
#define D1_NCLAIM 1
#endif
#ifndef D1_ENDX
#define D1_ENDX 2  // the queue's last D1_ENDX x G units: claimed just in time, at most D1_ENDD stages in flight
#endif
#ifndef D1_ENDD
#define D1_ENDD 1
#endif
      // claims in flight (D1_NCLAIM, <= 3): their results come back while the producer waits for free slots
      int cq0 = 1 << 20, cq1 = 1 << 20, cq2 = 1 << 20, npend = 0;
#ifndef D1_STATIC
      if (U > 2 * G) {
#else
      if (false) {
#endif
        cq0 = atomicAdd(claim, 1); npend = 1;
        if (D1_NCLAIM > 1) { cq1 = atomicAdd(claim, 1); npend = 2; }
        if (D1_NCLAIM > 2) { cq2 = atomicAdd(claim, 1); npend = 3; }
      }
      bool endm = false;
#ifdef D1_P0Z
      bool p0z = false;
#endif
      const uint64_t pol = l2_evict_first();
      int n = 0;
      int* descs = M.desc;
#ifdef D1_STAG
      unsigned long long stag0 = 0;
#endif
#ifdef D1_LEAN
      int pk2 = -1;  // D1_LEAN: the expert of the previous W2 unit issued (every consumer warp sees the same order)
#endif
#pragma unroll 1
      for (int t = 0;; t++) {
        const int slot = n % NSLOT;
        if (n >= NSLOT) mbar_wait_s(bempty + slot * 8, (uint32_t)((n / NSLOT) - 1) & 1u);
        int q;
#ifdef D1_STATIC
        if (true) {  // (experiment: round-robin static units, no claims)
#else
        if (t < 2) {
#endif
          q = b + G * t;
        } else if (npend > 0) {
          q = 2 * G + cq0;  // the oldest claim
          cq0 = cq1; cq1 = cq2; npend--;
          if (q >= U - D1_ENDX * G) {
            endm = true;  // no new claims ahead: the pending ones, then just in time
#ifdef D1_P0Z
          } else if (q >= 512 * E - D1_P0Z * G && q < 512 * E) {
            // phase 0's last D1_P0Z x G units (the last expert's inter completes with the slowest of them): claims
            // just in time (at most D1_ENDD stages in flight) until phase 1, so they spread over the most-ready CTAs
            p0z = true;
#endif
          } else {
            const int c = atomicAdd(claim, 1);
            if (npend == 0) cq0 = c; else if (npend == 1) cq1 = c; else cq2 = c;
            npend++;
          }
        } else {
          // end zone: claim only now (a slot is free and at most D1_ENDD - 1 stages are in flight), so that every
          // CTA holds few units when the queue runs dry and the fast SMs take the rest
          if (n >= D1_ENDD) mbar_wait_s(bfull + ((n - D1_ENDD) % NSLOT) * 8, (uint32_t)((n - D1_ENDD) / NSLOT) & 1u);
#ifdef D1_ENDB
          // D1_ENDB: and at most D1_ENDB units outstanding (issued, not yet consumed by every consumer warp): a
          // consumer-bound CTA otherwise enters the end zone with a full ring and its last claims wait behind it
          if (n >= D1_ENDB) mbar_wait_s(bempty + ((n - D1_ENDB) % NSLOT) * 8, (uint32_t)((n - D1_ENDB) / NSLOT) & 1u);
#endif
          q = 2 * G + atomicAdd(claim, 1);
#ifdef D1_P0Z
          if (p0z && q >= 512 * E) {  // phase 1 reached: claims ahead again (unless in the queue's end zone)
            p0z = false;
            if (q < U - D1_ENDX * G) { cq0 = atomicAdd(claim, 1); npend = 1; }
            else endm = true;
          }
#endif
        }
        if (q >= U) {
          descs[slot] = -1;  // end of this CTA's units: a plain arrival completes the slot's phase
#ifdef D1_SUB4
          for (int h = 0; h < 3; h++) mbar_arrive(bars + SUB_OFF + (slot * 3 + h) * 8);
#endif
          mbar_arrive(bfull + slot * 8);
          break;
        }
        int kind, k, mt;
        unit_dec(q, E, kind, k, mt);
#ifdef D1_DEPTH0
        // D1_DEPTH0: phase 0 (W13 units, no B loads behind the stream until phase 1) streams deeper
        {
          const int dep = kind == 1 ? D1_DEPTH0 : DEPTH;
          if (!endm && n >= dep) mbar_wait_s(bfull + ((n - dep) % NSLOT) * 8, (uint32_t)((n - dep) / NSLOT) & 1u);
        }
#else
        if (!endm && n >= DEPTH) mbar_wait_s(bfull + ((n - DEPTH) % NSLOT) * 8, (uint32_t)((n - DEPTH) / NSLOT) & 1u);
#endif
        const int e = M.ek[k];
        const uint8_t* src = kind == 1 ? p.w1 + ((size_t)e * 512 + mt) * GSTRIDE : p.w2 + ((size_t)e * 256 + mt) * GSTRIDE;
#ifdef D1_LEAN
        // q (bits 0-26), the expert k (27-29) and a B-switch flag (30): the consumers skip unit_dec and the compare
        const bool sw = kind == 2 && k != pk2;
        if (kind == 2) pk2 = k;
        descs[slot] = q | (k << 27) | (sw ? (1 << 30) : 0);
#else
        descs[slot] = q;
#endif
#ifdef D1_STAG
        // D1_STAG (ns): the CTA's second unit waits until its first one has landed or D1_STAG ns have passed, so the
        // first units of every CTA are not interleaved with the second ones in the start-up burst
        if (n == 1) {
          const unsigned long long tl = stag0 + D1_STAG;
          uint32_t ok = 0;
          while (!ok && gtime() < tl)
            asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                         : "=r"(ok) : "r"(bfull), "r"(0u) : "memory");
        }
#endif
#ifdef D1_SUB4
        // four sub-transfers, granule G of every consumer warp in sub-transfer G (two 4.5 KB copies each)
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const uint32_t bs = h < 3 ? bars + SUB_OFF + (slot * 3 + h) * 8 : bfull + slot * 8;
          mbar_expect_tx(bs, 8 * GRAN);
          tma_load_ef(ring_s + slot * STAGE + 4 * h * GRAN, src + 4 * h * GRAN, 4 * GRAN, bs, pol);
          tma_load_ef(ring_s + slot * STAGE + (16 + 4 * h) * GRAN, src + (16 + 4 * h) * GRAN, 4 * GRAN, bs, pol);
        }
#else
        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
#endif
#ifdef D1_STAG
        if (n == 0) stag0 = gtime();
#endif
        if (n == 0) TR(1);
        n++;
      }
    }
#ifdef D1_CSC
  } else if (warp == W_EXP) {
    // D1_CSC expander: every unit this CTA receives, in the consumers' order, then the end marker
    const uint32_t bexp = bars + (2 * NSLOT + 2 * NPART) * 8;
    const volatile int* descs = M.desc;
#pragma unroll 1
    for (int n = 0;; n++) {
      const int slot = n % NSLOT;
      mbar_wait(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
      const int qd = descs[slot];
      if (qd >= 0) d1k_csc_expand(smem + RING_OFF + slot * STAGE + 32768, lane);
      mbar_arrive(bexp + slot * 8);  // (every lane: its own stores released)
      if (qd < 0) break;
    }
#endif
  } else if (warp >= W_RED) {
    // the reducer: per unit, the 8 consumer warps' partial sums -> the 16 rows -> epilogue (SwiGLU into inter, or
    // z = y * gs and the m-tile's partial sum of squares of z (1 + w))
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;
    const float* partb = reinterpret_cast<const float*>(smem + PART_OFF);
    const uint32_t bpfull = bars + 2 * NSLOT * 8, bpempty = bpfull + NPART * 8;
#ifdef D1_REDLEAN
    // D1_REDLEAN: (1 + w) readiness checked once; progress as a plain shared store (ascending: one reducer warp)
    bool pwr = false;
    const uint32_t prog_s = smem_u32(&M.progress);
#endif
#ifdef D1_WEND
    unsigned long long wlast0 = 0, wlast1 = 0;  // the reducer's last real unit: bpfull seen / epilogue done
    unsigned long long wcyc = 0, wcsum = 0, wcn = 0;  // cycles of the last unit / sum over units / units
#endif
#pragma unroll 1
    for (int n = warp - W_RED;; n += NRED) {
      const int pb = n % NPART;
#ifdef D1_REDSPIN
      mbar_wait(bpfull + pb * 8, (uint32_t)(n / NPART) & 1u);
#else
      mbar_wait_s(bpfull + pb * 8, (uint32_t)(n / NPART) & 1u);
#endif
      const int q = M.pq[pb];
#ifdef D1_WEND
      const unsigned long long wr0 = gtime(), wc0 = clock64();
#endif
      if (q < 0) {
        if (lane == 0 && warp == W_RED) TR(13);
#ifdef D1_WEND
        if (lane == 0 && warp == W_RED) {
          p.trace[blockIdx.x * 32 + 24] = wlast0; p.trace[blockIdx.x * 32 + 25] = wlast1;
          p.trace[blockIdx.x * 32 + 26] = wcyc; p.trace[blockIdx.x * 32 + 27] = wcsum / (wcn ? wcn : 1);
        }
#endif
        break;
      }
      float v = 0.f;
      if (lane < 16) {
#pragma unroll
        for (int w = 0; w < NCW; w++) v += partb[(pb * NCW + w) * 16 + lane];
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bpempty + pb * 8);  // (the partials are in registers)
      int kind, k, mt;
      unit_dec(q, E, kind, k, mt);
      const int sl = M.slot[k];
      if (kind == 1) {
        const float up = __shfl_sync(FULL, v, (lane & 7) + 8);
        if (lane < 8) {
          const float gsc = M.g1[k];
          const float ga = v * gsc, ua = up * gsc;
          p.inter[(size_t)(par * 8 + sl) * HD + 8 * mt + lane] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
        }
      } else {
        const __nv_bfloat16 zb = to_bf16(v * M.g2[k]);  // y * gs; (1 + w) is applied in the combine
#ifdef D1_COMB1
        if (lane < 16) p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + lane] = zb;  // (the combine squares z itself)
#else
        float u = 0.f;
#ifdef D1_REDLEAN
        if (!pwr) { while (!ld_acquire_cta(&M.pwok)) __nanosleep(32); pwr = true; }
#endif
        if (lane < 16) {
          p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + lane] = zb;
#ifndef D1_REDLEAN
          while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
#endif
          u = __bfloat162float(zb) * (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF)[16 * mt + lane]));
          u *= u;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) u += __shfl_xor_sync(FULL, u, o);
        if (lane == 0) p.ssp[(size_t)(par * 8 + sl) * 256 + mt] = u;
#ifdef D1_CNTHINT
        __syncwarp();  // (the z stores of lanes 0-15 before lane 0's count)
        if (lane == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + 16 + par * 8 + k) : "memory");
#endif
#endif
      }
      __syncwarp();
#ifdef D1_REDLEAN
      if (lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(prog_s), "r"(q) : "memory");
#else
      if (lane == 0) atomicMax(&M.progress, q);
#endif
#ifdef D1_WEND
      wlast0 = wr0; wlast1 = gtime(); wcyc = clock64() - wc0; wcsum += wcyc; wcn++;
#endif
    }
  } else if (warp == W_AUX) {
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;
    // restore the other copy's rows (written by the previous call) to the sentinel: 2 x 8 rows x 8 KB over the grid
    {
      uint4* ip = reinterpret_cast<uint4*>(p.inter + (size_t)((par ^ 1) * 8) * HD);
      uint4* zp = reinterpret_cast<uint4*>(p.zbuf + (size_t)((par ^ 1) * 8) * HD);
      const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
      for (int u = b * 32 + lane; u < 8 * HD / 8; u += G * 32) { ip[u] = sv; zp[u] = sv; }
      uint4* sp = reinterpret_cast<uint4*>(p.ssp + (size_t)((par ^ 1) * 8) * 256);
      for (int u = b * 32 + lane; u < 8 * 256 / 4; u += G * 32) sp[u] = sv;
    }
    // (1 + w): the W2 epilogues' partial sums of squares and the combine read it from shared memory
    {
      __nv_bfloat162* pw2 = reinterpret_cast<__nv_bfloat162*>(smem + PW_OFF);
#pragma unroll 1
      for (int i0 = 0; i0 < HD / 4; i0 += 32 * 8) {  // 8 loads per lane in flight per round trip
        float4 w4[8];
#pragma unroll
        for (int j = 0; j < 8; j++) w4[j] = __ldg(reinterpret_cast<const float4*>(p.postw) + i0 + 32 * j + lane);  // 1 + w
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int i = i0 + 32 * j + lane;
          pw2[2 * i] = __floats2bfloat162_rn(w4[j].x - 1.f, w4[j].y - 1.f);  // w again, exactly
          pw2[2 * i + 1] = __floats2bfloat162_rn(w4[j].z - 1.f, w4[j].w - 1.f);
        }
      }
      __syncwarp();
      if (lane == 0) st_release_cta(&M.pwok, 1);
    }
#ifndef D1_NOWARM
#ifdef D1_COMB1
    if (b == G - 1)  // warm the end's code (the combining CTA's)
      d1k_comb1(p.zbuf, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, true, M.cred);
#else
    if (b < HD / 32)  // warm the end's code (same instructions as consumer warp 0's real pass)
      d1k_combine(p.zbuf, p.ssp, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, true, b);
#endif
#endif
    // phase 1's B operand, per expert and K half: expert k's inter features [2048 h, 2048 h + 2048) come from its
    // W13 m-tiles [256 h, 256 h + 256), queue units [512 k + 256 h, 512 k + 256 h + 256): once this CTA's own units
    // have passed them, poll them (sentinel-checked) into shared memory; consumer warps 4 h .. 4 h + 3 read them
    unsigned char* bbuf = smem + BBUF_OFF;
#pragma unroll 1
    for (int kh = 0; kh < 2 * E; kh++) {
      const int k = kh >> 1, h = kh & 1;
      {
        WD_DECL
        const int thr = 512 * k + 256 * h + 255;
#ifdef D1_LATETRIG
        // experts before the last: wait for this CTA's completed position (plenty of slack, fewer premature polls);
        // the last expert: its started position (it is on the critical path)
        const int dqthr = k == E - 1 ? thr : (1 << 30);
#else
        const int dqthr = thr;
#endif
        while (ld_acquire_cta(&M.progress) < thr && ld_acquire_cta(&M.dq) <= dqthr && !ld_acquire_cta(&M.bwait) &&
               ld_acquire_cta(&M.cdone) < NCW) { __nanosleep(D1_AUXNS); WD_CHECK("aux-trigger"); }
      }
      if (ld_acquire_cta(&M.cdone) >= NCW) break;  // every consumer warp is done: no more B needed
      if (h == 0 && k >= NBB) {
        // buffer k % NBB still holds expert k - NBB: wait until no consumer warp can need it (its latest switch is
        // past it, or it has copied it into registers); a warp blocked on a later expert's B counts as past
        const int ko = k - NBB;
        WD_DECL
        for (;;) {
          bool ok = true;
          if (lane < NCW) ok = ld_acquire_cta(&M.wt[lane]) > ko || ld_acquire_cta(&M.wc[lane]) == ko;
          if (__all_sync(FULL, ok)) break;
          __nanosleep(64);
          WD_CHECK("aux-bring");
        }
      }
      if (lane == 0 && kh == 2 * E - 1) TR(10);
      const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(par * 8 + M.slot[k]) * HD + 2048 * h);
      uint4 v[8];
      WD_DECL
#pragma unroll 1
      for (int ns = 64;; ns = min(ns * 2, 512)) {
        WD_CHECK("aux-poll");
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __ldcg(src + lane + 32 * i);
        bool st = false;
#pragma unroll
        for (int i = 0; i < 8; i++) st |= has_sent4(v[i]);
        if (!__any_sync(FULL, st)) break;
        __nanosleep(ns);
      }
      uint4* dst = reinterpret_cast<uint4*>(bbuf + (size_t)(k % NBB) * HD * 2 + 4096 * h);
#pragma unroll
      for (int i = 0; i < 8; i++) dst[lane + 32 * i] = v[i];
      __syncwarp();
      if (lane == 0) { st_release_cta(&M.bflag[kh], 1); if (kh == 2 * E - 1) TR(5); }
    }
  } else {
    // consumer warps: phase 0's B fragments (x[0]) are in flight since entry; then the units
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;
    float* partb = reinterpret_cast<float*>(smem + PART_OFF);
    const uint32_t bpfull = bars + 2 * NSLOT * 8, bpempty = bpfull + NPART * 8;
    const unsigned char* ring = smem + RING_OFF;
    const volatile int* descs = M.desc;
    const int hw = warp / (NCW / 2);  // this warp's K half (its K slice lies in features [2048 hw, 2048 hw + 2048))
    int curk = -1, n = 0;
#ifdef D1_DQA
    const uint32_t dq_s = smem_u32(&M.dq);  // D1_DQA: the progress word's shared address, once (not a generic store per unit)
#endif
#ifdef D1_PROF
    long long pw_t = 0, pm_t = 0, pp_t = 0, pb_t = 0;
#ifdef D1_SWPROF
    long long sw_t = 0, sw_w = 0, sw_n = 0;  // phase-1 B switches: total cycles, bflag-wait cycles, count
#endif
#endif
#pragma unroll 1
    for (;; n++) {
      const int slot = n % NSLOT;
#ifdef D1_PROF
      long long pc0 = clock64();
#endif
#if defined(D1_CSC)
      mbar_wait(bars + (2 * NSLOT + 2 * NPART + slot) * 8, (uint32_t)(n / NSLOT) & 1u);  // the slot, expanded
#elif defined(D1_CSUSP)
      mbar_wait_s(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);  // suspended wait: no issue slots taken while waiting
#elif defined(D1_SUB4)
      mbar_wait(bars + SUB_OFF + (slot * 3) * 8, (uint32_t)(n / NSLOT) & 1u);  // sub-transfer 0 (the rest: stage_mma_sub)
#else
      mbar_wait(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
#endif
#ifdef D1_PROF
      long long pc1 = clock64();
      pw_t += pc1 - pc0;
#endif
#ifdef D1_LEAN
      const int qd = descs[slot];
      if (qd < 0) break;
      const int q = qd & 0x07ffffff;
#else
      const int q = descs[slot];
      if (q < 0) break;
#endif
#ifndef D1_DONETRIG
      // the aux warp's B trigger: this CTA started unit q (ascending per CTA: a plain store)
#ifdef D1_DQA
      if (warp == 0 && lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(dq_s), "r"(q) : "memory");
#else
      if (warp == 0 && lane == 0) *reinterpret_cast<volatile int*>(&M.dq) = q;
#endif
#endif
      if (n == 0 && warp == 0 && lane == 0) TR(2);
#if !defined(D1_PROF) && !defined(D1_WEND)
      if (n < 16 && warp == 0 && lane == 0) TR(16 + n);
#endif
#ifdef D1_EARLY
      uint32_t esw[GPW];
      uint4 eq4[GPW][2];
      stage_load(ring + slot * STAGE, warp, lane, esw, eq4);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot * 8);  // (the piece is in registers: the slot may refill now)
#endif
#ifdef D1_LEAN
      if (qd & (1 << 30)) {
        const int k = (qd >> 27) & 7;
#else
      int kind, k, mt;
      unit_dec(q, E, kind, k, mt);
      if (kind == 2 && k != curk) {
#endif
#ifdef D1_SWPROF
        const long long swc0 = clock64();
#endif
        if (curk < 0 && warp == 0 && lane == 0) TR(8);
        if (lane == 0) st_release_cta(&M.wt[warp], k);  // (no earlier expert's buffer is needed by this warp again)
        if (!ld_acquire_cta(&M.bflag[2 * k + hw])) {
          if (warp == 0 && lane == 0) TR(6);
          if (lane == 0) st_release_cta(&M.bwait, 1);
          WD_DECL
#ifdef D1_SWPROF
          const long long sww0 = clock64();
#endif
          while (!ld_acquire_cta(&M.bflag[2 * k + hw])) { __nanosleep(32); WD_CHECK("cons-B"); }
#ifdef D1_SWPROF
          sw_w += clock64() - sww0;
#endif
        }
#ifdef D1_SUB4
        const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + 2 * c;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          const int o = (16 * (warp >> 2) + 4 * (j >> 1) + (warp & 3)) * 16 + (j & 1) * 8;
          bq[j][0] = g == 0 ? bb[o] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? bb[o + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
#else
        const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + kbase / 8;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq[j][0] = g == 0 ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
#endif
        __syncwarp();
        if (lane == 0) st_release_cta(&M.wc[warp], k);  // this warp's copy is done: the buffer may be reused
        if (curk < 0 && warp == 0 && lane == 0) TR(9);
        curk = k;
#ifdef D1_SWPROF
        sw_t += clock64() - swc0;
        sw_n++;
#endif
      }
#ifdef D1_PROF
      long long pc2 = clock64();
      pb_t += pc2 - pc1;
#endif
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef D1_EARLY
      stage_mma_reg(esw, eq4, warp, bq, acc);
#else
#if defined(D1_SUB4) && !defined(D1_NOMMA)
      stage_mma_sub(ring + slot * STAGE, warp, lane, bq, acc, bars + SUB_OFF + (slot * 3) * 8, bfull + slot * 8,
                    (uint32_t)(n / NSLOT) & 1u);
#elif !defined(D1_NOMMA)
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else
      // TIMING ONLY (wrong results, never submit): the decode + MMA skipped (bound on consumer-speed levers)
      acc[0] = (float)ring[slot * STAGE + lane];
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot * 8);
#endif
#ifdef D1_PROF
      long long pc3 = clock64();
      pm_t += pc3 - pc2;
#endif
      // post this warp's partial sums of the unit's 16 rows (token column 0) for the reducer warp
      const int pb = n % NPART;
      if (n >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((n / NPART) - 1) & 1u);
      float* part = partb + (pb * NCW + warp) * 16;
      if (c == 0) { part[g] = acc[0]; part[8 + g] = acc[2]; }
      if (warp == 0 && lane == 0) M.pq[pb] = q;
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bpfull + pb * 8);
#ifdef D1_PROF
      pp_t += clock64() - pc3;
#endif
    }
#ifdef D1_PROF
    if (lane == 0 && warp < 4) {
#ifdef D1_SWPROF
      pw_t = sw_w; pp_t = sw_t | (sw_n << 40);  // (SWPROF: slots 0 / 2 carry the switch wait / total + count)
#endif
      p.trace[blockIdx.x * 32 + 16 + warp * 4 + 0] = (unsigned long long)pw_t;
      p.trace[blockIdx.x * 32 + 16 + warp * 4 + 1] = (unsigned long long)pm_t;
      p.trace[blockIdx.x * 32 + 16 + warp * 4 + 2] = (unsigned long long)pp_t;
      p.trace[blockIdx.x * 32 + 16 + warp * 4 + 3] = (unsigned long long)(pb_t | ((long long)n << 40));
    }
#endif
#ifdef D1_WEND
    if (lane == 0) TR(16 + warp);  // D1_WEND: this consumer warp's last post
#endif
#pragma unroll 1
    for (int r = 0; r < NRED; r++, n++) {  // end of the units: an end marker for every reducer warp
      const int pb = n % NPART;
      if (n >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((n / NPART) - 1) & 1u);
      if (warp == 0 && lane == 0) M.pq[pb] = -1;
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bpfull + pb * 8);
    }
    if (warp == 0 && lane == 0) TR(3);
    if (lane == 0) st_release_cta(&M.wt[warp], 1 << 20);
    if (lane == 0) { __threadfence_block(); atomicAdd(&M.cdone, 1); }  // every consumer warp: the aux warp stops at NCW
#ifdef D1_COMB1
    if (b == G - 1) {  // D1_COMB1: this CTA's consumer warps finalize every feature
      while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
      d1k_comb1(p.zbuf, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, false, M.cred);
      if (warp == 0 && lane == 0) TR(7);
    }
#else
    // combine, distributed: warp 0 of CTA c < 128 finalizes features [32 c, 32 c + 32) (d1k_combine)
    if (warp == 0 && b < HD / 32) {
      while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
      for (int cb = b; cb < HD / 32; cb += G)  // (grids below 128 CTAs: H200 emulation runs)
        d1k_combine(p.zbuf, p.ssp, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, false, cb,
#ifdef D1_EGPROF
                    cb == b ? reinterpret_cast<unsigned long long*>(p.trace) + (size_t)b * 32 + 28 : nullptr,
#else
                    nullptr,
#endif
#ifdef D1_CNTHINT
                    p.ctrl + 16 + par * 8);
#else
                    nullptr);
#endif
      if (lane == 0) TR(7);
    }
#endif
  }
  __syncthreads();
#ifdef D1_ONEGEN
  // D1_ONEGEN: one generation step per call (CTA 0 adds G) instead of one same-address atomic per CTA at exit (the
  // next call is stream-ordered after this one, and every CTA read the generation at its start)
  if (tid == 0 && b == 0) atomicAdd(p.ctrl, G);
#else
  if (tid == 0) atomicAdd(p.ctrl, 1);
#endif
}

}  // namespace d1k

void d1k_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor trace, int64_t grid, torch::Tensor ssp) {
  d1k::Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.zbuf = reinterpret_cast<__nv_bfloat16*>(zbuf.data_ptr());
  p.ssp = ssp.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ctrl = ctrl.data_ptr<int>();
  p.trace = reinterpret_cast<unsigned long long*>(trace.data_ptr());
  p.local_start = (int)local_start;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(d1k::d1k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, d1k::SMEM_BYTES);
    init = true;
  }
  d1k::d1k_kernel<<<(int)grid, d1k::NTHREADS, d1k::SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
}
"""

D1K_CPP = r"""
#include <torch/extension.h>
void d1k_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor trace, int64_t grid,
                 torch::Tensor ssp);
"""

D1K_HDR = "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n"


def build(flags=(), name="d1k"):
    import re
    from torch.utils.cpp_extension import load_inline
    fl = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + list(flags)
    nm = name + "".join(re.sub(r"\W", "_", f.replace("-D", "_")) for f in flags)
    return load_inline(nm, cpp_sources=D1K_CPP, cuda_sources=D1K_HDR + D1K_CUDA, functions=["d1k_forward"],
                       extra_cuda_cflags=fl, verbose=False)


def make_state(own_state, device):
    import torch
    return {
        "inter": torch.full((2 * 8, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "zbuf": torch.full((2 * 8, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "ctrl": torch.zeros((64,), dtype=torch.int32, device=device),
        "trace": torch.zeros((132 * 32,), dtype=torch.int64, device=device),
        "ssp": torch.full((2 * 8 * 256,), -1, dtype=torch.int32, device=device).view(torch.float32),
    }


def run(mod, data, own, d1, out=None):
    import torch
    x = data["hidden_states"]
    if out is None:
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device=x.device)
    mod.d1k_forward(x, data["topk_ids"], data["topk_weights"], data["config"]["local_start"], own["w1"], own["w2"],
                    own["gs1"], own["gs2"], own["postw"], d1["inter"], d1["zbuf"], out, d1["ctrl"], d1["trace"],
                    own["grid"], d1["ssp"])
    return out
