// Tensor-core kernel for m = 33..256 on 12-bit compressed BF16 weights.
// Weights in "natural" k order inside a unit (lane (g, c) holds k = 16s + 2c + {0, 1, 8, 9}), so a warp's decoded
// registers are exactly its rows of a wgmma A fragment, and units of a warpgroup's 4 strips are interleaved per
// k-block ([row group][kb][NWG*4 strips][1536 B]) so a pipeline stage is one contiguous bulk copy.
// CTA = NWG consumer warpgroups (64 rows each) + 1 producer warp. Work item = (row group, token tile, K part).
// Stage = one k-block: x tile (NT tokens x 64 k, 128B swizzle, TMA 2D; tokens >= m are zero-filled) + the row
// group's units. Each consumer warp decodes its unit into A registers, patches escapes (true high byte from
// per-warp records), and the warpgroup issues 4 x wgmma.m64nNTk16 (A = registers, B = x tile).
// K split (S > 1): partials red.add into an FP32 workspace [row][token]; the CTA completing a tile converts it.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
// high bytes of 4 + 4 weights from one 32-bit code word: HG (row g), HG8 (row g + 8). Standard layout: code nibble =
// sign << 3 | exponent offset. D9_LAYOUT: offsets in bits 0-2 / 4-6 of each byte, row g's sign in bit 7, row g + 8's
// sign in bit 3 of the next byte (cyclic), so one 4-bit rotate lines both sign sets up at bit 7.
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace wg {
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
DEV void bulk_g2s_nh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV void red_v2(float* p, float a, float b) { asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(a), "f"(b) : "memory"); }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

DEV void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void wgmma_n128(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void wgmma_n256(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int N> DEV void wgmma_nt(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
template <> DEV void wgmma_nt<64>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n64(d, a0, a1, a2, a3, desc); }
template <> DEV void wgmma_nt<128>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n128(d, a0, a1, a2, a3, desc); }
template <> DEV void wgmma_nt<256>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n256(d, a0, a1, a2, a3, desc); }


struct Params {
  long long* dbg;
  const uint8_t* w;        // [RG][KB][NWG*4][1536]
  const uint32_t* esc;     // [items][NWG*4 warps][32] word0 records (seq = local k-block), sentinel 0xFFFFFFFF
  void* out;               // [m][N] bf16 (or fp32)
  float* ws;               // [N][TT*NT] fp32 workspace (S > 1), zero between calls
  int* cnt;                // [RG*TT] counters (S > 1)
  int m, N, KB, S, TT;
  uint32_t base4, base4b;
  // direct (fp32 out, S > 1): the K parts red.add straight into the output; the K part 0 CTA of each tile zeroes it at
  // the start and publishes the call epoch (per-CTA call counters tick[G], tile flags ready[RG * TT])
  int direct;
  unsigned* tick;
  unsigned* ready;
};

template <int NT, int NWG, int STAGES, int SQ>
struct Geo {
  static constexpr int XT = NT * 128;                        // x tile (bytes) of one k-block, multiple of 1024
  static constexpr int WB = NWG * 4 * 1536;                  // weights of one k-block
  static constexpr int STG = ((SQ * (XT + WB) + 1023) / 1024) * 1024;
  static constexpr int RECS = NWG * 4 * 32 * 4;
  static constexpr int SMEM = 1024 + STAGES * STG + RECS + 2 * STAGES * 8 + 64;
};

template <int NT, int NWG, int STAGES, int SQ, bool ROUTER, bool F32OUT, int ABL = 0>
__global__ void __launch_bounds__(NWG * 128 + 32, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p) {
  using GG = Geo<NT, NWG, STAGES, SQ>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);   // stays in the shared window
  const uint32_t sbase = s2u(smem);
  const uint32_t recs = sbase + STAGES * GG::STG;
  uint64_t* full = (uint64_t*)(smem + STAGES * GG::STG + GG::RECS);
  uint64_t* empty = full + STAGES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int NCW = NWG * 4;
  const int item = blockIdx.x;
  const int ks = item % p.S, tt = (item / p.S) % p.TT, rg = item / (p.S * p.TT);
  const int KBc = p.KB / p.S, kb0 = ks * KBc;
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) { mbar_init(s2u(&full[s]), 1); mbar_init(s2u(&empty[s]), NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  uint32_t* s_ep = (uint32_t*)(empty + STAGES);
  if (F32OUT && p.direct && warp < NCW) {
    // call epoch; the tile's K part 0 zeroes its output rows and publishes the epoch (the others wait at the end)
    if (tid == 0) *s_ep = atomicAdd(p.tick + blockIdx.x, 1u);
    named_sync(1, NWG * 128);
    if (ks == 0) {
      const int mt = min(NT, p.m - tt * NT), R = NWG * 64;
      for (int o = tid; o < mt * (R / 4); o += NWG * 128) {
        const int t = o / (R / 4), q = o - t * (R / 4);
        *(float4*)((float*)p.out + (size_t)(tt * NT + t) * p.N + rg * R + q * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __threadfence();
      named_sync(1, NWG * 128);
      if (tid == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p.ready + rg * p.TT + tt), "r"(*s_ep + 1u) : "memory");
    }
  }
  if (warp == NCW) {
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wsrc = p.w + ((size_t)rg * p.KB + kb0) * GG::WB;
      for (int it = 0; it < KBc / SQ; it++) {
        const int slot = it % STAGES;
        if (it >= STAGES) mbar_wait(s2u(&empty[slot]), ((it / STAGES) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]);
        const uint32_t sb = sbase + slot * GG::STG;
        if (p.dbg && blockIdx.x == 0 && it < 64) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[64 + it] = t_; }
        mbar_expect_tx(bar, ((ABL & 4) ? 0 : SQ * GG::XT) + ((ABL & 8) ? 0 : SQ * GG::WB) + (it == 0 ? GG::RECS : 0));
        if (it == 0) bulk_g2s_nh(recs, p.esc + (size_t)(rg * p.S + ks) * NCW * 32, GG::RECS, bar);
#pragma unroll
        for (int q = 0; q < SQ; q++)
          if (!(ABL & 4)) tma_2d(sb + q * GG::XT, &xmap, ((kb0 + it * SQ + q) / (ROUTER ? 2 : 1)) * 64, tt * NT, bar);
        if (!(ABL & 8)) bulk_g2s(sb + SQ * GG::XT, wsrc + (size_t)it * SQ * GG::WB, SQ * GG::WB, bar, pol);
      }
    }
  } else {
    float acc[NT / 2];
#pragma unroll
    for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
    uint32_t rec = 0xFFFFFFFFu, rnext = 0xFFFFFFFFu;
    int eidx = 0;
    // software pipeline: W registers of k-block j+1 are loaded while k-block j decodes and multiplies;
    // A fragments are double buffered (A0 / A1) so the decode never writes registers an in-flight wgmma reads.
    uint32_t A0[16], A1[16];
    uint4 wr[3];
    auto ldw = [&](const int j) {      // waits for the stage of k-block j (first k-block of a stage) and loads W(j)
      const int st = j / SQ, q = j % SQ;
      const int slot = st % STAGES;
      if (q == 0) {
        mbar_wait(s2u(&full[slot]), (st / STAGES) & 1);
        if (st == 0) { rec = lds32(recs + (warp * 32 + lane) * 4); rnext = __shfl_sync(0xffffffffu, rec, 0); }
      }
      const uint32_t ua = sbase + slot * GG::STG + SQ * GG::XT + q * GG::WB + warp * 1536 + lane * 16;
      wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024);
    };
    auto body = [&](const int j, uint32_t (&A)[16]) {
      const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w}, cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
      uint32_t b4 = p.base4;
      if (ROUTER) b4 = ((kb0 + j) & 1) ? p.base4b : p.base4;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        if (ABL & 1) { A[4 * s] = lg[s]; A[4 * s + 1] = lg8[s]; A[4 * s + 2] = cw[s]; A[4 * s + 3] = lg[s] ^ cw[s]; continue; }
        HG2(cw[s], b4, hg, hg8)
        A[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        A[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        A[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        A[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
      if (j + 1 < KBc) ldw(j + 1);      // prefetch next W while this k-block's math runs
      while ((rnext & 0xFFu) == (uint32_t)j) {
        if (lane == (int)((rnext >> 8) & 31)) {
          const int e = (rnext >> 13) & 31;
          const uint32_t hb = (rnext >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int q = 0; q < 16; q++)
            if ((e >> 1) == q) A[q] = (A[q] & msk) | val;
        }
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec, eidx & 31) : 0xFFFFFFFFu;
      }
      const int st = j / SQ, q = j % SQ;
      const uint64_t d0 = make_desc(sbase + (st % STAGES) * GG::STG + q * GG::XT);
      wg_fence();
      if (!(ABL & 2)) {
#pragma unroll
        for (int s = 0; s < 4; s++) wgmma_nt<NT>(acc, A[4 * s], A[4 * s + 1], A[4 * s + 2], A[4 * s + 3], d0 + 2 * s);
      } else {
#pragma unroll
        for (int s = 0; s < 16; s++) acc[s] += __uint_as_float(A[s] & 0x3f000000u);
      }
      wg_commit();
      wg_wait<1>();
      // k-block j-1 has retired: if it was the last of its stage, release that stage
      if (j >= 1 && ((j - 1) % SQ) == SQ - 1 && (tid & 127) == 0) mbar_arrive(s2u(&empty[((j - 1) / SQ) % STAGES]));
    };
    ldw(0);
#pragma unroll 1
    for (int j = 0; j < KBc; j += 2) {
      body(j, A0);
      if (j + 1 < KBc) body(j + 1, A1);
    }
    wg_wait<0>();
    if (p.dbg && blockIdx.x == 0 && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[128] = t_; }
    // epilogue: acc[4i + {0,1,2,3}] = D[row g (+8 for 2,3)][token 8i + 2c (+1 for odd)], rows of this warp's strip
    const int wgi = warp >> 2, wq = warp & 3;
    const int g = lane >> 2, c = lane & 3;
    const int row0 = rg * NWG * 64 + wgi * 64 + wq * 16;
    if (p.S == 1) {
      // stage the WG's 64 x NT tile (bf16) through the now idle stage memory, then write token rows of 64 columns
      __nv_bfloat16* tile = (__nv_bfloat16*)(smem + wgi * (NT * 64 * 2));
      named_sync(1, NWG * 128);   // all wgmma done in every warpgroup before reusing stage memory
      if (!F32OUT) {
#pragma unroll
        for (int i = 0; i < NT / 8; i++) {
          const int t = 8 * i + 2 * c;
          tile[(t) * 64 + wq * 16 + g] = __float2bfloat16(acc[4 * i + 0]);
          tile[(t + 1) * 64 + wq * 16 + g] = __float2bfloat16(acc[4 * i + 1]);
          tile[(t) * 64 + wq * 16 + g + 8] = __float2bfloat16(acc[4 * i + 2]);
          tile[(t + 1) * 64 + wq * 16 + g + 8] = __float2bfloat16(acc[4 * i + 3]);
        }
        named_sync(1, NWG * 128);
        const int mt = min(NT, p.m - tt * NT);
        for (int o = tid & 127; o < mt * 8; o += 128) {
          const int t = o >> 3, ch = o & 7;
          *(uint4*)((__nv_bfloat16*)p.out + (size_t)(tt * NT + t) * p.N + rg * NWG * 64 + wgi * 64 + ch * 8) = *(const uint4*)(tile + t * 64 + ch * 8);
        }
      } else {
#pragma unroll
        for (int i = 0; i < NT / 8; i++)
#pragma unroll
          for (int h = 0; h < 4; h++) {
            const int t = tt * NT + 8 * i + 2 * c + (h & 1), r = row0 + g + 8 * (h >> 1);
            if (t < p.m) ((float*)p.out)[(size_t)t * p.N + r] = acc[4 * i + h];
          }
      }
    } else {
      // split K: stage the WG's fp32 tile [NT][64] in idle stage memory, add it to ws[token][row] with coalesced
      // v4 reductions; the CTA that completes the tile converts it to the output and re-zeroes ws.
      float* tile = (float*)(smem + wgi * (NT * 64 * 4));
      named_sync(1, NWG * 128);
#pragma unroll
      for (int i = 0; i < NT / 8; i++) {
        const int t = 8 * i + 2 * c;
        tile[(t) * 64 + wq * 16 + g] = acc[4 * i + 0];
        tile[(t + 1) * 64 + wq * 16 + g] = acc[4 * i + 1];
        tile[(t) * 64 + wq * 16 + g + 8] = acc[4 * i + 2];
        tile[(t + 1) * 64 + wq * 16 + g + 8] = acc[4 * i + 3];
      }
      named_sync(1, NWG * 128);
      const int mt = min(NT, p.m - tt * NT);
      const int colbase = rg * NWG * 64 + wgi * 64;
      if (F32OUT && p.direct) {
        // add straight into the output once the tile's K part 0 has zeroed it (published long before this point)
        if (tid == 0 && ks != 0) {
          const unsigned want = *s_ep + 1u;
          unsigned v;
          long long spins = 0;
          do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.ready + rg * p.TT + tt) : "memory");
            if (++spins > (1ll << 24)) __trap();
          } while ((int)(v - want) < 0);
        }
        named_sync(1, NWG * 128);
        for (int o = tid & 127; o < mt * 16; o += 128) {
          const int t = o >> 4, q = o & 15;
          const float4 v = *(const float4*)(tile + t * 64 + q * 4);
          float* dst = (float*)p.out + (size_t)(tt * NT + t) * p.N + colbase + q * 4;
          asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
        return;
      }
      for (int o = tid & 127; o < mt * 16; o += 128) {
        const int t = o >> 4, q = o & 15;
        const float4 v = *(const float4*)(tile + t * 64 + q * 4);
        float* dst = p.ws + (size_t)(tt * NT + t) * p.N + colbase + q * 4;
        asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
      __threadfence();
      named_sync(1, NWG * 128);
      int* s_last = (int*)(smem + NWG * NT * 64 * 4);
      const int cidx = rg * p.TT + tt;
      if (tid == 0) *s_last = (atomicAdd(&p.cnt[cidx], 1) + 1 == p.S);
      named_sync(1, NWG * 128);
      if (*s_last) {
        __threadfence();
        const int R = NWG * 64;
        constexpr int PER = (NT * NWG * 16) / (NWG * 128);   // float4 per thread for a full tile
        float4 v[PER];
#pragma unroll
        for (int j = 0; j < PER; j++) {
          const int o = tid + j * NWG * 128, t = o / (R / 4), q = o - t * (R / 4);
          v[j] = t < mt ? __ldcg((const float4*)(p.ws + (size_t)(tt * NT + t) * p.N + rg * R) + q) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < PER; j++) {
          const int o = tid + j * NWG * 128, t = o / (R / 4), q = o - t * (R / 4);
          if (t < mt) {
            __stcg((float4*)(p.ws + (size_t)(tt * NT + t) * p.N + rg * R) + q, make_float4(0.f, 0.f, 0.f, 0.f));
            if (F32OUT) {
              *(float4*)((float*)p.out + (size_t)(tt * NT + t) * p.N + rg * R + q * 4) = v[j];
            } else {
              __nv_bfloat162 p0 = __floats2bfloat162_rn(v[j].x, v[j].y), p1 = __floats2bfloat162_rn(v[j].z, v[j].w);
              *(uint2*)((__nv_bfloat16*)p.out + (size_t)(tt * NT + t) * p.N + rg * R + q * 4) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
            }
          }
        }
        if (tid == 0) p.cnt[cidx] = 0;
      }
    }
  }
}
}  // namespace wg

static PFN_cuTensorMapEncodeTiled_v12000 wg_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt,
            int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa,
            int64_t direct) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  wg::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = out.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.S = (int)S;
  p.TT = (m + (int)NT - 1) / (int)NT;
  p.base4 = (uint32_t)base * 0x01010101u; p.base4b = (uint32_t)baseb * 0x01010101u;
  p.direct = (int)direct;
  p.tick = (unsigned*)cnt.data_ptr();               // direct: cnt holds tick[4096] then ready[4096] for this grid shape
  p.ready = p.tick + 4096;
  const int RG = N / (64 * (int)NWG);
  const int G = RG * p.TT * (int)S;
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)NT};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = wg_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
  const bool f32 = out.scalar_type() == torch::kFloat32;
#define WGLA(nt, nwg, stg, sq, ro, fo, ab)                                                                          \
  if (NT == nt && NWG == nwg && SQa == sq && (bool)router == ro && f32 == fo && abl == ab) {                                         \
    using GG = wg::Geo<nt, nwg, stg, sq>;                                                                      \
    auto kf = wg::kern<nt, nwg, stg, sq, ro, fo, ab>;                                                              \
    static bool init = false;                                                                              \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; } \
    kf<<<G, nwg * 128 + 32, GG::SMEM, st>>>(map, p);                                                       \
    return;                                                                                                \
  }
#define WGL(nt, nwg, stg, sq, ro, fo) WGLA(nt, nwg, stg, sq, ro, fo, 0)
#ifdef WG_ABL
  WGLA(128, 1, 4, 2, false, false, 15) WGLA(128, 2, 3, 2, false, false, 15) WGLA(128, 2, 3, 2, false, false, 2) WGLA(128, 2, 3, 2, false, false, 1)
#endif
  WGL(128, 1, 4, 2, false, false) WGL(128, 2, 3, 2, false, false) WGL(128, 2, 2, 4, false, false) WGL(128, 1, 2, 4, false, false)
  WGL(256, 1, 2, 2, false, false) WGL(256, 2, 2, 2, false, false)
  WGL(64, 1, 4, 2, false, false) WGL(64, 2, 4, 2, false, false)
  WGL(128, 1, 4, 2, true, true) WGL(256, 1, 2, 2, true, true) WGL(64, 1, 4, 2, true, true)
  TORCH_CHECK(false, "wg: no instantiation NT=", NT, " NWG=", NWG, " router=", router);
}
