// ogp (agent_m32, Oct 29): a copy of src/og.cu (agent_o's swap-AB SS-wgmma o GEMM) with the launch mode as a runtime
// switch. og always passes a cluster-dimension attribute, even at CL = 1; agent_router4 measured (H100, mb8.py) that
// such launches ingest data shared by many CTAs ~2x slower than plain launches (CTA placement), and every og CTA reads
// all of x (256 KB at m = 128). ogp_run(..., LA): LA = 0 plain launch when CL == 1, 1 = with the attribute (as og).
// Namespace / symbols renamed (og -> ogp) so both can live in one extension.
// og (from scratch/agent_o, Oct 27): swap-AB SS-wgmma GEMM for the o projection: CTA = 64 weight rows x NT tokens over
// the whole K (no split-K), producer warp + STG-stage ring (W tile + x tile, 128B swizzle; WP=1: W pre-swizzled k-block
// tiles from prepare(), one 8 KB bulk copy per stage), bf16 epilogue via stmatrix.trans + TMA store. Needs m <= NT.
#ifndef OGP_LIST
#define OGP_LIST OGPL(128, 1, 1, 8, 1, 0, 1, 1) OGPL(128, 1, 1, 8, 0, 0, 1, 1) OGPL(128, 1, 1, 9, 1, 0, 1, 1) OGPL(256, 1, 1, 5, 1, 0, 1, 1)
#endif
// og: swap-AB SS-wgmma GEMM for the o projection (N = 8192, K = 1024): out[m, N] = x W^T, BF16 in, FP32 accumulate.
// CTA = MW x 64 weight rows (wgmma A, M = 64) x NT tokens (wgmma B) over the whole K: no split-K, no cross-CTA reduction.
// Consumer warpgroups = MW row blocks x NWG token blocks (TN = NT / NWG tokens each) x KQ k-phases (phase q takes
// k-blocks s = q mod KQ; phases 1.. add their partials into phase 0 through shared memory at the end). One producer
// warp issues a ring of STG stages (W tile + x tile, 128B swizzle; STG == KB issues everything at t = 0). W through a
// 2D tensor map (WP = 0) or prepacked per CTA in k-block order, pre-swizzled, one 8 KB bulk copy per stage (WP = 1).
// x box = ceil8(m) rows when m < NT (no TMA zero-fill path). Epilogue: stmatrix.trans into a bf16 tile [NT][64] (128B
// swizzle), one TMA store per row block (rows >= m clipped). Scalar bf16 epilogue stores made ptxas serialize the ring
// loop's wgmma (C7514): keep the epilogue in packed bf16x2 / stmatrix form. CL = 2 multicasts x halves across a CTA
// pair (exact, but slower on H100); MW = 2 (128-row CTAs) also slower. Tested configs: MW = CL = 1.
// abl (compile-time ablations): 1 all CTAs load CTA 0's W (L2-hot), 2 no wgmma, 4 no store, 8 no epilogue,
// 32 wait for store completion, 64 shuffle epilogue instead of stmatrix. Timeline stamps with -DOG_TL.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace ogp {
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
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"((uint64_t)src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B (8 rows of 128 B)
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DEV void mbar_arrive_remote(uint32_t bar, uint32_t rank) {
  uint32_t rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
}
DEV uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifdef OG_TL
#define TLON 1
#else
#define TLON 0
#endif
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// generated by gen_wg.py
template <int N> DEV void wgmma_ss(float* d, uint64_t da, uint64_t db, int acc);
template <> DEV void wgmma_ss<16>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<48>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(acc));
}


template <int NT, int NWG, int KQ, int STG, int KB, int MW = 1>
struct Geo {
  static constexpr int TN = NT / NWG;                 // tokens per consumer warpgroup
  static constexpr int NCW = MW * NWG * KQ;           // consumer warpgroups
  static constexpr int THREADS = NCW * 128 + 32;      // + one producer warp
  static constexpr int WT = MW * 64 * 128;            // W tile: MW x 64 rows x 64 k
  static constexpr int XT = NT * 128;                 // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int OUT = MW * NT * 128;           // bf16 output tiles [MW][NT][64], 128B swizzle
  static constexpr int RED = (KQ - 1) * MW * NT * 64 * 4;  // fp32 partials of phases 1 .. KQ-1 (aliases the ring)
  static constexpr int A0 = RING > RED ? RING : RED;
  static constexpr bool SEP = 1024 + A0 + OUT + 2 * STG * 8 + 64 <= 232448;   // output tile after the ring
  static constexpr int OUT0 = SEP ? A0 : RED;         // else it aliases the ring after the partials
  static constexpr int BODY = SEP ? A0 + OUT : (RING > RED + OUT ? RING : RED + OUT);
  static constexpr int SMEM = 1024 + BODY + 2 * STG * 8 + 64;
  static_assert(TN % 16 == 0 && TN <= 256 && NT <= 256, "NT");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG <= KB && KB % KQ == 0, "STG");
};

template <int NT, int NWG, int KQ, int STG, int KB, int WP, int abl, int MW, int CL>
__global__ void __launch_bounds__(Geo<NT, NWG, KQ, STG, KB, MW>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
     const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes) {
  using GG = Geo<NT, NWG, KQ, STG, KB, MW>;
  constexpr int TN = GG::TN;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, r0 = cta * 64 * MW, lc = (abl & 1) ? 0 : cta, lr0 = lc * 64 * MW, ty = blockIdx.y, t0 = ty * NT;
  constexpr int PW = GG::NCW * 4;
  long long t_start = 0;
  if (TLON && dbg && tid == 0) t_start = gtime();
  if (warp == PW && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (!WP) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int s = 0; s < STG; s++) { mbar_init(s2u(&full[s]), 1); if (STG < KB) mbar_init(s2u(&empty[s]), MW * NWG * CL); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    // the first STG stages need no empty wait: issue them before the CTA barrier (with CL > 1 only the own W
    // tiles: the x halves are multicast into the partner, whose barriers must be initialised first)
    for (int s = 0; s < STG; s++) {
      const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE;
      mbar_expect_tx(bar, GG::WT + xbytes);
      if (WP) {
#pragma unroll
        for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
      } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
      if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
    }
  }
  if (CL > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp == PW && lane == 0) {
      const uint32_t rk = cta_rank();
      for (int s = 0; s < STG; s++) {
        const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE + GG::WT + rk * (xbytes / CL);
        tma_2d_mc(dst, &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
      }
    }
  } else {
    __syncthreads();
  }
  if (warp == PW) {
    if (STG < KB && lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int s = STG; s < KB; s++) {
        const int slot = s % STG;
        mbar_wait(s2u(&empty[slot]), ((s / STG) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
        mbar_expect_tx(bar, GG::WT + xbytes);
        if (WP) {
#pragma unroll
          for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
        } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
        if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
        else {
          const uint32_t rk = cta_rank();
          tma_2d_mc(dst + GG::WT + rk * (xbytes / CL), &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
        }
      }
    }
    return;
  }
  const int wg = warp >> 2, kq = wg / (NWG * MW), tq = (wg % (NWG * MW)) / MW, mw = wg % MW, ltid = tid & 127;
  float acc[TN / 2];
#pragma unroll
  for (int i = 0; i < TN / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int it = 0; it < KB / KQ; it++) {
    const int s = it * KQ + kq;
    const int slot = s % STG;
    mbar_wait(s2u(&full[slot]), (s / STG) & 1);
    if (TLON && dbg && ltid == 0 && wg < 3) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 2 + wg * 16 + s % 16] = gtime();
    const uint32_t wa = sb + slot * GG::STAGE + mw * 8192, xa = sb + slot * GG::STAGE + GG::WT + tq * TN * 128;
    wg_fence();
    if (!(abl & 2)) {
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma_ss<TN>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), 1);
    }
    wg_commit();
    if (STG < KB) {
      wg_wait<1>();
      if (it > 0 && ltid == 0 && s - KQ < KB - STG) {
        const uint32_t eb = s2u(&empty[(s - KQ) % STG]);
        if (CL == 1) mbar_arrive(eb);
        else {
#pragma unroll
          for (int r = 0; r < CL; r++) mbar_arrive_remote(eb, r);
        }
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (TLON && dbg && ltid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 50 + wg] = gtime();
  if (KQ > 1) {
    named_sync(1, GG::NCW * 128);           // every warpgroup is done reading the ring
    float* red = (float*)smem;
    if (kq > 0) {
      float* p = red + ((size_t)(((kq - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
      for (int i = 0; i < TN / 2; i++) p[i * 128] = acc[i];
    }
    named_sync(1, GG::NCW * 128);
    if (kq > 0) return;
#pragma unroll
    for (int q = 1; q < KQ; q++) {
      const float* p = red + ((size_t)(((q - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
      for (int i = 0; i < TN / 2; i++) acc[i] += p[i * 128];
    }
  } else if (!GG::SEP) {
    named_sync(1, GG::NCW * 128);           // the output tile aliases the ring
  }
  // acc[4 j + c]: W row 16 w + l / 4 + 8 (c >> 1) of the tile, token tq TN + 8 j + 2 (l % 4) + (c & 1). Lanes l and l ^ 4
  // hold adjacent rows: swap one value so each lane packs two adjacent rows of one token into a bf16x2 store (scalar
  // bf16 stores of the accumulators make ptxas serialize the main loop's wgmma). Tile [NT][64], 128B swizzle.
  if (abl & 8) return;
  unsigned char* ot = smem + GG::OUT0 + mw * NT * 128;
  const int w4 = warp & 3, g = lane >> 2, odd = g & 1;
  if (abl & 64) {
#pragma unroll
  for (int j = 0; j < TN / 8; j++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float a0 = acc[4 * j + 2 * h], a1 = acc[4 * j + 2 * h + 1];      // row r, tokens t, t + 1
      const float rcv = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
      const float lo = odd ? rcv : a0, hi = odd ? a1 : rcv;                 // rows (r & ~1, r | 1)
      const int t = tq * TN + 8 * j + 2 * (lane & 3) + odd, r = 16 * w4 + (g & ~1) + 8 * h;
      uint32_t pk;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(hi), "f"(lo));
      *(uint32_t*)(ot + t * 128 + ((((r >> 3) ^ (t & 7)) << 4) | ((r & 7) << 1))) = pk;
    }
  }
  } else {
    // stmatrix .trans: matrices (rows 0-7 | 8-15 of the warp's 16 W rows) x (token blocks j, j + 1); lane l gives the
    // address of stored row (token) l & 7 of matrix l >> 3: 8 W rows = one 16 B chunk of the swizzled tile row
    const int mi = lane >> 3, rh = mi & 1, tb = mi >> 1, i8 = lane & 7;
#pragma unroll
    for (int j = 0; j < TN / 8; j += 2) {
      uint32_t p0, p1, p2, p3;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j + 0]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
      const int t = tq * TN + 8 * (j + tb) + i8;
      const uint32_t addr = s2u(ot) + t * 128 + (((2 * w4 + rh) ^ (t & 7)) << 4);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  named_sync(2, MW * NWG * 128);
  if (TLON && dbg && tid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 60] = gtime();
  if (tid == 0 && !(abl & 4)) {
#pragma unroll
    for (int q = 0; q < MW; q++)
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(r0 + 64 * q), "r"(t0), "r"(sb + GG::OUT0 + q * NT * 128) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    if (abl & 32) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    else asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (TLON && dbg) { dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64] = t_start; dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 1] = gtime(); }
  }
}
}  // namespace ogp

static PFN_cuTensorMapEncodeTiled_v12000 ogp_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static CUtensorMap ogp_map(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool swz) {
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = ogp_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return map;
}

// w: BF16 [N, K] row-major (WP = 0) or packed [N / 64][KB][64 x 64 swizzled] (WP = 1); x: BF16 [m, K]; out: BF16 [m, N]
// m <= NT (one token tile); dbg: int64 [N / 64, 64] timestamps or an empty tensor
void ogp_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP,
            torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL, int64_t LA) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % (64 * MW) == 0 && K % 64 == 0 && (m <= NT || (MW > 1 && m % NT == 0)), "og: shape");
  // x box: ceil8(m) rows when m < NT (rows past the box stay stale and only feed output rows the store clips;
  // a box reaching past m makes TMA zero-fill, a slow path)
  const int xrows = m >= NT ? (int)NT : ((m + 7) / 8) * 8;
  TORCH_CHECK(CL == 1 || xrows == NT, "og: CL > 1 needs m == NT");
  CUtensorMap xmap = ogp_map(x.data_ptr(), m, K, 64, xrows / (int)CL, true);
  CUtensorMap wmap = WP ? xmap : ogp_map(w.data_ptr(), N, K, 64, 64 * (int)MW, true);
  CUtensorMap omap = ogp_map(out.data_ptr(), m, N, 64, (int)NT, true);
  long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define OGPL(nt, nwg, kq, stg, wp, ab, mw, cl)                                                                                  \
  if (NT == nt && NWG == nwg && KQ == kq && STG == stg && WP == wp && abl == ab && MW == mw && CL == cl && K == 1024) {                                  \
    using GG = ogp::Geo<nt, nwg, kq, stg, 16, mw>;                                                                       \
    auto kf = ogp::kern<nt, nwg, kq, stg, 16, wp, ab, mw, cl>;                                                                   \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    cudaLaunchConfig_t lc{};                                                                                        \
    lc.gridDim = dim3(N / (64 * mw), (m + nt - 1) / nt); lc.blockDim = dim3(GG::THREADS); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = (cl > 1 || LA) ? 1 : 0;                                                            \
    cudaLaunchKernelEx(&lc, kf, xmap, wmap, omap, (const __nv_bfloat16*)w.data_ptr(), dp, xrows * 128);             \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "og launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  OGP_LIST
  TORCH_CHECK(false, "ogp: no instantiation NT=", NT, " NWG=", NWG, " KQ=", KQ, " STG=", STG, " WP=", WP);
}
