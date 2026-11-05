// xq (agent_m32): GEMM on 12-bit compressed BF16 weights for small m (one token tile of NT = 16 / 32 tokens), wgmma RS
// (A = the register-decoded weights of 64-row warpgroup tiles, B = the x tile in shared memory, 128B swizzle).
// CTA = rows [rg 64 NWG, + 64 NWG) x k-blocks [kb0, kb0 + KBc) of K rank kp (a cluster of CL CTAs splits K).
// Consumer warpgroup (q, r): row half r of the tile, K phase q (local k-blocks j with j % KQ == q).
// Two modes:
//   XR = 1 (x resident): every x tile of the CTA's K range is requested at t = 0 (XS chunks of XC k-blocks, one 3D TMA
//          box + one barrier each, never reused); W streams through a ring of WS chunks of GW k-blocks (one bulk copy
//          each), a chunk freed once every consumer warp holds its units in registers.
//   XR = 0 (stages): a ring of WS stages, stage = W chunk (GW k-blocks) + the x chunk of the same k-blocks on one
//          barrier, freed when every consumer warpgroup's last wgmma reading it retired.
//   XR = 2 (decoupled stages): the same stage layout, but the W part is refilled by its own producer as soon as every
//          consumer warp holds its units in registers, the x part by a second producer once the wgmma retired (both
//          land on the stage's full barrier, count 2), so W bytes are never held while the tensor work drains.
// Big copies: the H200 streams best with a few large TMA copies in flight (probe47: 48 KB x 2 per SM).
// Escapes are corrected after the main loop (VE, exact): per consumer warp <= 31 records (row | kloc << 4 | hb << 14 |
// lb << 22, kloc = (j / KQ) 64 + k % 64), mma.sync m16n8k16 with A = (w, -v) bf16 pairs and B = x[t][k] duplicated,
// accumulated straight into the wgmma accumulators (same per-warp fragment layout: rows g / g + 8, tokens 8 i + 2 c ..).
// x values: from the resident tiles (XR 1) or staged in shared memory by a helper warp while the loop runs (XR 0).
// Nothing escape-related sits in the main loop or before it.
// Epilogue: K phases hand partials to phase 0 through shared memory; CL > 1: warp block b is owned by rank b % CL
// (non-owners push fp32 fragments by st.async into the owner's receive buffer); owners store bf16 tiles by TMA.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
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

namespace xq {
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
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t lds16(uint32_t a) { unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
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
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV bool mbar_try(uint32_t bar, uint32_t phase) {
  uint32_t ok;
  asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
  return ok != 0;
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// generated by src/gen_wgrs.py: wgmma.mma_async m64nNk16 f32.bf16.bf16, A from registers, B from a smem descriptor
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);
template <> DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<24>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<192>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<256>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}


struct Params {
  const uint8_t* w;              // W stream [NCH][G][GW * WB]: chunk ch of CTA c at (ch G + c) GW WB (stream order)
  const uint32_t* esc;           // VE records [G][NCT][32]: word 0 = staging base (XR 0), words 1..31 records, -1 = none
  const int* vek;                // XR 0: [G][STGMAX] global k of every staged record (-1 = none)
  const __nv_bfloat16* x;        // [m, K] (helper staging)
  long long* dbg;                // timeline stamps [G][16] or null
  __nv_bfloat16* out;            // [m, N]
  int m, N, K, KB, ngrp;
  uint32_t base4;                // base exponent x 0x01010101
  uint32_t xtb;                  // bytes of one loaded x k-block tile: ceil8(min(m, NT)) rows x 128
};

template <int NT, int NWG, int CL, int KQ, int GW, int WS, int XC, int XS, int XR>
struct Geo {
  static constexpr int NCW = NWG * 4, NCT = NCW * KQ;
  static constexpr int XT = NT * 128;                   // x k-block tile slot
  static constexpr int WB = NCW * 1536;                 // W bytes of one k-block
  static constexpr int WCH = GW * WB, XCH = XC * XT;    // W chunk, x chunk
  static constexpr bool XRES = XR == 1, DEC = XR == 2;
  static constexpr int STAGE = XRES ? 0 : XCH + WCH;    // XR 0 / 2: x chunk then W chunk
  static constexpr int OFF_W = XRES ? XS * XCH : 0;
  static constexpr int RING = XRES ? XS * XCH + WS * WCH : WS * STAGE;
  static constexpr int WPART = 32 * (NT / 2) * 4;       // one warp block's fp32 partial (fragment order)
  static constexpr int KQB = KQ * NCW * WPART;          // K-phase hand-over [KQ][NCW][NT / 8][32][4]: XR 1 in the W ring,
  static constexpr int OFF_KQB = XRES ? OFF_W : 0;      // XR 0 / 2 at the ring start
  static constexpr int NOWN = (NCW + CL - 1) / CL;
  static constexpr int RECVB = CL > 1 ? (CL - 1) * NOWN * WPART : 0;
  static constexpr int OFF_REC = RING;
  static constexpr int REC = NCT * 128;
  static constexpr int STGMAX = XRES ? 0 : 128;         // staged VE x rows per CTA (XR 0 / 2)
  static constexpr int OFF_STG = OFF_REC + REC;
  static constexpr int OFF_RECV = OFF_STG + STGMAX * NT * 2;
  static constexpr int OFF_BAR = (OFF_RECV + RECVB + 15) / 16 * 16;
  static constexpr int NBAR = 2 * WS + 3 + (XRES ? XS : DEC ? WS : 0);
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static constexpr int NTHR = NCT * 32 + (XRES ? 32 : DEC ? 96 : 64);   // + W producer [+ x producer] [+ VE helper]
  static_assert(NT == 16 || NT == 32, "NT");
  static_assert(XRES || XC == GW, "stages: x chunk = W chunk");
  static_assert(GW % KQ == 0 && XC % KQ == 0, "chunks hold whole K-phase rounds");
  static_assert(KQB <= (XRES ? WS * WCH : RING), "K-phase hand-over fits");
  static_assert(SMEM <= 232448, "shared memory");
};

// ABL (diagnostics, inexact): 1 no wgmma, 2 no x data, 4 no W data, 8 no VE, 16 fake decode
template <int NT, int NWG, int CL, int KQ, int GW, int WS, int XC, int XS, int XR, int ABL>
__global__ void __launch_bounds__(Geo<NT, NWG, CL, KQ, GW, WS, XC, XS, XR>::NTHR, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<NT, NWG, CL, KQ, GW, WS, XC, XS, XR>;
  constexpr int NCW = GG::NCW, NCT = GG::NCT;
  constexpr bool XRES = GG::XRES, DEC = GG::DEC;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t bars = sb + GG::OFF_BAR;
  // barriers: wfull[WS] wempty[WS] recbar stgbar rbar xfull[XS]
  auto WFULL = [&](int s) { return bars + 8u * s; };
  auto WEMPTY = [&](int s) { return bars + 8u * (WS + s); };
  const uint32_t recbar = bars + 8u * (2 * WS), stgbar = recbar + 8, rbar = recbar + 16;
  auto XFULL = [&](int s) { return bars + 8u * (2 * WS + 3 + s); };   // XR 1: x chunk full; XR 2: x part of stage s free
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = blockIdx.x, kp = c % CL, rg = c / CL;
  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
  const int NCH = (KBc + GW - 1) / GW;
  const int G = p.ngrp * CL;
  const bool tl = p.dbg != nullptr;
  const uint32_t xbytes = (ABL & 2) ? 0u : (uint32_t)XC * p.xtb;
  auto wbytes = [&](int ch) -> uint32_t { return (ABL & 4) ? 0u : (uint32_t)min(GW, KBc - ch * GW) * GG::WB; };
  auto xks = [&](int ch) { return min(kb0 + ch * XC, p.KB - XC); };   // global k-block at the start of x chunk ch's box
  uint64_t pol = 0;
  auto issue_w = [&](int ch) {   // W chunk ch (XR 0: + the x chunk of the same k-blocks) into slot ch % WS
    const int s = ch % WS;
    const uint32_t wb = wbytes(ch);
    mbar_expect_tx(WFULL(s), wb + (XR == 0 ? xbytes : 0u));
    if (XR == 0 && !(ABL & 2)) tma_3d(sb + s * GG::STAGE, &xmap, 0, 0, xks(ch), WFULL(s));
    if (wb) bulk_g2s_ef(sb + GG::OFF_W + s * (XRES ? GG::WCH : GG::STAGE) + (XRES ? 0 : GG::XCH),
                        p.w + ((size_t)ch * G + c) * GG::WCH, wb, WFULL(s), pol);
  };
  auto issue_xs = [&](int ch) {  // XR 2: the x part of stage ch % WS (second arrival on its full barrier)
    const int s = ch % WS;
    mbar_expect_tx(WFULL(s), xbytes);
    if (!(ABL & 2)) tma_3d(sb + s * GG::STAGE, &xmap, 0, 0, xks(ch), WFULL(s));
  };
  auto issue_x = [&](int ch) {   // XR 1: x chunk ch into its own region slot
    mbar_expect_tx(XFULL(ch), xbytes);
    if (!(ABL & 2)) tma_3d(sb + ch * GG::XCH, &xmap, 0, 0, xks(ch), XFULL(ch));
  };
  if (warp == NCT && lane == 0) {
    if (tl) { p.dbg[c * 16 + 0] = gtime(); uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[c * 16 + 5] = sm_; }
    for (int i = 0; i < WS; i++) { mbar_init(WFULL(i), DEC ? 2 : 1); mbar_init(WEMPTY(i), XR != 0 ? NCT : NWG * KQ); }
    mbar_init(recbar, 1); mbar_init(stgbar, 1);
    if (XRES) for (int i = 0; i < XS; i++) mbar_init(XFULL(i), 1);
    if (DEC) for (int i = 0; i < WS; i++) mbar_init(XFULL(i), NWG * KQ);
    if (CL > 1) {
      mbar_init(rbar, 1);
      mbar_expect_tx(rbar, (CL - 1) * ((NCW - kp + CL - 1) / CL) * GG::WPART);   // pushes into my warp blocks
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    const int NXC = (KBc + XC - 1) / XC;
    if (XRES) {
      // x chunk 0 and W chunk 0 first (the consumers need both to start), then the rest of the x and the W ring
      if (NXC > 0) issue_x(0);
      for (int ch = 0; ch < WS && ch < NCH; ch++) {
        issue_w(ch);
        if (ch + 1 < NXC) issue_x(ch + 1);
      }
      for (int ch = WS + 1; ch < NXC; ch++) issue_x(ch);
    } else {
      for (int ch = 0; ch < WS && ch < NCH; ch++) { if (DEC) issue_xs(ch); issue_w(ch); }
    }
    if (!(ABL & 8)) {
      mbar_expect_tx(recbar, GG::REC);
      bulk_g2s(sb + GG::OFF_REC, (const uint8_t*)(p.esc + (size_t)c * NCT * 32), GG::REC, recbar);
    }
  }
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCT) {
    if (warp == NCT && lane == 0) {
      for (int ch = WS; ch < NCH; ch++) {
        mbar_wait(WEMPTY(ch % WS), ((ch / WS) - 1) & 1);
        issue_w(ch);
      }
    } else if (DEC && warp == NCT + 1 && lane == 0) {   // x producer (XR 2)
      for (int ch = WS; ch < NCH; ch++) {
        mbar_wait(XFULL(ch % WS), ((ch / WS) - 1) & 1);
        issue_xs(ch);
      }
    } else if (!XRES && warp == NCT + (DEC ? 2 : 1) && !(ABL & 8)) {
      // helper: stage the VE x values (x[t][k] of every record of this CTA) from global memory while the loop runs
      unsigned short* stg = (unsigned short*)(smem + GG::OFF_STG);
#pragma unroll 1
      for (int r0 = 0; r0 < GG::STGMAX; r0 += 32) {
        const int kg = p.vek[(size_t)c * GG::STGMAX + r0 + lane];
        if (__ballot_sync(0xffffffffu, kg >= 0) == 0u) break;
        unsigned short v[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          v[t] = 0;
          if (kg >= 0 && t < p.m) v[t] = __bfloat16_as_ushort(p.x[(size_t)t * p.K + kg]);
        }
        if (kg >= 0) {
#pragma unroll
          for (int t = 0; t < NT; t++) stg[(r0 + lane) * NT + t] = v[t];
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(stgbar);
      if (tl && lane == 0) p.dbg[c * 16 + 9] = gtime();
    }
    return;
  }

  // ---------------------------------------------------------------- consumers
  const int q = warp / NCW, wr = warp % NCW;   // K phase, row warp (16-row strip of the tile)
  const int g = lane >> 2, cc = lane & 3;
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
  uint32_t A0[16], A1[16];
  uint4 wv[3];
  int xdone = -1;
  auto wunit = [&](int j) -> uint32_t {
    const int s = (j / GW) % WS;
    return sb + GG::OFF_W + s * (XRES ? GG::WCH : GG::STAGE) + (XRES ? 0 : GG::XCH) + (j % GW) * GG::WB + wr * 1536 + lane * 16;
  };
  auto xtile = [&](int j) -> uint32_t {
    const int ch = j / XC;
    const uint32_t base = XRES ? sb + ch * GG::XCH : sb + (ch % WS) * GG::STAGE;
    return base + (uint32_t)(kb0 + j - xks(ch)) * p.xtb;
  };
  auto ldw = [&](int j) {
    const int ch = j / GW;
    mbar_wait(WFULL(ch % WS), (ch / WS) & 1);
    const uint32_t a = wunit(j);
    wv[0] = lds128(a); wv[1] = lds128(a + 512); wv[2] = lds128(a + 1024);
  };
  auto dec = [&](uint32_t (&Ab)[16]) {
    const uint32_t lg[4] = {wv[0].x, wv[0].y, wv[0].z, wv[0].w}, lg8[4] = {wv[1].x, wv[1].y, wv[1].z, wv[1].w};
    const uint32_t cw[4] = {wv[2].x, wv[2].y, wv[2].z, wv[2].w};
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      if (ABL & 16) {
        Ab[4 * s] = lg[s] ^ 0x00400040u; Ab[4 * s + 1] = lg8[s] ^ 0x00400040u; Ab[4 * s + 2] = cw[s] ^ 0x00400040u; Ab[4 * s + 3] = lg[s] ^ cw[s];
      } else {
        HG2(cw[s], b4, hg, hg8)
        Ab[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        Ab[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        Ab[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        Ab[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
    }
  };
  // XR 1 / 2: this warp's units of the chunk holding k-block j are all in registers -> one arrive frees the W slot
  auto wrel = [&](int j) {
    if constexpr (XR != 0) {
      const int ch = j / GW;
      if (j + KQ >= min((ch + 1) * GW, KBc)) { __syncwarp(); if (lane == 0) mbar_arrive(WEMPTY(ch % WS)); }
    }
  };
  // XR 0 / 2: the wgmma of k-block j retired; free its stage (XR 2: its x part) if j was this warpgroup's last k-block in it
  auto srel = [&](int j) {
    if constexpr (!XRES) {
      const int ch = j / GW;
      if (j + KQ >= min((ch + 1) * GW, KBc) && (tid & 127) == 0) mbar_arrive(DEC ? XFULL(ch % WS) : WEMPTY(ch % WS));
    }
  };
  auto mma = [&](int j, uint32_t (&Ab)[16]) {
    if constexpr (XRES) {
      const int ch = j / XC;
      if (ch != xdone) { mbar_wait(XFULL(ch), 0); xdone = ch; }
    }
    const uint64_t d0 = make_desc(xtile(j));
    wg_fence();
    if constexpr (!(ABL & 1)) {
#pragma unroll
      for (int s = 0; s < 4; s++) wgmma_rs<NT>(acc, Ab + 4 * s, d0 + 2 * s, 1);
    } else {
      asm volatile("" :: "r"(Ab[0]), "r"(Ab[5]), "r"(Ab[10]), "r"(Ab[15]));
    }
    wg_commit();
    wg_wait<1>();
    if (j >= KQ) srel(j - KQ);
  };
  // VE escape corrections (exact), accumulated into acc in the middle of the main loop (all x tiles resident by then,
  // XR 0: once the helper staged the x values) after a wgmma drain, so nothing escape-related sits on the tail
  auto do_ve = [&]() {
    if constexpr (!(ABL & 8)) {
      mbar_wait(recbar, 0);
      const uint32_t vr = lds32(sb + GG::OFF_REC + warp * 128 + lane * 4);
      const uint32_t stgb = __shfl_sync(0xffffffffu, vr, 0);
      const uint32_t valid = __ballot_sync(0xffffffffu, lane >= 1 && vr != 0xFFFFFFFFu);
      const int ne = __popc(valid);                   // records in lanes 1 .. ne
      if (ne == 0) return;
      wg_wait<0>();
#pragma unroll
      for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
      const uint32_t b7v = p.base4 & 0x7Fu;
      for (int j0 = 0; j0 < ne; j0 += 8) {
        const int ia = j0 + cc, ib = j0 + cc + 4;
        const uint32_t ra = __shfl_sync(0xffffffffu, vr, (1 + ia) & 31), rb = __shfl_sync(0xffffffffu, vr, (1 + ib) & 31);
        const bool va = ia < ne, vb = ib < ne;
        auto pairof = [&](uint32_t r) {               // (w, -v) as bf16x2: low half virtual column 2j, high half 2j + 1
          const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
          const uint32_t w_ = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
          return w_ | (nv << 16);
        };
        const uint32_t pa = pairof(ra), pb = pairof(rb);
        uint32_t A[4];
        A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
        A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
        A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
        A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
        auto xval = [&](uint32_t r, int ii, int t) -> uint32_t {
          if constexpr (XRES) {
            const uint32_t kl = (r >> 4) & 1023u;
            const int j = q + KQ * (int)(kl >> 6), kk = (int)(kl & 63u);
            const int ch = j / XC;
            if (ch != xdone) mbar_wait(XFULL(ch), 0);
            return lds16(xtile(j) + t * 128 + ((((kk >> 3) ^ (t & 7)) << 4) | ((kk & 7) << 1)));
          } else {
            return lds16(sb + GG::OFF_STG + ((stgb + ii) * NT + t) * 2);
          }
        };
#pragma unroll
        for (int i = 0; i < NT / 8; i++) {
          const int t = 8 * i + g;
          const uint32_t xa = va ? xval(ra, ia, t) : 0u, xb = vb ? xval(rb, ib, t) : 0u;
          mma16816(acc + 4 * i, A, xa | (xa << 16), xb | (xb << 16));
        }
      }
    }
  };
  bool vedone = (ABL & 8) != 0;
  const int jve = q + ((KBc / 2) / (2 * KQ)) * 2 * KQ;   // an iteration start near the middle of this phase's k-blocks
  if (q < KBc) {
    ldw(q);
    if (tl && tid == 0) p.dbg[c * 16 + 1] = gtime();
    dec(A0); wrel(q);
  }
#pragma unroll 1
  for (int j0 = q; j0 < KBc; j0 += 2 * KQ) {
    if (!vedone && j0 >= jve && (XRES || mbar_try(stgbar, 0))) { do_ve(); vedone = true; }
    mma(j0, A0);
    if (j0 + KQ < KBc) {
      ldw(j0 + KQ); dec(A1); wrel(j0 + KQ);
      mma(j0 + KQ, A1);
      if (j0 + 2 * KQ < KBc) { ldw(j0 + 2 * KQ); dec(A0); wrel(j0 + 2 * KQ); }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (q < KBc) srel(q + ((KBc - 1 - q) / KQ) * KQ);   // this phase's last k-block retired
  if (tl && tid == 0) p.dbg[c * 16 + 2] = gtime();
  if (tl && warp == NCT - 1 && lane == 0) p.dbg[c * 16 + 10] = gtime();
  if (!vedone) {
    if constexpr (!XRES) mbar_wait(stgbar, 0);
    do_ve();
  }
  if (tl && tid == 0) p.dbg[c * 16 + 3] = gtime();

  // ---------------------------------------------------------------- reduction and store, distributed over the phases
  // token tile i (8 tokens) of warp block wr is reduced by phase i % KQ: the other phases hand it over through shared
  // memory (float4 per lane), then (CL > 1) the non-owner ranks push it to rank wr % CL (st.async), and the owning warp
  // stores its 16 rows x 8 tokens as bf16 row pairs straight to global memory.
  constexpr int NTT = NT / 8;
  if constexpr (KQ > 1) {
    float* kqb = (float*)(smem + GG::OFF_KQB);       // [KQ][NCW][NTT][32 lanes][4]
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");   // every warp is done with the rings
#pragma unroll
    for (int i = 0; i < NTT; i++)
      if (i % KQ != q)
        *(float4*)(kqb + ((((q * NCW + wr) * NTT + i) * 32 + lane) * 4)) = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
#pragma unroll
    for (int i = 0; i < NTT; i++)
      if (i % KQ == q) {
#pragma unroll
        for (int qq = 0; qq < KQ; qq++)
          if (qq != q) {
            const float4 u = *(const float4*)(kqb + ((((qq * NCW + wr) * NTT + i) * 32 + lane) * 4));
            acc[4 * i] += u.x; acc[4 * i + 1] += u.y; acc[4 * i + 2] += u.z; acc[4 * i + 3] += u.w;
          }
      }
    if (q >= NTT) return;                            // (KQ > NTT: phases without a token tile)
  }
  if (tl && tid == 0) p.dbg[c * 16 + 4] = gtime();
  const int row0 = rg * NWG * 64 + wr * 16;
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");      // every rank's receive barrier is set up
    const int owner = wr % CL, own = wr / CL;
    float* recvb = (float*)(smem + GG::OFF_RECV);
    if (owner != kp) {
      const int sidx = (kp - owner - 1 + CL) % CL;                    // sender slot on the owner: 0 .. CL - 2
      uint32_t dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                   : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWN + own) * GG::WPART)), "r"(owner));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar), "r"(owner));
#pragma unroll
      for (int i = 0; i < NTT; i++)
        if (i % KQ == q)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst + (uint32_t)((i * 32 + lane) * 16)), "f"(acc[4 * i]), "f"(acc[4 * i + 1]),
                          "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]), "r"(bar) : "memory");
      if (tl && lane == 0 && wr == 1 && q == 0) p.dbg[c * 16 + 6] = gtime();
      return;
    }
    mbar_wait(rbar, 0);
    if (tl && tid == 0) p.dbg[c * 16 + 6] = gtime();
#pragma unroll
    for (int qq = 0; qq < CL - 1; qq++) {
      const float4* rp = (const float4*)(recvb + (qq * GG::NOWN + own) * (GG::WPART / 4));
#pragma unroll
      for (int i = 0; i < NTT; i++)
        if (i % KQ == q) {
          const float4 u = rp[i * 32 + lane];
          acc[4 * i] += u.x; acc[4 * i + 1] += u.y; acc[4 * i + 2] += u.z; acc[4 * i + 3] += u.w;
        }
    }
  }
  // store: lanes g and g ^ 1 swap one value so each lane writes a row pair of one token as a 32-bit word
  {
    const bool odd = g & 1;
    const int rr = row0 + (g & ~1);
#pragma unroll
    for (int i = 0; i < NTT; i++)
      if (i % KQ == q) {
        const int t = 8 * i + 2 * cc + (odd ? 1 : 0);
        const float x0 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i] : acc[4 * i + 1], 4);
        const float x2 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i + 2] : acc[4 * i + 3], 4);
        const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, acc[4 * i + 1]) : __floats2bfloat162_rn(acc[4 * i], x0);
        const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, acc[4 * i + 3]) : __floats2bfloat162_rn(acc[4 * i + 2], x2);
        if (t < p.m) {
          *(__nv_bfloat162*)(p.out + (size_t)t * p.N + rr) = lo;
          *(__nv_bfloat162*)(p.out + (size_t)t * p.N + rr + 8) = hi;
        }
      }
  }
  if (tl && tid == 0) p.dbg[c * 16 + 7] = gtime();
}
}  // namespace xq

#ifndef XQ_LIST
#define XQ_LIST(X) X(32, 2, 2, 2, 2, 3, 4, 8, 1, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 xq_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: stream [NCH][G][GW WB] uint8; x [m, K] bf16 (m <= NT); out [m, N] bf16; esc [G][NCT][32] int32; vek [G][128] int32
// cfg = (NT, NWG, CL, KQ, GW, WS, XC, XS, XR, ABL[, LA])
void xq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor vek, int64_t base,
            torch::Tensor cfg_t, torch::Tensor dbg) {
  auto cf = cfg_t.data_ptr<int64_t>();
  const int64_t NT = cf[0], NWG = cf[1], CL = cf[2], KQ = cf[3], GW = cf[4], WS = cf[5], XC = cf[6], XS = cf[7], XR = cf[8], ABL = cf[9];
  const int64_t LA = cfg_t.numel() > 10 ? cf[10] : 0;   // 1: launch with a cluster attribute even at CL == 1 (placement probe)
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m <= NT && K % 64 == 0 && N % (64 * NWG) == 0, "xq: shape");
  xq::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.vek = (const int*)vek.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.m = m; p.N = N; p.K = K; p.KB = K / 64;
  p.ngrp = N / (64 * (int)NWG);
  p.base4 = (uint32_t)base * 0x01010101u;
  const int rb = (m + 7) & ~7;
  p.xtb = (uint32_t)rb * 128u;
  TORCH_CHECK(p.KB >= XC && p.KB >= GW, "xq: K below one chunk");
  TORCH_CHECK(XR != 1 || XS * XC >= (p.KB + CL - 1) / CL, "xq: resident x needs XS XC >= the K range");
  TORCH_CHECK(XR == 1 || WS >= 2, "xq: stages need WS >= 2");
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)};
    cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)rb, (cuuint32_t)XC};
    cuuint32_t estr[3] = {1, 1, 1};
    CUresult r = xq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "xq: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {16, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = xq_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "xq: out tensor map failed ", (int)r);
  }
  const int G = p.ngrp * (int)CL;
  auto st = at::cuda::getCurrentCUDAStream();
#define XQX(nt, nwg, cl, kq, gw, ws, xc, xs, xr, abl)                                                                \
  if (NT == nt && NWG == nwg && CL == cl && KQ == kq && GW == gw && WS == ws && XC == xc && XS == xs && XR == xr && ABL == abl) { \
    using GG = xq::Geo<nt, nwg, cl, kq, gw, ws, xc, xs, xr>;                                                          \
    auto kf = xq::kern<nt, nwg, cl, kq, gw, ws, xc, xs, xr, abl>;                                                     \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    cudaLaunchConfig_t lc = {};                                                                                       \
    lc.gridDim = dim3(G); lc.blockDim = dim3(GG::NTHR); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st;               \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl;                                     \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
    lc.attrs = at; lc.numAttrs = (cl > 1 || LA) ? 1 : 0;                                                              \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, p, omap);                                                       \
    TORCH_CHECK(e == cudaSuccess, "xq launch failed: ", cudaGetErrorString(e));                                       \
    return;                                                                                                           \
  }
  XQ_LIST(XQX)
  TORCH_CHECK(false, "xq: no instantiation for this config");
}
