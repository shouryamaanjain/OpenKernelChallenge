#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#endif
#define WQ_IL 0
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
#endif
#define WQ_EARLY 1
namespace wq {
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
DEV void tma_2d_pf(const CUtensorMap* map, int c0, int c1) {
asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)map), "r"(c0), "r"(c1) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t ctamask) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(ctamask) : "memory");
}
DEV void mbar_arrive_cl(uint32_t bar, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(bar), "r"(rank));
asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {
uint64_t d = 0;
d |= (uint64_t)((saddr >> 4) & 0x3FFF);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(1024 >> 4) << 32;
d |= (uint64_t)1 << 62;
return d;
}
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
const uint8_t* w;
const uint32_t* esc;
long long* dbg;
int m, N, KB, ngrp;
uint32_t base4;
int so;
int xpf;
__nv_bfloat16* out;
};
template <int NT, int NWG, int CL, int WS, int XS, int KQ = 1, int WC = 0, int AL = 0>
struct Geo {
static constexpr int NCW = NWG * 4;
static constexpr int XT = NT * 128;
static constexpr int WB = NCW * 1536;
static constexpr int XR = XS * XT, WR = WS * WB * (WC ? KQ : 1);
static constexpr int RECS = KQ * NCW * 40 * 4;
static constexpr int WPART = 32 * (NT / 2) * 4;
static constexpr int NOWN = (NCW + CL - 1) / CL;
static constexpr bool PW = CL > NCW;
static constexpr int NPT = NCW * (NT / 8), NOWNP = (NPT + CL - 1) / CL;
static constexpr int RECVB = CL > 1 ? (PW ? (CL - 1) * NOWNP * 512 : (CL - 1) * NOWN * WPART) : 0;
static constexpr int KQEND = NCW * NT * 32 + (KQ - 1) * NCW * 32 * (NT / 2) * 4;
static constexpr int OFF_W = XR, OFF_REC = XR + WR;
static constexpr int OFF_RECV = AL ? (KQEND + 15) / 16 * 16 : OFF_REC + RECS;
static constexpr int OFF_BAR = OFF_REC + RECS + (AL ? 0 : RECVB);
static_assert(!AL || (CL > 1 && OFF_RECV + RECVB <= XR), "aliased receive buffer must fit in the x ring");
static constexpr int SMEM = 1024 + OFF_BAR + (2 * XS + 2 * WS + 2) * 8 + 16;
static_assert(NT % 8 == 0 && NT <= 256, "NT");
static_assert(SMEM <= 232448, "shared memory");
static_assert(NT * 32 <= (CL > 1 ? WPART : XT * XS / NCW), "bf16 staging tile");
static_assert(KQ == 1 || NCW * NT * 32 + (KQ - 1) * NCW * 32 * (NT / 2) * 4 <= XT * XS, "K phases");
};
template <int NT, int NCT> struct RAc {
static constexpr bool on = NT >= 192 || (NCT >= 16 && NT >= 96);
static constexpr int prod = on ? 128 : 64;
static constexpr int L = (65536 / (NCT * 32 + prod)) / 8 * 8;
static constexpr int cons0 = L + ((L - 24) * 128 / (NCT * 32)) / 8 * 8;
static constexpr int cons = cons0 > 256 ? 256 : cons0;
static_assert(!on || (cons * NCT * 32 + 24 * 128 <= L * (NCT * 32 + 128)), "register split exceeds the launch allocation");
};
template <int NT, int NWG, int CL, int WS, int XS, int ABL = 0, int DPX = 2, int KQ = 1>
__global__ void __launch_bounds__(KQ * NWG * 128 + RAc<NT, KQ * NWG * 4>::prod, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p,
const __grid_constant__ CUtensorMap omap) {
constexpr int AL = DPX >= 80 ? 1 : 0, MC = (DPX % 80) >= 40 ? 2 : 1, DPX0 = DPX % 40;
constexpr int DP = DPX0 % 10, UB = (DPX0 / 10) % 2 + 1, WC = DPX0 / 20;
static_assert(MC == 1 || (CL == 1 && XS % MC == 0 && UB == 1 && DP != 3), "multicast: CL 1, XS % MC == 0, plain loop");
using GG = Geo<NT, NWG, CL, WS, XS, KQ, WC, AL>;
constexpr int NCW = GG::NCW;
constexpr int NCT = NCW * KQ;
extern __shared__ __align__(1024) unsigned char smem_raw[];
unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
const uint32_t sb = s2u(smem);
const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
float* recvb = (float*)(smem + GG::OFF_RECV);
uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
uint64_t* xempty = xfull + XS;
uint64_t* wfull = xempty + XS;
uint64_t* wempty = wfull + WS;
uint64_t* rbar = wempty + WS;
uint64_t* recbar = rbar + 1;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
constexpr int abl = ABL;
const int c = blockIdx.x, kp = c % CL, rg = (c / CL) % p.ngrp, t0 = (c / CL / p.ngrp) * NT;
const int mr = c % MC;
const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
#define WQ_TS(k) if (p.dbg && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + (k)] = t_; }
WQ_TS(0)
const bool wprod = warp == NCT && lane == 0 && !(abl & 16), xprod = warp == NCT + 1 && lane == 0 && !(abl & 32);
const size_t wstride = p.so ? (size_t)p.ngrp * CL * GG::WB : (size_t)GG::WB;
const uint8_t* wsrc = p.so ? p.w + (size_t)(rg * CL + kp) * GG::WB : p.w + ((size_t)rg * p.KB + kb0) * GG::WB;
uint64_t pol = 0;
auto wload = [&](const int j) {
const int slot = j % WS;
mbar_expect_tx(s2u(&wfull[slot]), (abl & 8) ? 0 : GG::WB);
if (!(abl & 8)) bulk_g2s_ef(wring + slot * GG::WB, wsrc + (size_t)j * wstride, GG::WB, s2u(&wfull[slot]), pol);
};
auto xload = [&](const int j) {
const int slot = j % XS;
const uint32_t bar = s2u(&xfull[slot]);
if (abl & 2) { mbar_arrive(bar); return; }
mbar_expect_tx(bar, GG::XT);
tma_2d(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, bar);
};
constexpr int WE = WQ_EARLY ? WS : 0, XE = (WQ_EARLY && MC == 1) ? XS : 0;
if (wprod) {
for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
mbar_init(s2u(recbar), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
mbar_expect_tx(s2u(recbar), GG::RECS);
bulk_g2s(recs, p.esc + (size_t)(rg * CL + kp) * NCT * 40, GG::RECS, s2u(recbar));
if (!WC) for (int j = 0; j < WE && j < KBc; j++) wload(j);
}
if (xprod) {
for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), NWG * MC); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
LAYER_WAIT();
LAYER_TRIGGER();
for (int j = 0; j < XE && j < KBc; j++) xload(j);
if (p.xpf && MC == 1)
for (int j = rg; j < KBc; j += p.ngrp)
if (j >= XE) tma_2d_pf(&xmap, (kb0 + j) * 64, t0);
}
if (tid == 0 && CL > 1) {
mbar_init(s2u(rbar), 1);
if constexpr (GG::PW) mbar_expect_tx(s2u(rbar), (CL - 1) * (kp < GG::NPT ? (GG::NPT - 1 - kp) / CL + 1 : 0) * 512);
else mbar_expect_tx(s2u(rbar), (CL - 1) * ((NCW - kp + CL - 1) / CL) * GG::WPART);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (CL > 1 || MC > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (warp >= NCT) {
if constexpr (RAc<NT, NCT>::on) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
if (wprod && !WC) {
for (int j = WE; j < KBc; j++) {
if (j >= WS) mbar_wait(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
wload(j);
}
} else if (MC > 1 && warp == NCT + 1) {
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (xprod) {
for (int j = 0; j < XS && j < KBc; j++) mbar_expect_tx(s2u(&xfull[j]), GG::XT);
for (int j = mr; j < KBc; j += MC) {
const int slot = j % XS;
if (j >= XS) mbar_wait(s2u(&xempty[slot]), ((j / XS) - 1) & 1);
tma_2d_mc(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, s2u(&xfull[slot]), (uint16_t)((1u << MC) - 1));
}
}
} else if (xprod) {
for (int j = XE; j < KBc; j++) {
if (j >= XS) mbar_wait(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
xload(j);
}
}
return;
}
if constexpr (RAc<NT, NCT>::on) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RAc<NT, NCT>::cons) : "memory");
const int q = warp / NCW, sw = warp % NCW;
float acc[NT / 2];
#pragma unroll
for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
const uint32_t wrecs = recs + warp * 40 * 4;
uint32_t myrec = 0xFFFFFFFFu;
uint32_t A[DP][16];
uint4 wr[3];
auto fence_acc = [&]() {
#pragma unroll
for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
};
const uint32_t wcring = wring + (uint32_t)warp * WS * 1536 + lane * 16;
const uint8_t* wcsrc = wsrc + sw * 1536 + lane * 16;
auto wcp = [&](const int j, const int slot) {
if (j < KBc && !(abl & 8)) {
const uint8_t* g = wcsrc + (size_t)j * wstride;
const uint32_t d = wcring + slot * 1536;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(g) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(g + 512) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(g + 1024) : "memory");
}
asm volatile("cp.async.commit_group;" ::: "memory");
};
if constexpr (WC) {
if (q < KBc)
#pragma unroll 1
for (int i = 0; i < WS; i++) wcp(q + KQ * i, i);
}
auto ldw = [&](const int j) {
if constexpr (WC) {
asm volatile("cp.async.wait_group %0;" :: "n"(WS - 1) : "memory");
const uint32_t ua = wcring + (((j - q) / KQ) % WS) * 1536;
wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024);
return;
}
const int slot = j % WS;
if (!(abl & 16)) mbar_wait(s2u(&wfull[slot]), (j / WS) & 1);
const uint32_t ua = wring + slot * GG::WB + sw * 1536 + lane * 16;
if constexpr (abl & 128) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
else { wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
};
auto dec = [&](uint32_t (&Ab)[16], const int h) {
const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w};
const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
const uint32_t b4 = p.base4;
#pragma unroll
for (int s = 2 * h; s < 2 * h + 2; s++) {
if (abl & 4) {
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
auto fin = [&](const int j, uint32_t (&Ab)[16]) {
if constexpr (WC) {
const int i = (j - q) / KQ;
wcp(j + KQ * WS, i % WS);
} else {
__syncwarp();
if (lane == 0 && !(abl & 16)) mbar_arrive(s2u(&wempty[j % WS]));
}
if (!(abl & 256)) {
while ((myrec & 0xFFu) == (uint32_t)j) {
const int e = (myrec >> 13) & 31;
const uint32_t hb = (myrec >> 18) & 0xFFu;
const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
for (int q = 0; q < 16; q++)
if ((e >> 1) == q) Ab[q] = (Ab[q] & msk) | val;
const uint32_t nx = myrec >> 26;
myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
}
}
};
auto prep = [&](const int j, uint32_t (&Ab)[16]) { dec(Ab, 0); dec(Ab, 1); fin(j, Ab); };
auto xrel = [&](const int jr) {
const int s = jr % XS;
if constexpr (MC == 1) {
mbar_arrive(s2u(&xempty[s]));
} else {
if (jr + XS >= KBc) return;
if ((warp % NCW) < 4) mbar_expect_tx(s2u(&xfull[s]), GG::XT);
if (s % MC == mr) mbar_arrive(s2u(&xempty[s]));
else mbar_arrive_cl(s2u(&xempty[s]), (uint32_t)(s % MC));
}
};
auto mma = [&](const int j, uint32_t (&Ab)[16]) {
const int xs = j % XS;
if (!(abl & 32)) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
const uint64_t d0 = make_desc(xring + xs * GG::XT);
if constexpr ((abl & 64) && NWG > 1) asm volatile("bar.sync 2, %0;" :: "n"(NCW * 32) : "memory");
wg_fence();
if (!(abl & 1)) {
#pragma unroll
for (int s = 0; s < 4; s++) wgmma_rs<NT>(acc, Ab + 4 * s, d0 + 2 * s, 1);
} else {
asm volatile("" :: "r"(Ab[0]), "r"(Ab[5]), "r"(Ab[10]), "r"(Ab[15]));
}
wg_commit();
wg_wait<DP - 1>();
if (j >= (DP - 1) * KQ && (tid & 127) == 0 && !(abl & 32)) xrel(j - (DP - 1) * KQ);
};
if (q < KBc) {
ldw(q);
WQ_TS(1)
if (!(abl & 16)) {
mbar_wait(s2u(recbar), 0);
const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
}
prep(q, A[0]);
}
if constexpr (UB > 1) {
uint32_t B[DP][UB][16];
#pragma unroll
for (int v = 0; v < UB; v++) B[0][v][0] = 0;
if (q < KBc) {
#pragma unroll
for (int v = 1; v < UB; v++) { ldw(q + KQ * v); prep(q + KQ * v, B[0][v]); }
#pragma unroll
for (int i = 0; i < 16; i++) B[0][0][i] = A[0][i];
}
const int NG = KBc > q ? (KBc - q) / (UB * KQ) : 0;
#pragma unroll 1
for (int g0 = 0; g0 < NG; g0 += DP) {
#pragma unroll
for (int u = 0; u < DP; u++) {
const int g = g0 + u;
if (g < NG) {
const int jb = q + KQ * UB * g;
#pragma unroll
for (int v = 0; v < UB; v++)
if (!(abl & 32)) mbar_wait(s2u(&xfull[(jb + KQ * v) % XS]), ((jb + KQ * v) / XS) & 1);
wg_fence();
#pragma unroll
for (int v = 0; v < UB; v++) {
const uint64_t d0 = make_desc(xring + ((jb + KQ * v) % XS) * GG::XT);
#pragma unroll
for (int s4 = 0; s4 < 4; s4++) wgmma_rs<NT>(acc, B[u][v] + 4 * s4, d0 + 2 * s4, 1);
}
wg_commit();
wg_wait<DP - 1>();
if (g >= DP - 1 && (tid & 127) == 0 && !(abl & 32)) {
const int jr = q + KQ * UB * (g - (DP - 1));
#pragma unroll
for (int v = 0; v < UB; v++) mbar_arrive(s2u(&xempty[(jr + KQ * v) % XS]));
}
if (g + 1 < NG) {
#pragma unroll
for (int v = 0; v < UB; v++) { ldw(jb + KQ * UB + KQ * v); prep(jb + KQ * UB + KQ * v, B[(u + 1) % DP][v]); }
}
}
}
}
} else if constexpr (DP == 3) {
if (q + KQ < KBc) ldw(q + KQ);
#pragma unroll 1
for (int j0 = q; j0 < KBc; j0 += 3 * KQ) {
#pragma unroll
for (int u = 0; u < 3; u++) {
const int j = j0 + u * KQ;
if (j < KBc) {
const int xs = j % XS;
if (!(abl & 32)) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
const uint64_t d0 = make_desc(xring + xs * GG::XT);
const bool nx = j + KQ < KBc;
uint32_t (&An)[16] = A[(u + 1) % 3];
wg_fence();
wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
if (nx) dec(An, 0);
wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
if (nx) dec(An, 1);
wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
wg_commit();
if (nx) fin(j + KQ, An);
if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
wg_wait<1>();
if (j >= KQ && (tid & 127) == 0 && !(abl & 32)) mbar_arrive(s2u(&xempty[(j - KQ) % XS]));
}
}
}
} else {
#pragma unroll 1
for (int j0 = q; j0 < KBc; j0 += DP * KQ) {
#pragma unroll
for (int u = 0; u < DP; u++) {
const int j = j0 + u * KQ;
if (j < KBc) {
mma(j, A[u]);
if (j + KQ < KBc) { ldw(j + KQ); prep(j + KQ, A[(u + 1) % DP]); }
}
}
}
}
wg_wait<0>();
if constexpr (WC) asm volatile("cp.async.wait_group 0;" ::: "memory");
fence_acc();
const int g = lane >> 2, cc = lane & 3;
const int row0 = rg * NWG * 64 + sw * 16;
if constexpr (KQ > 1) {
float* pr = (float*)(smem + NCW * NT * 32) + sw * (32 * (NT / 2));
constexpr int PS = NCW * 32 * (NT / 2);
asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
if (q > 0) {
#pragma unroll
for (int i = 0; i < NT / 2; i++) pr[(q - 1) * PS + i * 32 + lane] = acc[i];
}
asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
if (q > 0) return;
#pragma unroll
for (int qq = 0; qq < KQ - 1; qq++)
#pragma unroll
for (int i = 0; i < NT / 2; i++) acc[i] += pr[qq * PS + i * 32 + lane];
}
auto store_tile = [&](uint32_t* tile) {
const bool odd = g & 1;
const int r2 = g >> 1;
#pragma unroll
for (int i = 0; i < NT / 8; i++) {
const int t = 8 * i + 2 * cc + (odd ? 1 : 0);
const float x0 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i] : acc[4 * i + 1], 4);
const float x2 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i + 2] : acc[4 * i + 3], 4);
const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, acc[4 * i + 1]) : __floats2bfloat162_rn(acc[4 * i], x0);
const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, acc[4 * i + 3]) : __floats2bfloat162_rn(acc[4 * i + 2], x2);
tile[t * 8 + r2] = *(const uint32_t*)&lo;
tile[t * 8 + 4 + r2] = *(const uint32_t*)&hi;
}
};
if constexpr (CL == 1) {
if constexpr (KQ == 1) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
uint32_t* tile = (uint32_t*)smem + sw * (NT * 8);
store_tile(tile);
WQ_TS(2)
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((uint64_t)&omap), "r"(row0), "r"(t0), "r"(s2u(tile)) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
WQ_TS(4)
} else {
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if constexpr (AL) {
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
WQ_TS(2)
if constexpr (GG::PW) {
#pragma unroll
for (int j4 = 0; j4 < NT / 8; j4++) {
const int pc = sw * (NT / 8) + j4, o = pc % CL;
if (o != kp) {
const int sidx = (kp - o - 1 + CL) % CL;
uint32_t dst, bar;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
: "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWNP + pc / CL) * 512 + lane * 16)), "r"(o));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(o));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]), "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
}
}
bool waited = false;
#pragma unroll
for (int j4 = 0; j4 < NT / 8; j4++) {
const int pc = sw * (NT / 8) + j4;
if (pc % CL == kp) {
if (!waited) { mbar_wait(s2u(rbar), 0); waited = true; }
float v0 = acc[4 * j4], v1 = acc[4 * j4 + 1], v2 = acc[4 * j4 + 2], v3 = acc[4 * j4 + 3];
#pragma unroll
for (int qq = 0; qq < CL - 1; qq++) {
const float4 u = *(const float4*)(recvb + ((qq * GG::NOWNP + pc / CL) * 512 + lane * 16) / 4);
v0 += u.x; v1 += u.y; v2 += u.z; v3 += u.w;
}
const int t = t0 + 8 * j4 + 2 * cc, rr = row0 + g;
if (t < p.m) { p.out[(size_t)t * p.N + rr] = __float2bfloat16_rn(v0); p.out[(size_t)t * p.N + rr + 8] = __float2bfloat16_rn(v2); }
if (t + 1 < p.m) { p.out[(size_t)(t + 1) * p.N + rr] = __float2bfloat16_rn(v1); p.out[(size_t)(t + 1) * p.N + rr + 8] = __float2bfloat16_rn(v3); }
}
}
WQ_TS(4)
return;
}
const int owner = sw % CL, own = sw / CL;
if (owner != kp) {
const int sidx = (kp - owner - 1 + CL) % CL;
uint32_t dst, bar;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
: "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWN + own) * GG::WPART)), "r"(owner));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(owner));
#pragma unroll
for (int j4 = 0; j4 < NT / 8; j4++)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst + (uint32_t)((j4 * 32 + lane) * 16)), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]),
"f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
WQ_TS(3)
} else {
mbar_wait(s2u(rbar), 0);
WQ_TS(3)
#pragma unroll
for (int qq = 0; qq < CL - 1; qq++) {
const float4* rp = (const float4*)(recvb + (qq * GG::NOWN + own) * (GG::WPART / 4));
#pragma unroll
for (int j4 = 0; j4 < NT / 8; j4++) {
const float4 u = rp[j4 * 32 + lane];
acc[4 * j4] += u.x; acc[4 * j4 + 1] += u.y; acc[4 * j4 + 2] += u.z; acc[4 * j4 + 3] += u.w;
}
}
__syncwarp();
uint32_t* tile = (uint32_t*)(recvb + own * (GG::WPART / 4));
store_tile(tile);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((uint64_t)&omap), "r"(row0), "r"(t0), "r"(s2u(tile)) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
WQ_TS(4)
}
}
}
}
#ifndef WQ_LIST
#define WQ_LIST(X) \
X(32, 1, 2, 16, 8, 1, 4) X(32, 1, 1, 16, 8, 1, 4) X(32, 1, 3, 20, 8, 1, 4) X(32, 1, 11, 2, 3, 2, 1) X(32, 1, 11, 2, 4, 2, 1) X(32, 1, 6, 2, 4, 2, 1) \
X(16, 1, 11, 2, 4, 2, 1) X(16, 1, 6, 2, 4, 2, 1) X(16, 1, 3, 2, 4, 2, 1) X(32, 1, 2, 2, 4, 2, 1) X(16, 1, 2, 2, 4, 2, 1)
#endif
static PFN_cuTensorMapEncodeTiled_v12000 wq_get_encode() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
}
return fn;
}
void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp) {
const int64_t abl = abl_dp & 0xFFFF, KQ = (abl_dp >> 20) & 15 ? (abl_dp >> 20) & 15 : 1;
const int64_t DP = ((abl_dp >> 16) & 15 ? (abl_dp >> 16) & 15 : 2) + 20 * ((abl_dp >> 25) & 1) + 40 * ((abl_dp >> 26) & 1) + 80 * ((abl_dp >> 27) & 1);
const int m = x.size(0), K = x.size(1), N = out.size(1);
wq::Params p;
p.w = (const uint8_t*)w.data_ptr();
p.esc = (const uint32_t*)esc.data_ptr();
p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
p.m = m; p.N = N; p.KB = (int)KB;
p.ngrp = N / (64 * (int)NWG);
p.base4 = (uint32_t)base * 0x01010101u;
p.so = (int)((abl_dp >> 24) & 1);
p.xpf = (int)((abl_dp >> 28) & 1);
p.out = (__nv_bfloat16*)out.data_ptr();
CUtensorMap xmap, omap;
{
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64, (cuuint32_t)NT};
cuuint32_t estr[2] = {1, 1};
CUresult r = wq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "wq: x tensor map failed ", (int)r);
}
{
cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)N * 2};
cuuint32_t box[2] = {16, (cuuint32_t)NT};
cuuint32_t estr[2] = {1, 1};
CUresult r = wq_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "wq: out tensor map failed ", (int)r);
}
if ((DP % 20) >= 10) {
const int ub = (int)((DP % 20) / 10) + 1;
for (int r = 0; r < CL; r++) TORCH_CHECK((((r + 1) * KB) / CL - (r * KB) / CL) % (ub * KQ) == 0, "wq: KBc % (UB KQ) != 0");
}
const int TT = (m + (int)NT - 1) / (int)NT;
const int G = p.ngrp * (int)CL * TT;
auto st = at::cuda::getCurrentCUDAStream();
#define WQLA(nt, nwg, cl, ws, xs, ab, dp, kq)                                                                       \
if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && abl == ab && DP == dp && KQ == kq) {              \
using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, dp >= 80>;                                            \
auto kf = wq::kern<nt, nwg, cl, ws, xs, ab, dp, kq>;                                                              \
static bool init = false;                                                                                         \
if (!init) {                                                                                                      \
cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                \
if (cl * ((dp % 80) >= 40 ? 2 : 1) > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
init = true;                                                                                                    \
}                                                                                                                 \
cudaLaunchConfig_t cfg = {};                                                                                      \
cfg.gridDim = dim3(G); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4>::prod); cfg.dynamicSmemBytes = GG::SMEM; cfg.stream = st;     \
cudaLaunchAttribute at[2];                                                                                        \
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1; \
at[1].id = cudaLaunchAttributeClusterDimension; at[1].val.clusterDim.x = cl * ((dp % 80) >= 40 ? 2 : 1);         \
at[1].val.clusterDim.y = 1; at[1].val.clusterDim.z = 1;                                                           \
cfg.attrs = at; cfg.numAttrs = cl * ((dp % 80) >= 40 ? 2 : 1) > 1 ? 2 : 1;                                        \
cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
TORCH_CHECK(e == cudaSuccess, "wq launch failed: ", cudaGetErrorString(e));                                       \
return;                                                                                                           \
}
#define WQL(nt, nwg, cl, ws, xs, dp, kq) WQLA(nt, nwg, cl, ws, xs, 0, dp, kq)
WQ_LIST(WQL)
TORCH_CHECK(false, "wq: no instantiation NT=", NT, " NWG=", NWG, " CL=", CL, " WS=", WS, " XS=", XS);
}
int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS) {
const int64_t DP = 2, KQ = 1;
#define WQM(nt, nwg, cl, ws, xs, dp, kq)                                                                            \
if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && dp == 2 && kq == 1) {                            \
using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, dp >= 80>;                                            \
auto kf = wq::kern<nt, nwg, cl, ws, xs, 0, dp, kq>;                                                               \
cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                  \
if (cl > 1) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                          \
cudaLaunchConfig_t cfg = {};                                                                                      \
cfg.gridDim = dim3(cl * 64); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4>::prod); cfg.dynamicSmemBytes = GG::SMEM;               \
cudaLaunchAttribute at[1];                                                                                        \
at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1;          \
at[0].val.clusterDim.z = 1;                                                                                       \
cfg.attrs = at; cfg.numAttrs = 1;                                                                                 \
int n = 0;                                                                                                        \
cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)kf, &cfg);                                              \
return e == cudaSuccess ? n : -(int)e;                                                                            \
}
WQ_LIST(WQM)
return 0;
}
#define WQX_LIST(X) X(4, 3, 2, 134610944)
namespace wqx {