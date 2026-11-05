
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
#include <cstdint>
static int g_a7_carve = -1;
void a7_set_carve(int64_t c) { g_a7_carve = (int)c; }
namespace {
#define OKC_NP 128
#define OKC_WS 1
#define OKC_WS8 1
#define OKC_NP8 128
#define OKC_WSMINB 2
#define OKC_SETMAXNREG 1
#define OKC_PREGS 0
#define OKC_TMAPG 1
#define OKC_XHALFPV 0
#define OKC_XNOWAIT 0
#define OKC_MRGDBG 0
#define OKC_MERGE2 1
#define OKC_MERGE3 1
#define OKC_IDXFIRST 1
#define OKC_MAGICDIV 1
#define OKC_SC1 1
#define OKC_QP16 1
#define OKC_ONENEW 1
#define OKC_SC8 1
#define OKC_PINDIV 1
#define OKC_ONEPRED 1
#define OKC_LATETID 1
#define OKC_PGCONT 0
#define OKC_TMAPG8 0
#define OKC_ST8F 4
#define OKC_COOP 1
#define OKC_PVW 0
#define OKC_WGDEC 1
#define OKC_SEGDBG 0
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#define OKC_PV8 1
#define OKC_PROF 0
#define OKC_PROFPV8 0
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#define OKC_PV8FLAT 1
#define OKC_QSS 1
#define OKC_PV8SYNC 0
#define OKC_Q8RAW 1
#define OKC_FLATCOOP1C 0
#define OKC_RAWTHR 0
#define OKC_PCHK 1
#define OKC_TURN 0
#define OKC_CLSM 0
#define OKC_PDLKV 0
#ifndef OKC_PDLKV2
#define OKC_PDLKV2 1
#endif
#define OKC_RARE 1
#define OKC_PCHKTEST 0
#define OKC_UNEV 0
#define OKC_W0L1 0
#define OKC_SEGK8 600
#define OKC_SEGK1 400
#define OKC_W0SPREAD 0
#define OKC_W0EARLY 1
#define OKC_W0FORCEBAD 0
#define OKC_W0BID 1
#define OKC_DBGON 0
#define OKC_BALPART 0
#define OKC_CONT 0
#define OKC_DYN 0
#define OKC_FINWARM 0
#define OKC_PVW1 1
#define OKC_NOXCH1 0
#define OKC_PVSPLIT 1
#define OKC_QKZ 0
#define OKC_INV2 1
#define OKC_OZF 1
#define OKC_XP_ARRALL 1
#define OKC_XP_NOMASK 0
#define OKC_IRANGE 0
#define OKC_PATCHNI 1
#define OKC_PARITY 1
#define OKC_SENSE2 0
#define OKC_UNRN 1
#define OKC_ADDRN 1
#define OKC_OFF32 1
#define OKC_UNR8 2
#define OKC_RED4 1
#define OKC_SWAPHALF 0
#define OKC_LATESYNC 1
#define OKC_LATESYNCN 1
#define OKC_QKFIRST 1
#define OKC_FPART 1
#define OKC_EARLYBAR 1
#define OKC_PTPF 1
#define OKC_FPRO 0
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
#define OKC_COOPGUARD 1
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)
#define OKC_ST1F 3
#ifndef OKC_STN
#define OKC_STN 3
#endif
#define OKC_UWARP 1
#define OKC_INEW 0
#define OKC_ADDR 1
#define OKC_STSM 0
#define OKC_STSMPR 1
#define OKC_TCHUNK 1
#define OKC_EXPPOLY 0
#define OKC_EXH8 0
#define OKC_NOSYNC0 1
#define OKC_LAZYMAX 1
#define OKC_SENSE 0
#define OKC_WSPLIT 500
#define OKC_F2 0
#define OKC_S2 0
#define OKC_PTR 0
#define OKC_PTRD 2
#define OKC_XP_NOTR 0
#define OKC_XP_NOFENCE 0
#define OKC_XP_NOEXP 0
#define OKC_CLDBG 0
#define OKC_SPINDBG 0
template <int L, bool F>
struct Cfg {
static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);
static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;
static constexpr int NTX = NT + NP;
static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);
static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
"producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;
struct Params {
const __nv_bfloat16* qkv;
const int* seq_lens;
const int64_t* cache_loc;
uint8_t* k_cache;
uint8_t* v_cache;
const int* page_table;
const float* k_scale;
const float* v_scale;
const float* inv_freq;
__nv_bfloat16* out;
float* ws_acc;
float* ws_l;
int* ws_cnt;
int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
long long* dbg;
int cs, ncl;
float* scratch;
int* bar;
int ld_qkv, row_bytes;
float scale_log2;
int tma;
int coop;
int lp;
int lrb;
int off32;
int w0;
int resident;
unsigned ns_magic;
int unev;
int pdlf;
CUtensorMap tk, tv;
CUtensorMap tpt;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
#define OKC_TMA 0
__device__ __forceinline__ void mbar_fence_init() {
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
else __syncthreads();
}
__device__ __forceinline__ float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
uint32_t d;
asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
uint32_t d;
asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
return pack_h2(ex2(lo), ex2(hi));
}
__device__ __forceinline__ float pr8(float x) {
return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
uint32_t* b1) {
const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
const int k0 = kb + 2 * tig;
const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
uint32_t x;
x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
__device__ __forceinline__ void gpu_fence() {
__threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ long long gtime() {
long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
return t;
}
#define DBG(k)                                                                                      \
if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \
p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
: "memory");
}
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
__device__ __forceinline__ void fence_proxy_async() {
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint64_t desc, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"%32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"%32, %33, p, 1, 1;\n}\n"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
"=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
"=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
"=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
: "l"(da), "l"(db), "r"(0));
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
"{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
"+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
const float rd = __fdividef(1.f, __int2float_rn(d));
int q = __float2int_rz(__int2float_rn(x) * rd);
const int r = x - q * d;
q += (r >= d) - (r < 0);
return q;
}
__device__ __forceinline__ float sigm(float x) {
return __fdividef(1.f, 1.f + __expf(-x));
}
__device__ __forceinline__ void pdl_wait() {
asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
for (int e0 = 0; e0 < N; e0 += NTH) {
const int e = e0 + tid;
if ((N % NTH) == 0 || e < N) f(e);
}
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
__half2_raw a, b;
a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ void red_v2(float* a, float x, float y) {
asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
}
__device__ __forceinline__ float quad_max(float v) {
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
return v;
}
__device__ __forceinline__ float quad_sum(float v) {
v += __shfl_xor_sync(0xffffffffu, v, 1);
v += __shfl_xor_sync(0xffffffffu, v, 2);
return v;
}
__device__ __forceinline__ float oct_sum(float v) {
v += __shfl_xor_sync(0xffffffffu, v, 1);
v += __shfl_xor_sync(0xffffffffu, v, 2);
v += __shfl_xor_sync(0xffffffffu, v, 4);
return v;
}
__device__ __forceinline__ int cl_rank(const Params& p) {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return (int)r;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_done(const Params& p) {
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
uint32_t a = smem_u32(local + off_floats), r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
uint32_t a = smem_u32(local + off_floats), r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
float v;
asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
return v;
}
template <int L, bool F>
struct Smem {
uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
uint64_t mbar[8];
uint64_t pbar[4];
int pgc;
int dbgn;
int vidx;
alignas(128) int pidx[4][80];
uint64_t full[8];
uint64_t empty[8];
uint64_t vtf[2];
uint64_t vte[2];
uint64_t qdone;
int claim[2];
int nxt[4][2];
int idx[2 * Cfg<L, F>::STAGES * TILE];
alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
__device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
__nv_bfloat16 kvst[L * 4 * 64];
__nv_bfloat16 gst[L * 4 * 64];
uint8_t kn[L * ROWB];
uint8_t vn[L * ROWB];
float cs[L * 32];
float sn[L * 32];
float ifreq[32];
float scl[4];
long long cloc[L];
int flag;
int sense;
int cum[F ? MAXB + 1 : 1];
int seg[F ? MAXSEG : 1][3];
int nseg;
int fcs, fce;
int pseg[F ? MAXSEG : 1][3];
int pnseg, pchunk;
int dq[F ? 16 : 1][4];
uint64_t dqf[F ? 16 : 1];
uint64_t dqe[F ? 16 : 1];
};
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
const int row0, const int bp, float* RB, float* RL) {
constexpr int NT = Cfg<L, false>::NT;
const int tid = threadIdx.x;
bool fin = true;
const int clu = fdiv_i(blockIdx.x, CS);
const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
for (int e = tid; e < RPC * 16; e += NT) {
const int row = row0 + (e >> 4);
float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
red_v4(acc, a.x, a.y, a.z, a.w);
}
for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
__threadfence();
__syncthreads();
if (tid == 0) {
const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
S.flag = (old == p.ncl - 1);
}
__syncthreads();
fin = S.flag;
if (fin) {
__threadfence();
for (int e = tid; e < RPC * 16; e += NT) {
const int row = row0 + (e >> 4);
constexpr int NCM = 4;
float4 v[NCM];
#pragma unroll
for (int c = 0; c < NCM; ++c)
if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < NCM; ++c) {
if (c < p.nc) {
a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
*reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
}
for (int e = tid; e < RPC; e += NT) {
float a = 0.f;
for (int c = 0; c < p.nc; ++c) {
float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
a += __ldcg(lw);
*lw = 0.f;
}
RL[e] = a;
}
if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
__syncthreads();
}
return fin;
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
const int n_keys, const int chunk) {
constexpr int NT = Cfg<L, false>::NT;
constexpr int STAGES = Cfg<L, false>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
const int tid = threadIdx.x;
const int CS = p.cs, rank = cl_rank(p);
const int RPC = fdiv_i(L * 16, CS);
const int pairs = p.Hkv >> 1;
const int bp = b * pairs + pair;
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
float* RB = PL + 1024;
float* RL = RB + RPC * 64;
constexpr int REGION = L * 16 * 64 + 1024;
if (OKC_CLDBG) DBG(7);
cl_sync(p, 1);
DBG(4);
long long dbgc0 = 0;
if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
const int row0 = rank * RPC;
if constexpr (L == 1) {
const int TOT0 = RPC * 17 * CS;
const int lcs = 31 - __clz(CS);
#pragma unroll 1
for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
int TOT = TOT0;
if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));
if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {
float4 v[2];
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int k = k0 + u * NT + tid;
const int item = k >> lcs, q = k & (CS - 1);
const int rl = item / 17, slot = item - rl * 17;
v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
if (k < TOT) {
if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
}
}
#pragma unroll
for (int u = 0; u < 2; ++u) {
for (int off = 1; off < CS; off <<= 1) {
v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
}
const int k = k0 + u * NT + tid;
const int item = k >> lcs, q = k & (CS - 1);
const int rl = item / 17, slot = item - rl * 17;
if (k < TOT && q == 0) {
if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
else RL[rl] = v[u].x;
}
}
}
}
} else
{
constexpr int CSMAX = 16;
for (int e = tid; e < RPC * 16; e += NT) {
const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
const bool lrow = (e & 15) == 0;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float la = 0.f;
#pragma unroll 1
for (int q0 = 0; q0 < CS; q0 += 4) {
float4 v[4];
float lv[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
}
#pragma unroll
for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
}
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
if (lrow) RL[e >> 4] = la;
}
if (false)
for (int e = tid; e < RPC * 16; e += NT) {
const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
const bool lrow = (e & 15) == 0;
float4 v[CSMAX];
float lv[CSMAX];
#pragma unroll
for (int q = 0; q < CSMAX; ++q) {
if (q < CS) {
v[q] = cl_ld4(p, PB, q, off, REGION);
lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
}
}
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float la = 0.f;
#pragma unroll
for (int q = 0; q < CSMAX; ++q)
if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
*reinterpret_cast<float4*>(&RB[e * 4]) = a;
if (lrow) RL[e >> 4] = la;
}
}
if (OKC_CLDBG) {
long long c1;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
}
if (OKC_CLDBG) DBG(8);
DBG(14);
cl_sync(p, 2);
cl_done(p);
DBG(6);
bool fin = true;
if (OKC_CLDBG) DBG(9);
if (p.ncl > 1) {
fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
}
if (fin) {
if (OKC_CLDBG) DBG(10);
long long dbgc2 = 0;
if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
const float vscale = S.scl[1];
for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
const int e = eb + (tid & 31);
const bool act = e < RPC * 16;
const int rl = act ? (e >> 4) : 0, c4 = e & 15;
const int row = row0 + rl;
const int j = row >> 4, hh = row & 15;
const float lsum = act ? RL[rl] : 0.f;
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint2 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float2 gt = __bfloat1622float2(g2[k]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
ow[k] = *reinterpret_cast<uint32_t*>(&r2);
}
if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
}
if (OKC_CLDBG) {
long long c3;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
}
DBG(5);
}
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
constexpr int NT = Cfg<L, false>::NT;
constexpr int STAGES = Cfg<L, false>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
for (int e = threadIdx.x; e < RPC * 8; e += NT) {
const int rl = e >> 3, ch = e & 7;
const int row = row0 + rl, j = row >> 4, hh = row & 15;
cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
}
}
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
const bool act, float (&y)[8], float& lsum) {
if (OKC_SC1 && p.nc == 1) {
if (act) {
float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
lsum += lc;
*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
}
return;
}
if (OKC_SC8 && p.nc == 8) {
if (act) {
float4 xa[8], xb[8];
float lc[8];
#pragma unroll
for (int c = 0; c < 8; ++c) {
const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
}
#pragma unroll
for (int c = 0; c < 8; ++c) {
y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
lsum += lc[c];
float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
}
}
return;
}
#pragma unroll 1
for (int c0 = 0; c0 < p.nc; c0 += 4) {
float4 xa[4], xb[4];
float lc[4];
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int c = c0 + u;
xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
lc[u] = 0.f;
if (act && c < p.nc) {
const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
}
}
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int c = c0 + u;
if (act && c < p.nc) {
y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
lsum += lc[u];
float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
}
}
}
}
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
const int dry) {
const int tid = threadIdx.x;
constexpr int PASSES = L * 16 / (NT / 8);
constexpr int GP = PASSES >= 2 ? 2 : 1;
const int part = tid & 7;
#pragma unroll 1
for (int p0 = 0; p0 < PASSES; p0 += GP) {
float4 xa[GP], xb[GP];
float lc[GP];
uint4 graw[GP];
#pragma unroll
for (int u = 0; u < GP; ++u) {
const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
const int j = rr >> 4, hh = rr & 15;
const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
}
#pragma unroll
for (int u = 0; u < GP; ++u) {
const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
const int j = rr >> 4, hh = rr & 15;
float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
if (!dry) {
*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
}
const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
ss = oct_sum(ss);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}
}
}
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
SM& S = *Sp;
const int t0 = start + i * TILE;
const int lo = max(t0, seq), hi = min(t0 + TILE, end);
if (lo < hi) {
for (int e = tid; e < (hi - lo) * 8; e += NT) {
const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
if constexpr (!PTR)
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
if (L == 8) fence_proxy_async();
}
return lo < hi;
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
const int start_, const int end_, const int seq_, const int n_keys_,
const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
const bool skip_init_ = false) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
constexpr bool ONE = !FLAT && (MODE & 4) != 0;
const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
constexpr int NT = Cfg<L, FLAT>::NT;
constexpr int STAGES = Cfg<L, FLAT>::STAGES;
constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr bool WS = Cfg<L, FLAT>::WS;
const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
const int g = lane >> 2, tig = lane & 3;
const int split = first ? 0 : 1;
const int pairs = p.Hkv >> 1;
const int bp = b * pairs + pair;
const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
if constexpr (WS) {
constexpr int NP = Cfg<L, FLAT>::NP;
constexpr int PR = NP / 8;
constexpr int PK = TILE / PR;
if (!CONT && !skip_init_) {
if (ROLE == 2 && tid == 0) {
for (int st = 0; st < STAGES; ++st) {
mbar_init_n(&S.full[st], NP);
mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));
}
if constexpr (PTR) {
for (int k = 0; k < 2; ++k) {
mbar_init_n(&S.vtf[k], NP);
mbar_init_n(&S.vte[k], NT / 32);
}
mbar_init_n(&S.qdone, NT / 32);
}
mbar_fence_init();
}
__syncthreads();
}
if constexpr (ROLE == 1) {
const int q = tid - NT;
if (q == 0) FPRO_STAMP(42);
const int ch = q & 7, r0 = q >> 3;
const int* ptr = p.page_table + (ix_t)b * p.max_pages;
const int cache_end = min(end, seq);
int pg[PK];
static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
constexpr int PS = 4, PD = 3;
int pgb = 0;
if constexpr (TMAPG_ON) {
if constexpr (OKC_PGCONT) {
pgb = S.pgc;
} else {
if (q == 0) {
for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
mbar_fence_init();
}
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
}
}
const long long pt_total = (long long)p.B * p.max_pages;
const long long pt_lim = (pt_total + 3) & ~3LL;
auto fetch_pages = [&](int x) {
if (q == 0 && x < ntiles) {
const int slot = (pgb + x) % PS;
const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
const long long w0 = e0 & ~3LL;
const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
const int bytes = (int)(w1 - w0) * 4;
mbar_expect_tx(&S.pbar[slot], bytes);
bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
}
};
if constexpr (TMAPG_ON) {
for (int x = 0; x < PD; ++x) fetch_pages(x);
}
auto load_pages_t = [&](int x, int* dst) {
const int slot = (pgb + x) % PS;
mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
const int fp = (start + x * TILE) >> p.lp;
const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int pos = start + x * TILE + r0 + PR * k;
dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
}
};
auto load_pages = [&](int x, int* dst) {
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int pos = start + x * TILE + r0 + PR * k;
dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
}
};
if constexpr (!TMAPG_ON) load_pages(0, pg);
if (OKC_FPRO >= 2 && q == 0) {
asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
volatile int sink = pg[0] + pg[PK - 1];
(void)sink;
FPRO_STAMP(45);
}
auto ptr_transpose = [&](int y) {
if constexpr (PTR) {
const int sty = (tb + y) % STAGES;
if (y == 0) {
mbar_wait_full(&S.qdone, 0);
for (int e = q; e < 4 * 32; e += NP)
*reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
}
mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);
const int t0 = start + y * TILE;
const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
if (nlo < nhi) {
for (int e = q; e < (nhi - nlo) * 8; e += NP) {
const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
*reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
*reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
}
if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);
const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
const int pr0 = (pvw >= 4) ? 1 : 0;
const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
for (int h = 0; h < 2; ++h) {
#pragma unroll
for (int u = 0; u < 2; ++u) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
for (int g2 = 0; g2 < 2; ++g2) {
const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
*reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
*reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
}
}
}
fence_proxy_async();
mbar_arrive(&S.vtf[y & 1]);
}
};
PROF_INIT
for (int x = 0; x < ntiles; ++x) {
const int st = (tb + x) % STAGES;
int pgn[PK];
if constexpr (TMAPG_ON) {
fetch_pages(x + PD);
load_pages_t(x, pg);
} else {
load_pages(x + 1, pgn);
}
PROF_MARK(2);
if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
PROF_MARK(0);
if (x == 0 && q == 0) FPRO_STAMP(46);
const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
for (int k = 0; k < PK; ++k) {
const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
}
} else
#pragma unroll
for (int k = 0; k < PK; ++k) {
const int r = r0 + PR * k;
const int pos = start + x * TILE + r;
const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
if (pos < cache_end) {
if (p.off32) {
const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
cp_async16(kb + so, p.k_cache + off, 16);
cp_async16(vb + so, p.v_cache + off, 16);
} else
{
const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
cp_async16(kb + so, p.k_cache + off, 16);
cp_async16(vb + so, p.v_cache + off, 16);
}
} else if (pos >= end) {
cp_async16_zero(kb + so, p.k_cache);
cp_async16_zero(vb + so, p.v_cache);
}
}
cp_async_mbar_arrive(&S.full[st]);
if (x == 0 && q == 0) FPRO_STAMP(43);
if constexpr (PTR) {
if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
}
PROF_MARK(1);
PROF_TILE;
if constexpr (TMAPG_ON) {
asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
} else {
#pragma unroll
for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
}
}
if constexpr (PTR) {
for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
}
if constexpr (TMAPG_ON && OKC_PGCONT) {
if (q == 0) S.pgc = pgb + ntiles;
}
PROF_DUMP;
if constexpr (!CONT) {
cp_wait<0>();
__syncthreads();
}
return true;
}
}
if constexpr (ROLE != 1) {
const int prow = tid >> 1, phalf = tid & 1;
const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
const int part = tid & 7;
const int cchunk = tid & 7, crow0 = tid >> 3;
constexpr int RPP = NT / 8;
auto issue_kv = [&](int x, bool with_new) {
const int st = x % STAGES;
const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
bool generic = false;
if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
cp_async16(kst + so, p.k_cache + off, 16);
cp_async16(vst + so, p.v_cache + off, 16);
}
return;
}
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const int pos = start + x * TILE + r;
const int sw = ((cchunk ^ (r & 7)) << 4);
uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
if (pos < end && pos < seq) {
if (p.off32) {
const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
cp_async16(smem_u32(dk), p.k_cache + off, 16);
cp_async16(smem_u32(dv), p.v_cache + off, 16);
} else
{
const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
cp_async16(smem_u32(dk), p.k_cache + off, 16);
cp_async16(smem_u32(dv), p.v_cache + off, 16);
}
} else if (pos < end) {
if (with_new) {
*reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
*reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
generic = true;
}
} else {
*reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
}
}
if (L == 8 && generic) fence_proxy_async();
};
auto issue_idx = [&](int y) {
if (phalf == 0 && prow < TILE && y < ntiles) {
const int pos = start + y * TILE + prow;
if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
}
};
auto ws_patch = [&](int i, int st) {
const int t0 = start + i * TILE;
const int lo = max(t0, seq), hi = min(t0 + TILE, end);
if (lo < hi) {
for (int e = tid; e < (hi - lo) * 8; e += NT) {
const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
if constexpr (!PTR)
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
if (L == 8) fence_proxy_async();
}
return lo < hi;
};
auto ws_acquire = [&](int i, int st) {
mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
const int t0 = start + i * TILE;
const int lo = max(t0, seq), hi = min(t0 + TILE, end);
if (lo < hi) {
for (int e = tid; e < (hi - lo) * 8; e += NT) {
const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
if constexpr (!PTR)
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
if (L == 8) fence_proxy_async();
}
return lo < hi;
};
int tidL = tid, partL = part;
constexpr int QPASS = L * 16 / RPP;
const bool has_new = end > seq;
constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
(!FLAT || OKC_PV8FLAT);
constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
{
const bool pdlkv = (OKC_PDLKV2 & 1) && !WS && !Cfg<L, FLAT>::S2 && !ONE && ((MODE & 8) == 0 || (OKC_PDLKV2 & 2)) && p.pdlf;
if constexpr (!WS) {
#pragma unroll
for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
}
cp_commit();
if constexpr (!WS && !Cfg<L, FLAT>::S2) {
if (pdlkv) {
cp_wait<0>();
csync<WS, NT>();
#pragma unroll
for (int k = 0; k < STAGES - 1; ++k) {
if (k < ntiles) issue_kv(k, false);
issue_idx(k + STAGES - 1);
cp_commit();
}
}
}
if (OKC_LATETID && !WS && (MODE & 8)) {
asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
partL = tidL & 7;
}
pdl_wait();
#if OKC_A7EARLY
pdl_launch_dependents();
#endif
if (tid == 0) FPRO_STAMP(44);
tfor<L * 16 * 8, NT>(tidL, [&](int e) {
const int rr = e >> 3, ch = e & 7;
const int j = rr >> 4, hh = rr & 15;
cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
});
if (has_new) {
tfor<L * 4 * 8, NT>(tidL, [&](int e) {
const int rr = e >> 3, ch = e & 7;
const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
});
}
if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)
cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
else if (tidL >= 16 && tidL < 16 + L) {
const int jj = tidL - 16;
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
}
cp_commit();
if (split == 0 && (FLAT || !M_CL)) {
tfor<L * 16, NT>(tidL, [&](int e) {
const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
});
}
if (pdlkv) cp_wait<0>();
else cp_wait<IDXF ? 1 : 0>();
csync<WS, NT>();
if constexpr (!FLAT && (MODE & 8) != 0) {
if (seq_real_ != seq) {
cp_wait<0>();
__syncthreads();
return false;
}
}
DBG(1);
if constexpr (!WS) {
constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
bool one = false;
if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
one = true;
const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
const int cend = min(end, seq);
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
if constexpr (OKC_ONEPRED) {
const int pr = start + r;
const bool cached = !OKC_ONENEW || pr < cend;
const bool doit = cached || pr >= end;
const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
} else if (!OKC_ONENEW || start + r < cend) {
const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
cp_async16(kst + so, p.k_cache + off, 16);
cp_async16(vst + so, p.v_cache + off, 16);
} else if (start + r >= end) {
cp_async16_zero(kst + so, p.k_cache);
cp_async16_zero(vst + so, p.v_cache);
}
}
#pragma unroll
for (int k = 0; k < STAGES - 1; ++k) cp_commit();
}
if (!one && !pdlkv) {
#pragma unroll
for (int k = 0; k < STAGES - 1; ++k) {
if (k < PRE && k < ntiles) issue_kv(k, false);
issue_idx(k + STAGES - 1);
if (k < PRE - 1 || k == STAGES - 2) cp_commit();
}
}
}
DBG(8);
}
if constexpr (IDXF) {
cp_wait<STAGES - 1>();
csync<WS, NT>();
}
if (p.rope) {
tfor<L * 32, NT>(tidL, [&](int e) {
const int j = e >> 5, i = e & 31;
const float ang = (float)(seq + j) * S.ifreq[i];
float sv, cv;
const float kq = rintf(ang * 0.15915493667125702f);
float rr = fmaf(-kq, 6.25f, ang);
rr = fmaf(-kq, 0.03318530693650246f, rr);
rr = fmaf(-kq, 2.430837753308879e-10f, rr);
__sincosf(rr, &sv, &cv);
S.cs[e] = cv;
S.sn[e] = sv;
});
}
csync<WS, NT>();
DBG(9);
const float kscale = S.scl[0], vscale = S.scl[1];
const float sl2 = p.scale_log2 * kscale;
if constexpr (QDIR && OKC_QP16) {
constexpr int RP4 = NT / 4;
constexpr int QP4 = L * 16 / RP4;
const int q4 = tidL & 3;
#pragma unroll
for (int ps = 0; ps < QP4; ++ps) {
const int rr = ps * RP4 + (tidL >> 2);
const int j = rr >> 4, hh = rr & 15;
const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
float x[16];
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 fa = __bfloat1622float2(ha[e]);
const float2 fb = __bfloat1622float2(hb[e]);
x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 16; ++e) x[e] *= r;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 8; ++e) {
const int i = q4 * 8 + e;
const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
const float a0 = x[2 * e], a1 = x[2 * e + 1];
x[2 * e] = a0 * c - a1 * sn;
x[2 * e + 1] = a0 * sn + a1 * c;
}
}
const int hk4 = hh >> 3, gg4 = hh & 7;
const int r4 = j * 8 + gg4, kb = q4 * 16;
*reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
}
} else
#pragma unroll
for (int ps = 0; ps < QPASS; ++ps) {
const int rr = ps * RPP + (tidL >> 3);
const int j = rr >> 4, hh = rr & 15;
const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
float x[8];
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 f = __bfloat1622float2(h2[e]);
x[2 * e] = f.x;
x[2 * e + 1] = f.y;
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss = oct_sum(ss);
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= r;
if (p.rope) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int i = partL * 4 + e;
const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
const float a0 = x[2 * e], a1 = x[2 * e + 1];
x[2 * e] = a0 * c - a1 * sn;
x[2 * e + 1] = a0 * sn + a1 * c;
}
}
uint4 qw;
uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
const int hk = hh >> 3, gg = hh & 7;
if constexpr (QDIR) {
const int r = j * 8 + gg, kb = partL * 8;
*reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
continue;
}
#pragma unroll
for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
if constexpr (WS) {
*reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
} else {
uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
*reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
}
}
if constexpr (QDIR) fence_proxy_async();
DBG(10);
if (has_new) {
#pragma unroll
for (int ps = 0; ps < KPASS; ++ps) {
const int rr = ps * RPP + (tidL >> 3);
const bool live = rr < L * 4;
const int kind = rr / (2 * L);
const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
float x[8];
const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 f = __bfloat1622float2(h2[e]);
x[2 * e] = f.x;
x[2 * e + 1] = f.y;
}
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss = oct_sum(ss);
float sc;
if (kind == 0) {
const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
for (int e = 0; e < 8; ++e) x[e] *= r;
if (p.rope && live) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int i = partL * 4 + e;
const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
const float a0 = x[2 * e], a1 = x[2 * e + 1];
x[2 * e] = a0 * c - a1 * sn;
x[2 * e + 1] = a0 * sn + a1 * c;
}
}
sc = __fdividef(1.f, kscale);
} else {
sc = __fdividef(1.f, vscale);
}
if (live) {
uint32_t w0 = 0, w1 = 0;
#pragma unroll
for (int e = 0; e < 4; ++e) {
w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
}
uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
*reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
const int pos = seq + jj;
if (pos >= start && pos < end) {
const int64_t row = S.cloc[jj];
uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
*reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
}
}
}
}
csync<WS, NT>();
DBG(11);
if (!WS && has_new) {
for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
const int st = x % STAGES;
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const int pos = start + x * TILE + r;
if (pos >= seq && pos < end) {
const int sw = ((cchunk ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
}
}
}
if (L == 8) fence_proxy_async();
}
if constexpr (!FLAT && OKC_FINWARM) {
if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
}
DBG(2);
constexpr int MT = 1;
constexpr int NROW = (L == 1) ? 1 : 2;
constexpr bool S2 = Cfg<L, FLAT>::S2;
constexpr bool F2 = Cfg<L, FLAT>::F2;
const int sid = (S2 || F2) ? (warp >> 3) : 0;
const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
: ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));
const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
: ((L == 1) ? (warp >> 1) : (warp & 3));
const int wgi = (S2 || F2) ? 2 * sid + hk : hk;
float o[MT][8][4];
#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
float m_r[NROW], l_r[NROW];
#pragma unroll
for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);
if constexpr (L == 1) {
uint32_t qa[4][2];
{
const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
}
PROF_INIT
for (int i = 0; i < ntiles; ++i) {
if constexpr (WS) {
if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
PROF_MARK(0);
if (i == 0) DBG(12);
} else {
cp_wait<STAGES - 2>();
__syncthreads();
PROF_MARK(0);
if (i == 0) DBG(12);
if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
PROF_MARK(1);
}
const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
const int t0 = start + i * TILE;
const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
float s[4][4];
uint32_t kw[4][4];
#pragma unroll
for (int nt = 0; nt < 4; ++nt) {
const int key = 32 * wsub + 8 * nt + g;
const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
}
#pragma unroll
for (int nt = 0; nt < 4; ++nt) {
float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int h = 0; h < 2; ++h) {
mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
}
s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
}
PROF_MARK(2);
if (!interior) {
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
if (pos >= end) s[nt][e] = -INFINITY;
}
}
float mx = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
mx = quad_max(mx);
const float m_new = fmaxf(m_r[0], mx);
if (m_new != -INFINITY) {
const float alpha = ex2(m_r[0] - m_new);
m_r[0] = m_new;
float ls = 0.f;
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const float pv = ex2(s[nt][e] - m_new);
s[nt][e] = pv;
ls += pv;
}
if constexpr (ONE) {
l_r[0] = ls;
} else {
l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
}
#pragma unroll
for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {
uint32_t b0[8], b1[8];
load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
}
}
if constexpr (WS) {
__syncwarp();
if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
}
PROF_MARK(3);
PROF_TILE;
if (i == 0) DBG(13);
}
PROF_DUMP;
pdl_launch_dependents();
} else {
uint8_t* V16 = S.kvq;
const uint32_t v16_base = smem_u32(V16) + hk * 8192;
uint32_t qa8[2][4];
if constexpr (!QDIR) {
const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
const int r0 = 16 * wsub + g, r1 = r0 + 8;
const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
}
}
if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {
#pragma unroll
for (int ks = 0; ks < 2; ++ks)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int kb = 32 * ks + 16 * hf + 4 * tig;
*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
qa8[ks][2 * hf];
*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
qa8[ks][2 * hf + 1];
}
fence_proxy_async();
}
if constexpr (PTR) {
__syncwarp();
if (lane == 0) mbar_arrive(&S.qdone);
}
}
float cr[2] = {0.f, 0.f};
const float ssc = OKC_Q8RAW ? sl2 : 1.f;
const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
float thr[2] = {0.f, 0.f};
float lacc[4] = {0.f, 0.f, 0.f, 0.f};
bool first = true;
if constexpr (OKC_OZF) {
float* oz = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
const uint32_t ONES = 0x3C003C00u;
const int ckey = tid >> 2, cq = tid & 3;
constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
const int vr0 = (vw >= 4) ? 1 : 0;
const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
const int stj = lane & 7, stm = lane >> 3;
const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);
constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
!PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
!(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
int st_c = tb % STAGES;
uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
const uint32_t vsrc0 = smem_u32(S.v);
uint8_t* vtb_c = S.kvq + hk * 4608;
const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
const int i_new = seq > start ? (seq - start) / TILE : 0;
uint32_t i_lo = 0, i_span = 0;
if constexpr (OKC_IRANGE) {
const int a = (lo_all - start + TILE - 1) / TILE;
const int z = hi_all - (TILE - 1) - start;
const int bz = z >= 0 ? z / TILE : -1;
i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
}
uint32_t r_lo = 0x7fffffffu, r_span = 0u;
if constexpr (OKC_RARE && WS && ADDR) {
const int hi2 = min(end - 1, seq - 1);
const int a = (lo_all - start + TILE - 1) / TILE;
const int z = hi2 - (TILE - 1) - start;
const int bz = z >= 0 ? z / TILE : -1;
r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
}
PROF_INIT
constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
if constexpr (TURN && OKC_TURN == 1) {
if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);
}
int i_cur = 0, cnt2 = 0;
if constexpr (F2) {
if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
csync<WS, NT>();
if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
wgsync(wgi);
i_cur = S.nxt[wgi][0];
}
const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);
#pragma unroll (UNR8)
for (int jj = 0; jj < nit; ++jj) {
const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);
if (F2 && i >= ntiles) break;
if constexpr (F2) {
if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
const int st0 = (tb + i) % STAGES;
mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);
const int t0n = start + i * TILE;
const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
if (nlo < nhi) {
for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
const int sw = ((c ^ (r & 7)) << 4);
*reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
*reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
}
fence_proxy_async();
wgsync(wgi);
}
PROF_MARK(0);
} else if constexpr (WS) {
bool patched;
if constexpr (ADDR) {
mbar_wait_full(&S.full[st_c], ph_c);
if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
else patched = (i >= i_new) && ws_patch(i, st_c);
} else if constexpr (OKC_INEW) {
mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
} else {
patched = ws_acquire(i, (tb + i) % STAGES);
}
if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
PROF_MARK(0);
if (i == 0) DBG(12);
} else if constexpr (S2) {
cp_wait<2>();
__syncthreads();
PROF_MARK(0);
if (jj == 0) DBG(12);
if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
issue_idx(2 * jj + 2 * STAGES - 2);
cp_commit();
if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
issue_idx(2 * jj + 2 * STAGES - 1);
cp_commit();
PROF_MARK(1);
if (i >= ntiles) continue;
} else {
if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();
__syncthreads();
PROF_MARK(0);
if (i == 0) DBG(12);
if constexpr (!OKC_QKFIRST) {
if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
}
PROF_MARK(1);
}
const int st = ADDR ? st_c : (tb + i) % STAGES;
const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {
wgmma_wait<0>();
float* od = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
float s[32];
wgmma_fence();
if constexpr (PV8 && OKC_QSS && ADDR) {
const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
} else if constexpr (PV8 && OKC_QSS) {
const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
} else {
wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
}
wgmma_commit();
if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {
if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
}
if constexpr (PV8 && FLAT && OKC_PVW1) {
wgmma_wait<1>();
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
float* od0 = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);
const uint32_t v16b = smem_u32(V16t) + hk * 8192;
uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
if constexpr (PV8 && !PTR) {
if (F2 ? cnt2 == 0 : jj == 0) {
const int wt = tid & 127;
*reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
make_uint2(0x38383838u, 0x38383838u);
}
}
if constexpr (PTR) {
} else if constexpr (PV8) {
const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);
if constexpr (STSM_ON) {
stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
prmt(r2, r3, vsel1));
} else {
#pragma unroll
for (int g2 = 0; g2 < 2; ++g2) {
const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
*reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
*reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
}
}
}
if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN) fence_proxy_async();
} else {
const uint8_t* V = S.v + st * STAGE_BYTES;
const bool dec = WS && OKC_WGDEC;
const int wt = tid & 127;
const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
const int hd = c >> 2, fc = (c & 3) * 2;
const int ckey = vkey;
const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
*reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
*reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
}
if (OKC_PVW) fence_proxy_async();
}
if constexpr (PTR) {
} else if (LSYNC || LSYNCN) {
} else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);
else csync<WS, NT>();
PROF_MARK(2);
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(s[e]);
if constexpr (PV8) {
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
if constexpr (WS) {
if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
}
if constexpr (PTR) {
if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
}
PROF_MARK(3);
const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
const int t0 = start + i * TILE;
const bool interior = OKC_XP_NOMASK || common_t ||
(OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
if (!interior) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int pj = seq + 2 * wsub + hf;
const int vlo = p.window ? max(start, pj - p.window + 1) : start;
const int vhi = min(end - 1, pj);
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 8 * nt + 2 * tig + e;
if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
}
}
}
constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
const bool chk = PCHK && !first;
float mlo = -INFINITY, mhi = -INFINITY;
if (!chk) {
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
}
}
if (!OKC_RAWTHR && !chk) {
mlo *= ssc;
mhi *= ssc;
}
float dlo, dhi;
if (first) {
if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
dlo = (mlo == -INFINITY) ? 0.f : mlo;
dhi = (mhi == -INFINITY) ? 0.f : mhi;
cr[0] = dlo; cr[1] = dhi;
if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
first = false;
} else {
dlo = cr[0]; dhi = cr[1];
if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
: (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
}
}
PROF_MARK(4);
if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);
if constexpr (TURN && OKC_TURN == 2) {
if (hk == 1 && jj == 0) bar_sync_n(6, 256);
}
if constexpr (PV8) {
constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
!TURN && !PTR;
if constexpr (PK2) {
auto pack2 = [&]() {
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* sv = s + 16 * kk;
pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
}
};
pack2();
if (chk) {
constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
(pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
if (__any_sync(0xffffffffu, ov != 0u)) {
float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
}
hlo = quad_max(hlo) * ssc;
hhi = quad_max(hhi) * ssc;
const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
pack2();
}
}
float* odk = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
if constexpr (LSYNC) {
fence_proxy_async();
wgsync(wgi);
}
wgmma_fence();
if constexpr (ADDR) {
wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
} else {
wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
}
wgmma_commit();
}
#pragma unroll
for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
bool rchk = chk;
#pragma unroll 1
for (;;) {
pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
if constexpr (!PCHK) break;
else {
if (!rchk) break;
{
constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
if (!__any_sync(0xffffffffu, ov != 0u)) break;
{
float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
hlo = quad_max(hlo) * ssc;
hhi = quad_max(hhi) * ssc;
const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {
wgmma_wait<0>();
float* odw = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
#pragma unroll
for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
cr[0] = nlo; cr[1] = nhi;
dlo = nlo; dhi = nhi;
rchk = false;
}
}
}
}
#undef EXQ
if constexpr (PVSPLIT) {
float* od = &o[0][0][0];
if constexpr (LSYNCN) {
if (kk == 0) {
fence_proxy_async();
wgsync(wgi);
}
}
if (kk == 0) {
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
wgmma_fence();
if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
wgmma_commit();
}
}
if constexpr (TURN && OKC_TURN == 1) {
if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
}
if constexpr (TURN && OKC_TURN == 2) {
if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
}
float* od = &o[0][0][0];
if constexpr (PVSPLIT) {
if constexpr (OKC_PVSPLIT == 1) {
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
} else {
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);
wgmma_fence();
if constexpr (ADDR) {
wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
} else {
const uint32_t vtaddr = smem_u32(vtb);
wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
}
wgmma_commit();
if (OKC_PV8SYNC) {
wgmma_wait<0>();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
}
} else {
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
const int mi = lane >> 3;
const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
for (int dp = 0; dp < 4; ++dp) {
uint32_t b0a, b1a, b0b, b1b;
ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
}
mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
}
}
PROF_MARK(5);
PROF_TILE;
if (i == 0) DBG(13);
if constexpr (F2) {
i_cur = S.nxt[wgi][(cnt2 + 1) & 1];
++cnt2;
}
if constexpr (ADDR) {
if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
vdesc_c ^= vdesc_x;
}
}
PROF_DUMP;
pdl_launch_dependents();
if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
wgmma_wait<0>();
if constexpr (PV8) {
#pragma unroll
for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
}
{
float* od = &o[0][0][0];
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
}
}
m_r[0] = first ? -INFINITY : cr[0];
m_r[1] = first ? -INFINITY : cr[1];
l_r[0] = 0.25f * lacc[0];
l_r[1] = 0.25f * lacc[2];
if constexpr (F2) {
csync<WS, NT>();
float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
if (sid == 1) {
xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
}
csync<WS, NT>();
if (sid == 0) {
#pragma unroll
for (int r = 0; r < 2; ++r) {
const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
m_r[r] = mm;
l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
for (int t = 0; t < 8; ++t) {
o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
}
}
}
}
}
DBG(3);
bool do_red = true;
if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;
if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
cp_wait<0>();
csync<WS, NT>();
float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
if (wsub == 1) {
xs[0] = m_r[0];
xs[1] = l_r[0];
#pragma unroll
for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
}
csync<WS, NT>();
if (wsub == 0) {
const float m1 = xs[0], l1 = xs[1];
const float mm = fmaxf(m_r[0], m1);
const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
m_r[0] = mm;
l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
for (int t = 0; t < 8; ++t) {
o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
}
} else {
do_red = false;
}
}
if (M_CL) {
cp_wait<0>();
csync<WS, NT>();
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
#pragma unroll 1
for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
if (ph == 1) csync<WS, NT>();
const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
#pragma unroll
for (int r = 0; r < NROW; ++r) {
const int mt = r >> 1, hf = r & 1;
const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
const int row = j * 16 + hk * 8 + g;
const float lsum = quad_sum(l_r[r]);
if (do_red && mine) {
const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
if constexpr (L == 1) {
#pragma unroll
for (int c = 0; c < 2; ++c)
#pragma unroll
for (int t4 = 0; t4 < 8; t4 += 4)
*reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
} else {
#pragma unroll
for (int t = 0; t < 8; ++t) {
float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
*d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
}
}
if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
}
}
}
csync<WS, NT>();
cluster_finish<L>(p, S, b, pair, n_keys, chunk);
return true;
}
if (do_red) {
#pragma unroll
for (int r = 0; r < NROW; ++r) {
const int mt = r >> 1, hf = r & 1;
const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
const int hh = hk * 8 + g;
const float lsum = quad_sum(l_r[r]);
const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
if constexpr (L == 1) {
#pragma unroll
for (int c = 0; c < 2; ++c)
#pragma unroll
for (int t4 = 0; t4 < 8; t4 += 4)
red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
} else if constexpr (OKC_RED4) {
const bool odd = tig & 1;
#pragma unroll
for (int t = 0; t < 8; t += 2) {
const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
}
} else {
#pragma unroll
for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
}
if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
}
}
if (OKC_MRGDBG) DBG(7);
constexpr bool MRG2 = OKC_MERGE2;
const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
csync<WS, NT>();
if (OKC_MRGDBG) DBG(6);
if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
DBG(4);
} else if (!FLAT && M_COOP) {
const int split_idx = (int)blockIdx.x;
int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
int R = fdiv_i(L * 16 + nact - 1, nact);
if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
int* flag = p.ws_cnt + 24576 + bp;
int sense;
if (OKC_SENSE2) sense = S.sense;
else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
const int mine = end - start;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
if (old + mine == n_keys) {
p.ws_cnt[bp] = 0;
asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
if (v != sense) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0 && OKC_PARITY) {
const int ep = S.sense;
int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
const int mine = end - start;
int old;
if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
else old = atomicAdd(c, mine);
if (old + mine == n_keys) {
p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
p.ws_cnt[24576 + bp] = ep + 1;
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
if (v >= n_keys) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0) {
atomicAdd(p.ws_cnt + bp, end - start);
int v;
SPIN_T0;
for (int spin = 0;; ++spin) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
if (v >= n_keys) break;
SPIN_CHECK;
if (OKC_SPINDBG && spin > (1 << 20)) {
printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n", blockIdx.x,
blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
break;
}
__nanosleep(64);
}
}
csync<WS, NT>();
DBG(4);
const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
const int part = tid & 7;
for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
const int rr = rbase + (tid >> 3);
const bool act = rr < r_hi;
const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
: make_uint4(0, 0, 0, 0);
float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float lsum = 0.f;
sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}
if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
csync<WS, NT>();
if (tid == 0) {
const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
if (old + 1 == nact) {
p.ws_cnt[bp] = 0;
p.ws_cnt[16384 + bp] = 0;
}
}
}
DBG(5);
} else {
if (tid == 0) {
const int mine = end - start;
int old;
if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
else old = atomicAdd(p.ws_cnt + bp, mine);
S.flag = (old + mine == n_keys);
}
csync<WS, NT>();
DBG(4);
if (S.flag) {
if constexpr (!MRG2) gpu_fence();
DBG(14);
if (p.nc == 1) {
fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
} else
{
const int part = tid & 7;
for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
const int j = rr >> 4, hh = rr & 15;
float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float lsum = 0.f;
const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
ss = oct_sum(ss);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
*reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}
}
if (tid == 0) p.ws_cnt[bp] = 0;
DBG(5);
if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
}
}
if constexpr (CONT) csync<WS, NT>();
else __syncthreads();
}
return true;
}
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
const int tid = threadIdx.x;
pdl_wait();
#if OKC_A7EARLY
pdl_launch_dependents();
#endif
const int G = gridDim.x * gridDim.y * gridDim.z;
const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
int* cnt = p.ws_cnt + 30000;
if constexpr (!OKC_MERGE3) gpu_fence();
csync<WS, NT>();
constexpr bool PAR = OKC_PARITY;
if (tid == 0 && PAR) {
cp_wait<0>();
const int ep = *reinterpret_cast<const volatile int*>(sense_s);
int* ac = p.ws_cnt + 30020 + (ep & 1);
int old;
if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
else old = atomicAdd(ac, 1);
if (old + 1 == G) {
p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
p.ws_cnt[30022] = ep + 1;
if (OKC_W0ENABLE) {
cnt[2] = 0;
cnt[3] = 0;
for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
}
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
if (v >= G) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0 && OKC_SENSE) {
int sense;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
if (old + 1 == G) {
cnt[0] = 0;
asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
} else {
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
if (v != sense) break;
SPIN_CHECK;
__nanosleep(64);
}
}
} else if (tid == 0) {
atomicAdd(cnt, 1);
int v;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
if (v >= G) break;
SPIN_CHECK;
__nanosleep(64);
}
}
csync<WS, NT>();
const int pairs = p.Hkv >> 1;
const int rows = p.B * pairs * L * 16;
const int R = fdiv_i(rows + G - 1, G);
const int r_lo = c * R, r_hi = min(rows, r_lo + R);
const float vscale = __ldg(p.v_scale);
const int part = tid & 7;
for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
const int r = rbase + (tid >> 3);
const bool act = r < r_hi;
const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
const int j = rr >> 4, hh = rr & 15;
const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
: make_uint4(0, 0, 0, 0);
float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float lsum = 0.f;
sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
const float s0 = sigm(gt.x), s1 = sigm(gt.y);
__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}
if (!OKC_SENSE && !PAR) {
csync<WS, NT>();
if (tid == 0) {
const int old = atomicAdd(cnt + 1, 1);
if (old + 1 == G) {
cnt[0] = 0;
cnt[1] = 0;
cnt[2] = 0;
cnt[3] = 0;
for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
}
}
}
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
constexpr int NT = Cfg<L, FLAT>::NT;
constexpr int STAGES = Cfg<L, FLAT>::STAGES;
constexpr int IDX_SLOTS = 2 * STAGES;
extern __shared__ __align__(1024) uint8_t smem_raw[];
Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
const int pair = blockIdx.z;
DBG(0);
if (!FLAT) {
const int split = blockIdx.x, b = blockIdx.y;
const int seq_ld = __ldg(p.seq_lens + b);
constexpr bool SPEC = (MODE & 8) != 0;
int seq = SPEC ? p.max_pages - L : seq_ld;
for (;;) {
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int n_keys = seq + L - lo;
int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
chunk = (chunk + 15) & ~15;
if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
else chunk = fdiv_i(ntl, p.n_splits) << 6;
}
int start = lo + split * chunk;
int end = min(seq + L, start + chunk);
const int unev_tiles = (n_keys + 63) >> 6;
const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
if (unev) {
const int H = p.unev;
const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
start = lo + (int)(unev_tiles * w_s / wn) * 64;
end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
}
if (start >= end) {
if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
pdl_wait();
#if OKC_A7EARLY
pdl_launch_dependents();
#endif
cluster_stage_gate<L>(p, S, b, pair);
if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
cp_commit();
float* PB = reinterpret_cast<float*>(S.k);
float* PL = PB + L * 16 * 64;
for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
cp_wait<0>();
__syncthreads();
cluster_finish<L>(p, S, b, pair, n_keys, chunk);
}
return;
}
if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
chunk, 0, SPEC ? seq_ld : seq))
return;
seq = seq_ld;
}
}
if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
if (p.coop && threadIdx.x == 0) {
cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
cp_commit();
}
}
const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
unsigned w0_smid = 0;
int w0_rank = 0;
if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
const int Gx = gridDim.x;
w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
gpu_fence();
atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);
}
if (w0g && threadIdx.x == 32) {
unsigned smid;
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
const int Gx = gridDim.x;
const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);
w0g_gen = (int)(og / (unsigned)Gx);
w0g_par = w0g_gen & 1;
if (og % (unsigned)Gx == (unsigned)Gx - 1) {
for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
}
w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
__threadfence();
atomicAdd(p.ws_cnt + 32001, 1);
w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
}
constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
!OKC_SWAPHALF && !OKC_DYN;
if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
if (threadIdx.x == 32) {
for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
}
mbar_fence_init();
}
}
if (threadIdx.x < 32) {
int run = 0;
int incl_l = 0, n_l = 0, seq_l = 0;
for (int b0 = 0; b0 < p.B; b0 += 32) {
const int b = b0 + (int)threadIdx.x;
int n = 0;
if (b < p.B) {
const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
n = seq + L - lo;
seq_l = seq;
}
int incl = n;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, incl, o);
if ((int)threadIdx.x >= o) incl += t;
}
if (b < p.B) S.cum[b + 1] = run + incl;
run += __shfl_sync(0xffffffffu, incl, 31);
incl_l = incl;
n_l = n;
}
if (threadIdx.x == 0) S.cum[0] = 0;
if (fpart && p.B > 32) {
__syncwarp();
if (threadIdx.x == 0) {
constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
if (SEGKF > 0) {
auto vmapg = [&](int v) -> int {
int lo_b = 0, hi_b = p.B - 1;
while (lo_b < hi_b) {
const int mid = (lo_b + hi_b + 1) >> 1;
if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
}
return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
};
csg = vmapg(csg);
ceg = vmapg(ceg);
}
int b = 0, n = 0;
while (S.cum[b + 1] <= csg) ++b;
for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
S.seg[n][0] = b;
S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
++n;
}
S.nseg = n;
S.fcs = csg;
S.fce = ceg;
}
} else if (fpart) {
const unsigned FULL = 0xffffffffu;
const int lane_f = (int)threadIdx.x;
constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int excl = incl_l - n_l;
const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
const int cf = blockIdx.x, Gf = gridDim.x;
int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
if (SEGKF > 0) {
const int vstart = excl + lane_f * SEGKF;
const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
const int bs = 31 - __clz(ms), be = 31 - __clz(me);
const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
csf = min(csf - bs * SEGKF, is);
cef = min(cef - be * SEGKF, ie);
}
const bool in = lane_f < p.B && incl_l > csf && excl < cef;
const unsigned mi = __ballot_sync(FULL, in);
const int rank = __popc(mi & ((1u << lane_f) - 1u));
if (in && rank < MAXSEG) {
S.seg[rank][0] = lane_f;
S.seg[rank][1] = max(csf, excl) - excl;
S.seg[rank][2] = min(cef, incl_l) - excl;
}
if (lane_f == 0) {
S.nseg = min(__popc(mi), MAXSEG);
S.fcs = csf;
S.fce = cef;
}
if (OKC_PTPF && mi != 0u && csf < cef) {
const int b0 = __ffs(mi) - 1;
const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
if (cend > s0) {
const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
const long long l0 = e0 >> 5, l1 = e1 >> 5;
if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
}
}
}
}
__syncthreads();
if (threadIdx.x == 0) FPRO_STAMP(40);
const int64_t T0 = S.cum[p.B];
constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
const int c = blockIdx.x, G = gridDim.x;
const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
int cs, ce;
if constexpr (fpart) {
cs = S.fcs;
ce = S.fce;
} else {
cs = (int)((int64_t)cpart * T / G);
ce = (int)((int64_t)(cpart + 1) * T / G);
}
if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
}
int vc = c;
if (w0on) {
if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
unsigned smid = w0_smid;
int* reg = p.ws_cnt + 31000;
int* arrive = p.ws_cnt + 30002;
int* bad = p.ws_cnt + 30003;
int rank = w0_rank;
if (!OKC_W0EARLY) {
asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);
if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;
gpu_fence();
atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
}
int v;
SPIN_T0;
if (OKC_W0SPREAD) {
for (int k = 0; k < 8; ++k) {
const int need = (G - k + 7) >> 3;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
if (v >= need) break;
SPIN_CHECK;
}
}
} else {
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
if (v >= G) break;
SPIN_CHECK;
}
}
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
if (OKC_W0BID && !v) {
int other;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
rank = (other > 0 && other - 1 < c) ? 1 : 0;
}
S.vidx = v ? -1 : (int)(smid * 2 + rank);
}
__syncthreads();
if (S.vidx >= 0) {
vc = S.vidx;
const int64_t sp = vc >> 1, r = vc & 1;
cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
}
}
if (w0g) {
if (threadIdx.x == 32) {
const unsigned smid = (unsigned)w0g_rank >> 2;
int rank = w0g_rank & 3;
int v;
const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
SPIN_T0;
for (;;) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
if ((int)((unsigned)v - need) >= 0) break;
SPIN_CHECK;
}
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
if (!v) {
int other;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
rank = (other > 0 && other - 1 < c) ? 1 : 0;
}
S.vidx = v ? -1 : (int)(smid * 2 + rank);
}
__syncthreads();
if (S.vidx >= 0) {
vc = S.vidx;
const int64_t sp = vc >> 1, r = vc & 1;
cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
}
}
if (SEGK > 0 && !fpart) {
auto vmap = [&](int v) -> int {
int lo_b = 0, hi_b = p.B - 1;
while (lo_b < hi_b) {
const int mid = (lo_b + hi_b + 1) >> 1;
if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
}
return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
};
cs = vmap(cs);
ce = vmap(ce);
}
if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
if constexpr (L == 8 || OKC_FLATCOOP1C) {
if (p.coop) {
if constexpr (Cfg<L, FLAT>::WS) {
if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
} else {
flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
}
}
}
return;
}
if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
if (threadIdx.x == Cfg<L, FLAT>::NT) {
for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
S.pgc = 0;
mbar_fence_init();
}
__syncthreads();
}
if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {
if (threadIdx.x == 0) {
for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
}
mbar_fence_init();
}
}
if (threadIdx.x == 0 && !fpart) {
int b = 0, n = 0;
while (S.cum[b + 1] <= cs) ++b;
for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
S.seg[n][0] = b;
S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
++n;
}
S.nseg = n;
}
if (!fpart) __syncthreads();
if (threadIdx.x == 0) FPRO_STAMP(41);
const int nseg = S.nseg;
auto run_segments = [&](auto role) {
constexpr int R = decltype(role)::value;
int tb = 0;
#pragma unroll 1
for (int k = 0; k < nseg; ++k) {
const int b = S.seg[k][0];
const int seq = __ldg(p.seq_lens + b);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int n_keys = seq + L - lo;
const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
if (s0 < s1) {
segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
OKC_CONT ? tb : 0, 0,
OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
tb += (s1 - s0 + TILE - 1) / TILE;
}
if (lead) p.dbg[dbase + 1] = gtime();
}
if constexpr (R == 1 && OKC_CONT) cp_wait<0>();
};
if constexpr (Cfg<L, FLAT>::WS) {
if (threadIdx.x >= Cfg<L, FLAT>::NT) {
if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
run_segments(std::integral_constant<int, 1>());
} else {
if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
run_segments(std::integral_constant<int, 2>());
if constexpr (L == 8 || OKC_FLATCOOP1C) {
if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
}
}
} else {
run_segments(std::integral_constant<int, 0>());
if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
}
}
}
}
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
Params p = p0;
p.pdlf = (pdl && p0.pdlf != 2) ? 1 : 0;
static bool init = false;
const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
const int sm = p.flat ? sm_f : sm_n;
static int occ_c = 0, occ_f = 0, nsm = 0;
static int occ_c1 = 0;
typedef void (*KernFn)(const Params);
static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
if (!init) {
for (int m = 1; m < 4; ++m)
cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
init = true;
}
Params q = p;
if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
(int)grid.x <= 2 * nsm) ? nsm : 0;
const bool cl = cs > 1 && clusters;
KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
: (long long)p.max_pages * p.P;
if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
}

if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
int occ_k = occ_c;
KernFn plain = kn[1];
if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
q.coop = 0;
kern = plain;
}
}
if (!p.flat && cs > 1 && !clusters) kern = kn[0];
if (cl || pdl) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;
cfg.stream = stream;
cudaLaunchAttribute attr[3];
int na = 0;
if (g_a7_carve >= 0) {
attr[na].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
attr[na].val.sharedMemCarveout = (unsigned)g_a7_carve;
++na;
}
if (cl) {
attr[na].id = cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x = cs;
attr[na].val.clusterDim.y = 1;
attr[na].val.clusterDim.z = 1;
++na;
}
if (pdl) {
attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na].val.programmaticStreamSerializationAllowed = 1;
++na;
}
cfg.attrs = attr;
cfg.numAttrs = na;
cudaLaunchKernelEx(&cfg, kern, q);
} else {
kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
}
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
static EncodeTiledFn encode = nullptr;
if (!encode) {
void* fn = nullptr;
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
encode = reinterpret_cast<EncodeTiledFn>(fn);
}
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
cuuint32_t box[2] = {128, 1};
cuuint32_t es[2] = {1, 1};
const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return m;
}
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
int64_t tma) {
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.seq_lens = seq_lens.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.page_table = page_table.data_ptr<int>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
p.inv_freq = inv_freq.data_ptr<float>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ws_acc = ws_acc.data_ptr<float>();
p.ws_l = ws_l.data_ptr<float>();
p.ws_cnt = ws_cnt.data_ptr<int>();
p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
p.lp = 0;
while ((1 << p.lp) < P) ++p.lp;
p.max_pages = (int)page_table.size(1);
p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
p.cs = (int)cs; p.ncl = (int)ncl;
p.scratch = scratch.data_ptr<float>();
p.bar = bar.data_ptr<int>();
p.ld_qkv = (int)qkv.size(-1);
p.row_bytes = (int)(Hkv * 64);
TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
p.lrb = 0;
while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
p.scale_log2 = (float)scale_log2;
dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
static int major = -1;
if (major < 0) {
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
}
p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
p.w0 = (int)((tma >> 2) & 4095);
if (p.w0 == 0) p.w0 = 1024;
if (p.tma) {
const long long rows = k_cache.numel() / (Hkv * 64);
p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
} else {
memset(&p.tk, 0, sizeof(p.tk));
memset(&p.tv, 0, sizeof(p.tv));
}
memset(&p.tpt, 0, sizeof(p.tpt));
const bool pdl = ((tma >> 16) & 1) && major >= 9;
p.pdlf = ((tma >> 17) & 1) ? 2 : 0;
if (L == 1) launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
else launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}
