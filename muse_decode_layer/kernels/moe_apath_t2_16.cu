
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#define LT_MAXR 3
namespace {
#ifdef MPASS
#ifndef DBG_NOW
#error "MPASS needs the A-only build (DBG_NOW)"
#endif
#define AORD(S_, k) ((int)(S_).vord[k])
#else
#define AORD(S_, k) ((S_).order[(S_).nwe + (k)])
#endif
constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
constexpr int NCW = 8;
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_HELP = NCW + 3;
constexpr int NTHREADS = (NCW + 4) * 32;
#define NPART_N 4
constexpr int NPART = NPART_N;
constexpr int GRAN = 1152;
constexpr int STAGE = 32 * GRAN;
constexpr int WMT = 16;
constexpr int REG_LAUNCH = 168, REG_SUPPORT = 56, REG_CONSUMER = 224;
static_assert(NCW * 32 * REG_CONSUMER + 4 * 32 * REG_SUPPORT <= ((NCW + 4) * 32) * REG_LAUNCH, "register pool");
__host__ __device__ constexpr int wkg(int nv) { return 1; }
__host__ __device__ constexpr int wstages(int nv) { return 32 / wkg(nv); }
__host__ __device__ constexpr int wst(int nv) { return WMT * wkg(nv) * GRAN; }
#ifdef WSTEP8
constexpr int WMAXN = 72;
static_assert(WMAXN * 256 * wkg(WMAXN) <= STAGE - wst(WMAXN), "W token tile exceeds the slot");
#else
constexpr int WMAXN = 64;
#endif
#ifdef DBG_NOW
constexpr int WMIN = 100000;
#else
#ifdef A16S
constexpr int WMIN = 17;
#else
constexpr int WMIN = 9;
#endif
#endif
#define NSLOT_N 4
constexpr int NSLOT = NSLOT_N;
#define MAXM_N 512
constexpr int MAXM = MAXM_N;
constexpr int MAXPAIRS = MAXM * TOPK;
constexpr int NMT1 = 512, NMT2 = 256;
constexpr int CA = 8;
#define CA16 10
__device__ __forceinline__ int acost(int u, int n16u) {
#ifdef A16C
return u <= n16u ? u * CA16 : n16u * CA16 + (u - n16u) * CA;
#else
return u * CA;
#endif
}
__device__ __forceinline__ int aunit(int c, int n16u) {
#ifdef A16C
const int c16 = n16u * CA16;
return c <= c16 ? c / CA16 : n16u + (c - c16) / CA;
#else
return c / CA;
#endif
}
#define DQ_PER_CTA p.dqpc
constexpr int ZSCR = MAXM * TOPK;
#ifndef DQ_GRAB
#define DQ_GRAB p.dqgrab
#endif
constexpr unsigned FULL = 0xffffffffu;
constexpr int C_EXIT = 1, C_XPREP = 2, C_DQ = 4, C_DQS = 8, C_CNT1 = 64, C_CNT2 = 96;
#ifdef PACK7
constexpr int XPREP_PER_CTA = NCW - 1;
#else
constexpr int XPREP_PER_CTA = 1;
#endif
#ifdef LPOOL
constexpr int C_LP = 128;
constexpr int CSET0 = 256, CSET = 192, C_GEN = CSET0 + 2 * CSET;
#else
constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;
#endif
constexpr int C_PREVN = 16;
constexpr size_t CROWS = (size_t)(ZSCR + 1) * HD;
#define CLR_DELAY_NS 8000
#define SS_NS 700
#define DF_MAXE 4
#ifndef WC16
#define WC16 156
#define WC32 172
#define WC48 195
#define WC64 218
#endif
__device__ __forceinline__ int wcost(int nv) {
#ifdef WSTEP8
return nv <= 16 ? WC16 : nv <= 24 ? (WC16 + WC32) / 2 : nv <= 32 ? WC32 : nv <= 40 ? (WC32 + WC48) / 2 : nv <= 48 ? WC48
: nv <= 56 ? (WC48 + WC64) / 2 : nv <= 64 ? WC64 : WC64 + (WC64 - WC48) / 2;
#else
return nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64;
#endif
}
struct Desc {
int kind;
int e, mt, col0, ncols, stage, nv;
int boff;
};
struct Sched {
int cnt[NEXP];
int off[NEXP + 1];
int order[NEXP];
#ifdef MPASS
unsigned char vord[2 * NEXP], vcol[2 * NEXP];
#endif
int nche[NEXP];
int n_active, nwe;
int wp[NEXP], wnv[NEXP], wc[NEXP];
int wb[2][NEXP + 1];
int wqoff[NEXP];
int xpre[NEXP + 1];
int nW[2], nA[2];
int dp[2];
int nwb[2], a0[2], a1[2];
int wf[2];
int a2[2], a3[2];
int w13_ack;
int rready[2];
int early, early_e, early_mt;
int fa;
int rr;
int wtr;
int first;
int pdone;
int gate, gatecnt;
int p0end;
int prdone, cdone;
int bst_n, bst_k;
int bst_tag, cons_key;
int lp[2];
int lg[2];
int cbase;
int n16;
int cpar;
size_t coff;
int cdiff[136];
uint4 tscr[32];
int wcnt[NCW][NEXP];
int wpos[NCW][NEXP];
float cred[2][NCW][TOPK];
float ctopw[8 * TOPK];
Desc pdesc[NPART];
float gs1[NEXP], gs2[NEXP];
alignas(16) float postw[HD];
int ready1[NEXP];
int ready2[NEXP];
unsigned short pairs[MAXPAIRS];
unsigned char eid[MAXPAIRS];
};
constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;
#ifdef WSTEP8
constexpr int PART_BYTES = NPART * NCW * 32 * 16 > WMAXN * 256 ? NPART * NCW * 32 * 16 : WMAXN * 256;
constexpr int B16_OFF = PART_OFF + PART_BYTES;
#else
constexpr int B16_OFF = PART_OFF + NPART * NCW * 32 * 16;
#endif
#ifdef A16S
constexpr int B16_BYTES = NCW * 8 * 1024;
#else
constexpr int B16_BYTES = 0;
#endif
#ifdef ALLT
#ifndef XS_M_N
#define XS_M_N 2
#endif
constexpr int XS_M = XS_M_N;
constexpr int XS_OFF = B16_OFF + B16_BYTES;
constexpr int XS_BYTES = XS_M * 4096 * 2 + (XS_M == 0 ? 0 : 0);
#else
constexpr int XS_OFF = B16_OFF + B16_BYTES;
constexpr int XS_BYTES = 0;
#endif
#ifdef BSTAGE
#ifndef NBST_N
#define NBST_N 4
#endif
constexpr int NBST = NBST_N;
constexpr int BST_BYTES = NBST * HD * 2;
#else
constexpr int BST_BYTES = 0;
#endif
constexpr int BST_OFF = XS_OFF + XS_BYTES;
constexpr int BAR_OFF = BST_OFF + BST_BYTES;
constexpr int BAR_BST = 4 * NSLOT + 2 * NPART;
constexpr int NBARS = 4 * NSLOT + 2 * NPART + 2;
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
#ifdef SMEM_PAD
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched) + SMEM_PAD;
#else
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);
#endif
static_assert(SMEM_BYTES <= 232448, "shared memory");
static_assert(wst(32) + 32 * 256 * wkg(32) <= STAGE && wst(64) + 64 * 256 * wkg(64) <= STAGE, "W stage");
struct Params {
const __nv_bfloat16* x;
uint8_t* xp;
uint8_t* ip;
const int* ids;
const float* topw;
int M, local_start;
int rr;
int dqgrab;
int dqpc;
int dq1, dq1pc;
int wadapt;
int wmix;
const int* ls_ptr;
const uint8_t* w1;
const uint8_t* w2;
const float* gs1;
const float* gs2;
const float* postw;
__nv_bfloat16* inter;
__nv_bfloat16* zbuf;
__nv_bfloat16* out;
int* ctrl;
uint8_t* prevr;
int depth3;
const uint8_t* wm_base;
int wm_U, wm_G, wm_n, wm_stride, wm_bytes;
int amax;
const __nv_bfloat16* addend;
};
__device__ __forceinline__ unsigned long long gtime() {
unsigned long long t;
asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
return t;
}
#ifdef MOE_TRACE
__device__ unsigned long long g_trace[132 * 128];
__device__ int g_dbgb[132 * 4];
#define TRACE(slot) do { g_trace[blockIdx.x * 128 + (slot)] = gtime(); } while (0)
#define TRACEV(slot, v) do { g_trace[blockIdx.x * 128 + (slot)] = (unsigned long long)(v); } while (0)
#ifdef MOE_WT
#define WT_ON 1
#else
#define WT_ON 0
#endif
#else
#define TRACE(slot) do {} while (0)
#define TRACEV(slot, v) do {} while (0)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
asm volatile(
"{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
"r"(lane)
: "memory");
}
__device__ __forceinline__ void mbar_arrive_pred(uint32_t bar, int lane, bool pred) {
asm volatile(
"{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
"@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
"r"(lane), "r"((int)pred)
: "memory");
}
__device__ __forceinline__ void mbar_arrive_release(uint32_t bar) {
asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint32_t bar, uint32_t cnt) {
asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
#ifdef DBG_WATCHDOG
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity);
__device__ __noinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
long long t0 = clock64();
while (!mbar_try(bar, parity)) {
if (clock64() - t0 > 4000000000ll) {
printf("WATCHDOG cta %d warp %d lane %d bar %u parity %u\n", blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, bar, parity);
asm volatile("trap;");
}
}
}
#else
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
#endif
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
#ifdef MOE_SUSP
asm volatile(
"{\n"
".reg .pred p;\n"
"WAITS_%=:\n"
"mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
"@!p bra WAITS_%=;\n"
"}\n" ::"r"(bar),
"r"(parity), "n"(1000000)
: "memory");
#else
mbar_wait(bar, parity);
#endif
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
uint32_t ok;
asm volatile(
"{\n"
".reg .pred p;\n"
"mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
"selp.u32 %0, 1, 0, p;\n"
"}\n"
: "=r"(ok)
: "r"(bar), "r"(parity)
: "memory");
return ok != 0;
}
__device__ __forceinline__ void prefetch_l1(const void* p) {
asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
int v;
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ void wait_count(const int* p, int target) {
int ns = 128;
while (ld_relaxed(p) < target) {
__nanosleep(ns);
ns = min(ns * 2, 1024);
}
}
__device__ __forceinline__ int ld_acquire_cta(const int* p) {
int v;
asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
return v;
}
__device__ __forceinline__ void st_release_cta(int* p, int v) {
asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
__device__ __forceinline__ uint64_t l2_evict_normal() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
return pol;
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
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
"l"(src), "r"(bytes), "r"(bar)
: "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ void ldsm_x4w(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K>
__device__ __forceinline__ void wg_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory");
}
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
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
#ifdef WSTEP8
__device__ __forceinline__ void wgmma_n24(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n40(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 0;\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n56(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, 1, 1, 1, 0;\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n72(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1, 0;\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
#endif
template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
#ifdef WSTEP8
else if constexpr (N == 24) wgmma_n24(d, a0, a1, a2, a3, desc);
else if constexpr (N == 40) wgmma_n40(d, a0, a1, a2, a3, desc);
else if constexpr (N == 56) wgmma_n56(d, a0, a1, a2, a3, desc);
else if constexpr (N == 72) wgmma_n72(d, a0, a1, a2, a3, desc);
#endif
else wgmma_n64(d, a0, a1, a2, a3, desc);
}
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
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
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
uint32_t& a2, uint32_t& a3) {
a0 = hmul2(q & 0x81C081C0u, Sg);
a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
#ifdef MOENEW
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
#endif
__host__ __device__ __forceinline__ int lpool_lp(int D, int nAe, int NMT) {
if (nAe <= 0) return 0;
const int lp = D * 3 / 4 / nAe;
return lp < NMT / 4 ? lp : NMT / 4;
}
__host__ __device__ __forceinline__ int lpool_lg(int D, int nAe, int NMT) {
if (nAe <= 0) return 0;
const int lg = (D - lpool_lp(D, nAe, NMT) * nAe) / nAe;
return lg < NMT / 8 ? lg : NMT / 8;
}
__device__ __forceinline__ int wfind(const int* wb, int n, int i) {
int lo = 0, hi = n - 1;
while (lo < hi) {
const int mid = (lo + hi + 1) >> 1;
if (wb[mid] <= i) lo = mid; else hi = mid - 1;
}
return lo;
}
#ifdef WMIRROR
#define SNAKE_FLIP(r, ph) ((((r) + (ph)) & 1) != 0)
#else
#define SNAKE_FLIP(r, ph) (((r) & 1) != 0)
#endif
__device__ __forceinline__ void cta_range_body(Sched& S, int ph, int lane) {
const int G = gridDim.x, b = blockIdx.x;
const int nA = S.nA[ph] - S.dp[ph], nwe = S.nwe;
const int* wb = S.wb[ph];
#pragma unroll 1
for (int i = lane; i <= G; i += 32) S.cdiff[i] = 0;
__syncwarp();
int tw = 0;
if (lane < nwe) {
const int u0 = wb[lane], u1 = wb[lane + 1], c = S.wc[lane];
tw = (u1 - u0) * c;
int r = 0, rG = 0;
#pragma unroll 1
while (rG + G <= u0) { rG += G; r++; }
#pragma unroll 1
for (; rG < u1; rG += G, r++) {
int lo = max(u0, rG) - rG, hi = min(u1, rG + G) - 1 - rG;
if (SNAKE_FLIP(r, ph)) { const int t = G - 1 - hi; hi = G - 1 - lo; lo = t; }
atomicAdd(&S.cdiff[lo], c);
atomicAdd(&S.cdiff[hi + 1], -c);
}
}
#pragma unroll
for (int d = 16; d > 0; d >>= 1) tw += __shfl_xor_sync(FULL, tw, d);
__syncwarp();
const int n16u = S.n16 * (ph == 0 ? NMT1 : NMT2), Atot = acost(nA, n16u);
const int tau = (Atot + tw + G - 1) / G;
#ifdef FIRSTA
const int Gp = ph == 0 ? min(G, nA) : 0;
#else
const int Gp = 0;
#endif
const int K = (G + 31) >> 5;
const int b0 = lane * K, b1 = min(G, b0 + K);
int dsum = 0;
#pragma unroll 1
for (int bb = b0; bb < b1; bb++) dsum += S.cdiff[bb];
int incl = dsum;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t = __shfl_up_sync(FULL, incl, d);
if (lane >= d) incl += t;
}
int C = incl - dsum;
int capsum = 0, pre_b = 0, cap_b = 0;
#pragma unroll 1
for (int bb = b0; bb < b1; bb++) {
C += S.cdiff[bb];
const int cap = max(0, tau - C - (bb < Gp ? CA : 0));
if (bb == b) { pre_b = capsum; cap_b = cap; }
capsum += cap;
}
incl = capsum;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t = __shfl_up_sync(FULL, incl, d);
if (lane >= d) incl += t;
}
const int total = __shfl_sync(FULL, incl, 31);
const int owner = b / K;
const int pre = __shfl_sync(FULL, incl - capsum + pre_b, owner);
const int cap = __shfl_sync(FULL, cap_b, owner);
#ifdef A16C
const float f = total > 0 ? (float)Atot / (float)total : 0.f;
const int a0 = min(nA, aunit(__float2int_rd((float)pre * f + 0.5f), n16u));
const int a1 = (int)blockIdx.x == G - 1 ? nA : min(nA, aunit(__float2int_rd((float)(pre + cap) * f + 0.5f), n16u));
#else
const float f = total > 0 ? (float)(nA - Gp) / (float)total : 0.f;
const int a0 = Gp + min(nA - Gp, __float2int_rd((float)pre * f + 0.5f));
const int a1 = (int)blockIdx.x == G - 1 ? nA : Gp + min(nA - Gp, __float2int_rd((float)(pre + cap) * f + 0.5f));
#endif
if (lane == 0) {
S.a0[ph] = a0;
S.a1[ph] = a1;
S.a2[ph] = 0;
S.a3[ph] = 0;
st_release_cta(&S.rready[ph], 1);
}
__syncwarp();
}
__device__ __noinline__ void cta_range(Sched& S, int ph, int lane) { cta_range_body(S, ph, lane); }
__device__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s) {
const int n = S.cnt[lane];
const int key = (n << 5) | (31 - lane);
int rank = 0;
#pragma unroll 8
for (int k = 0; k < 32; k++) rank += __shfl_sync(FULL, key, k) > key;
const int n_active = __popc(__ballot_sync(FULL, n > 0));
if (n > 0) S.order[rank] = lane;
#ifdef MPASS
__syncwarp();
int n_a;
{
const int ve = lane < n_active ? S.order[lane] : 0;
const int vp = lane < n_active ? (S.cnt[ve] + 7) >> 3 : 0;
int vinc = vp;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t = __shfl_up_sync(FULL, vinc, d);
if (lane >= d) vinc += t;
}
#pragma unroll 1
for (int q = 0; q < vp; q++) {
S.vord[vinc - vp + q] = (unsigned char)ve;
S.vcol[vinc - vp + q] = (unsigned char)(8 * q);
}
n_a = __shfl_sync(FULL, vinc, 31);
}
__syncwarp();
#else
const int n_a = n_active;
#endif
#ifdef A16S
const int n16 = __popc(__ballot_sync(FULL, n > 8 && n < WMIN));
#else
const int n16 = 0;
#endif
if (lane == 0) S.n16 = n16;
#ifndef MOE_NOEARLY
if (!__any_sync(FULL, n >= WMIN) && !S.rr) {
__syncwarp();
if (lane == 0) {
const int G = gridDim.x, b = blockIdx.x;
#ifdef LPOOL
const int D0 = min(n_active * NMT1 / 4, DQ_PER_CTA * G), lp = lpool_lp(D0, n_active, NMT1);
const int NMm = NMT1 - lp - lpool_lg(D0, n_active, NMT1), nA = n_active * NMm;
const int P = 0;
const bool two = false;
#else
const int NMm = NMT1;
const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
const int P = (n_a + 1) / 2 * NMT1;
#ifdef NOGRP2
const bool two = false;
#else
const bool two = n_a >= 2 && P < nA;
#endif
#endif
const int n16u = n16 * NMT1, cP = acost(P, n16u), cA = acost(nA, n16u);
const int a0 = two ? aunit(b * cP / G, n16u) : aunit(b * cA / G, n16u);
const int a1 = two ? aunit((b + 1) * cP / G, n16u) : aunit((b + 1) * cA / G, n16u);
#if defined(WGATE) && !defined(WGATE1)
if (false) {
#else
if (a1 > a0) {
#endif
#ifdef MPASS
const int e = S.vord[a0 / NMm], mt = a0 % NMm;
#else
const int e = S.order[a0 / NMm], mt = a0 % NMm;
#endif
mbar_expect_tx(bars_s, STAGE);
tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * STAGE, STAGE, bars_s, l2_evict_first());
#ifdef EARLYARR
mbar_arrive(bars_s);
#endif
TRACE(111);
S.early = 1;
S.early_e = e;
S.early_mt = mt;
}
}
}
#endif
int incl = n;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t = __shfl_up_sync(FULL, incl, d);
if (lane >= d) incl += t;
}
S.off[lane] = incl - n;
if (lane == 31) S.off[NEXP] = incl;
S.ready1[lane] = 0;
S.ready2[lane] = 0;
#ifdef A16S
S.nche[lane] = n > 8 && n < WMIN ? 2 : 1;
#else
S.nche[lane] = 1;
#endif
__syncwarp();
#ifdef MPASS
if (lane < n_active) S.nche[S.order[lane]] = (S.cnt[S.order[lane]] + 7) >> 3;
__syncwarp();
#endif
#ifdef DBG_NOW
S.wp[lane] = 0;
S.wnv[lane] = 0;
S.wc[lane] = 0;
S.wqoff[lane] = 0;
S.xpre[lane] = 0;
S.wb[0][lane] = 0;
S.wb[1][lane] = 0;
const int nwe = 0;
if (lane == 31) {
S.xpre[NEXP] = 0;
S.wb[0][NEXP] = 0;
S.wb[1][NEXP] = 0;
S.nW[0] = 0;
S.nW[1] = 0;
S.nA[0] = n_a * NMT1;
S.nA[1] = n_a * NMT2;
S.n_active = n_active;
S.nwe = 0;
S.w13_ack = 0;
}
#else
const int ne = lane < n_active ? S.cnt[S.order[lane]] : 0;
const bool isw = ne >= WMIN;
const int nwe = __popc(__ballot_sync(FULL, isw));
int P = 0, nv = 0, cw = 0;
if (isw) {
P = (ne + WMAXN - 1) / WMAXN;
#ifdef WSTEP8
nv = max(16, ((ne + P - 1) / P + 7) / 8 * 8);
#else
nv = ((ne + P - 1) / P + 15) / 16 * 16;
#endif
cw = wcost(nv);
S.nche[S.order[lane]] = P;
}
if (p.wadapt) {
int nwu = P * (NMT1 / WMT);
#pragma unroll
for (int d = 16; d > 0; d >>= 1) nwu += __shfl_xor_sync(FULL, nwu, d);
if (isw && nwu < (int)gridDim.x) cw = cw * 3 / 2;
}
S.wp[lane] = P;
S.wnv[lane] = nv;
S.wc[lane] = cw;
{
const int bytes = P * nv * 8192, items = isw ? ne * 64 : 0;
int ib = bytes, ii = items;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int tb = __shfl_up_sync(FULL, ib, d), ti = __shfl_up_sync(FULL, ii, d);
if (lane >= d) { ib += tb; ii += ti; }
}
S.wqoff[lane] = ib - bytes;
S.xpre[lane] = ii - items;
if (lane == 31) S.xpre[NEXP] = ii;
}
const int u0 = (NMT1 / WMT) * P, u1 = (NMT2 / WMT) * P;
int i0 = u0, i1 = u1, c0 = u0 * cw, c1 = u1 * cw;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t0 = __shfl_up_sync(FULL, i0, d), t1 = __shfl_up_sync(FULL, i1, d);
if (lane >= d) { i0 += t0; i1 += t1; }
}
#pragma unroll
for (int d = 16; d > 0; d >>= 1) {
c0 += __shfl_xor_sync(FULL, c0, d);
c1 += __shfl_xor_sync(FULL, c1, d);
}
S.wb[0][lane] = i0 - u0;
S.wb[1][lane] = i1 - u1;
if (lane == 31) {
S.wb[0][NEXP] = i0;
S.wb[1][NEXP] = i1;
S.nW[0] = i0;
S.nW[1] = i1;
S.nA[0] = (n_active - nwe) * NMT1;
S.nA[1] = (n_active - nwe) * NMT2;
S.n_active = n_active;
S.nwe = nwe;
S.w13_ack = 0;
}
#endif
__syncwarp();
if (lane < 2) {
const int ph = lane, G = gridDim.x, b = blockIdx.x;
const int nW = S.nW[ph], nAll = S.nA[ph];
#ifdef NOPOOLW
const int D = nW > 0 ? 0 : min(nAll / 4, DQ_PER_CTA * G);
#else
const bool dq1_ = p.dq1 == 1 ? ph == 1 : (p.dq1 == 2 ? (ph == 1 && nW == 0) : false);
const int D = nW >= G ? 0 : min(nAll / 4, (dq1_ ? p.dq1pc : DQ_PER_CTA) * G);
#endif
#ifdef LPOOL
const int nAe_ = n_active - nwe, NMTf_ = ph == 0 ? NMT1 : NMT2;
const int lp_ = lpool_lp(D, nAe_, NMTf_), lg_ = lpool_lg(D, nAe_, NMTf_);
S.lp[ph] = lp_;
S.lg[ph] = lg_;
const int nA = nAe_ * (NMTf_ - lp_ - lg_);
S.dp[ph] = lg_ * nAe_;
S.nA[ph] = nA + S.dp[ph];
#else
const int nA = nAll - D;
S.dp[ph] = D;
#endif
int nwb = 0;
for (int r = 0; r * G < nW; r++)
if (r * G + (SNAKE_FLIP(r, ph) ? G - 1 - b : b) < nW) nwb = r + 1;
S.nwb[ph] = nwb;
{
int wf = 0;
if (ph == 0) {
wf = (p.wmix & 1) && nwb > 0 && b < G / 2;
} else if ((p.wmix & 2) && nwb > 0) {
wf = 1;
#pragma unroll 1
for (int kw = 0; kw < nwb && wf; kw++) {
const int i = kw * G + (SNAKE_FLIP(kw, 1) ? G - 1 - b : b);
const int o = wfind(S.wb[1], S.nwe, i);
#pragma unroll 1
for (int i0 = S.wb[0][o]; i0 < S.wb[0][o + 1]; i0++) {
const int r0 = i0 / G, c0 = SNAKE_FLIP(r0, 0) ? G - 1 - (i0 - r0 * G) : i0 - r0 * G;
if (c0 >= G / 2) { wf = 0; break; }
}
}
}
S.wf[ph] = wf;
}
if (nW == 0) {
S.a2[ph] = S.a3[ph] = 0;
#ifdef LPOOL
const int NMT = (ph == 0 ? NMT1 : NMT2) - S.lp[ph] - S.lg[ph];
#else
const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
const int P = (n_a - nwe + 1) / 2 * NMT;
if (S.rr) {
S.a0[ph] = 0;
S.a1[ph] = (nA - b + G - 1) / G;
#if defined(LPOOL) || defined(NOGRP2)
} else if (false) {
#elif defined(P1C)
} else if (n_active - nwe >= 2 && P < nA && ph == 0) {
#else
} else if (n_a - nwe >= 2 && P < nA) {
#endif
const int n16u = n16 * NMT, cP = acost(P, n16u), cA = acost(nA, n16u);
S.a0[ph] = aunit(b * cP / G, n16u);
S.a1[ph] = aunit((b + 1) * cP / G, n16u);
S.a2[ph] = aunit(cP + b * (cA - cP) / G, n16u);
S.a3[ph] = aunit(cP + (b + 1) * (cA - cP) / G, n16u);
} else {
const int n16u = n16 * NMT, cA = acost(nA, n16u);
S.a0[ph] = aunit(b * cA / G, n16u);
S.a1[ph] = aunit((b + 1) * cA / G, n16u);
}
S.rready[ph] = 1;
} else {
S.rready[ph] = 0;
}
}
}
__device__ void build_pairs(Sched& S, const Params& p, int warp, int lane) {
const int npairs = p.M * TOPK;
const int seg = ((npairs + NCW - 1) / NCW + 31) / 32 * 32;
const int beg = warp * seg, end = min(npairs, beg + seg);
S.wcnt[warp][lane] = 0;
__syncwarp();
for (int b = beg; b < end; b += 32) {
const int i = b + lane;
const int e = i < end ? S.eid[i] : NEXP;
const unsigned m = __match_any_sync(FULL, e);
if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[warp][e] += __popc(m);
__syncwarp();
}
asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
{
int base = S.off[lane];
for (int w = 0; w < warp; w++) base += S.wcnt[w][lane];
S.wpos[warp][lane] = base;
}
__syncwarp();
for (int b = beg; b < end; b += 32) {
const int i = b + lane;
const int e = i < end ? S.eid[i] : NEXP;
const unsigned m = __match_any_sync(FULL, e);
if (e < NEXP) {
const int rank = __popc(m & ((1u << lane) - 1));
S.pairs[S.wpos[warp][e] + rank] = (unsigned short)i;
}
__syncwarp();
if (e < NEXP && lane == __ffs(m) - 1) S.wpos[warp][e] += __popc(m);
__syncwarp();
}
asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}
__device__ void build_pairs7(Sched& S, const Params& p, int warp, int lane) {
const int npairs = p.M * TOPK, wi = warp - 1;
const int seg = ((npairs + NCW - 2) / (NCW - 1) + 31) / 32 * 32;
const int beg = wi * seg, end = min(npairs, beg + seg);
int off = S.cnt[lane];
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t = __shfl_up_sync(FULL, off, d);
if (lane >= d) off += t;
}
off -= S.cnt[lane];
S.wcnt[wi][lane] = 0;
__syncwarp();
#ifdef CMPCT
#pragma unroll 1
#endif
for (int b = beg; b < end; b += 32) {
const int i = b + lane;
const int e = i < end ? S.eid[i] : NEXP;
const unsigned m = __match_any_sync(FULL, e);
if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[wi][e] += __popc(m);
__syncwarp();
}
asm volatile("bar.sync 5, %0;" ::"n"((NCW - 1) * 32) : "memory");
{
int base = off;
#ifdef CMPCT
#pragma unroll 1
#endif
for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];
S.wpos[wi][lane] = base;
}
__syncwarp();
#ifdef CMPCT
#pragma unroll 1
#endif
for (int b = beg; b < end; b += 32) {
const int i = b + lane;
const int e = i < end ? S.eid[i] : NEXP;
const unsigned m = __match_any_sync(FULL, e);
if (e < NEXP) {
const int rank = __popc(m & ((1u << lane) - 1));
S.pairs[S.wpos[wi][e] + rank] = (unsigned short)i;
}
__syncwarp();
if (e < NEXP && lane == __ffs(m) - 1) S.wpos[wi][e] += __popc(m);
__syncwarp();
}
}
__device__ __forceinline__ int ld_acquire_cta_c(const int* p) {
int v;
asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
return v;
}
__device__ __forceinline__ int n_items(const Sched& S, int ph) {
while (!ld_acquire_cta_c(&S.rready[ph])) __nanosleep(32);
#ifdef FIRSTA
return (ph == 0 ? S.fa : 0) + S.nwb[ph] + S.a1[ph] - S.a0[ph] + S.a3[ph] - S.a2[ph];
#else
return S.nwb[ph] + S.a1[ph] - S.a0[ph] + S.a3[ph] - S.a2[ph];
#endif
}
__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {
const int G = gridDim.x, b = blockIdx.x;
d.stage = 0;
d.boff = 0;
const int n1 = S.a1[ph] - S.a0[ph], na = n1 + S.a3[ph] - S.a2[ph];
#ifdef DBG_NOW
if (false) {
const int kw = 0;
#else
const bool wfst = S.wf[ph];
const int nwk = S.nwb[ph];
const bool isw = wfst ? k < nwk : k >= na;
const int kw = wfst ? k : k - na;
if (wfst && !isw) k -= nwk;
if (isw) {
#endif
const int i = kw * G + (SNAKE_FLIP(kw, ph) ? G - 1 - b : b);
const int* wb = S.wb[ph];
const int o = wfind(wb, S.nwe, i);
const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o];
const int U = ph == 0 ? NMT1 / WMT : NMT2 / WMT;
#ifdef WPASSL2
const int r = i - wb[o], rb = r / P, ps = r - rb * P;
#else
const int r = i - wb[o], ps = r / U, rb = r - ps * U;
#endif
d.kind = 3 + ph;
d.e = e;
d.mt = WMT * rb;
d.col0 = ps * cnt / P;
d.ncols = (ps + 1) * cnt / P - d.col0;
d.nv = S.wnv[o];
d.boff = S.wqoff[o] + ps * d.nv * 8192;
} else {
#ifdef DBG_NOW
const int j = S.rr ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
#else
const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
#endif
#ifdef LPOOL
const int NMT = (ph == 0 ? NMT1 : NMT2) - S.lp[ph] - S.lg[ph];
#else
const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
const int oa = j / NMT;
const int e = AORD(S, oa);
d.kind = 1 + ph;
d.e = e;
d.mt = j - oa * NMT;
#ifdef MPASS
d.col0 = S.vcol[oa];
d.ncols = min(8, S.cnt[e] - d.col0);
#else
d.col0 = 0;
d.ncols = S.cnt[e];
#endif
d.nv = 0;
}
}
__device__ __forceinline__ void a_item(const Sched& S, int ph, int j, Desc& d) {
#ifdef LPOOL
const int NMTf = ph == 0 ? NMT1 : NMT2, lg = S.lg[ph], NMs = NMTf - S.lp[ph] - lg, j0 = S.nA[ph] - S.dp[ph];
if (j >= j0 && lg > 0) {
const int q = j - j0, oq = q / lg, e = S.order[S.nwe + oq];
d.kind = 1 + ph; d.e = e; d.mt = NMTf - lg + (q - oq * lg); d.col0 = 0; d.ncols = S.cnt[e]; d.nv = 0; d.stage = 0;
d.boff = 0;
return;
}
const int NMT = NMs;
#else
const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
const int oa = j / NMT;
const int e = AORD(S, oa);
d.kind = 1 + ph;
d.e = e;
d.mt = j - oa * NMT;
#ifdef MPASS
d.col0 = S.vcol[oa];
d.ncols = min(8, S.cnt[e] - d.col0);
#else
d.col0 = 0;
d.ncols = S.cnt[e];
#endif
d.nv = 0;
d.stage = 0;
d.boff = 0;
}
__device__ void producer(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s, const CUtensorMap* tm1,
const CUtensorMap* tm2) {
int n = 0;
const uint64_t pol = l2_evict_first();
auto emit = [&](Desc d, int ph) {
#ifdef DBG_NOW
constexpr bool w = false;
#else
const bool w = d.kind >= 3;
#endif
#ifdef DBG_L2SRC
const uint8_t* base = (ph == 0 ? p.w1 : p.w2) + (size_t)(d.mt % 32) * STAGE;
#else
const uint8_t* base = ph == 0 ? p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE : p.w2 + ((size_t)d.e * NMT2 + d.mt) * STAGE;
#endif
const int kg = w ? wkg(d.nv) : 1;
for (int st = 0; st < (w ? wstages(d.nv) : 1); st++, n++) {
const int slot = n % NSLOT;
const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
descb = bars_s + (2 * NSLOT + slot) * 8;
mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);
#ifdef DEPTHF
d.stage = st;
descs[slot] = d;
#ifdef CDRY
mbar_arrive_release(descb);
#else
mbar_arrive(descb);
#endif
#endif
#ifdef DEPTHF
#ifdef DEPTHF_ALL
if (!w && n >= DEPTHF) {
#elif defined(DEPTHF_W)
if (!w && S.nW[ph] > 0 && n >= DEPTHF) {
#else
if (!w && S.nW[ph] == 0 && n >= DEPTHF) {
#endif
const int m = n - DEPTHF;
mbar_wait_s(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
}
#endif
#ifndef DEPTHF
d.stage = st;
descs[slot] = d;
#ifdef CDRY
mbar_arrive_release(descb);
#else
mbar_arrive(descb);
#endif
#endif
const uint32_t dst = ring_s + slot * STAGE;
if (!w) {
mbar_expect_tx(full, STAGE);
tma_load_ef(dst, base, STAGE, full, pol);
} else {
mbar_expect_tx(full, WMT * GRAN);
#ifdef WPASSL2
tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full,
S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
#endif
}
}
};
for (int ph = 0; ph < 2; ph++) {
const int ni = n_items(S, ph);
const int k0 = ph == 0 ? S.first : 0;
n += k0;
for (int k = k0; k < ni; k++) {
Desc d;
get_item(S, ph, k, d);
emit(d, ph);
}
const int D = S.dp[ph], j0 = S.nA[ph] - D;
#ifdef PIPECLAIM
if (D > 0) {
int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
while (u < D) {
const int un = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
for (int q = u; q < min(u + DQ_GRAB, D); q++) {
Desc d;
a_item(S, ph, j0 + q, d);
emit(d, ph);
}
u = un;
}
}
#elif defined(PC1) || defined(PC01)
#ifdef PC01
if (D >= 4 * (int)gridDim.x) {
#else
if (ph == 1 && D >= 4 * (int)gridDim.x) {
#endif
int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
while (u < D) {
const int un = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
for (int q = u; q < min(u + DQ_GRAB, D); q++) {
Desc d;
a_item(S, ph, j0 + q, d);
emit(d, ph);
}
u = un;
}
} else {
while (D > 0) {
const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
if (u >= D) break;
for (int q = u; q < min(u + DQ_GRAB, D); q++) {
Desc d;
a_item(S, ph, j0 + q, d);
emit(d, ph);
}
}
}
#elif defined(DQ_SUB)
if (D > 0) {
const int s0 = (int)blockIdx.x * DQ_SUB / (int)gridDim.x;
for (int i = 0; i < DQ_SUB; i++) {
const int sg = (s0 + i) % DQ_SUB, lo = sg * D / DQ_SUB, hi = (sg + 1) * D / DQ_SUB;
for (;;) {
const int u = lo + atomicAdd(p.ctrl + S.cbase + C_DQS + 2 * sg + ph, DQ_GRAB);
if (u >= hi) break;
for (int q = u; q < min(u + DQ_GRAB, hi); q++) {
Desc d;
a_item(S, ph, j0 + q, d);
emit(d, ph);
}
}
}
}
#else
while (D > 0) {
const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
if (u >= D) break;
for (int q = u; q < min(u + DQ_GRAB, D); q++) {
Desc d;
a_item(S, ph, j0 + q, d);
emit(d, ph);
}
}
#endif
}
const int slot = n % NSLOT;
mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
descs[slot].kind = 0;
mbar_arrive_release(bars_s + (2 * NSLOT + slot) * 8);
mbar_arrive_release(bars_s + slot * 8);
}
__device__ __forceinline__ unsigned char* smem_dyn() {
extern __shared__ __align__(128) unsigned char smem_d[];
return smem_d;
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ void loader(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
bool xready = false;
int key_prev = -1;
#if defined(BSTAGE) && !defined(PBST) && !defined(STG2)
int bkey_prev = -1, bst_k = 0;
#endif
for (int n = 0;; n++) {
const int slot = n % NSLOT;
mbar_wait_s(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);
const Desc d = descs[slot];
if (d.kind == 0) {
mbar_arrive_lane0(bars_s + slot * 8, lane);
break;
}
#ifdef DBG_NOW
{
#else
if (d.kind < 3) {
#endif
#if defined(BSTAGE) && !defined(PBST) && !defined(STG2)
{
const int keyb = (d.kind << 24) | (d.e << 16) | d.col0;
if (keyb != bkey_prev) {
bkey_prev = keyb;
if (lane == 0 && d.ncols >= 1 && d.ncols <= NBST && !(d.kind == 1 && p.M == 1) &&
(bst_k == 0 || mbar_try(bars_s + (BAR_BST + 1) * 8, (bst_k - 1) & 1))) {
*reinterpret_cast<volatile int*>(&S.bst_k) = bst_k;
*reinterpret_cast<volatile int*>(&S.bst_n) = n;
const uint32_t dst = smem_u32(smem_dyn() + BST_OFF), fb = bars_s + BAR_BST * 8;
mbar_expect_tx(fb, d.ncols * HD * 2);
for (int r = 0; r < d.ncols; r++) {
const int pair = S.pairs[S.off[d.e] + d.col0 + r];
const __nv_bfloat16* row = d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + S.coff + (size_t)pair * HD;
tma_load(dst + r * HD * 2, row, HD * 2, fb);
}
bst_k++;
__threadfence_block();
}
__syncwarp();
}
}
#endif
#ifdef EARLYARR
if (n >= S.first)
#endif
mbar_arrive_lane0(bars_s + slot * 8, lane);
const int key = (d.kind << 24) | (d.e << 16) | d.col0;
if (key != key_prev) {
key_prev = key;
const int t = lane >> 2;
#ifdef MOE_FR
if (t < d.ncols && d.kind == 1) {
#else
if (t < d.ncols && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
#ifdef LTOUCH
}
#ifdef LTOUCHNC
if (d.ncols <= LT_MAXR) {
#else
if (d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {
const int r = i / (HD * 2 / 32), sct = i % (HD * 2 / 32);
const int pair = S.pairs[S.off[d.e] + d.col0 + r];
const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
: p.inter + S.coff + (size_t)pair * HD);
cp_async16_ca(smem_u32(S.tscr + lane), row + sct * 32);
}
asm volatile("cp.async.commit_group;" ::: "memory");
#else
const int pair = S.pairs[S.off[d.e] + d.col0 + t];
const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
: p.inter + S.coff + (size_t)pair * HD);
#pragma unroll
for (int q = 0; q < 16; q++) prefetch_l1(row + ((lane & 3) * 16 + q) * 128);
#endif
}
}
continue;
}
if (d.stage == 0 && lane == 0) {
const bool w13 = d.kind == 3;
if (!w13 || !xready) {
const int* ctr = w13 ? p.ctrl + S.cbase + C_XPREP : p.ctrl + S.cbase + C_CNT1 + d.e;
const int target = w13 ? (int)gridDim.x * XPREP_PER_CTA : NMT1 * S.nche[d.e];
int ns = 64;
while (ld_acquire(ctr) < target) {
__nanosleep(ns);
ns = min(ns * 2, 512);
}
fence_proxy_async_global();
if (w13 && !xready) TRACE(119);
if (w13) xready = true;
}
}
if (lane == 0) {
const uint32_t bytes = d.nv * 256 * wkg(d.nv);
#ifdef DBG_NOB
mbar_arrive_release(bars_s + slot * 8);
#else
mbar_expect_tx(bars_s + slot * 8, bytes);
tma_load(ring_s + slot * STAGE + wst(d.nv), (d.kind == 3 ? p.xp : p.ip) + d.boff + (size_t)d.stage * bytes,
bytes, bars_s + slot * 8);
#endif
}
__syncwarp();
}
}
__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
const int total = S.xpre[S.nwe];
const int nw = gridDim.x;
#pragma unroll 1
for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
const int i = base + lane;
if (i >= total) continue;
const int o = wfind(S.xpre, S.nwe, i);
const int r = i - S.xpre[o];
const int t = r >> 6, j = r & 63;
const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o], NV = S.wnv[o];
int ps = 0;
while ((ps + 1) * cnt / P <= t) ps++;
const int nn = t - ps * cnt / P;
const int pair = S.pairs[S.off[e] + t];
const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(pair >> 3) * HD + j * 64);
uint4 L[8];
#pragma unroll
for (int q = 0; q < 8; q++) L[q] = __ldg(src + q);
const int kg = wkg(NV), jj = j % (2 * kg);
uint8_t* dst = p.xp + S.wqoff[o] + (size_t)ps * NV * 8192 + (j / (2 * kg)) * NV * 256 * kg + (nn >> 3) * 256 + (nn & 7) * 16;
#pragma unroll
for (int s = 0; s < 4; s++)
#pragma unroll
for (int h = 0; h < 2; h++) {
const int w = 2 * (s & 1) + h;
uint4 v;
v.x = sel4(L[s >> 1], w);
v.y = sel4(L[2 + (s >> 1)], w);
v.z = sel4(L[4 + (s >> 1)], w);
v.w = sel4(L[6 + (s >> 1)], w);
*reinterpret_cast<uint4*>(dst + (4 * jj + s) * (NV / 8) * 256 + h * 128) = v;
}
}
}
__device__ void helper(const Params& p, Sched& S, int lane) {
#ifdef PACK7
if (false) {
#else
#ifdef DBG_NOW
if (false) {
#else
if (S.nwe > 0) {
#endif
#endif
asm volatile("bar.sync 3, %0;" ::"n"((NCW + 1) * 32) : "memory");
prepack_x(p, S, lane);
__syncwarp();
if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
if (lane == 0) TRACE(116);
}
const bool active = S.cnt[lane] > 0;
const int t1 = NMT1 * S.nche[lane];
bool done1 = !active;
const int npairs = p.M * TOPK, c = S.cpar, c2 = c ^ 1;
for (int i = blockIdx.x * 32 + lane; i < npairs; i += gridDim.x * 32) {
const int e = S.eid[i];
p.prevr[c * MAXPAIRS + i] = (uint8_t)(e < NEXP && S.cnt[e] >= WMIN ? e + 64 : e);
}
if (blockIdx.x == 0 && lane == 0) p.ctrl[C_PREVN + c] = npairs;
const int np2 = ld_relaxed(p.ctrl + C_PREVN + c2);
int pc = blockIdx.x;
unsigned todo = 0, wmask = 0;
const unsigned long long t_clear = gtime() + CLR_DELAY_NS;
bool clr_done = np2 <= (int)blockIdx.x;
#ifdef HTOUCH
int te0 = -1, te1 = -1;
if (S.nW[1] == 0 && ld_acquire_cta_c(&S.rready[1])) {
#ifdef LPOOL
if (S.a1[1] > S.a0[1]) te0 = S.order[S.nwe + S.a0[1] / (NMT2 - S.lp[1] - S.lg[1])];
#else
if (S.a1[1] > S.a0[1]) te0 = AORD(S, S.a0[1] / NMT2);
if (S.a3[1] > S.a2[1]) te1 = AORD(S, S.a2[1] / NMT2);
#endif
}
auto touch = [&](int e) {
const int nc = min(S.cnt[e], 3), base = S.off[e];
for (int t = 0; t < nc; t++) {
const char* row = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)S.pairs[base + t] * HD);
#pragma unroll 4
for (int k = lane; k < HD * 2 / 32; k += 32) cp_async16_ca(smem_u32(S.tscr + lane), row + k * 32);
}
asm volatile("cp.async.commit_group;" ::: "memory");
};
#endif
for (;;) {
if (!clr_done && gtime() >= t_clear) {
if (todo == 0) {
const int q = pc + lane * (int)gridDim.x;
const int v = q < np2 ? p.prevr[c2 * MAXPAIRS + q] : NEXP;
todo = __ballot_sync(FULL, (v & 63) < NEXP);
wmask = __ballot_sync(FULL, v >= 64);
if (todo == 0) {
pc += 32 * gridDim.x;
clr_done = pc >= np2;
}
}
if (todo != 0) {
const int l = __ffs(todo) - 1;
todo &= todo - 1;
const size_t row = (size_t)c2 * CROWS + (size_t)(pc + l * (int)gridDim.x) * HD;
uint4* zr = reinterpret_cast<uint4*>(p.zbuf + row);
uint4* ir = reinterpret_cast<uint4*>(p.inter + row);
const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
const bool aexp = !(wmask >> l & 1);
#pragma unroll 4
for (int k = lane; k < HD / 8; k += 32) {
#ifdef DBG_NOCLR
if (sv.x == 0x12345u) zr[k] = sv;
#elif defined(CLRNA)
asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(zr + k), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w) : "memory");
if (aexp) asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ir + k), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w) : "memory");
#else
zr[k] = sv;
if (aexp) ir[k] = sv;
#endif
}
if (todo == 0) {
pc += 32 * gridDim.x;
clr_done = pc >= np2;
}
}
}
if (!done1 && ld_relaxed(p.ctrl + S.cbase + C_CNT1 + lane) >= t1) {
*reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
done1 = true;
}
#ifdef HTOUCH
#ifdef HTLATE
if (te0 >= 0 && __shfl_sync(FULL, done1, te0) && *reinterpret_cast<volatile int*>(&S.p0end)) { touch(te0); te0 = -1; }
#else
if (te0 >= 0 && __shfl_sync(FULL, done1, te0)) { touch(te0); te0 = -1; }
#endif
if (te1 >= 0 && __shfl_sync(FULL, done1, te1)) { touch(te1); te1 = -1; }
#endif
#ifdef STG2
if (__all_sync(FULL, done1) && clr_done && stg_done) break;
#else
if (__all_sync(FULL, done1) && clr_done) break;
#endif
#ifdef MOE_FR
__nanosleep(64);
#else
__nanosleep(200);
#endif
}
}
__device__ __forceinline__ void load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
uint4 (&bq)[8][2]) {
const int g = lane >> 2, c = lane & 3;
const int kbase = warp * 512 + 16 * c;
const bool valid = g < d.ncols;
const int pair = valid ? (int)S.pairs[S.off[d.e] + d.col0 + g] : 0;
if (d.kind == 1) {
const __nv_bfloat16* src = p.x + (size_t)(pair >> 3) * HD + kbase;
#pragma unroll
for (int j = 0; j < 8; j++) {
bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
}
} else {
const __nv_bfloat16* src = p.inter + S.coff + (size_t)pair * HD + kbase;
#ifdef NOCNT
if (false) {
#else
if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) {
#endif
if (lane == 0) {
const int target = NMT1 * S.nche[d.e];
int ns = 32;
while (ld_relaxed(p.ctrl + S.cbase + C_CNT1 + d.e) < target) {
__nanosleep(ns);
ns = min(ns * 2, 256);
}
}
__syncwarp();
}
int ns = 64;
for (;;) {
bool stale = false;
#pragma unroll
for (int j = 0; j < 8; j++) {
#ifdef MOE_FR
if (false) {
#else
if (ns == 64) {
#endif
#ifdef W2NC
bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
#else
bq[j][0] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
bq[j][1] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
#endif
} else {
bq[j][0] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
bq[j][1] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
}
stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
}
if (!__any_sync(FULL, stale)) break;
#ifdef MOE_FR
if (++tries > 4) __nanosleep(32);
#else
__nanosleep(ns);
ns = min(ns * 2, 512);
#endif
}
}
}
__device__ __forceinline__ void prefetch_b(const Params& p, Sched& S, const Desc& d, int warp, int lane) {
const int g = lane >> 2, c = lane & 3;
if (g >= d.ncols) return;
const int pair = (int)S.pairs[S.off[d.e] + d.col0 + g];
const __nv_bfloat16* src;
if (d.kind == 1) {
src = p.x + (size_t)(pair >> 3) * HD;
} else {
if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) return;
src = p.inter + S.coff + (size_t)pair * HD;
}
src += warp * 512 + c * 128;
prefetch_l1(src);
prefetch_l1(src + 64);
}
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
float (&acc)[4]) {
const unsigned char* piece = st_smem + warp * 4 * GRAN;
float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef MOENEW
const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays one IMAD)
#endif
#pragma unroll
for (int G = 0; G < 4; G++) {
const unsigned char* gr = piece + G * GRAN;
const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
const int j = 2 * G + jj;
const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
#ifdef MOENEW
const uint32_t Sp = scale2p(sw, jj * 2, k16);
#else
const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#endif
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t a0, a1, a2, a3;
#ifdef MOENEW
dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif
const uint4& b = bq[j][s >> 1];
mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
}
}
}
#pragma unroll
for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}
__device__ __forceinline__ void st_na_b16(__nv_bfloat16* a, __nv_bfloat16 v) {
asm volatile("st.global.L1::no_allocate.b16 [%0], %1;" ::"l"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
}
__device__ __forceinline__ void epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {
const int g = lane >> 2, c = lane & 3;
const int base = S.off[d.e] + d.col0;
const int ca = 2 * c, cb = ca + 1;
#ifdef ALLT
const bool allt = d.kind == 1 && p.M <= 8 && d.ncols > 0;
const int pa = allt ? (int)S.tp[d.e][ca] : ca < d.ncols ? (int)S.pairs[base + min(ca, d.ncols - 1)] : ZSCR;
const int pb = allt ? (int)S.tp[d.e][cb] : cb < d.ncols ? (int)S.pairs[base + min(cb, d.ncols - 1)] : ZSCR;
#else
const int pa = ca < d.ncols ? (int)S.pairs[base + min(ca, d.ncols - 1)] : ZSCR;
const int pb = cb < d.ncols ? (int)S.pairs[base + min(cb, d.ncols - 1)] : ZSCR;
#endif
if (d.kind == 1) {
const float gsc = S.gs1[d.e];
const int f = 8 * d.mt + g;
const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;
__nv_bfloat16* inter = p.inter + S.coff;
#ifdef INA
st_na_b16(inter + (size_t)pa * HD + f, to_bf16(ga / (1.f + __expf(-ga)) * ua));
st_na_b16(inter + (size_t)pb * HD + f, to_bf16(gb / (1.f + __expf(-gb)) * ub));
#else
inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
#endif
} else {
const float gsc = S.gs2[d.e];
const int f0 = 16 * d.mt + g, f1 = f0 + 8;
const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;
__nv_bfloat16* zbuf = p.zbuf + S.coff;
#ifdef ZNA
st_na_b16(zbuf + (size_t)pa * HD + f0, to_bf16(v[0] * w0));
st_na_b16(zbuf + (size_t)pa * HD + f1, to_bf16(v[2] * w1));
st_na_b16(zbuf + (size_t)pb * HD + f0, to_bf16(v[1] * w0));
st_na_b16(zbuf + (size_t)pb * HD + f1, to_bf16(v[3] * w1));
#else
zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
#endif
}
__syncwarp();
if (lane == 0 && d.ncols > 0) atomicAdd(p.ctrl + S.cbase + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);
}
template <int NV>
__device__ __forceinline__ void epilogue_w(const Params& p, const Sched& S, const Desc& d, const float* acc, int mt,
int lane) {
const int g = lane >> 2, c = lane & 3;
const int base = S.off[d.e] + d.col0;
if (d.kind == 3) {
const float gsc = S.gs1[d.e];
constexpr int KST = 128 * wkg(NV);
const int f = 8 * mt + g, k = f % KST;
uint8_t* tile = p.ip + d.boff + (size_t)(f / KST) * NV * 2 * KST + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2;
const int ks = 4 * (k >> 6) + (k >> 2 & 3);
#pragma unroll
for (int j = 0; j < NV / 8; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
const int col = 8 * j + 2 * c + h;
const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
*reinterpret_cast<__nv_bfloat16*>(tile + (ks * (NV / 8) + (col >> 3)) * 256 + (col & 7) * 16) =
__float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
}
}
} else {
const float gsc = S.gs2[d.e];
const int f = 16 * mt + g;
const float w0 = S.postw[f] * gsc, w1 = S.postw[f + 8] * gsc;
#pragma unroll
for (int j = 0; j < NV / 8; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
const int col = 8 * j + 2 * c + h;
const size_t row = (size_t)(col < d.ncols ? (int)S.pairs[base + min(col, d.ncols - 1)] : ZSCR) * HD;
p.zbuf[S.coff + row + f] = to_bf16(acc[4 * j + h] * w0);
p.zbuf[S.coff + row + f + 8] = to_bf16(acc[4 * j + 2 + h] * w1);
}
}
}
}
template <int NV>
__device__ __forceinline__ void epilogue_w13s(const Sched& S, const Desc& d, const float* acc, int mtl, unsigned char* T,
int lane) {
const int g = lane >> 2, c = lane & 3;
const float gsc = S.gs1[d.e];
const int k = 8 * mtl + g;
unsigned char* tile = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2;
const int ks = 4 * (k >> 6) + (k >> 2 & 3);
#pragma unroll
for (int j = 0; j < NV / 8; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
const int col = 8 * j + 2 * c + h;
const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
*reinterpret_cast<__nv_bfloat16*>(tile + (ks * (NV / 8) + (col >> 3)) * 256 + (col & 7) * 16) =
__float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
}
}
}
#ifdef WCE
template <int NV>
__device__ __forceinline__ void epilogue_w13c(const Sched& S, const Desc& d, float (&acc)[NV / 2], int mtl,
unsigned char* T, int lane) {
const int g = lane >> 2, c = lane & 3;
const float gsc = S.gs1[d.e];
const int k = 8 * mtl + g;
const int ks = 4 * (k >> 6) + (k >> 2 & 3);
unsigned char* ptr = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2 + ks * (NV / 8) * 256 + 2 * c * 16;
#pragma unroll 1
for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
for (int q = 0; q < 2; q++) {
if constexpr ((NV / 8) % 2 == 1) { if (j + q >= NV / 8) break; }
#pragma unroll
for (int h = 0; h < 2; h++) {
const float ga = acc[4 * q + h] * gsc, ua = acc[4 * q + 2 + h] * gsc;
*reinterpret_cast<__nv_bfloat16*>(ptr + (j + q) * 256 + h * 16) = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
}
}
#pragma unroll
for (int i = 0; i < NV / 2 - 8; i++) acc[i] = acc[i + 8];
}
}
template <int NV>
__device__ __forceinline__ void epilogue_wc(const Params& p, const Sched& S, const Desc& d, float (&acc)[NV / 2], int mt,
int lane) {
const int g = lane >> 2, c = lane & 3;
const int base = S.off[d.e] + d.col0;
const float gsc = S.gs2[d.e];
const int f = 16 * mt + g;
const float w0 = S.postw[f] * gsc, w1 = S.postw[f + 8] * gsc;
__nv_bfloat16* zb = p.zbuf + S.coff + f;
#pragma unroll 1
for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
for (int q = 0; q < 2; q++) {
if constexpr ((NV / 8) % 2 == 1) { if (j + q >= NV / 8) break; }
#pragma unroll
for (int h = 0; h < 2; h++) {
const int col = 8 * (j + q) + 2 * c + h;
const size_t row = (size_t)(col < d.ncols ? (int)S.pairs[base + min(col, d.ncols - 1)] : ZSCR) * HD;
zb[row] = to_bf16(acc[4 * q + h] * w0);
zb[row + 8] = to_bf16(acc[4 * q + 2 + h] * w1);
}
}
#pragma unroll
for (int i = 0; i < NV / 2 - 8; i++) acc[i] = acc[i + 8];
}
}
#endif
#define STAG_A_NS 450
#define STAG_W_NS 350
template <int NV>
__device__ __forceinline__ void run_w(const Params& p, const Sched& S, const Desc& d, const unsigned char* ring,
uint32_t ring_s, uint32_t bars_s, int n0, int warp, int lane, float4* part, int na) {
float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
constexpr int NST = wstages(NV);
#if defined(MOE_TRACE) && defined(MOE_WT)
if (warp == 0 && lane == 0 && !S.wtr) TRACEV(92, NV);
#endif
const int wg = warp >> 2, wi = warp & 3;
const int m0 = 8 * wg + wi, m1 = m0 + 4;
#ifdef MOE_PD
auto stage = [&](int st) {
const int n = n0 + st, slot = n % NSLOT;
#ifdef MOE_TRACE
#ifndef MOE_IT
if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(70 + 2 * st);
#endif
#endif
mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#ifdef MOE_TRACE
if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#ifndef MOE_IT
if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(71 + 2 * st);
#endif
#endif
const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
uint4 qa[2], qb[2];
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
}
constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += GS) {
uint32_t A[GS][8];
#pragma unroll
for (int u = 0; u < GS; u++) {
dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
}
wg_fence();
#pragma unroll
for (int u = 0; u < GS; u++) {
const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
}
wg_commit();
wg_wait<1>();
}
}
};
#pragma unroll 1
for (int st = 0; st < NST; st += 2) {
stage(st);
stage(st + 1);
wg_wait<0>();
mbar_arrive_lane0(bars_s + (NSLOT + (n0 + st) % NSLOT) * 8, lane);
mbar_arrive_lane0(bars_s + (NSLOT + (n0 + st + 1) % NSLOT) * 8, lane);
}
#elif defined(MOE_ROT)
int slot = n0 % NSLOT;
mbar_wait(bars_s + slot * 8, (n0 / NSLOT) & 1);
uint32_t sa = *reinterpret_cast<const uint32_t*>(ring + slot * STAGE + m0 * GRAN + 1024 + lane * 4);
uint32_t sb = *reinterpret_cast<const uint32_t*>(ring + slot * STAGE + m1 * GRAN + 1024 + lane * 4);
uint4 qa[2], qb[2];
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
qa[jj] = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m0 * GRAN + jj * 512 + lane * 16);
qb[jj] = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m1 * GRAN + jj * 512 + lane * 16);
}
#pragma unroll 1
for (int st = 0; st < NST; st++) {
const int n = n0 + st;
const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
#ifdef MOE_GS2
constexpr int GS = 2;
#else
constexpr int GS = NV >= 48 ? 2 : 4;
#endif
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += GS) {
uint32_t A[GS][8];
#pragma unroll
for (int u = 0; u < GS; u++) {
dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
}
wg_fence();
#pragma unroll
for (int u = 0; u < GS; u++) {
const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
}
wg_commit();
wg_wait<1>();
}
}
const int slot_n = (n + 1) % NSLOT;
if (st + 1 < NST) {
mbar_wait(bars_s + slot_n * 8, ((n + 1) / NSLOT) & 1);
sa = *reinterpret_cast<const uint32_t*>(ring + slot_n * STAGE + m0 * GRAN + 1024 + lane * 4);
sb = *reinterpret_cast<const uint32_t*>(ring + slot_n * STAGE + m1 * GRAN + 1024 + lane * 4);
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
qa[jj] = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m0 * GRAN + jj * 512 + lane * 16);
qb[jj] = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m1 * GRAN + jj * 512 + lane * 16);
}
}
wg_wait<0>();
mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
slot = slot_n;
}
#else
#pragma unroll 1
for (int st = 0; st < NST; st++) {
const int n = n0 + st, slot = n % NSLOT;
#ifdef WPROBE
if (!probe_ok) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
probe_ok = false;
#else
mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#endif
const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
uint4 qa[2], qb[2];
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
}
#ifdef WMMA16
if constexpr (NV == 16) {
const uint32_t tb = ring_s + slot * STAGE + wst(NV) + (lane >> 4) * 256 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t A[8], b0, b1, b2, b3;
ldsm_x4w(tb + (4 * jj + s) * (NV / 8) * 256, b0, b1, b2, b3);
dequant(sel4(qa[jj], s), Sga, Sha, A[0], A[1], A[2], A[3]);
dequant(sel4(qb[jj], s), Sgb, Shb, A[4], A[5], A[6], A[7]);
mma16816(acc0, A[0], A[1], A[2], A[3], b0, b1);
mma16816(acc0 + 4, A[0], A[1], A[2], A[3], b2, b3);
mma16816(acc1, A[4], A[5], A[6], A[7], b0, b1);
mma16816(acc1 + 4, A[4], A[5], A[6], A[7], b2, b3);
}
}
mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
continue;
}
#endif
constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += GS) {
uint32_t A[GS][8];
#pragma unroll
for (int u = 0; u < GS; u++) {
dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
}
wg_fence();
#pragma unroll
for (int u = 0; u < GS; u++) {
const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
}
wg_commit();
wg_wait<1>();
}
}
wg_wait<0>();
mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
}
#endif
if (d.kind == 3) {
#pragma unroll
for (int i = 1; i <= NPART; i++) {
const int k = na - i;
if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
}
unsigned char* T = reinterpret_cast<unsigned char*>(part);
#ifdef WCE
epilogue_w13c<NV>(S, d, acc0, m0, T, lane);
epilogue_w13c<NV>(S, d, acc1, m1, T, lane);
#else
epilogue_w13s<NV>(S, d, acc0, m0, T, lane);
epilogue_w13s<NV>(S, d, acc1, m1, T, lane);
#endif
asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
const uint4* src = reinterpret_cast<const uint4*>(T);
uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT) * NV * 256);
#pragma unroll
#ifdef WSTEP8
for (int i = warp * 32 + lane; i < NV * 16; i += NCW * 32) dst[i] = src[i];
#else
for (int i = 0; i < NV / 16; i++) dst[i * NCW * 32 + warp * 32 + lane] = src[i * NCW * 32 + warp * 32 + lane];
#endif
asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
} else {
#ifdef WCE
epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
#else
epilogue_w<NV>(p, S, d, acc0, d.mt + m0, lane);
epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);
#endif
}
}
__device__ __forceinline__ void post(Sched& S, float4* part, uint32_t bars_s, int na, const Desc& d, const float* acc,
int warp, int lane) {
const int b = na % NPART;
const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
if (acc != nullptr) part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
if (warp == 0 && lane == 0) S.pdesc[b] = d;
__syncwarp();
if (lane == 0) mbar_arrive_release(pfull);
}
__device__ void consumer(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring, uint32_t ring_s,
float4* part, uint32_t bars_s, int warp, int lane) {
int n = 0, na = 0, nw13 = 0;
for (;;) {
int slot = n % NSLOT;
Desc d;
{
mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
d = descs[slot];
}
if (d.kind == 0) break;
if (d.kind <= 2) {
uint4 bq[8][2];
#ifdef EDISP
int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;
#else
int key_prev = -1, tok_prev = -2;
#endif
for (;;) {
#ifdef DBG_ONEB
const int key = d.kind << 24;
#else
const int key = (d.kind << 24) | (d.e << 16) | d.col0;
#endif
if (key != key_prev) {
#ifdef A16S
const int tok = d.kind == 1 && d.ncols <= 8 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -2 - (d.ncols > 8);
#elif defined(ALLT)
const int tok = d.kind == 1 && p.M <= 8 ? ((lane >> 2) < p.M ? (lane >> 2) : -1)
: d.kind == 1 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -1;
#else
const int tok = d.kind == 1 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -1;
#endif
#ifdef A16S
if (!(d.kind == 1 && d.ncols <= 8 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#else
#if defined(DBG_B3) || defined(DBG_B3X)
#ifdef DBG_B3X
if (d.kind == 1) {
#else
if (d.kind == 2) {
#endif
load_b(p, S, d, warp, lane, bq);
uint32_t sink_ = 0;
#pragma unroll
for (int j = 0; j < 8; j++) sink_ |= bq[j][0].x | bq[j][1].w;
if (sink_ == 0x7fffffffu) S.tscr[lane].x = sink_;
it2_b0 = gtime();
}
#endif
if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
key_prev = key;
tok_prev = tok;
}
float acc[4] = {0.f, 0.f, 0.f, 0.f};
stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
post(S, part, bars_s, na++, d, acc, warp, lane);
n++;
slot = n % NSLOT;
mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
d = descs[slot];
if (d.kind == 0 || d.kind > 2) break;
}
if (d.kind == 0) break;
}
#ifndef DBG_NOW
switch (d.nv) {
case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#if !defined(WMAX_NV) || WMAX_NV > 16
#ifdef WSTEP8
case 24: run_w<24>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
#if !defined(WMAX_NV) || WMAX_NV > 32
#ifdef WSTEP8
case 40: run_w<40>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
case 56: run_w<56>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
case 72: run_w<72>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#else
default: asm volatile("trap;"); break;
#endif
}
#endif
n += wstages(d.nv);
if (d.kind == 3) {
while (*reinterpret_cast<volatile int*>(&S.w13_ack) < nw13) __nanosleep(32);
nw13++;
asm volatile("bar.arrive 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
}
post(S, part, bars_s, na++, d, nullptr, warp, lane);
}
Desc stop;
stop.kind = 0;
post(S, part, bars_s, na, stop, nullptr, warp, lane);
}
__device__ void reducer(const Params& p, Sched& S, float4* part, uint32_t bars_s, int lane) {
#ifndef DBG_NOW
if (S.nW[1] > 0) cta_range(S, 1, lane);
#endif
for (int n = -2;; n++) {
const int b = (n + NPART) % NPART;
const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
if (n >= 0) mbar_wait_s(pfull, (n / NPART) & 1);
Desc d;
if (n >= 0) {
d = S.pdesc[b];
} else {
d.kind = n == -2 ? 2 : 1; d.e = 0; d.mt = 0; d.col0 = 0; d.ncols = 0; d.nv = 0; d.stage = 0; d.boff = 0;
}
if (d.kind == 0) {
if (lane == 0) TRACE(4);
break;
}
#ifdef DBG_NOW
if (true) {
#else
if (d.kind <= 2) {
#endif
float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int w = 0; w < NCW; w++) {
const float4 t = part[(b * NCW + w) * 32 + lane];
v[0] += t.x; v[1] += t.y; v[2] += t.z; v[3] += t.w;
}
__syncwarp();
if (lane == 0 && n >= 0) mbar_arrive(pempty);
epilogue(p, S, d, lane, v);
} else {
if (d.kind == 3) {
asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
if (lane == 0) {
__threadfence();
atomicAdd(p.ctrl + S.cbase + C_CNT1 + d.e, WMT);
*reinterpret_cast<volatile int*>(&S.w13_ack) = S.w13_ack + 1;
}
} else if (lane == 0) {
atomicAdd(p.ctrl + S.cbase + C_CNT2 + d.e, WMT);
}
__syncwarp();
if (lane == 0) mbar_arrive(pempty);
}
}
}
__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
constexpr int FPW = HD / NCW;
const int f = warp * FPW + lane * 16;
uint4* stage = reinterpret_cast<uint4*>(ring) + (size_t)warp * TOPK * 64;
if ((int)blockIdx.x < p.M) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
int it = 0;
for (int t = blockIdx.x; t < p.M; t += gridDim.x, it++) {
const int e = lane < TOPK ? (int)S.eid[t * TOPK + lane] : NEXP;
const unsigned okm = __ballot_sync(FULL, e < NEXP);
if (it == 0 && warp == 0 && lane == 0) TRACE(126);
const uint4* zb = reinterpret_cast<const uint4*>(p.zbuf + S.coff + (size_t)t * TOPK * HD + f);
#pragma unroll 1
for (unsigned m = okm; m; m &= m - 1) {
const int r = __ffs(m) - 1;
cp_async16(smem_u32(stage + (r * 32 + lane) * 2), zb + (size_t)r * (HD / 8));
cp_async16(smem_u32(stage + (r * 32 + lane) * 2 + 1), zb + (size_t)r * (HD / 8) + 1);
}
asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
float* cred = S.cred[it & 1][warp];
#pragma unroll 1
for (unsigned m = okm; m; m &= m - 1) {
const int r = __ffs(m) - 1;
uint4 z0 = stage[(r * 32 + lane) * 2], z1 = stage[(r * 32 + lane) * 2 + 1];
for (int ns = 32; __any_sync(FULL, has_sent4(z0) | has_sent4(z1)); ns = min(ns * 2, 128)) {
__nanosleep(ns);
z0 = __ldcg(zb + (size_t)r * (HD / 8));
z1 = __ldcg(zb + (size_t)r * (HD / 8) + 1);
stage[(r * 32 + lane) * 2] = z0;
stage[(r * 32 + lane) * 2 + 1] = z1;
}
const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
float s = 0.f;
#pragma unroll
for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }
zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }
#pragma unroll
for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
if (lane == 0) cred[r] = s;
}
if (it == 0 && warp == 0 && lane == 0) TRACE(127);
asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
float coef = 0.f;
if (okm >> lane & 1) {
float tot = 0.f;
#pragma unroll
for (int ww = 0; ww < NCW; ww++) tot += S.cred[it & 1][ww][lane];
coef = (it < 8 ? S.ctopw[it * TOPK + lane] : __ldg(p.topw + t * TOPK + lane)) * rsqrtf(tot * (1.f / HD) + 1e-8f);
}
float o[16];
#pragma unroll
for (int q = 0; q < 16; q++) o[q] = 0.f;
#pragma unroll 1
for (unsigned m = okm; m; m &= m - 1) {
const int r = __ffs(m) - 1;
const float cf = __shfl_sync(FULL, coef, r);
const uint4 z[2] = {stage[(r * 32 + lane) * 2], stage[(r * 32 + lane) * 2 + 1]};
const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(z);
#pragma unroll
for (int q = 0; q < 8; q++) {
const float2 a = __bfloat1622float2(zz[q]);
o[2 * q] += cf * a.x;
o[2 * q + 1] += cf * a.y;
}
}
uint4 ov[2];
__nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
for (int q = 0; q < 8; q++) oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
op[0] = ov[0];
op[1] = ov[1];
}
}
__device__ __forceinline__ void warp0_schedule(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s,
int lane) {
build_order(S, lane, p, ring_s, bars_s);
__syncwarp();
#ifndef DBG_NOW
#ifdef CR1
if (S.nW[0] > 0) cta_range(S, 0, lane);
#else
if (S.nW[0] > 0) cta_range_body(S, 0, lane);
#endif
#endif
if (lane == 0) {
S.first = 0;
#ifdef WFIRST
if (S.a1[0] > S.a0[0] && S.nwb[0] == 0) {
#elif defined(FIRSTA)
if (S.fa || S.a1[0] > S.a0[0]) {
#else
if (S.a1[0] > S.a0[0] && !S.wf[0]) {
#endif
Desc d;
get_item(S, 0, 0, d);
descs[0] = d;
#ifdef CDRY
mbar_arrive_release(bars_s + (2 * NSLOT) * 8);
#else
mbar_arrive(bars_s + (2 * NSLOT) * 8);
#endif
#if defined(WGATE) && !defined(WGATE1)
if (false) {
#else
if (!S.early) {
#endif
TRACE(115);
mbar_expect_tx(bars_s, STAGE);
tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE, STAGE, bars_s, l2_evict_first());
#ifdef EARLYARR
mbar_arrive(bars_s);
#endif
}
S.first = 1;
#ifdef EARLY2
if (S.nW[0] == 0 && n_items(S, 0) > 1) {
Desc d1;
get_item(S, 0, 1, d1);
descs[1] = d1;
#ifdef CDRY
mbar_arrive_release(bars_s + (2 * NSLOT + 1) * 8);
#else
mbar_arrive(bars_s + (2 * NSLOT + 1) * 8);
#endif
#ifndef WGATE
mbar_expect_tx(bars_s + 8, STAGE);
tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)d1.e * NMT1 + d1.mt) * STAGE, STAGE, bars_s + 8, l2_evict_first());
#endif
#ifdef EARLYARR
mbar_arrive(bars_s + 8);
#endif
S.first = 2;
}
#endif
}
}
}
__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
const __grid_constant__ CUtensorMap tm2) {
extern __shared__ __align__(128) unsigned char smem[];
unsigned char* ring = smem + RING_OFF;
float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
if (tid == 0) { TRACE(0); TRACEV(124, clock64()); }
const int npairs = p.M * TOPK;
const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
const int lstart = __ldg(p.ls_ptr);
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifdef IDS8
constexpr int NIDV = 8;
#else
constexpr int NIDV = 4;
#endif
int idv[NIDV];
#pragma unroll
for (int u = 0; u < NIDV; u++) {
const int i = tid + u * NTHREADS;
idv[u] = i < npairs ? __ldg(p.ids + i) : 0;
}
if (tid == 0) {
for (int s = 0; s < NSLOT; s++) {
mbar_init(bars_s + s * 8, 2);
mbar_init(bars_s + (NSLOT + s) * 8, NCW);
mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
}
for (int b = 0; b < NPART; b++) {
mbar_init(bars_s + (4 * NSLOT + b) * 8, NCW);
mbar_init(bars_s + (4 * NSLOT + NPART + b) * 8, 1);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if (tid < NEXP) S.cnt[tid] = 0;
if (tid == 0) { S.rr = p.rr; S.wtr = 0; S.early = 0; S.pdone = 0; S.gate = 0; S.gatecnt = 0; S.p0end = 0; S.prdone = 0; S.cdone = 0; S.bst_n = -1; S.bst_k = 0; S.bst_tag = -1; S.cons_key = -1; }
__syncthreads();
#pragma unroll
for (int u = 0; u < NIDV; u++) {
const int i = tid + u * NTHREADS;
const int le = idv[u] - lstart;
if (i < npairs) S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
}
#pragma unroll 1
for (int i = tid + NIDV * NTHREADS; i < npairs; i += NTHREADS) {
const int le = __ldg(p.ids + i) - lstart;
S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
}
if (tid == 0) {
S.cpar = (int)(gen / gridDim.x & 1u);
S.cbase = CSET0 + CSET * S.cpar;
S.coff = (size_t)S.cpar * CROWS;
}
__syncthreads();
if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;
#ifdef CMPCT
#pragma unroll 1
#endif
for (int b = warp * 32; b < npairs; b += NTHREADS) {
const int i = b + lane;
const int e = i < npairs ? S.eid[i] : NEXP;
const unsigned m = __match_any_sync(FULL, e);
if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
}
__syncthreads();
#ifdef EDISP
if (warp >= NCW) {
#ifndef EDISP4
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
#endif
{
const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
const char* xb = reinterpret_cast<const char*>(p.x);
for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - NCW * 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
o += (size_t)(4 * 32) * 128)
prefetch_l2(xb + o);
}
while (!ld_acquire_cta_c(&S.pdone)) __nanosleep(64);
if (warp == W_PROD) {
if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
__syncwarp();
} else if (warp == W_HELP) {
helper(p, S, lane);
} else if (warp == W_RED) {
reducer(p, S, part, bars_s, lane);
} else {
loader(p, S, descs, ring_s, bars_s, lane);
}
} else {
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
if (warp == 0) {
warp0_schedule(p, S, descs, ring_s, bars_s, lane);
__syncwarp();
if (lane == 0) st_release_cta(&S.pdone, 1);
if (lane == 0) TRACE(1);
#ifdef EDISP4
while (!ld_acquire_cta_c(&S.prdone) || !ld_acquire_cta_c(&S.cdone)) __nanosleep(32);
#endif
#ifndef PACK7
if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");
#endif
asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
if (lane == 0) TRACE(113);
}
consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
if (warp == 0 && lane == 0) TRACE(5);
#ifndef DBG_NOCOMBINE
combine(p, S, ring, warp, lane);
#endif
if (warp == 0 && lane == 0) TRACE(6);
}
#else
if (warp != 0) {
if (warp < NCW) {
for (int i = tid - 32; i < HD / 4; i += NCW * 32 - 32) cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
if (tid - 32 < NEXP) {
cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + tid - 32);
cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + tid - 32);
}
for (int i = tid - 32; i < 8 * TOPK; i += NCW * 32 - 32) {
const int t = blockIdx.x + (i / TOPK) * gridDim.x;
if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
const char* xb = reinterpret_cast<const char*>(p.x);
for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
o += (size_t)(NTHREADS - 32) * 128)
prefetch_l2(xb + o);
if (warp < NCW) {
build_pairs7(S, p, warp, lane);
if (warp == 1 && lane == 0) TRACE(112);
}
}
if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
__syncthreads();
if (tid == 0) {
TRACE(1);
}
if (warp >= NCW) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
if (warp == W_PROD) {
if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
__syncwarp();
} else if (warp == W_HELP) {
helper(p, S, lane);
} else if (warp == W_RED) {
reducer(p, S, part, bars_s, lane);
} else {
loader(p, S, descs, ring_s, bars_s, lane);
}
} else {
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
#ifndef PACK7
if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");
#endif
asm volatile("cp.async.wait_all;" ::: "memory");
asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
if (warp == 0 && lane == 0) TRACE(113);
consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
if (warp == 0 && lane == 0) TRACE(5);
#ifndef DBG_NOCOMBINE
combine(p, S, ring, warp, lane);
#endif
if (warp == 0 && lane == 0) TRACE(6);
}
#endif
__syncthreads();
if (tid == 0) {
TRACE(7);
TRACEV(125, clock64());
#ifdef DBG_B
TRACEV(122, g_dbgb[blockIdx.x * 4]);
TRACEV(123, g_dbgb[blockIdx.x * 4 + 1]);
TRACEV(118, g_dbgb[blockIdx.x * 4 + 2]);
TRACEV(119, g_dbgb[blockIdx.x * 4 + 3]);
g_dbgb[blockIdx.x * 4] = 0;
g_dbgb[blockIdx.x * 4 + 1] = 0;
g_dbgb[blockIdx.x * 4 + 2] = 0;
g_dbgb[blockIdx.x * 4 + 3] = 0;
#else
TRACEV(120, n_items(S, 0));
TRACEV(121, n_items(S, 1));
TRACEV(122, S.nwb[0]);
TRACEV(123, S.nwb[1]);
#endif
asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");
}
}
}
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,
torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,
torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes,
int64_t amax, torch::Tensor addend) {
Params p;
p.amax = (int)amax;
TORCH_CHECK(amax == 0 && addend.numel() == 0, "moe: hybrid paths are compiled out (MOE_HYB)");
TORCH_CHECK(wm_n == 0, "moe: unpooler warming is compiled out (MOE_UWARM)");
p.addend = addend.numel() ? reinterpret_cast<const __nv_bfloat16*>(addend.data_ptr()) : nullptr;
p.ls_ptr = ls.data_ptr<int>();
p.dqpc = (int)((rr >> 8) & 255);
p.wadapt = (int)((rr >> 16) & 1);
p.depth3 = (int)((rr >> 17) & 1);
p.dq1 = (int)((rr >> 18) & 3);
p.dq1pc = (int)((rr >> 20) & 15);
p.wmix = (int)((rr >> 24) & 15);
rr &= 1;
TORCH_CHECK(rik == 0, "rik is not supported by the rebased moe kernel");
p.prevr = prevr.data_ptr<uint8_t>();
p.wm_base = wm_n > 0 ? (const uint8_t*)wm.data_ptr() : nullptr;
p.wm_U = (int)wm_U; p.wm_G = (int)wm_G; p.wm_n = wm_n > 0 ? (int)wm_n : 0; p.wm_stride = (int)wm_stride; p.wm_bytes = (int)wm_bytes;
p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
p.xp = xp.data_ptr<uint8_t>();
p.ip = ip.data_ptr<uint8_t>();
p.ids = ids.data_ptr<int>();
p.topw = topw.data_ptr<float>();
p.M = x.size(0);
p.local_start = 0;
p.rr = (int)rr;
p.dqgrab = p.M == 1 ? 1 : 2;
p.w1 = w1.data_ptr<uint8_t>();
p.w2 = w2.data_ptr<uint8_t>();
p.gs1 = gs1.data_ptr<float>();
p.gs2 = gs2.data_ptr<float>();
p.postw = postw.data_ptr<float>();
p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
p.zbuf = reinterpret_cast<__nv_bfloat16*>(zbuf.data_ptr());
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ctrl = ctrl.data_ptr<int>();
static bool init = false;
if (!init) {
cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
init = true;
}
static CUtensorMap tm1, tm2;
static const void* tm_src[2] = {nullptr, nullptr};
if (tm_src[0] != p.w1 || tm_src[1] != p.w2) {
PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
for (int b = 0; b < 2; b++) {
const torch::Tensor& w = b == 0 ? w1 : w2;
const cuuint64_t rows = (cuuint64_t)(w.numel() / (32 * GRAN));
cuuint64_t dims[3] = {GRAN / 8, 32, rows};
cuuint64_t strides[2] = {GRAN, 32 * GRAN};
cuuint32_t box[3] = {GRAN / 8, 1, WMT};
cuuint32_t es[3] = {1, 1, 1};
CUresult r = enc(b == 0 ? &tm1 : &tm2, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
}
tm_src[0] = p.w1;
tm_src[1] = p.w2;
}
const int Mtot = (int)x.size(0);
for (int t0 = 0; t0 < Mtot; t0 += MAXM) {
p.M = min(MAXM, Mtot - t0);
p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()) + (size_t)t0 * HD;
p.ids = ids.data_ptr<int>() + (size_t)t0 * TOPK;
p.topw = topw.data_ptr<float>() + (size_t)t0 * TOPK;
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + (size_t)t0 * HD;
p.dqgrab = p.M == 1 ? 1 : 2;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr; cfg.numAttrs = 1;
cudaError_t e = cudaLaunchKernelEx(&cfg, moe_kernel, p, tm1, tm2);
TORCH_CHECK(e == cudaSuccess, "moe launch: ", cudaGetErrorString(e));
}
}
