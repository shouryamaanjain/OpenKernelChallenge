
#define M8_NCW 16
#define M8_NSLOT 3
#define M8_NOFUSED
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace m8 {
constexpr int HD = 4096, NEXP = 32, TOPK = 8, MAXT = 8;
constexpr int MAXTT = 32;
constexpr int MAXTH = 256;
constexpr int MAXU = 64;
constexpr int UL_PEND = -1, UL_END = 0x7FFFFFFF;
#ifndef M8_NCW
#define M8_NCW 8
#endif
constexpr int NCW = M8_NCW, W_PROD = NCW, W_RED = NCW + 1, NTHREADS = (NCW + 2) * 32;
constexpr int GPW = 32 / NCW, JPW = 2 * GPW, KPW = 4096 / NCW;
constexpr int RPW = 64 / NCW, NBAT = RPW / 4;
constexpr int GRAN = 1152, STAGE = 32 * GRAN;
constexpr int QB = 576;
#ifndef M8_NSLOT
#define M8_NSLOT 4
#endif
constexpr int NSLOT = M8_NSLOT;
#define M8_MINB 1
constexpr unsigned FULL = 0xffffffffu;
constexpr int NXB = 3;
constexpr int RING_OFF = 0;
#define M8_NPK 2
constexpr int NPK = M8_NPK;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;
constexpr int INTER_OFF = PART_OFF + NPK * 4 * NCW * 32 * 16;
constexpr int BAR_OFF = INTER_OFF + NXB * MAXT * 64 * 2;
#ifdef M8_PROG
constexpr int NPKB = 4;
#else
constexpr int NPKB = 1;
#endif
constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 4;
constexpr int XS_BYTES = 0;
constexpr int XCH = 2 * NSLOT, FRE = XCH + NXB, PKB = FRE + NXB, PKF = PKB + NPK * NPKB, IFR = PKF + NPK;
constexpr int TABB = IFR + NXB, BLDB = TABB + 1, XLB = BLDB + 1, FRB = XLB + 1;
constexpr int XS_OFF = (BAR_OFF + NBARS * 8 + 15) / 16 * 16;
constexpr int ZST_LD = 68;
constexpr int ZST_OFF = XS_OFF + XS_BYTES;
constexpr int TAB_OFF = ZST_OFF + NCW * MAXT * ZST_LD * 4;
struct Tab {
int E;
int U;
int ul[MAXU];
int gids[TOPK];
float gwt[TOPK];
float ssp[NCW];
int ex[NEXP];
int ntok[NEXP];
int fill[NEXP];
int ubase[NEXP];
int unch[NEXP];
int ns;
unsigned char tok[NEXP][MAXTT];
unsigned short route[NEXP][MAXTT];
float gs1[NEXP], gs2[NEXP];
};
constexpr int XB_OFF = (TAB_OFF + (int)sizeof(Tab) + 127) / 128 * 128;
constexpr int SMEM_BYTES = XB_OFF + HD * 2;
struct Params {
const __nv_bfloat16* x;
const int* ids;
const int* ls_ptr;
int T;
const uint8_t* w1;
const uint8_t* w2q;
const float* gs1;
const float* gs2;
float* z;
int* cnt;
const float* topw;
const float* postw;
__nv_bfloat16* out;
const float* pp;
const float* lg;
const float* rbias;
const float* gain;
int cap;
int* ids_out;
float* wts_out;
int amax;
unsigned* amask_out;
int dynpct;
int front;
int* pool;
int warm;
int etma;
int ltrig;
int idf;
int prew2;
int xbulk;
int froute;
int fastr;
int cdry;
int dryr;
int cxb;
const int* rflag;
int ecap;
};
__device__ __forceinline__ int m8_u0(int cl, int N, int ncl, int front) {
if (front) { const int q = N / ncl, r = N % ncl; return cl * q + (cl < r ? cl : r); }
return (int)((long)cl * N / ncl);
}
__device__ __forceinline__ int dyn_groups(int E, int U, int ncl, int pct) { return U >= 3 * ncl ? 64 * E * pct / 100 : 0; }
__device__ __forceinline__ int group_unit(const Tab& S, int E, int U, int gi) {
if (gi >= 64 * E) return U;
const int e = S.ex[gi >> 6];
return S.ubase[e] + (gi & 63) * S.unch[e];
}
__device__ __forceinline__ uint32_t f2ord(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
#define MP_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }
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
"{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
#ifndef M8_ACQ_CL
mbar_wait(bar, parity);
return;
#endif
asm volatile(
"{\n.reg .pred p;\nWAITC_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra WAITC_%=;\n}\n"
::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_normal() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
__device__ __forceinline__ uint64_t l2_evict_first() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ uint32_t map_rank(uint32_t addr, uint32_t rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_b32(uint32_t addr, uint32_t v, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(addr), "r"(v), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t bar_cluster_addr) {
#ifdef M8_REL_FRE
asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster_addr) : "memory");
#else
asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster_addr) : "memory");
#endif
}
__device__ __forceinline__ void st_cluster_u32(uint32_t addr, uint32_t v) {
asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
#ifdef M8_TRACE
__device__ unsigned long long g_m8tr[264 * 64];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)
#ifndef M8_TRK
#define M8_TRK 3
#endif
#ifndef M8_TRW
#define M8_TRW 0
#endif
#define M8F(kk, slot) do { if ((kk) == M8_TRK && threadIdx.x == 32 * M8_TRW) g_m8tr[blockIdx.x * 64 + 32 + (slot)] = (unsigned long long)clock64(); } while (0)
#else
#define M8T(slot) do {} while (0)
#define M8F(kk, slot) do {} while (0)
#endif
#ifdef M8_L2SRC
#define L2W(off) ((off) & ((size_t)(M8_L2SRC) - 1) & ~(size_t)15)
#else
#define L2W(off) (off)
#endif
__device__ __forceinline__ void red_add_v4(float* a, float4 v) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void red_add_if(float* a, float v, bool pr) {
asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\n@q red.global.add.f32 [%0], %1;\n}" :: "l"(a), "f"(v), "r"((unsigned)pr));
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
a0 = hmul2(q & 0x81C081C0u, Sg);
a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
#ifdef M8PACKSC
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
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2], float (&acc)[4]) {
const unsigned char* piece = st_smem + warp * GPW * GRAN;
float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int G = 0; G < GPW; G++) {
const unsigned char* gr = piece + G * GRAN;
const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
const int j = 2 * G + jj;
const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
#ifdef M8PACKSC
const uint32_t Sp = scale2p(sw, jj * 2, 16u + ((uint32_t)warp >> 8));
#else
const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#endif
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t a0, a1, a2, a3;
#ifdef M8PACKSC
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
__device__ __forceinline__ void stage_z(float* zst, const float (&acc)[4][4], int g, int c, int nt) {
#pragma unroll
for (int ii = 0; ii < 4; ii++) {
zst[(2 * c) * ZST_LD + 16 * ii + g] = acc[ii][0];
zst[(2 * c + 1) * ZST_LD + 16 * ii + g] = acc[ii][1];
zst[(2 * c) * ZST_LD + 16 * ii + g + 8] = acc[ii][2];
zst[(2 * c + 1) * ZST_LD + 16 * ii + g + 8] = acc[ii][3];
}
}
__device__ __forceinline__ uint32_t bf2(float a, float b) {
__nv_bfloat162 h = __floats2bfloat162_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NTHREADS, M8_MINB) moe8_kernel(const Params p_) {
#ifdef M8_FIXED
Params p = p_;
if (!p_.froute) { p.pp = nullptr; p.lg = nullptr; p.rbias = nullptr; p.gain = nullptr; }
p.cap = 0; p.amax = 0; p.amask_out = nullptr;
p.dynpct = 0; p.pool = nullptr; p.warm = 1; p.etma = 0; p.ltrig = 1; p.idf = 1; p.prew2 = 1;
#else
const Params& p = p_;
#endif
extern __shared__ __align__(128) unsigned char smem[];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
unsigned char* ring = smem + RING_OFF;
const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
__nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(smem + INTER_OFF);
Tab& S = *reinterpret_cast<Tab*>(smem + TAB_OFF);
const uint32_t rank = cluster_rank(), other = rank ^ 1u;
const int cl = blockIdx.x >> 1, ncl = gridDim.x >> 1;
M8T(0);
if (!p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (tid == 0) {
for (int i = 0; i < NSLOT; i++) { mbar_init(bars_s + i * 8, 1); mbar_init(bars_s + (NSLOT + i) * 8, NCW); }
for (int i = 0; i < NXB; i++) {
mbar_init(bars_s + (XCH + i) * 8, 1); mbar_init(bars_s + (FRE + i) * 8, 1); mbar_init(bars_s + (IFR + i) * 8, NCW);
}
for (int i = 0; i < NPK * NPKB; i++) mbar_init(bars_s + (PKB + i) * 8, NCW);
for (int i = 0; i < NPK; i++) mbar_init(bars_s + (PKF + i) * 8, 1);
mbar_init(bars_s + TABB * 8, 1); mbar_init(bars_s + BLDB * 8, NCW); mbar_init(bars_s + XLB * 8, 1); mbar_init(bars_s + FRB * 8, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
#if defined(M8_FIXED) && defined(M8_PWC)
constexpr bool pw = true;
#else
const bool pw = p.prew2 && p.T <= MAXT && (p.pp == nullptr || p.froute) && p.amax == 0 && p.dynpct == 0;
#endif
if (warp == (pw ? W_RED : 0))
for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;
const int ls = *p.ls_ptr;
const float g1pre = warp == 0 ? __ldg(p.gs1 + lane) : 0.f, g2pre = warp == 0 ? __ldg(p.gs2 + lane) : 0.f;
#if !defined(M8_BULKRED) && !defined(M8_NORED) && !defined(M8_NOLOAD) && !defined(M8_PROG) && !defined(M8_HOIST) && \
!defined(M8_NOPF) && !defined(M8_NT1)
if (pw) {
constexpr int DRYU = 0;
auto getu = [&](int k) -> int {
if (k >= MAXU) return UL_END;
int v = *reinterpret_cast<volatile int*>(&S.ul[k]);
while (v == UL_PEND) { __nanosleep(32); v = *reinterpret_cast<volatile int*>(&S.ul[k]); }
return v;
};
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (warp == W_RED) {
const int g = lane >> 2, c = lane & 3;
const float g1r = __ldg(p.gs1 + lane), g2r = __ldg(p.gs2 + lane);
float frbi[8];
if (p.froute) {
#pragma unroll
for (int k = 0; k < 8; k++) frbi[k] = __ldg(p.rbias + k * 32 + lane);
if (lane == 0) {
mbar_expect_tx(bars_s + FRB * 8, HD * 8);
tma_load_ef(smem_u32(smem + PART_OFF), p.gain, HD * 4, bars_s + FRB * 8, l2_evict_normal());
}
}
float rr = 1.f;
int fr_e = -1;
float* frp = reinterpret_cast<float*>(smem + ZST_OFF) + (NCW / 2) * (MAXT * ZST_LD);
#pragma unroll 1
for (int rpass = (p.froute && p.dryr) ? 0 : 1; rpass < 2; rpass++) {
const bool rdry = rpass == 0;
fr_e = -1;
if (!rdry) {
if (p.rflag) {
if (lane == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(p.rflag) : "memory");
if (f >= p.T) break;
__nanosleep(64);
}
}
__syncwarp();
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
}
if (p.froute) {
if (lane == 0 && !rdry) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
float lg[8], sc[8];
#pragma unroll
for (int k = 0; k < 8; k++) lg[k] = __ldcg(p.lg + k * 32 + lane);
#pragma unroll
for (int k = 0; k < 8; k++) sc[k] = __fdividef(1.f, 1.f + __expf(-lg[k] * 0.1767766952966369f));
uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
k0 = (f2ord(sc[0] + frbi[0]) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
k1 = (f2ord(sc[1] + frbi[1]) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
k2 = (f2ord(sc[2] + frbi[2]) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
k3 = (f2ord(sc[3] + frbi[3]) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
k4 = (f2ord(sc[4] + frbi[4]) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
k5 = (f2ord(sc[5] + frbi[5]) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
k6 = (f2ord(sc[6] + frbi[6]) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
k7 = (f2ord(sc[7] + frbi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
if (p.fastr) {
uint32_t thr = 0xFFFFFFFFu, t0, t1, t2, t3, t4, t5, t6, t7;
#define M8_TOPR(tk) { const uint32_t a0 = k0 < thr ? k0 : 0u, a1 = k1 < thr ? k1 : 0u, a2 = k2 < thr ? k2 : 0u, \
a3 = k3 < thr ? k3 : 0u, a4 = k4 < thr ? k4 : 0u, a5 = k5 < thr ? k5 : 0u, a6 = k6 < thr ? k6 : 0u, a7 = k7 < thr ? k7 : 0u; \
thr = __reduce_max_sync(FULL, max(max(max(a0, a1), max(a2, a3)), max(max(a4, a5), max(a6, a7)))); tk = thr; }
M8_TOPR(t0) M8_TOPR(t1) M8_TOPR(t2) M8_TOPR(t3) M8_TOPR(t4) M8_TOPR(t5) M8_TOPR(t6) M8_TOPR(t7)
#undef M8_TOPR
k0 = t0; k1 = t1; k2 = t2; k3 = t3; k4 = t4; k5 = t5; k6 = t6; k7 = t7;
} else {
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k1, k2) MP_CAS(k5, k6)
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k2, k4) MP_CAS(k3, k5)
MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
#pragma unroll
for (int s = 1; s < 32; s <<= 1) {
const uint32_t o0 = __shfl_xor_sync(FULL, k7, s), o1 = __shfl_xor_sync(FULL, k6, s);
const uint32_t o2 = __shfl_xor_sync(FULL, k5, s), o3 = __shfl_xor_sync(FULL, k4, s);
const uint32_t o4 = __shfl_xor_sync(FULL, k3, s), o5 = __shfl_xor_sync(FULL, k2, s);
const uint32_t o6 = __shfl_xor_sync(FULL, k1, s), o7 = __shfl_xor_sync(FULL, k0, s);
k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
}
uint32_t mine = k0;
mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
mine = lane == 7 ? k7 : mine;
const int e = 255 - (int)(mine & 0xFFu), owner = e & 31, slot = e >> 5;
float sv = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
const float xv = __shfl_sync(FULL, sc[k], owner);
sv = slot == k ? xv : sv;
}
float tot = lane < 8 ? sv : 0.f;
tot += __shfl_xor_sync(FULL, tot, 1);
tot += __shfl_xor_sync(FULL, tot, 2);
tot += __shfl_xor_sync(FULL, tot, 4);
if (lane < 8) {
fr_e = e;
if (blockIdx.x == 0 && !rdry) { p.ids_out[lane] = e; p.wts_out[lane] = __fdividef(sv, tot + 1e-15f); }
}
}
if (p.froute && p.fastr) {
const unsigned lt = (1u << lane) - 1;
const int vl = (fr_e >= 0 && fr_e - ls >= 0 && fr_e - ls < NEXP) ? fr_e - ls : -1;
const unsigned act = __reduce_or_sync(FULL, vl >= 0 ? (1u << vl) : 0u);
if (vl >= 0) { S.tok[vl][0] = (unsigned char)0; S.route[vl][0] = (unsigned short)lane; }
S.ntok[lane] = (int)((act >> lane) & 1u);
if ((act >> lane) & 1u) S.ex[__popc(act & lt)] = lane;
S.gs1[lane] = g1r;
S.gs2[lane] = g2r;
__syncwarp();
const int E_ = __popc(act), U_ = 64 * E_;
const int u0 = m8_u0(cl, U_, ncl, p.front), u1 = m8_u0(cl + 1, U_, ncl, p.front);
for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
S.unch[lane] = (int)((act >> lane) & 1u);
S.ubase[lane] = 64 * __popc(act & lt);
if (lane == 0) {
S.E = E_; S.U = U_; S.ns = u1 - u0;
if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
} else {
const int npairs = p.T * TOPK;
int v0 = p.froute ? (fr_e >= 0 ? fr_e - ls : -1) : (lane < npairs ? (p.rflag ? __ldcg(p.ids + lane) : __ldg(p.ids + lane)) - ls : -1);
int v1 = lane + 32 < npairs ? (p.rflag ? __ldcg(p.ids + lane + 32) : __ldg(p.ids + lane + 32)) - ls : -1;
v0 = (v0 >= 0 && v0 < NEXP) ? v0 : -1;
v1 = (v1 >= 0 && v1 < NEXP) ? v1 : -1;
const unsigned lt = (1u << lane) - 1;
S.ntok[lane] = 0;
__syncwarp();
const unsigned m0 = __match_any_sync(FULL, v0), m1 = __match_any_sync(FULL, v1);
const int r0 = __popc(m0 & lt), r1 = __popc(m1 & lt);
if (v0 >= 0) {
S.tok[v0][r0] = (unsigned char)(lane / TOPK); S.route[v0][r0] = (unsigned short)lane;
if (r0 == 0) S.ntok[v0] = __popc(m0);
}
__syncwarp();
const int b1 = v1 >= 0 ? S.ntok[v1] : 0;
__syncwarp();
if (v1 >= 0) {
S.tok[v1][b1 + r1] = (unsigned char)((lane + 32) / TOPK); S.route[v1][b1 + r1] = (unsigned short)(lane + 32);
if (r1 == 0) S.ntok[v1] = b1 + __popc(m1);
}
__syncwarp();
const int cnt = S.ntok[lane];
const unsigned act = __ballot_sync(FULL, cnt > 0);
if (cnt > 0) S.ex[__popc(act & lt)] = lane;
S.gs1[lane] = g1r;
S.gs2[lane] = g2r;
__syncwarp();
const int E_ = __popc(act), U_ = 64 * E_;
const int u0 = m8_u0(cl, U_, ncl, p.front), u1 = m8_u0(cl + 1, U_, ncl, p.front);
for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
S.unch[lane] = cnt > 0 ? 1 : 0;
S.ubase[lane] = 64 * __popc(act & lt);
if (lane == 0) {
S.E = E_; S.U = U_; S.ns = u1 - u0;
if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
}
__syncwarp();
if (lane == 0 && !rdry) mbar_arrive_rel(bars_s + TABB * 8);
}
if (p.froute) {
float ssq = 0.f;
__nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(smem + XB_OFF);
mbar_wait(bars_s + FRB * 8, 0);
#pragma unroll 8
for (int j = 0; j < 32; j++) {
const float4 v = *reinterpret_cast<const float4*>(frp + 128 * j + 4 * lane);
ssq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
if (!p.cxb) {
const float4 gg = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(smem + PART_OFF) + 128 * j + 4 * lane);
uint2 h;
h.x = bf2(v.x * gg.x, v.y * gg.y); h.y = bf2(v.z * gg.z, v.w * gg.w);
*reinterpret_cast<uint2*>(xb + 128 * j + 4 * lane) = h;
}
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(FULL, ssq, o);
rr = rsqrtf(ssq * (1.f / 4096.f) + 1e-5f);
__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + XLB * 8);
}
for (int k = -1;; k++) {
if (k == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
const bool dry = k < 0;
const int ui = dry ? DRYU : getu(k);
if (ui == UL_END) break;
const int e = ui & 255, j = dry ? 0 : k % NXB, b = dry ? 0 : k % NPK;
const float4* pk = part + b * (4 * NCW * 32);
float4 s4[4];
if (!dry) mbar_wait(bars_s + (PKB + b) * 8, (k / NPK) & 1);
#pragma unroll
for (int i = 0; i < 4; i++) s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
for (int w = 1; w < NCW; w++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const float4 v = pk[(i * NCW + w) * 32 + lane];
s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
}
const float gsc = S.gs1[e] * rr;
uint32_t wa[4], wb[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ga = s4[i].x * gsc, gb = s4[i].y * gsc, ua = s4[i].z * gsc, ub = s4[i].w * gsc;
const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua, vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
const float na = __shfl_down_sync(FULL, va, 4), nb = __shfl_down_sync(FULL, vb, 4);
wa[i] = bf2(va, na); wb[i] = bf2(vb, nb);
}
if (k >= NXB) {
mbar_wait(bars_s + (IFR + j) * 8, ((k / NXB) - 1) & 1);
if (lane == 0) mbar_arrive_remote(map_rank(bars_s + (FRE + j) * 8, other));
mbar_wait_cl(bars_s + (FRE + j) * 8, ((k / NXB) - 1) & 1);
}
if ((g & 1) == 0 && !dry) {
__nv_bfloat16* ib = inter + j * (MAXT * 64);
const uint32_t rbar = map_rank(bars_s + (XCH + j) * 8, other);
#pragma unroll
for (int i = 0; i < 4; i++) {
const int f = 8 * (4 * (int)rank + i) + g;
uint32_t* la = reinterpret_cast<uint32_t*>(ib + (2 * c) * 64 + f);
uint32_t* lb = reinterpret_cast<uint32_t*>(ib + (2 * c + 1) * 64 + f);
*la = wa[i];
*lb = wb[i];
st_async_b32(map_rank(smem_u32(la), other), wa[i], rbar);
st_async_b32(map_rank(smem_u32(lb), other), wb[i], rbar);
}
}
__syncwarp();
if (lane == 0 && !dry) { mbar_arrive(bars_s + (PKF + b) * 8); mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2); }
}
} else if (warp == W_PROD) {
if (lane == 0) {
const uint64_t pol_first = l2_evict_first(), pol_keep = l2_evict_normal();
uint64_t pol = pol_first;
int n = 0;
bool bwait = false;
auto issue = [&](const uint8_t* src, bool dry) {
const int slot = n % NSLOT;
if (!dry && bwait && n >= p.ecap) { mbar_wait(bars_s + BLDB * 8, 0); bwait = false; }
if (!dry && p.cap > 0 && n >= p.cap) {
const int m = n - p.cap;
mbar_wait(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
}
mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
if (!dry) {
mbar_expect_tx(bars_s + slot * 8, STAGE);
tma_load_ef(ring_s + slot * STAGE, src, STAGE, bars_s + slot * 8, pol);
if (n == 0) M8T(49);
}
n++;
};
for (int k = -1;; k++) {
const bool dry = k < 0;
if (k == 0) {
n = 0;
mbar_wait(bars_s + TABB * 8, 0);
if (p.froute) {
} else if (p.xbulk) {
mbar_expect_tx(bars_s + XLB * 8, HD * 2);
tma_load_ef(smem_u32(smem + XB_OFF), p.x, HD * 2, bars_s + XLB * 8, pol_keep);
} else if (p.rflag && p.ecap > 0) bwait = true;
else mbar_wait(bars_s + BLDB * 8, 0);
M8T(54);
}
const int ui = dry ? DRYU : getu(k);
if (ui != UL_END) {
const int e = ui & 255, q = (ui >> 8) & 255;
pol = (ui >> 24) ? pol_first : pol_keep;
const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
for (int i = 0; i < 4; i++) {
issue(b13 + (size_t)i * STAGE, dry);
if (dry) break;
}
}
if (k >= 1) {
const int up = getu(k - 1), e = up & 255, q = (up >> 8) & 255;
pol = (up >> 24) ? pol_first : pol_keep;
const uint8_t* b2 = p.w2q + L2W((((size_t)e * 64 + q) * 256 + 128 * rank) * QB);
for (int h = 0; h < 2; h++) issue(b2 + (size_t)h * 64 * QB, false);
}
if (ui == UL_END) break;
}
}
__syncwarp();
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
} else {
const int g = lane >> 2, c = lane & 3;
int n = 0;
uint4 bq[JPW][2];
auto load_bq = [&](int ui, bool dry) {
const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
const bool valid = !dry && idx < S.ntok[e];
if (p.froute && p.cxb && !dry) {
const float* pr = reinterpret_cast<const float*>(smem + ZST_OFF) + (NCW / 2) * (MAXT * ZST_LD) + warp * KPW + 16 * c;
const float* gr = reinterpret_cast<const float*>(smem + PART_OFF) + warp * KPW + 16 * c;
#pragma unroll
for (int jj = 0; jj < JPW; jj++)
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
uint4 q = make_uint4(0u, 0u, 0u, 0u);
if (valid) {
const float4 a0 = *reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh), a1 = *reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh + 4);
const float4 g0 = *reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh), g1 = *reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4);
q = make_uint4(bf2(a0.x * g0.x, a0.y * g0.y), bf2(a0.z * g0.z, a0.w * g0.w), bf2(a1.x * g1.x, a1.y * g1.y), bf2(a1.z * g1.z, a1.w * g1.w));
}
bq[jj][hh] = q;
}
return;
}
if ((p.xbulk || p.froute) && !dry) {
const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(smem + XB_OFF) + warp * KPW + 16 * c;
#pragma unroll
for (int jj = 0; jj < JPW; jj++)
#pragma unroll
for (int hh = 0; hh < 2; hh++)
bq[jj][hh] = valid ? *reinterpret_cast<const uint4*>(xs + jj * 64 + 8 * hh) : make_uint4(0u, 0u, 0u, 0u);
return;
}
const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
#pragma unroll
for (int jj = 0; jj < JPW; jj++)
#pragma unroll
for (int hh = 0; hh < 2; hh++)
asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
"@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
: "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)
: "l"(src + jj * 64 + 8 * hh), "r"((unsigned)valid));
};
auto ztargets = [&](int u2, float* (&zt)[MAXT / 2]) -> int {
const int e2 = u2 & 255, ch2 = (u2 >> 16) & 255, nt2 = min(MAXT, S.ntok[e2] - MAXT * ch2);
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int t = (lane + 32 * i) >> 4;
zt[i] = p.z + (size_t)S.route[e2][MAXT * ch2 + (t < nt2 ? t : 0)] * HD + 4 * ((lane + 32 * i) & 15);
}
return nt2;
};
for (int k = -1;; k++) {
if (k < 0 && (p.cdry == 1 || (p.cdry == 2 && (warp & 4)))) continue;
const bool dry = k < 0;
if (k <= 0) {
if (k == 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
mbar_wait(bars_s + TABB * 8, 0);
if (p.froute && p.cxb) mbar_wait(bars_s + FRB * 8, 0);
else if (p.xbulk || p.froute) mbar_wait(bars_s + XLB * 8, 0);
n = 0;
}
const int uf = dry ? DRYU : getu(0);
load_bq(uf == UL_END ? DRYU : uf, dry || uf == UL_END);
if (k == 0 && p.froute && p.cxb) asm volatile("bar.sync 9, %0;" ::"n"(NCW * 32) : "memory");
if (k == 0) {
__syncwarp();
if (lane == 0) mbar_arrive(bars_s + BLDB * 8);
M8T(51);
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
M8T(52);
}
}
const int ui = dry ? DRYU : getu(k);
const bool has = dry || ui != UL_END;
const bool d13 = !dry || warp >= NCW / 2, d2 = !dry || warp < NCW / 2;
float* zt[MAXT / 2];
if (has && d13) {
const int kb = dry ? 0 : k % NPK;
float4* pk = part + kb * (4 * NCW * 32);
const int n_save = n;
#pragma unroll 1
for (int i = 0; i < 4; i++, n++) {
const int slot = n % NSLOT;
if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
if (k == 0 && i == 0) M8T(48);
float acc[4] = {0.f, 0.f, 0.f, 0.f};
stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
if (dry) break;
if (i == 0 && k >= NPK) mbar_wait(bars_s + (PKF + kb) * 8, ((k / NPK) - 1) & 1);
pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
__syncwarp();
if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
}
if (dry) n = n_save;
if (!dry) {
__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb) * 8);
M8T(3 + 2 * k);
}
{
const int un = dry ? DRYU : getu(k + 1);
if (dry || (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF))) load_bq(un, dry);
}
}
if (k >= 1 || (dry && d2)) {
const int kk = dry ? 0 : k - 1;
const int n_save = n;
const int nt = ztargets(dry ? DRYU : getu(kk), zt);
const int j = kk % NXB;
if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
if (!dry) M8T(4 + 2 * kk);
const __nv_bfloat16* ib = inter + j * (MAXT * 64);
const uint4 b0 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c);
const uint4 b1 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c + 8);
float* zst = reinterpret_cast<float*>(smem + ZST_OFF) + warp * (MAXT * ZST_LD);
#pragma unroll 1
for (int h = 0; h < 2; h++, n++) {
const int slot = n % NSLOT;
if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#pragma unroll
for (int hb = 0; hb < NBAT; hb++) {
float acc[4][4];
#pragma unroll
for (int ii = 0; ii < 4; ii++) {
const unsigned char* rec = ring + slot * STAGE + (RPW * warp + 4 * hb + ii) * QB;
const uint4 q4 = *reinterpret_cast<const uint4*>(rec + lane * 16);
const uint32_t sw = *reinterpret_cast<const unsigned short*>(rec + 512 + lane * 2);
#ifdef M8PACKSC
const uint32_t Sp = scale2p(sw, 0, 16u + ((uint32_t)warp >> 8));
#else
const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);
#endif
acc[ii][0] = acc[ii][1] = acc[ii][2] = acc[ii][3] = 0.f;
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t a0, a1, a2, a3;
#ifdef M8PACKSC
dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif
const uint4& b = (s < 2) ? b0 : b1;
mma16816(acc[ii], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
}
}
__syncwarp();
stage_z(zst, acc, g, c, nt);
__syncwarp();
if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int idx = lane + 32 * i;
if (idx < 16 * nt) {
const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
if (!dry) red_add_v4(zt[i] + rb, v);
}
}
}
}
if (dry) M8T(50); else if (kk < 16) M8T(32 + kk);
__syncwarp();
if (lane == 0 && !dry) mbar_arrive(bars_s + (IFR + j) * 8);
if (dry) n = n_save;
}
if (!has) break;
}
M8T(59);
}
__syncwarp();
cluster_sync();
M8T(60);
return;
}
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
M8T(1);
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const bool fused = p.pp != nullptr;
uint4 bq[JPW][2];
const bool early_bq = p.etma && p.T <= MAXT && !fused && p.amax == 0;
int idr0 = 0, idr1 = 0;
if (early_bq && p.idf && warp == 0) {
const int np_ = p.T * TOPK;
asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %2, 0;\nmov.b32 %0, 0;\n@pv ld.global.nc.b32 %0, [%1];\n}"
: "=&r"(idr0) : "l"(p.ids + (lane < np_ ? lane : 0)), "r"((unsigned)(lane < np_)));
asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %2, 0;\nmov.b32 %0, 0;\n@pv ld.global.nc.b32 %0, [%1];\n}"
: "=&r"(idr1) : "l"(p.ids + (lane + 32 < np_ ? lane + 32 : 0)), "r"((unsigned)(lane + 32 < np_)));
}
if (early_bq && warp < NCW) {
const int gt = lane >> 2;
const __nv_bfloat16* src = p.x + (size_t)(gt < p.T ? gt : 0) * HD + warp * KPW + 16 * (lane & 3);
#pragma unroll
for (int jj = 0; jj < JPW; jj++)
#pragma unroll
for (int hh = 0; hh < 2; hh++)
asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
"@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
: "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)
: "l"(src + jj * 64 + 8 * hh), "r"((unsigned)(gt < p.T)));
}
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + XS_OFF);
if (fused) {
float pv[16];
if (warp == 0) {
float bi[8], sc[8];
#pragma unroll
for (int k = 0; k < 8; k++) {
bi[k] = __ldg(p.rbias + k * 32 + lane);
sc[k] = __fdividef(1.f, 1.f + __expf(-__ldcg(p.lg + k * 32 + lane) * 0.1767766952966369f));
}
uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
k0 = (f2ord(sc[0] + bi[0]) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
k1 = (f2ord(sc[1] + bi[1]) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
k2 = (f2ord(sc[2] + bi[2]) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
k3 = (f2ord(sc[3] + bi[3]) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
k4 = (f2ord(sc[4] + bi[4]) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
k5 = (f2ord(sc[5] + bi[5]) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
k6 = (f2ord(sc[6] + bi[6]) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
k7 = (f2ord(sc[7] + bi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k1, k2) MP_CAS(k5, k6)
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k2, k4) MP_CAS(k3, k5)
MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
#pragma unroll
for (int s2 = 1; s2 < 32; s2 <<= 1) {
const uint32_t o0 = __shfl_xor_sync(FULL, k7, s2), o1 = __shfl_xor_sync(FULL, k6, s2);
const uint32_t o2 = __shfl_xor_sync(FULL, k5, s2), o3 = __shfl_xor_sync(FULL, k4, s2);
const uint32_t o4 = __shfl_xor_sync(FULL, k3, s2), o5 = __shfl_xor_sync(FULL, k2, s2);
const uint32_t o6 = __shfl_xor_sync(FULL, k1, s2), o7 = __shfl_xor_sync(FULL, k0, s2);
k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
uint32_t mine = k0;
mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
mine = lane == 7 ? k7 : mine;
const int eg = 255 - (int)(mine & 0xFFu), owner = eg & 31, slot = eg >> 5;
float sv = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
const float x = __shfl_sync(FULL, sc[k], owner);
sv = slot == k ? x : sv;
}
float tot = lane < 8 ? sv : 0.f;
tot += __shfl_xor_sync(FULL, tot, 1);
tot += __shfl_xor_sync(FULL, tot, 2);
tot += __shfl_xor_sync(FULL, tot, 4);
if (lane < 8) {
const float wv = __fdividef(sv, tot + 1e-15f);
S.gids[lane] = eg;
S.gwt[lane] = wv;
if (blockIdx.x == 0) { p.ids_out[lane] = eg; p.wts_out[lane] = wv; }
}
} else if (warp <= 8) {
const int i0 = (tid - 32) * 16;
#pragma unroll
for (int q4 = 0; q4 < 4; q4++) {
const float4 v = __ldcg(reinterpret_cast<const float4*>(p.pp + i0) + q4);
pv[4 * q4] = v.x; pv[4 * q4 + 1] = v.y; pv[4 * q4 + 2] = v.z; pv[4 * q4 + 3] = v.w;
}
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 16; k++) ss += pv[k] * pv[k];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
if (lane == 0) S.ssp[warp - 1] = ss;
}
__syncwarp();
}
if (p.amax > 0) {
constexpr int PPT = (MAXTH * TOPK + NTHREADS - 1) / NTHREADS;
const int npairs = p.T * TOPK;
int vv[PPT];
#pragma unroll
for (int u = 0; u < PPT; u++) {
const int pr = tid + u * NTHREADS;
const int v = pr < npairs ? __ldg(p.ids + pr) - ls : -1;
vv[u] = (unsigned)v < (unsigned)NEXP ? v : -1;
}
if (tid < NEXP) { S.ntok[tid] = 0; S.fill[tid] = 0; }
__syncthreads();
#pragma unroll
for (int u = 0; u < PPT; u++) {
if (u * NTHREADS < npairs) {
const unsigned m = __match_any_sync(FULL, vv[u]);
if (vv[u] >= 0 && lane == __ffs(m) - 1) atomicAdd(&S.ntok[vv[u]], __popc(m));
}
}
__syncthreads();
const int cnt = S.ntok[lane];
const unsigned am = __ballot_sync(FULL, cnt > 0 && cnt <= p.amax);
#pragma unroll
for (int u = 0; u < PPT; u++) {
const int v = vv[u];
if (v >= 0 && (am >> v & 1)) {
const int pr = tid + u * NTHREADS, pos = atomicAdd(&S.fill[v], 1);
S.tok[v][pos] = (unsigned char)(pr / TOPK);
S.route[v][pos] = (unsigned short)pr;
}
}
__syncthreads();
if (warp == 0) {
if (am >> lane & 1) {
const int n = cnt;
for (int a = 1; a < n; a++) {
const unsigned short r = S.route[lane][a];
const unsigned char tk = S.tok[lane][a];
int b = a - 1;
for (; b >= 0 && S.route[lane][b] > r; b--) { S.route[lane][b + 1] = S.route[lane][b]; S.tok[lane][b + 1] = S.tok[lane][b]; }
S.route[lane][b + 1] = r;
S.tok[lane][b + 1] = tk;
}
}
const unsigned lt = (1u << lane) - 1;
if (am >> lane & 1) S.ex[__popc(am & lt)] = lane;
S.gs1[lane] = g1pre;
S.gs2[lane] = g2pre;
__syncwarp();
const int E = __popc(am), U = 64 * E, Us = U - dyn_groups(E, U, ncl, p.dynpct);
const int u0 = m8_u0(cl, Us, ncl, p.front), u1 = m8_u0(cl + 1, Us, ncl, p.front);
for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
S.unch[lane] = (am >> lane) & 1;
S.ubase[lane] = 64 * __popc(am & lt);
if (lane == 0) {
S.E = E; S.U = U; S.ns = u1 - u0;
if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
if (blockIdx.x == 0) *p.amask_out = am;
}
}
} else if (warp == 0 && p.T <= MAXT) {
const int npairs = p.T * TOPK;
const bool idf_ = early_bq && p.idf;
int v0 = lane < npairs ? (fused ? S.gids[lane] : (idf_ ? idr0 : __ldg(p.ids + lane))) - ls : -1;
int v1 = lane + 32 < npairs ? (idf_ ? idr1 : __ldg(p.ids + lane + 32)) - ls : -1;
v0 = (v0 >= 0 && v0 < NEXP) ? v0 : -1;
v1 = (v1 >= 0 && v1 < NEXP) ? v1 : -1;
const unsigned lt = (1u << lane) - 1;
S.ntok[lane] = 0;
__syncwarp();
const unsigned m0 = __match_any_sync(FULL, v0), m1 = __match_any_sync(FULL, v1);
const int r0 = __popc(m0 & lt), r1 = __popc(m1 & lt);
if (v0 >= 0) {
S.tok[v0][r0] = (unsigned char)(lane / TOPK); S.route[v0][r0] = (unsigned short)lane;
if (r0 == 0) S.ntok[v0] = __popc(m0);
}
__syncwarp();
const int b1 = v1 >= 0 ? S.ntok[v1] : 0;
__syncwarp();
if (v1 >= 0) {
S.tok[v1][b1 + r1] = (unsigned char)((lane + 32) / TOPK); S.route[v1][b1 + r1] = (unsigned short)(lane + 32);
if (r1 == 0) S.ntok[v1] = b1 + __popc(m1);
}
__syncwarp();
const int cnt = S.ntok[lane];
const unsigned act = __ballot_sync(FULL, cnt > 0);
if (cnt > 0) S.ex[__popc(act & lt)] = lane;
S.gs1[lane] = g1pre;
S.gs2[lane] = g2pre;
__syncwarp();
const int E = __popc(act), U = 64 * E, cl = blockIdx.x >> 1, ncl = gridDim.x >> 1, Us = U - dyn_groups(E, U, ncl, p.dynpct);
const int u0 = m8_u0(cl, Us, ncl, p.front), u1 = m8_u0(cl + 1, Us, ncl, p.front);
for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
S.unch[lane] = cnt > 0 ? 1 : 0;
S.ubase[lane] = 64 * __popc(act & lt);
if (lane == 0) {
S.E = E; S.U = U; S.ns = u1 - u0;
if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
#if !(defined(M8_FIXED) && defined(M8_PWC))
} else if (warp == 0) {
const int npairs = p.T * TOPK;
const unsigned lt = (1u << lane) - 1;
int vv[MAXTT * TOPK / 32];
#pragma unroll
for (int i = 0; i < MAXTT * TOPK / 32; i++) {
const int pr = 32 * i + lane;
int v = pr < npairs ? __ldg(p.ids + pr) - ls : -1;
vv[i] = (v >= 0 && v < NEXP) ? v : -1;
}
S.ntok[lane] = 0;
__syncwarp();
#pragma unroll
for (int i = 0; i < MAXTT * TOPK / 32; i++) {
if (32 * i < npairs) {
const int v = vv[i], pr = 32 * i + lane;
const unsigned m = __match_any_sync(FULL, v);
const int r = __popc(m & lt);
const int b = v >= 0 ? S.ntok[v] : 0;
__syncwarp();
if (v >= 0) {
S.tok[v][b + r] = (unsigned char)(pr / TOPK); S.route[v][b + r] = (unsigned short)pr;
if (r == 0) S.ntok[v] = b + __popc(m);
}
__syncwarp();
}
}
const int cnt = S.ntok[lane];
const unsigned act = __ballot_sync(FULL, cnt > 0);
if (cnt > 0) S.ex[__popc(act & lt)] = lane;
const int nch = (cnt + MAXT - 1) / MAXT;
int sc = nch;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += y; }
S.gs1[lane] = g1pre;
S.gs2[lane] = g2pre;
const int U = __shfl_sync(FULL, 64 * sc, 31), cl = blockIdx.x >> 1, ncl = gridDim.x >> 1;
const int mb = 64 * (sc - nch);
S.unch[lane] = nch;
S.ubase[lane] = mb;
__syncwarp();
const int Ea = __popc(act), Gs = 64 * Ea - dyn_groups(Ea, U, ncl, p.dynpct);
const int Us = group_unit(S, Ea, U, Gs);
const int u0 = m8_u0(cl, Us, ncl, p.front), u1 = m8_u0(cl + 1, Us, ncl, p.front);
for (int u = u0 + lane; u - lane < u1; u += 32) {
int e = 0, nc = 1, bb = 0;
#pragma unroll
for (int x = 0; x < NEXP; x++) {
const int bx = __shfl_sync(FULL, mb, x), nx = __shfl_sync(FULL, nch, x);
if (nx > 0 && bx <= u) { e = x; nc = nx; bb = bx; }
}
const int r = u - bb, q = r / nc, c = r - q * nc;
if (u < u1) S.ul[u - u0] = e | (q << 8) | (c << 16) | ((c == nc - 1 ? 1 : 0) << 24);
}
if (lane == 0) {
S.E = __popc(act); S.U = U; S.ns = u1 - u0;
if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
}
#else
}
#endif
__syncthreads();
M8T(2);
const int U = S.U, E = S.E, Dg = dyn_groups(E, U, ncl, p.dynpct), Gs = 64 * E - Dg, ns = S.ns;
const int npre = (early_bq && Dg == 0 && ns > 0) ? NSLOT : 0;
if (npre > 0 && warp == 0 && lane == 0) {
const int ui = S.ul[0], e = ui & 255, q = (ui >> 8) & 255;
const uint64_t pol = l2_evict_first();
const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
#pragma unroll
for (int i = 0; i < NSLOT; i++) {
#ifdef M8_NOLOAD
mbar_arrive(bars_s + i * 8);
#else
mbar_expect_tx(bars_s + i * 8, STAGE);
tma_load_ef(ring_s + i * STAGE, b13 + (size_t)i * STAGE, STAGE, bars_s + i * 8, pol);
#endif
}
M8T(49);
}
#ifndef M8_RELARR
if (Dg == 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
else
#endif
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
M8T(53);
const int Dn = Dg;
auto getu = [&](int k) -> int {
if (k >= MAXU) return UL_END;
int v = *reinterpret_cast<volatile int*>(&S.ul[k]);
while (v == UL_PEND) { __nanosleep(32); v = *reinterpret_cast<volatile int*>(&S.ul[k]); }
return v;
};
if (warp == W_PROD) {
if (Dn > 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
const int maxch = p.amax > 0 ? 1 : (p.T + MAXT - 1) / MAXT;
int nslot = ns, pend = 0, pend_r = 0;
bool claims_done = false;
auto put = [&](int j, int code) {
*reinterpret_cast<volatile int*>(&S.ul[j]) = code;
st_cluster_u32(map_rank(smem_u32(&S.ul[j]), 1), (uint32_t)code);
};
auto claim_finish = [&]() {
if (!pend) return;
pend = 0;
if (pend_r >= Dg) { put(nslot, UL_END); claims_done = true; return; }
const int gi = Gs + pend_r, e = S.ex[gi >> 6], q = gi & 63, nc = S.unch[e];
for (int c = 0; c < nc; c++) put(nslot + c, e | (q << 8) | (c << 16) | ((c == nc - 1 ? 1 : 0) << 24));
nslot += nc;
};
auto claim_issue = [&](int k) {
if (rank != 0 || Dg == 0 || claims_done || pend || nslot > k + 2) return;
if (nslot + maxch >= MAXU) { put(nslot, UL_END); claims_done = true; return; }
pend = 1;
pend_r = atomicAdd(p.pool, 1);
};
if (lane == 0)
while (rank == 0 && Dg > 0 && !claims_done && nslot < 2) { claim_issue(0); claim_finish(); }
asm volatile("bar.sync 6, %0;" ::"n"((NCW + 1) * 32) : "memory");
M8T(54);
if (lane == 0) {
#ifdef M8_POLFIRST
const uint64_t pol_first = l2_evict_first(), pol_keep = pol_first;
#else
const uint64_t pol_first = l2_evict_first(), pol_keep = l2_evict_normal();
M8T(55);
#endif
uint64_t pol = pol_first;
int n = 0;
auto issue = [&](const uint8_t* src) {
if (n < npre) { n++; return; }
const int slot = n % NSLOT;
if (p.cap > 0 && n >= p.cap) {
const int m = n - p.cap;
mbar_wait(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
}
mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
#ifdef M8_NOLOAD
mbar_arrive(bars_s + slot * 8);
#else
mbar_expect_tx(bars_s + slot * 8, STAGE);
tma_load_ef(ring_s + slot * STAGE, src, STAGE, bars_s + slot * 8, pol);
#endif
if (n == 0) M8T(49);
n++;
};
for (int k = 0;; k++) {
claim_issue(k);
const int ui = getu(k);
if (ui != UL_END) {
const int e = ui & 255, q = (ui >> 8) & 255;
pol = (ui >> 24) ? pol_first : pol_keep;
const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
for (int i = 0; i < 4; i++) issue(b13 + (size_t)i * STAGE);
}
if (k >= 1) {
const int up = getu(k - 1), e = up & 255, q = (up >> 8) & 255;
pol = (up >> 24) ? pol_first : pol_keep;
const uint8_t* b2 = p.w2q + L2W((((size_t)e * 64 + q) * 256 + 128 * rank) * QB);
for (int h = 0; h < 2; h++) issue(b2 + (size_t)h * 64 * QB);
}
claim_finish();
if (ui == UL_END) break;
}
}
__syncwarp();
if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
} else if (warp < NCW) {
const int g = lane >> 2, c = lane & 3;
int n = 0;
auto load_bq = [&](int ui) {
const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
const bool valid = idx < S.ntok[e];
if (fused) {
const float* pr = p.pp + warp * KPW + 16 * c;
const float* gr = p.gain + warp * KPW + 16 * c;
#pragma unroll
for (int jj = 0; jj < JPW; jj++) {
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
uint32_t w4[4] = {0u, 0u, 0u, 0u};
if (valid) {
const float4 a = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh));
const float4 b = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh + 4));
const float4 ga = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh));
const float4 gb = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4));
w4[0] = bf2(a.x * ga.x, a.y * ga.y); w4[1] = bf2(a.z * ga.z, a.w * ga.w);
w4[2] = bf2(b.x * gb.x, b.y * gb.y); w4[3] = bf2(b.z * gb.z, b.w * gb.w);
}
bq[jj][hh] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
}
}
} else {
const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
#pragma unroll
for (int jj = 0; jj < JPW; jj++)
#pragma unroll
for (int hh = 0; hh < 2; hh++)
asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
"@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
: "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)
: "l"(src + jj * 64 + 8 * hh), "r"((unsigned)valid));
}
};
{
const int u_first = getu(0);
if (u_first != UL_END && !early_bq) load_bq(u_first);
}
asm volatile("bar.arrive 6, %0;" ::"n"((NCW + 1) * 32) : "memory");
M8T(51);
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
M8T(52);
const int u0p = (early_bq && p.T > 1) ? getu(0) : UL_END;
if (u0p != UL_END) {
const int e0 = u0p & 255;
const bool v0 = g < S.ntok[e0];
const int srcl = 4 * (v0 ? (int)S.tok[e0][g] : 0) + c;
#pragma unroll
for (int jj = 0; jj < JPW; jj++)
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
uint4& b = bq[jj][hh];
b.x = __shfl_sync(FULL, b.x, srcl); b.y = __shfl_sync(FULL, b.y, srcl);
b.z = __shfl_sync(FULL, b.z, srcl); b.w = __shfl_sync(FULL, b.w, srcl);
if (!v0) b = make_uint4(0u, 0u, 0u, 0u);
}
}
auto ztargets = [&](int u2, float* (&zt)[MAXT / 2]) -> int {
const int e2 = u2 & 255, ch2 = (u2 >> 16) & 255, nt2 = min(MAXT, S.ntok[e2] - MAXT * ch2);
#ifdef M8_BULKRED
zt[0] = p.z + (size_t)S.route[e2][MAXT * ch2 + (lane < nt2 ? lane : 0)] * HD;
#else
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int t = (lane + 32 * i) >> 4;
zt[i] = p.z + (size_t)S.route[e2][MAXT * ch2 + (t < nt2 ? t : 0)] * HD + 4 * ((lane + 32 * i) & 15);
}
#endif
return nt2;
};
const int kst = (p.warm && getu(0) != UL_END) ? -1 : 0;
for (int k = kst;; k++) {
const int ui = k >= 0 ? getu(k) : UL_END;
const bool has = ui != UL_END;
float* zt[MAXT / 2];
if (has) {
const int kb = k % NPK;
float4* pk = part + kb * (4 * NCW * 32);
#pragma unroll 1
for (int i = 0; i < 4; i++, n++) {
const int slot = n % NSLOT;
M8F(k, 2 * i);
mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
M8F(k, 2 * i + 1);
if (k == 0 && i == 0) M8T(48);
float acc[4] = {0.f, 0.f, 0.f, 0.f};
stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
if (i == 0 && k >= NPK) mbar_wait(bars_s + (PKF + kb) * 8, ((k / NPK) - 1) & 1);
pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
__syncwarp();
if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
}
#ifndef M8_PROG
__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb) * 8);
#endif
M8F(k, 8);
M8T(3 + 2 * k);
#ifndef M8_NOPF
{
const int un = getu(k + 1);
if (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(un);
}
#endif
}
if (k >= 1 || k < 0) {
const bool dry = k < 0;
const int kk = dry ? 0 : k - 1;
const int n_save = n;
#ifndef M8_HOIST
const int nt = ztargets(getu(kk), zt);
#endif
const int j = kk % NXB;
M8F(kk + 1, 13);
if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
M8F(kk + 1, 14);
M8T(4 + 2 * kk);
const __nv_bfloat16* ib = inter + j * (MAXT * 64);
const uint4 b0 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c);
const uint4 b1 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c + 8);
float* zst = reinterpret_cast<float*>(smem + ZST_OFF) + warp * (MAXT * ZST_LD);
#pragma unroll 1
for (int h = 0; h < 2; h++, n++) {
const int slot = n % NSLOT;
M8F(kk + 1, 15 + 3 * h);
if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
M8F(kk + 1, 16 + 3 * h);
#pragma unroll
for (int hb = 0; hb < NBAT; hb++) {
float acc[4][4];
#pragma unroll
for (int ii = 0; ii < 4; ii++) {
const unsigned char* rec = ring + slot * STAGE + (RPW * warp + 4 * hb + ii) * QB;
const uint4 q4 = *reinterpret_cast<const uint4*>(rec + lane * 16);
const uint32_t sw = *reinterpret_cast<const unsigned short*>(rec + 512 + lane * 2);
#ifdef M8PACKSC
const uint32_t Sp = scale2p(sw, 0, 16u + ((uint32_t)warp >> 8));
#else
const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);
#endif
acc[ii][0] = acc[ii][1] = acc[ii][2] = acc[ii][3] = 0.f;
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t a0, a1, a2, a3;
#ifdef M8PACKSC
dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif
const uint4& b = (s < 2) ? b0 : b1;
mma16816(acc[ii], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
}
}
#if defined(M8_BULKRED)
if (lane < MAXT) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
__syncwarp();
stage_z(zst, acc, g, c, nt);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (hb == NBAT - 1 && lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
if (lane < nt) {
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;"
:: "l"(zt[0] + rb), "r"(smem_u32(zst + lane * ZST_LD)) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
#elif !defined(M8_NORED)
__syncwarp();
stage_z(zst, acc, g, c, nt);
__syncwarp();
if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int idx = lane + 32 * i;
if (idx < 16 * nt) {
const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
#ifdef M8_NORED2
if (v.x == 12345.f) p.z[g] = v.y;
#else
if (!dry) red_add_v4(zt[i] + rb, v);
#endif
}
}
#else
if (acc[0][0] == 12345.f) p.z[g] = acc[1][1] + acc[2][2] + acc[3][3];
__syncwarp();
if (hb == NBAT - 1 && lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
#endif
}
M8F(kk + 1, 17 + 3 * h);
}
if (kk < 16) M8T(32 + kk);
__syncwarp();
if (lane == 0 && !dry) mbar_arrive(bars_s + (IFR + j) * 8);
if (dry) n = n_save;
}
M8F(k, 21);
if (!has && k >= 0) break;
}
M8T(59);
} else {
const int g = lane >> 2, c = lane & 3;
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
for (int k = 0;; k++) {
const int ui = getu(k);
if (ui == UL_END) break;
const int e = ui & 255, j = k % NXB, b = k % NPK;
M8F(k, 0);
const float4* pk = part + b * (4 * NCW * 32);
float4 s4[4];
#ifdef M8_PROG
#pragma unroll
for (int i = 0; i < 4; i++) {
mbar_wait(bars_s + (PKB + b * NPKB + i) * 8, (k / NPK) & 1);
s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
for (int w = 1; w < NCW; w++) {
const float4 v = pk[(i * NCW + w) * 32 + lane];
s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
}
}
M8F(k, 22);
#else
mbar_wait(bars_s + (PKB + b) * 8, (k / NPK) & 1);
M8F(k, 22);
#pragma unroll
for (int i = 0; i < 4; i++) s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
for (int w = 1; w < NCW; w++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const float4 v = pk[(i * NCW + w) * 32 + lane];
s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
}
#endif
M8F(k, 23);
float gsc = S.gs1[e];
if (fused) {
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 8; w++) tot += S.ssp[w];
gsc *= rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
}
uint32_t wa[4], wb[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ga = s4[i].x * gsc, gb = s4[i].y * gsc, ua = s4[i].z * gsc, ub = s4[i].w * gsc;
const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua, vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
const float na = __shfl_down_sync(FULL, va, 4), nb = __shfl_down_sync(FULL, vb, 4);
wa[i] = bf2(va, na); wb[i] = bf2(vb, nb);
}
if (k >= NXB) {
mbar_wait(bars_s + (IFR + j) * 8, ((k / NXB) - 1) & 1);
if (lane == 0) mbar_arrive_remote(map_rank(bars_s + (FRE + j) * 8, other));
mbar_wait_cl(bars_s + (FRE + j) * 8, ((k / NXB) - 1) & 1);
}
M8F(k, 24);
if ((g & 1) == 0) {
__nv_bfloat16* ib = inter + j * (MAXT * 64);
const uint32_t rbar = map_rank(bars_s + (XCH + j) * 8, other);
#pragma unroll
for (int i = 0; i < 4; i++) {
const int f = 8 * (4 * (int)rank + i) + g;
uint32_t* la = reinterpret_cast<uint32_t*>(ib + (2 * c) * 64 + f);
uint32_t* lb = reinterpret_cast<uint32_t*>(ib + (2 * c + 1) * 64 + f);
*la = wa[i];
*lb = wb[i];
st_async_b32(map_rank(smem_u32(la), other), wa[i], rbar);
st_async_b32(map_rank(smem_u32(lb), other), wb[i], rbar);
}
}
__syncwarp();
if (lane == 0) { mbar_arrive(bars_s + (PKF + b) * 8); mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2); }
M8F(k, 25);
}
}
__syncwarp();
cluster_sync();
M8T(60);
if (Dg > 0 && tid == 0) {
__threadfence();
if (atomicAdd(p.pool + 1, 1) == (int)gridDim.x - 1) { p.pool[0] = 0; p.pool[1] = 0; }
}
}
__global__ void __launch_bounds__(512) moe8c_kernel(float* z, const int* ids, const int* ls_ptr, const float* topw,
const float* postw, __nv_bfloat16* out, float* pz, float* lz,
const float* gs2, const unsigned* amask, int hoist) {
M8T(61);
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
__shared__ float red[TOPK][16];
__shared__ float coef[TOPK];
const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int f0 = tid * 8;
float pw[8];
{
const float4 a = __ldg(reinterpret_cast<const float4*>(postw + f0));
const float4 b = __ldg(reinterpret_cast<const float4*>(postw + f0 + 4));
pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
}
#ifndef M8_NOCPRE
const int ls = *ls_ptr;
const float gsl = __ldg(gs2 + lane);
int idv[TOPK];
float twv = 0.f;
if (hoist) {
#pragma unroll
for (int s = 0; s < TOPK; s++) idv[s] = __ldcg(ids + t * TOPK + s);
twv = tid < TOPK ? __ldcg(topw + t * TOPK + tid) : 0.f;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
M8T(62);
if (!hoist) {
#pragma unroll
for (int s = 0; s < TOPK; s++) idv[s] = __ldcg(ids + t * TOPK + s);
twv = tid < TOPK ? __ldcg(topw + t * TOPK + tid) : 0.f;
}
if (pz) {
reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
if (tid < 64) reinterpret_cast<float4*>(lz + (size_t)t * 256)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
}
const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;
unsigned local = 0;
float zz[TOPK][8];
#pragma unroll
for (int s = 0; s < TOPK; s++) {
const int e = idv[s] - ls;
const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
const float gg = __shfl_sync(FULL, gsl, e & 31);
if (lo) local |= 1u << s;
float ss = 0.f;
if (lo) {
float* zr = z + (size_t)(t * TOPK + s) * HD + f0;
const float4 za_ = __ldcg(reinterpret_cast<const float4*>(zr)), zb_ = __ldcg(reinterpret_cast<const float4*>(zr + 4));
zz[s][0] = za_.x * gg * pw[0]; zz[s][1] = za_.y * gg * pw[1]; zz[s][2] = za_.z * gg * pw[2]; zz[s][3] = za_.w * gg * pw[3];
zz[s][4] = zb_.x * gg * pw[4]; zz[s][5] = zb_.y * gg * pw[5]; zz[s][6] = zb_.z * gg * pw[6]; zz[s][7] = zb_.w * gg * pw[7];
reinterpret_cast<float4*>(zr)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
reinterpret_cast<float4*>(zr)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < 8; k++) ss += zz[s][k] * zz[s][k];
} else {
#pragma unroll
for (int k = 0; k < 8; k++) zz[s][k] = 0.f;
}
#else
asm volatile("griddepcontrol.wait;" ::: "memory");
M8T(62);
if (pz) {
reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
if (tid < 64) reinterpret_cast<float4*>(lz + (size_t)t * 256)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
}
const int ls = *ls_ptr;
const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;
unsigned local = 0;
float g2s[TOPK];
#pragma unroll
for (int s = 0; s < TOPK; s++) {
const int e = __ldg(ids + t * TOPK + s) - ls;
const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
if (lo) local |= 1u << s;
g2s[s] = lo ? __ldg(gs2 + e) : 0.f;
}
float zz[TOPK][8];
#pragma unroll
for (int s = 0; s < TOPK; s++) {
float ss = 0.f;
if (local >> s & 1) {
float* zr = z + (size_t)(t * TOPK + s) * HD + f0;
const float4 a = __ldcg(reinterpret_cast<const float4*>(zr));
const float4 b = __ldcg(reinterpret_cast<const float4*>(zr + 4));
const float gg = g2s[s];
zz[s][0] = a.x * gg * pw[0]; zz[s][1] = a.y * gg * pw[1]; zz[s][2] = a.z * gg * pw[2]; zz[s][3] = a.w * gg * pw[3];
zz[s][4] = b.x * gg * pw[4]; zz[s][5] = b.y * gg * pw[5]; zz[s][6] = b.z * gg * pw[6]; zz[s][7] = b.w * gg * pw[7];
reinterpret_cast<float4*>(zr)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
reinterpret_cast<float4*>(zr)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < 8; k++) ss += zz[s][k] * zz[s][k];
} else {
#pragma unroll
for (int k = 0; k < 8; k++) zz[s][k] = 0.f;
}
#endif
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
if (lane == 0) red[s][warp] = ss;
}
__syncthreads();
if (tid < TOPK) {
float ss = 0.f;
for (int w = 0; w < 16; w++) ss += red[tid][w];
#ifndef M8_NOCPRE
coef[tid] = (local >> tid & 1) ? twv * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
#else
coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
#endif
}
__syncthreads();
float o[8];
#pragma unroll
for (int k = 0; k < 8; k++) o[k] = 0.f;
#pragma unroll
for (int s = 0; s < TOPK; s++) {
const float cf = coef[s];
#pragma unroll
for (int k = 0; k < 8; k++) o[k] += cf * zz[s][k];
}
uint4 v;
v.x = bf2(o[0], o[1]); v.y = bf2(o[2], o[3]); v.z = bf2(o[4], o[5]); v.w = bf2(o[6], o[7]);
*reinterpret_cast<uint4*>(out + (size_t)t * HD + f0) = v;
M8T(63);
}
template <int SL>
__global__ void __launch_bounds__(HD / SL / 4) moe8c2_kernel(float* z, const int* ids, const int* ls_ptr, const float* topw,
const float* postw, __nv_bfloat16* out, const float* gs2,
const unsigned* amask) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int NT = HD / SL / 4, NW = NT / 32;
__shared__ float red[TOPK][NW];
__shared__ float part[TOPK];
__shared__ float coef[TOPK];
const int t = blockIdx.x / SL, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const uint32_t r = cluster_rank();
const int f0 = (int)r * (HD / SL) + tid * 4;
const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + f0));
asm volatile("griddepcontrol.wait;" ::: "memory");
const int ls = *ls_ptr;
const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;
unsigned local = 0;
float g2s[TOPK];
#pragma unroll
for (int s = 0; s < TOPK; s++) {
const int e = __ldg(ids + t * TOPK + s) - ls;
const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
if (lo) local |= 1u << s;
g2s[s] = lo ? __ldg(gs2 + e) : 0.f;
}
float4 zv[TOPK];
#pragma unroll
for (int s = 0; s < TOPK; s++)
zv[s] = (local >> s & 1) ? __ldcg(reinterpret_cast<const float4*>(z + (size_t)(t * TOPK + s) * HD + f0))
: make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int s = 0; s < TOPK; s++) {
const float gg = g2s[s];
zv[s].x *= gg * pw.x; zv[s].y *= gg * pw.y; zv[s].z *= gg * pw.z; zv[s].w *= gg * pw.w;
if (local >> s & 1) *reinterpret_cast<float4*>(z + (size_t)(t * TOPK + s) * HD + f0) = make_float4(0.f, 0.f, 0.f, 0.f);
float ss = zv[s].x * zv[s].x + zv[s].y * zv[s].y + zv[s].z * zv[s].z + zv[s].w * zv[s].w;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
if (lane == 0) red[s][warp] = ss;
}
__syncthreads();
if (tid < TOPK) {
float ss = 0.f;
#pragma unroll
for (int w = 0; w < NW; w++) ss += red[tid][w];
part[tid] = ss;
}
cluster_sync();
if (tid < TOPK) {
float tot = 0.f;
#pragma unroll
for (int q = 0; q < SL; q++) {
float v;
asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(map_rank(smem_u32(&part[tid]), (uint32_t)q)) : "memory");
tot += v;
}
coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(tot * (1.f / HD) + 1e-8f) : 0.f;
}
__syncthreads();
float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
for (int s = 0; s < TOPK; s++) {
const float cf = coef[s];
o0 += cf * zv[s].x; o1 += cf * zv[s].y; o2 += cf * zv[s].z; o3 += cf * zv[s].w;
}
uint2 v;
v.x = bf2(o0, o1); v.y = bf2(o2, o3);
*reinterpret_cast<uint2*>(out + (size_t)t * HD + f0) = v;
cluster_sync();
}
}
static int g_m8c_slices = 1;
void moe8c_slices(int64_t s) { g_m8c_slices = (int)s; }
void moe8_trace(torch::Tensor out) {
}
void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
m8::Params p = {};
p.cap = (int)((grid >> 16) & 0xFF);
p.amax = (int)((grid >> 24) & 0xF);
p.dynpct = (int)((grid >> 32) & 0xFF);
p.front = (int)((grid >> 49) & 0x1);
p.warm = (int)((grid >> 40) & 0x1);
p.etma = (int)((grid >> 41) & 0x1);
p.ltrig = (int)((grid >> 42) & 0x1);
p.idf = (int)((grid >> 43) & 0x1);
p.prew2 = (int)((grid >> 44) & 0x1);
p.xbulk = (int)((grid >> 50) & 0x1) && x.size(0) == 1;
p.froute = (int)((grid >> 51) & 0x1) && x.size(0) == 1;
p.fastr = (int)((grid >> 56) & 0x1);
p.cdry = (int)((grid >> 54) & 0x3);
p.dryr = (int)((grid >> 52) & 0x1);
p.cxb = (int)((grid >> 53) & 0x1);
if ((grid >> 45) & 1) {
TORCH_CHECK(pp.numel() == 0 && lg.numel() >= 2 && lg.scalar_type() == at::kInt, "moe8 early routing: flags");
p.rflag = lg.data_ptr<int>() + 1;
p.ecap = (int)((grid >> 46) & 0x7);
TORCH_CHECK(p.prew2 && p.amax == 0 && p.dynpct == 0, "moe8 early routing: the pre-warm path only");
}
grid &= 0xFFFF;
if (p.dynpct > 0) {
TORCH_CHECK(p.dynpct <= 100 && amask.numel() >= 4, "moe8 dynamic tail: pool counters (amask[1..2])");
p.pool = amask.data_ptr<int>() + 1;
}
TORCH_CHECK(p.amax <= m8::MAXT, "moe8: amax <= 8");
if (p.amax > 0) {
TORCH_CHECK(amask.numel() >= 1, "moe8 hybrid: amask");
p.amask_out = reinterpret_cast<unsigned*>(amask.data_ptr<int>());
}
if (pp.numel() > 0) {
TORCH_CHECK(x.size(0) == 1, "moe8 fused mode: T = 1");
p.pp = pp.data_ptr<float>(); p.lg = lg.data_ptr<float>(); p.rbias = rbias.data_ptr<float>(); p.gain = gain.data_ptr<float>();
p.ids_out = ids.data_ptr<int>(); p.wts_out = wts.data_ptr<float>();
}
p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
p.ids = ids.data_ptr<int>();
p.ls_ptr = ls.data_ptr<int>();
p.T = (int)x.size(0);
TORCH_CHECK(p.T <= (p.amax > 0 ? m8::MAXTH : m8::MAXTT), "moe8: at most 32 tokens (256 in hybrid mode)");
TORCH_CHECK(z.numel() >= (int64_t)p.T * 8 * 4096, "moe8: z rows");
p.w1 = w1.data_ptr<uint8_t>();
p.w2q = w2q.data_ptr<uint8_t>();
p.gs1 = gs1.data_ptr<float>();
p.gs2 = gs2.data_ptr<float>();
p.z = z.data_ptr<float>();
static bool init = false;
if (!init) {
cudaFuncSetAttribute(m8::moe8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, m8::SMEM_BYTES);
init = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)(grid & ~1LL));
cfg.blockDim = dim3(m8::NTHREADS);
cfg.dynamicSmemBytes = m8::SMEM_BYTES;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8_kernel, p) == cudaSuccess, "moe8 launch");
}
void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask, int64_t flags) {
const int T = (int)out.size(0);
const int sl = g_m8c_slices >= 0 ? g_m8c_slices : (T <= 16 ? 8 : T <= 32 ? 4 : 1);
if (sl > 1 && pz.numel() == 0) {
cudaLaunchConfig_t cf2 = {};
cf2.gridDim = dim3((unsigned)(T * sl));
cf2.blockDim = dim3((unsigned)(m8::HD / sl / 4));
cf2.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute a2[2];
a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
a2[0].val.programmaticStreamSerializationAllowed = 1;
a2[1].id = cudaLaunchAttributeClusterDimension;
a2[1].val.clusterDim.x = (unsigned)sl; a2[1].val.clusterDim.y = 1; a2[1].val.clusterDim.z = 1;
cf2.attrs = a2;
cf2.numAttrs = 2;
const unsigned* amp = amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr;
cudaError_t er;
if (sl == 8)
er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<8>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
gs2.data_ptr<float>(), amp);
else if (sl == 4)
er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<4>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
gs2.data_ptr<float>(), amp);
else
er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<2>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
gs2.data_ptr<float>(), amp);
TORCH_CHECK(er == cudaSuccess, "moe8c2 launch: ", cudaGetErrorString(er));
return;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)out.size(0));
cfg.blockDim = dim3(512);
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8c_kernel, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
topw.data_ptr<float>(), postw.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
pz.numel() ? pz.data_ptr<float>() : (float*)nullptr,
lz.numel() ? lz.data_ptr<float>() : (float*)nullptr, gs2.data_ptr<float>(),
amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr,
(int)(flags & 1)) == cudaSuccess,
"moe8c launch");
}
